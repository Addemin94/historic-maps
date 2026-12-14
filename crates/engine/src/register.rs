//! Registering historic photos against modern satellite imagery.
//!
//! 1. Consecutive frames in a strip are phase-correlated. Their pixel shift versus the
//!    distance between exposure points gives metres per pixel and how the image is
//!    rotated relative to the flight direction.
//! 2. Each photo is then searched against satellite imagery with masked normalised
//!    cross-correlation (FFT over all shifts), around that prior: first coarse over
//!    ±2 km, then fine around the best hit. Coastlines and bare rock carry the match.
//! 3. `finalize` accepts confident matches, drops ones that disagree with their strip
//!    neighbours and interpolates the rest along the strip.

use anyhow::{Context, Result};
use common::{Fit, Photo, sweref};
use image::{GrayImage, imageops, imageops::FilterType};
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    f64::consts::PI,
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tokio::sync::Semaphore;

/// Frame-pair calibrations (raw measurements, independent of how they're used), under the cache dir.
pub const PAIRS_DIR: &str = "register-v1/pairs";
/// Registration results, one `FitResult` per photo id; bump when the search changes.
pub const FITS_DIR: &str = "register-v3/fits";

// ---------------------------------------------------------------------------------------------
// Reference imagery

const REF_ZOOM: u8 = 14;
const REF_URL: &str = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile";

/// Satellite tiles (Esri World Imagery), cached on disk forever.
pub struct RefTiles {
    http: reqwest::Client,
    dir: PathBuf,
    mem: Mutex<HashMap<(u32, u32), Arc<GrayImage>>>,
    permits: Semaphore,
    /// When set, reference grids come from this WMS (in SWEREF 99 TM) instead of satellite tiles.
    wms: Option<WmsReference>,
}

/// A WMS serving SWEREF 99 TM (EPSG:3006), e.g. Lantmäteriet's historical orthophotos.
pub struct WmsReference {
    pub url: String,
    pub layer: String,
    /// HTTP Basic credentials.
    pub user: String,
    pub pass: String,
}

/// A north-up raster in SWEREF 99 TM, centred on the point it was sampled around.
pub struct Grid {
    pub w: usize,
    pub h: usize,
    pub res: f64,
    pub data: Vec<f32>,
}

fn global_px(lon: f64, lat: f64) -> (f64, f64) {
    let n = (1u64 << REF_ZOOM) as f64 * 256.0;
    let x = (lon + 180.0) / 360.0 * n;
    let y = (1.0 - lat.to_radians().tan().asinh() / PI) / 2.0 * n;
    (x, y)
}

impl RefTiles {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            http: reqwest::Client::builder().user_agent("historic-maps (personal viewer)").build().expect("http client"),
            dir,
            mem: Mutex::new(HashMap::new()),
            permits: Semaphore::new(4),
            wms: None,
        }
    }

    /// Reference imagery from a WMS instead of satellite tiles.
    pub fn with_wms(mut self, wms: WmsReference) -> Self {
        self.wms = Some(wms);
        self
    }

    async fn wms_grid(&self, wms: &WmsReference, e0: f64, n0: f64, w: usize, h: usize, res: f64) -> Result<Grid> {
        // WMS 1.3.0 uses EPSG:3006's own axis order: northing first.
        let (e1, n1) = (e0 + w as f64 * res, n0 - h as f64 * res);
        let url = format!(
            "{}?service=WMS&version=1.3.0&request=GetMap&layers={}&styles=&crs=EPSG:3006&bbox={n1},{e0},{n0},{e1}&width={w}&height={h}&format=image/jpeg",
            wms.url, wms.layer
        );
        let bytes = {
            let _permit = self.permits.acquire().await?;
            self.http.get(&url).basic_auth(&wms.user, Some(&wms.pass)).send().await?.error_for_status()?.bytes().await?
        };
        let img = image::load_from_memory(&bytes).context("reference WMS image")?.to_luma8();
        anyhow::ensure!(img.width() as usize == w && img.height() as usize == h, "reference WMS returned {}x{}", img.width(), img.height());
        Ok(Grid { w, h, res, data: img.iter().map(|&v| v as f32).collect() })
    }

    async fn tile(&self, x: u32, y: u32) -> Result<Arc<GrayImage>> {
        if let Some(t) = self.mem.lock().unwrap().get(&(x, y)) {
            return Ok(t.clone());
        }
        let path = self.dir.join(format!("{REF_ZOOM}/{x}_{y}.jpg"));
        let bytes = match tokio::fs::read(&path).await {
            Ok(b) => b,
            Err(_) => {
                let _permit = self.permits.acquire().await?;
                let url = format!("{REF_URL}/{REF_ZOOM}/{y}/{x}");
                let b = self.http.get(&url).send().await?.error_for_status()?.bytes().await?.to_vec();
                tokio::fs::create_dir_all(path.parent().unwrap()).await?;
                tokio::fs::write(&path, &b).await?;
                b
            }
        };
        let img = Arc::new(image::load_from_memory(&bytes).with_context(|| format!("ref tile {x}/{y}"))?.to_luma8());
        let mut mem = self.mem.lock().unwrap();
        if mem.len() > 2000 {
            mem.clear();
        }
        mem.insert((x, y), img.clone());
        Ok(img)
    }

    /// Samples a grid of `w` x `h` cells centred on (ce, cn).
    pub async fn grid(&self, ce: f64, cn: f64, w: usize, h: usize, res: f64) -> Result<Grid> {
        let e0 = ce - (w as f64 / 2.0 + 0.5) * res;
        let n0 = cn + (h as f64 / 2.0 + 0.5) * res;
        if let Some(wms) = &self.wms {
            return self.wms_grid(wms, e0, n0, w, h, res).await;
        }
        let corners = [(e0, n0), (e0 + w as f64 * res, n0), (e0, n0 - h as f64 * res), (e0 + w as f64 * res, n0 - h as f64 * res)]
            .map(|(e, n)| sweref::to_lonlat(e, n))
            .map(|(lon, lat)| global_px(lon, lat));
        let tx0 = (corners.iter().map(|c| c.0).fold(f64::MAX, f64::min) / 256.0).floor() as u32;
        let tx1 = (corners.iter().map(|c| c.0).fold(f64::MIN, f64::max) / 256.0).floor() as u32;
        let ty0 = (corners.iter().map(|c| c.1).fold(f64::MAX, f64::min) / 256.0).floor() as u32;
        let ty1 = (corners.iter().map(|c| c.1).fold(f64::MIN, f64::max) / 256.0).floor() as u32;
        let mut tiles = HashMap::new();
        for x in tx0..=tx1 {
            for y in ty0..=ty1 {
                tiles.insert((x, y), self.tile(x, y).await?);
            }
        }
        tokio::task::spawn_blocking(move || {
            let sample = |e: f64, n: f64| {
                let (lon, lat) = sweref::to_lonlat(e, n);
                let (gx, gy) = global_px(lon, lat);
                let t = &tiles[&((gx / 256.0) as u32, (gy / 256.0) as u32)];
                t.get_pixel((gx % 256.0) as u32, (gy % 256.0) as u32).0[0] as f32
            };
            // Average four sub-samples per cell so coarse grids don't alias.
            let q = res / 4.0;
            let mut data = Vec::with_capacity(w * h);
            for r in 0..h {
                for c in 0..w {
                    let e = e0 + (c as f64 + 0.5) * res;
                    let n = n0 - (r as f64 + 0.5) * res;
                    data.push((sample(e - q, n - q) + sample(e + q, n - q) + sample(e - q, n + q) + sample(e + q, n + q)) / 4.0);
                }
            }
            Grid { w, h, res, data }
        })
        .await
        .map_err(Into::into)
    }
}

// ---------------------------------------------------------------------------------------------
// FFT helpers

struct Fft2 {
    w: usize,
    h: usize,
    row: [Arc<dyn Fft<f32>>; 2],
    col: [Arc<dyn Fft<f32>>; 2],
}

impl Fft2 {
    fn new(w: usize, h: usize) -> Self {
        let mut p = FftPlanner::new();
        Self { w, h, row: [p.plan_fft_forward(w), p.plan_fft_inverse(w)], col: [p.plan_fft_forward(h), p.plan_fft_inverse(h)] }
    }

    fn run(&self, data: &mut [Complex32], inverse: bool) {
        let i = inverse as usize;
        for r in data.chunks_exact_mut(self.w) {
            self.row[i].process(r);
        }
        let mut buf = vec![Complex32::default(); self.h];
        for c in 0..self.w {
            for r in 0..self.h {
                buf[r] = data[r * self.w + c];
            }
            self.col[i].process(&mut buf);
            for r in 0..self.h {
                data[r * self.w + c] = buf[r];
            }
        }
        if inverse {
            let k = 1.0 / (self.w * self.h) as f32;
            data.iter_mut().for_each(|v| *v *= k);
        }
    }

    fn forward(&self, real: &[f32]) -> Vec<Complex32> {
        let mut d: Vec<Complex32> = real.iter().map(|&v| Complex32::new(v, 0.0)).collect();
        self.run(&mut d, false);
        d
    }

    /// Circular cross-correlation: out[t] = sum_x a[x + t] * b[x].
    fn correlate(&self, fa: &[Complex32], fb: &[Complex32]) -> Vec<f32> {
        let mut d: Vec<Complex32> = fa.iter().zip(fb).map(|(a, b)| a * b.conj()).collect();
        self.run(&mut d, true);
        d.into_iter().map(|c| c.re).collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Frame-to-frame calibration

/// Long side of the images used for phase correlation.
const PAIR_WORK_PX: f64 = 256.0;
/// Phase-correlation peaks weaker than this (relative to the background) are noise.
pub const STRONG_PEAK: f64 = 2.0;

/// What one pair of consecutive frames says about the first frame's geometry.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PairCal {
    pub m_per_px: f64,
    /// Image-top direction minus flight heading, degrees.
    pub rel_deg: f64,
    pub peak: f64,
}

fn hann(i: usize, n: usize) -> f32 {
    (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()) as f32
}

/// Content at p in `a` appears at p - shift in `b`. Returns (shift_x, shift_y, peak) in `a`'s pixels.
fn pair_shift(a: &GrayImage, b: &GrayImage) -> (f64, f64, f64) {
    let k = PAIR_WORK_PX / a.width().max(a.height()) as f64;
    let (w, h) = ((a.width() as f64 * k).round() as u32, (a.height() as f64 * k).round() as u32);
    let prep = |img: &GrayImage| {
        let img = imageops::resize(img, w, h, FilterType::Triangle);
        let mean = img.iter().map(|&v| v as f32).sum::<f32>() / (w * h) as f32;
        img.enumerate_pixels()
            .map(|(x, y, p)| (p.0[0] as f32 - mean) * hann(x as usize, w as usize) * hann(y as usize, h as usize))
            .collect::<Vec<f32>>()
    };
    let (w, h) = (w as usize, h as usize);
    let fft = Fft2::new(w, h);
    let fa = fft.forward(&prep(a));
    let fb = fft.forward(&prep(b));
    let mut x: Vec<Complex32> = fa
        .iter()
        .zip(&fb)
        .map(|(a, b)| {
            let v = a * b.conj();
            v / (v.norm() + 1e-9)
        })
        .collect();
    fft.run(&mut x, true);
    let vals: Vec<f32> = x.iter().map(|c| c.re).collect();
    let (imax, &max) = vals.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    let mut sorted = vals.clone();
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let bg = sorted[1..50].iter().sum::<f32>() / 49.0;
    let (mut ix, mut iy) = ((imax % w) as i64, (imax / w) as i64);
    if ix > w as i64 / 2 {
        ix -= w as i64;
    }
    if iy > h as i64 / 2 {
        iy -= h as i64;
    }
    (ix as f64 / k, iy as f64 / k, (max / bg.max(1e-9)) as f64)
}

/// Calibration from frame `a` to the next frame `b` (raw exposure points, not registered ones).
pub fn calibrate_pair(pa: &Photo, a: &GrayImage, pb: &Photo, b: &GrayImage) -> Option<PairCal> {
    if (a.width() > a.height()) != (b.width() > b.height()) {
        return None;
    }
    let (mx, my, peak) = pair_shift(a, b);
    let (de, dn) = (pb.e - pa.e, pb.n - pa.n);
    let pix = mx.hypot(my);
    if pix < 1.0 {
        return None;
    }
    // The camera moved by +shift in image pixels (x right, y down).
    let ground = de.atan2(dn).to_degrees();
    let img = mx.atan2(-my).to_degrees();
    Some(PairCal { m_per_px: de.hypot(dn) / pix, rel_deg: (ground - img - pa.heading_deg).rem_euclid(360.0), peak })
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

/// Median of angles that may wrap around 0/360.
fn median_angle(v: Vec<f64>) -> Option<f64> {
    let first = *v.first()?;
    // Unwrap relative to the first angle, then take the median.
    median(v.into_iter().map(|a| first + ((a - first + 180.0).rem_euclid(360.0) - 180.0)).collect()).map(|a| a.rem_euclid(360.0))
}

/// Starting geometry for the absolute search.
#[derive(Clone, Copy, Debug)]
pub struct Prior {
    pub rotation_deg: f64,
    pub side_m: f64,
    /// No usable frame pairs: search all four 90° orientations and a wide scale range.
    pub uncertain: bool,
}

/// Pair scales further than this factor from the camera estimate are failed correlations.
const PLAUSIBLE_SCALE: (f64, f64) = (0.6, 1.6);

/// Starting geometry for each photo of a strip. Scale is one value per strip (same
/// altitude and camera), the median of plausible strong pairs. Rotation comes from the
/// photo's own pairs if any (hand-held cameras turn between frames), else the strip's.
/// `pairs` maps frame number -> calibration with the next frame.
pub fn priors(strip: &[(&Photo, &GrayImage)], pairs: &HashMap<u32, PairCal>) -> HashMap<String, Prior> {
    let landscape = |img: &GrayImage| img.width() >= img.height();
    let orientation: HashMap<u32, bool> = strip.iter().filter_map(|(p, img)| Some((p.number?, landscape(img)))).collect();
    // Camera-based guess of metres per pixel, to throw out absurd pair scales.
    let estimate = median(strip.iter().map(|(p, img)| p.side_m / img.width().min(img.height()) as f64).collect());
    let strong: Vec<(u32, PairCal)> = pairs
        .iter()
        .filter(|(_, c)| c.peak >= STRONG_PEAK)
        .filter(|(_, c)| estimate.is_some_and(|e| (PLAUSIBLE_SCALE.0..=PLAUSIBLE_SCALE.1).contains(&(c.m_per_px / e))))
        .map(|(&n, &c)| (n, c))
        .collect();
    let strip_m_per_px = median(strong.iter().map(|(_, c)| c.m_per_px).collect());

    strip
        .iter()
        .map(|(p, img)| {
            let short_px = img.width().min(img.height()) as f64;
            let num = p.number.unwrap_or(0);
            let own: Vec<f64> = strong.iter().filter(|(n, _)| *n == num || n + 1 == num).map(|(_, c)| c.rel_deg).collect();
            let same: Vec<f64> = strong.iter().filter(|(n, _)| orientation.get(n) == Some(&landscape(img))).map(|(_, c)| c.rel_deg).collect();
            let rel = median_angle(own).or_else(|| median_angle(same));
            let prior = match (strip_m_per_px, rel) {
                (Some(m), Some(rel)) => Prior { rotation_deg: p.heading_deg + rel, side_m: m * short_px, uncertain: false },
                _ => Prior { rotation_deg: p.heading_deg, side_m: p.side_m, uncertain: true },
            };
            (p.id.clone(), prior)
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Absolute registration

const COARSE_RES: f64 = 20.0;
/// Lantmäteriet's exposure points are only a first guess, so search widely.
const COARSE_SEARCH_M: f64 = 2000.0;
const FINE_RES: f64 = 8.0;
const FINE_SEARCH_M: f64 = 80.0;
/// Second-best peaks closer than this to the best one are the same peak.
const SECOND_PEAK_EXCLUSION_M: f64 = 250.0;

/// Result of the search for one photo, kept on disk. Accept/reject is decided later
/// in `finalize`, so thresholds can be tuned without re-running the search.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FitResult {
    pub prior_rotation: f64,
    pub prior_side: f64,
    pub e: f64,
    pub n: f64,
    pub rotation: f64,
    pub side: f64,
    /// Best normalised cross-correlation (coarse stage).
    pub ncc: f64,
    /// Best correlation at least `SECOND_PEAK_EXCLUSION_M` away from the best one.
    pub second: f64,
    /// Second pass: searched close to a position interpolated from matched neighbours.
    #[serde(default)]
    pub narrow: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchArea {
    /// Around Lantmäteriet's exposure point, which may be well off.
    Wide,
    /// Around a position interpolated from matched neighbours in the strip.
    Narrow,
}

/// How far the second pass searches around the interpolated position.
const NARROW_SEARCH_M: f64 = 400.0;

fn standardize(v: &mut [f32]) {
    let n = v.len() as f32;
    let mean = v.iter().sum::<f32>() / n;
    let std = (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt().max(1e-6);
    v.iter_mut().for_each(|x| *x = (*x - mean) / std);
}

struct Hit {
    ncc: f32,
    rotation: f64,
    side: f64,
    de: f64,
    dn: f64,
}

/// Grid size that fits the template at every searched shift without wrap-around.
pub fn grid_cells(radius_m: f64, search_m: f64, res: f64) -> usize {
    (2.0 * (radius_m + search_m) / res).ceil() as usize + 4
}

/// Masked NCC of the photo against `refg` for every (rotation, side) combination and
/// every shift up to `search_m`. Returns the best hit and the best value elsewhere.
fn search_stage(photo: &GrayImage, aspect: f64, refg: &Grid, combos: &[(f64, f64)], search_m: f64) -> (Hit, f32) {
    let (w, h, res) = (refg.w, refg.h, refg.res);
    let fft = Fft2::new(w, h);
    let mut r = refg.data.clone();
    standardize(&mut r);
    let r2: Vec<f32> = r.iter().map(|v| v * v).collect();
    let (fr, fr2) = (fft.forward(&r), fft.forward(&r2));
    let s = (search_m / res).round() as i64;
    let (cx, cy) = ((w / 2) as f64, (h / 2) as f64);

    // Photo downscaled so one pixel is about half a grid cell.
    let longest = combos.iter().map(|c| c.1).fold(0.0, f64::max) * aspect.max(1.0 / aspect);
    let m_per_px = longest / photo.width().max(photo.height()) as f64;
    let f = (res / 2.0 / m_per_px).max(1.0);
    let small = imageops::resize(photo, (photo.width() as f64 / f) as u32, (photo.height() as f64 / f) as u32, FilterType::Triangle);
    let (pw, ph) = (small.width() as f64, small.height() as f64);

    let mut best = Hit { ncc: -2.0, rotation: 0.0, side: 0.0, de: 0.0, dn: 0.0 };
    let mut maps = Vec::with_capacity(combos.len());
    for &(rot, side) in combos {
        let short = side / 2.0;
        let (hw, hh) = if aspect >= 1.0 { (short * aspect, short) } else { (short, short / aspect) };
        let t = rot.to_radians();
        let (right, up) = ((t.cos(), -t.sin()), (t.sin(), t.cos()));
        let mut tm = vec![0.0f32; w * h];
        let mut m = vec![0.0f32; w * h];
        let mut vals = Vec::new();
        for row in 0..h {
            for col in 0..w {
                let (de, dn) = ((col as f64 - cx) * res, (cy - row as f64) * res);
                let u = (de * right.0 + dn * right.1) / hw;
                let v = (de * up.0 + dn * up.1) / hh;
                if u.abs() <= 1.0 && v.abs() <= 1.0 {
                    let px = ((u + 1.0) / 2.0 * (pw - 1.0)).round() as u32;
                    let py = ((1.0 - v) / 2.0 * (ph - 1.0)).round() as u32;
                    tm[row * w + col] = small.get_pixel(px, py).0[0] as f32;
                    m[row * w + col] = 1.0;
                    vals.push(row * w + col);
                }
            }
        }
        // Standardise the template over its own footprint.
        let n = vals.len() as f32;
        let mean = vals.iter().map(|&i| tm[i]).sum::<f32>() / n;
        let std = (vals.iter().map(|&i| (tm[i] - mean).powi(2)).sum::<f32>() / n).sqrt().max(1e-6);
        for &i in &vals {
            tm[i] = (tm[i] - mean) / std;
        }
        // With a standardised template, sum(T) = 0 and sum(T^2) = n.
        let (fm, fmt) = (fft.forward(&m), fft.forward(&tm));
        let (sr, sr2, str_) = (fft.correlate(&fr, &fm), fft.correlate(&fr2, &fm), fft.correlate(&fr, &fmt));

        let side_cells = (2 * s + 1) as usize;
        let mut map = vec![-2.0f32; side_cells * side_cells];
        for ty in -s..=s {
            for tx in -s..=s {
                let idx = (ty.rem_euclid(h as i64) as usize) * w + tx.rem_euclid(w as i64) as usize;
                let var_r = sr2[idx] - sr[idx] * sr[idx] / n;
                let ncc = if var_r > 1e-3 { str_[idx] / (n * var_r).sqrt() } else { -2.0 };
                map[(ty + s) as usize * side_cells + (tx + s) as usize] = ncc;
                if ncc > best.ncc {
                    best = Hit { ncc, rotation: rot, side, de: tx as f64 * res, dn: -ty as f64 * res };
                }
            }
        }
        maps.push(map);
    }

    let excl = (SECOND_PEAK_EXCLUSION_M / res).powi(2);
    let (bx, by) = (best.de / res, -best.dn / res);
    let side_cells = (2 * s + 1) as usize;
    let mut second = -2.0f32;
    for map in &maps {
        for (i, &v) in map.iter().enumerate() {
            let (tx, ty) = ((i % side_cells) as f64 - s as f64, (i / side_cells) as f64 - s as f64);
            if (tx - bx).powi(2) + (ty - by).powi(2) > excl && v > second {
                second = v;
            }
        }
    }
    (best, second)
}

fn coarse_combos(prior: &Prior, search: SearchArea) -> Vec<(f64, f64)> {
    let quads: &[f64] = if prior.uncertain { &[0.0, 90.0, 180.0, 270.0] } else { &[0.0] };
    let scales: &[f64] = match (search, prior.uncertain) {
        (SearchArea::Narrow, _) => &[0.95, 1.0, 1.05],
        (SearchArea::Wide, true) => &[0.7, 0.8, 0.9, 1.0, 1.15, 1.3],
        (SearchArea::Wide, false) => &[0.9, 1.0, 1.1],
    };
    let rotations: Vec<i32> = match search {
        SearchArea::Narrow => (-6..=6).step_by(2).collect(),
        SearchArea::Wide => (-12..=12).step_by(3).collect(),
    };
    let mut out = Vec::new();
    for q in quads {
        for &d in &rotations {
            for s in scales {
                out.push((prior.rotation_deg + q + d as f64, prior.side_m * s));
            }
        }
    }
    out
}

/// Two-stage search around `centre`. `ref_at` samples reference imagery: (centre e, centre n, w, h, res).
pub async fn register<F, Fut>(photo: Arc<GrayImage>, centre: (f64, f64), prior: Prior, search: SearchArea, ref_at: F, cpu: &Semaphore) -> Result<FitResult>
where
    F: Fn(f64, f64, usize, usize, f64) -> Fut,
    Fut: Future<Output = Result<Grid>>,
{
    let aspect = photo.width() as f64 / photo.height() as f64;
    let radius = |side: f64| side / 2.0 * aspect.max(1.0 / aspect).hypot(1.0);

    let combos = coarse_combos(&prior, search);
    let search_m = if search == SearchArea::Wide { COARSE_SEARCH_M } else { NARROW_SEARCH_M };
    let max_side = combos.iter().map(|c| c.1).fold(0.0, f64::max);
    let cells = grid_cells(radius(max_side), search_m, COARSE_RES);
    let coarse_ref = ref_at(centre.0, centre.1, cells, cells, COARSE_RES).await?;
    let (hit, second) = {
        let _permit = cpu.acquire().await?;
        let photo = photo.clone();
        tokio::task::spawn_blocking(move || search_stage(&photo, aspect, &coarse_ref, &combos, search_m)).await?
    };

    let (ce, cn) = (centre.0 + hit.de, centre.1 + hit.dn);
    let fine: Vec<(f64, f64)> = (-2..=2).flat_map(|d| (-2..=2).map(move |s| (hit.rotation + d as f64, hit.side * (1.0 + 0.02 * s as f64)))).collect();
    let cells = grid_cells(radius(hit.side * 1.04), FINE_SEARCH_M, FINE_RES);
    let fine_ref = ref_at(ce, cn, cells, cells, FINE_RES).await?;
    let (fhit, _) = {
        let _permit = cpu.acquire().await?;
        tokio::task::spawn_blocking(move || search_stage(&photo, aspect, &fine_ref, &fine, FINE_SEARCH_M)).await?
    };

    Ok(FitResult {
        prior_rotation: prior.rotation_deg,
        prior_side: prior.side_m,
        e: ce + fhit.de,
        n: cn + fhit.dn,
        rotation: fhit.rotation.rem_euclid(360.0),
        side: fhit.side,
        ncc: hit.ncc as f64,
        second: second as f64,
        narrow: search == SearchArea::Narrow,
    })
}

/// Coarse resolution and rotation/scale steps of `register_placed`.
const PLACED_RES: f64 = 8.0;
/// Final resolution and search of `register_placed`.
const PRECISE_RES: f64 = 4.0;
const PRECISE_SEARCH_M: f64 = 16.0;

/// Registration of a photo whose placement is already roughly known (e.g. from a solved
/// network): searches `search_m` around `centre` at 8 m with rotation within ±3° and scale
/// within ±3% of `prior`, then refines at 4 m (±0.5°, ±1%). `ncc`/`second` come from the
/// 8 m stage; the result is marked `narrow`.
pub async fn register_placed<F, Fut>(
    photo: Arc<GrayImage>,
    centre: (f64, f64),
    prior: Prior,
    search_m: f64,
    ref_at: F,
    cpu: &Semaphore,
) -> Result<FitResult>
where
    F: Fn(f64, f64, usize, usize, f64) -> Fut,
    Fut: Future<Output = Result<Grid>>,
{
    let aspect = photo.width() as f64 / photo.height() as f64;
    let radius = |side: f64| side / 2.0 * aspect.max(1.0 / aspect).hypot(1.0);
    let combos: Vec<(f64, f64)> = (-2..=2)
        .flat_map(|d| [0.97, 1.0, 1.03].map(|s| (prior.rotation_deg + 1.5 * d as f64, prior.side_m * s)))
        .collect();
    let cells = grid_cells(radius(prior.side_m * 1.03), search_m, PLACED_RES);
    let coarse_ref = ref_at(centre.0, centre.1, cells, cells, PLACED_RES).await?;
    let (hit, second) = {
        let _permit = cpu.acquire().await?;
        let photo = photo.clone();
        tokio::task::spawn_blocking(move || search_stage(&photo, aspect, &coarse_ref, &combos, search_m)).await?
    };
    let (ce, cn) = (centre.0 + hit.de, centre.1 + hit.dn);
    let fine: Vec<(f64, f64)> =
        (-1..=1).flat_map(|d| (-1..=1).map(move |s| (hit.rotation + 0.5 * d as f64, hit.side * (1.0 + 0.01 * s as f64)))).collect();
    let cells = grid_cells(radius(hit.side * 1.01), PRECISE_SEARCH_M, PRECISE_RES);
    let fine_ref = ref_at(ce, cn, cells, cells, PRECISE_RES).await?;
    let (fhit, _) = {
        let _permit = cpu.acquire().await?;
        tokio::task::spawn_blocking(move || search_stage(&photo, aspect, &fine_ref, &fine, PRECISE_SEARCH_M)).await?
    };
    Ok(FitResult {
        prior_rotation: prior.rotation_deg,
        prior_side: prior.side_m,
        e: ce + fhit.de,
        n: cn + fhit.dn,
        rotation: fhit.rotation.rem_euclid(360.0),
        side: fhit.side,
        ncc: hit.ncc as f64,
        second: second as f64,
        narrow: true,
    })
}

/// Whether a registration is good enough to place its photo.
pub fn is_accepted(f: &FitResult) -> bool {
    accepted(f)
}

// ---------------------------------------------------------------------------------------------
// Strip consistency

/// A match counts if it's good and clearly better than any other place.
const ACCEPT_NCC: f64 = 0.3;
const ACCEPT_MARGIN: f64 = 0.05;
/// The narrow search window holds fewer look-alikes, so a smaller margin will do.
const ACCEPT_MARGIN_NARROW: f64 = 0.03;
/// Matches whose shift differs this much from nearby frames in the strip are dropped.
const OUTLIER_M: f64 = 350.0;
/// Matches whose size differs more than this from the strip's median match are dropped.
const SIZE_TOLERANCE: f64 = 0.25;
const NEIGHBOUR_FRAMES: u32 = 4;

fn accepted(f: &FitResult) -> bool {
    let margin = if f.narrow { ACCEPT_MARGIN_NARROW } else { ACCEPT_MARGIN };
    f.ncc >= ACCEPT_NCC && f.ncc - f.second >= margin
}

/// Applies registration results to the photos of one strip (raw exposure points in,
/// final placements out). Photos without a result stay `Pending`.
pub fn finalize(strip: &mut [Photo], fits: &HashMap<String, FitResult>) {
    let shift = |p: &Photo, f: &FitResult| (f.e - p.e, f.n - p.n);
    let mut good: Vec<(u32, (f64, f64), &FitResult)> = strip
        .iter()
        .filter_map(|p| {
            let f = fits.get(&p.id)?;
            (accepted(f) && p.number.is_some()).then(|| (p.number.unwrap(), shift(p, f), f))
        })
        .collect();

    // Drop matches that disagree with their neighbours.
    let snapshot = good.clone();
    good.retain(|(num, (de, dn), _)| {
        let near: Vec<(f64, f64)> =
            snapshot.iter().filter(|(m, _, _)| m != num && m.abs_diff(*num) <= NEIGHBOUR_FRAMES).map(|(_, s, _)| *s).collect();
        if near.len() < 2 {
            return true;
        }
        let me = median(near.iter().map(|s| s.0).collect()).unwrap();
        let mn = median(near.iter().map(|s| s.1).collect()).unwrap();
        (de - me).hypot(dn - mn) <= OUTLIER_M
    });
    // All frames of a strip were taken from about the same altitude.
    if good.len() >= 3 {
        let med = median(good.iter().map(|g| g.2.side).collect()).unwrap();
        good.retain(|g| (g.2.side / med - 1.0).abs() <= SIZE_TOLERANCE);
    }
    good.sort_by_key(|g| g.0);
    let keep: HashSet<u32> = good.iter().map(|g| g.0).collect();
    let rot_fix = median_angle(good.iter().map(|(_, _, f)| (f.rotation - f.prior_rotation).rem_euclid(360.0)).collect()).unwrap_or(0.0);
    let side_fix = median(good.iter().map(|(_, _, f)| f.side / f.prior_side).collect()).unwrap_or(1.0);

    for p in strip.iter_mut() {
        let Some(f) = fits.get(&p.id) else { continue };
        match p.number {
            Some(num) if keep.contains(&num) => {
                (p.e, p.n, p.rotation_deg, p.side_m, p.fit) = (f.e, f.n, f.rotation, f.side, Fit::Matched);
            }
            Some(num) if !good.is_empty() => {
                // Linear interpolation of the shift between the nearest good frames.
                let before = good.iter().rev().find(|g| g.0 < num);
                let after = good.iter().find(|g| g.0 > num);
                let (de, dn) = match (before, after) {
                    (Some(a), Some(b)) => {
                        let t = (num - a.0) as f64 / (b.0 - a.0) as f64;
                        (a.1.0 + (b.1.0 - a.1.0) * t, a.1.1 + (b.1.1 - a.1.1) * t)
                    }
                    (Some(g), None) | (None, Some(g)) => g.1,
                    (None, None) => unreachable!(),
                };
                p.e += de;
                p.n += dn;
                p.rotation_deg = f.prior_rotation + rot_fix;
                p.side_m = f.prior_side * side_fix;
                p.fit = Fit::Interpolated;
            }
            _ => {
                p.rotation_deg = f.prior_rotation;
                p.side_m = f.prior_side;
                p.fit = Fit::Estimated;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angle_median_wraps() {
        let m = median_angle(vec![355.0, 2.0, 5.0]).unwrap();
        assert!((m - 2.0).abs() < 1e-9, "{m}");
    }

    #[test]
    fn phase_correlation_finds_shift() {
        // Smooth random-ish texture, b is a shifted by (12, -7) px.
        let tex = |x: i64, y: i64| (((x * 7 + y * 13) % 31) as f64 * 3.0 + ((x / 9 + y / 5) % 7) as f64 * 20.0) as u8;
        let a = GrayImage::from_fn(300, 200, |x, y| image::Luma([tex(x as i64, y as i64)]));
        let b = GrayImage::from_fn(300, 200, |x, y| image::Luma([tex(x as i64 + 12, y as i64 - 7)]));
        let (sx, sy, peak) = pair_shift(&a, &b);
        // Content at p in a is at p - shift in b.
        assert!((sx - 12.0).abs() < 2.5 && (sy + 7.0).abs() < 2.5 && peak > STRONG_PEAK, "{sx} {sy} {peak}");
    }

    #[test]
    fn ncc_search_finds_offset() {
        // Reference: a bright blob pattern; the photo is the same pattern, the search starts 200 m off.
        let res = 20.0;
        let cells = 160;
        let pattern = |e: f64, n: f64| (((e / 90.0).sin() * (n / 130.0).cos() + (e / 37.0 + n / 53.0).sin()) * 60.0 + 128.0) as f32;
        let (true_e, true_n) = (1000.0, 2000.0);
        let (start_e, start_n) = (true_e - 200.0, true_n + 100.0);
        let e0 = start_e - (cells as f64 / 2.0 + 0.5) * res;
        let n0 = start_n + (cells as f64 / 2.0 + 0.5) * res;
        let data = (0..cells * cells).map(|i| pattern(e0 + ((i % cells) as f64 + 0.5) * res, n0 - ((i / cells) as f64 + 0.5) * res)).collect();
        let refg = Grid { w: cells, h: cells, res, data };
        // 1000 m x 1000 m photo, north up, 2 m pixels.
        let photo = GrayImage::from_fn(500, 500, |x, y| {
            image::Luma([pattern(true_e - 500.0 + x as f64 * 2.0, true_n + 500.0 - y as f64 * 2.0).clamp(0.0, 255.0) as u8])
        });
        let (hit, second) = search_stage(&photo, 1.0, &refg, &[(0.0, 1000.0)], 600.0);
        assert!((hit.de - 200.0).abs() <= res && (hit.dn + 100.0).abs() <= res, "{} {}", hit.de, hit.dn);
        assert!(hit.ncc > 0.9 && hit.ncc > second, "{} {second}", hit.ncc);
    }
}
