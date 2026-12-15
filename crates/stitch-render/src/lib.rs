//! Renders the solved photos into an XYZ tile pyramid.
//!
//! 1. Cleaning: the fiducial star (centre mark and rays) is removed from each plate
//!    (`fiducials`), and plate frame remnants at the edges are masked out (`frame`).
//! 2. Photometry: a flat field shared by all plates (the camera's vignetting) is estimated
//!    from the photos themselves and divided out. Each plate is dehazed (smooth local
//!    black level subtracted, local tonal range stretched to a common one). Each photo then
//!    gets a gain (matched via the contrast of overlaps, solved in log space so it can't
//!    collapse to zero) and an offset plus linear gradient (least squares over brightness
//!    samples in overlaps). One global stretch with a mild gamma follows, then a
//!    thresholded unsharp mask.
//! 3. Leaf tiles at the highest zoom: every pixel blends the photos covering it, preferring
//!    the one whose centre is nearest on the ground (least distortion). Blending is
//!    two-band: brightness blends across a wide band around the seams, detail across a
//!    narrow one, so seams don't show and detail isn't averaged into a blur. Photos are
//!    sampled bicubically and fade out towards their edges. Damage found by `crosscheck` only
//!    makes a photo lose to any other photo covering the spot (it never costs coverage), and
//!    is left out of the photo's statistics and low-pass band.
//! 4. Lower zooms are 2x2 box downsamples of their children, so they come out anti-aliased.
//!
//! The per-photo steps are shared with `live`, which renders single tiles on demand (the
//! server's live mosaic) from the photometry a batch render saves in `photometry.json`.

mod batch;
pub mod crosscheck;
pub mod fiducials;
pub mod frame;
pub mod live;

pub use batch::{RenderOptions, render};
pub use engine::relief;

use anyhow::{Context, Result, bail};
use common::sweref;
use engine::stitch::{Similarity, Solution, StitchPhoto};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    f64::consts::PI,
    ops::RangeInclusive,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

const TILE: usize = 256;
/// Border ignored on every side of a photo, as a fraction of its short side.
const MARGIN: f64 = 0.015;
/// Where no other photo takes over, coverage fades out over this distance inside the
/// margin (fraction of the short side), so the outer boundary isn't a hard edge.
const ALPHA_RAMP: f64 = 0.025;
/// Zone inside the margin over which a photo fades out, as a fraction of its short side.
const TAPER: f64 = 0.10;
/// A neighbour starts to blend in when its centre is at most this much farther away
/// (on the ground) than the best photo's, so seams get a soft band about this wide.
const SEAM_BAND_M: f64 = 100.0;
/// The same for image detail (see two-band blending in `Renderer::leaf`): narrow, so detail
/// isn't averaged across photos registered only to within metres.
const DETAIL_BAND_M: f64 = 15.0;
/// Extra centre distance charged at the very edge of a photo's faded zone, which pushes
/// seams away from image edges where a neighbour can take over.
const EDGE_PENALTY_M: f64 = 150.0;
/// Plate core: the inner part (fraction of width and of height) every pixel prefers. Outside
/// it, a photo's score grows by `CORE_SLOPE` metres per metre, so its outer ring is only used
/// where no other photo's core reaches (coverage doesn't shrink), while seams stay soft.
const CORE: f64 = 0.65;
const CORE_SLOPE: f64 = 4.0;
/// Core used for the photometric overlap statistics (slightly larger, to keep enough samples
/// in the side overlaps between strips).
const STATS_CORE: f64 = 0.75;
/// Score penalty at an inpainted fiducial centre (fading out over one more radius), so a
/// neighbour's real pixels win there when there is one.
const PATCH_PENALTY_M: f64 = 1500.0;
/// Score penalty on damage found by `crosscheck` (scratches, blobs, ink). It is more than
/// any other photo's score can reach (centre distance up to ~900 m, outer ring up to ~900 m,
/// fiducial patch 1500 m, edge 150 m), so any other photo covering the spot wins outright and
/// the damaged one gets no weight in either band. Where no other photo covers the spot, the
/// damaged photo is still used: damage never costs coverage.
const DAMAGE_PENALTY_M: f64 = 10_000.0;
/// It fades out over this distance from the damage, so little of the photo is lost.
const DAMAGE_FADE_M: f64 = 10.0;
/// Brightness (the low-pass band) is different: a damaged photo's low-pass band is filled in
/// across its damage from the undamaged pixels around it, so it is clean and can blend like
/// at any seam. Damage only makes it a little less preferred there, ramping in over a wide
/// band, so a neighbour with a slightly different exposure filling in the detail doesn't
/// leave a hard-edged patch.
const DAMAGE_LOW_PENALTY_M: f64 = 300.0;
const DAMAGE_LOW_FADE_M: f64 = 60.0;
/// Weight of damaged pixels in a photo's own statistics (not zero, so a region that is all
/// damage still averages to its own values).
const DAMAGE_WEIGHT: f32 = 1e-3;
/// Most photos considered per pixel.
const MAX_CAND: usize = 16;
/// Flat-field grid (cells across, down).
const FLAT_GRID: (usize, usize) = (24, 16);
/// Downsampling factor of the images used for overlap statistics.
const LOW: usize = 4;
/// Spacing of overlap samples on the ground, metres.
const SAMPLE_STEP_M: f64 = 25.0;
/// Gamma of the final tone curve (> 1 darkens mid-tones).
const GAMMA: f32 = 1.15;
/// Unsharp mask strength and noise threshold (grey levels).
const SHARPEN_AMOUNT: f32 = 0.5;
const SHARPEN_THRESHOLD: f32 = 3.0;
/// Extra pixels kept clear of detected plate frame remnants.
const FRAME_MARGIN: f64 = 3.0;
/// Dehaze blocks (across, down) per plate.
const DEHAZE_GRID: (usize, usize) = (8, 8);
/// Neighbourhood (in blocks) over which black and white levels take the extreme value.
const DEHAZE_SPREAD: i64 = 0;
/// Local tonal range is never taken as less than this share of a typical plate's range.
const MIN_LOCAL_RANGE: f32 = 0.8;
/// Where each plate's local black and white levels end up.
const DEHAZE_BLACK: f32 = 20.0;
const DEHAZE_WHITE: f32 = 220.0;
/// Photometric solve. Priors keep corrections small: overlaps alone leave a large-scale
/// brightness ramp undetermined, and view-dependent effects (sun glare on water) would
/// otherwise accumulate into drift across the map.
/// Prior on log gain.
const GAIN_SIGMA: f64 = 0.15;
/// Weight of one well-sampled pair's contrast ratio in the gain solve.
const GAIN_PAIR_WEIGHT: f64 = 25.0;
/// Priors on offset and on gradient (grey levels at the image edge).
const OFFSET_SIGMA: f64 = 10.0;
const GRADIENT_SIGMA: f64 = 6.0;
/// Expected disagreement of one overlap sample (grey levels), and the number of samples a
/// pair counts as at most, so big overlaps don't outvote everything else.
const NOISE: f64 = 15.0;
const PAIR_SAMPLES: f64 = 40.0;
/// Zoom of the spatial index cells.
const INDEX_ZOOM: u8 = 14;

pub struct RenderStats {
    pub tiles: usize,
    pub photos: usize,
}

#[derive(Serialize)]
struct Meta {
    /// west, south, east, north (degrees).
    bounds: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
    photos: usize,
}

/// A photo's pixels, ready to render once `finish`ed: photometrically corrected and
/// sharpened, with a low-pass band and mipmaps. Shared between tiles (and, live, between
/// requests), independent of where the photo is placed.
pub struct Pixels {
    w: usize,
    h: usize,
    /// Corrected pixels (0..255 scale) once finished; raw / partly corrected before.
    px: Vec<f32>,
    /// Low-pass of `px` at 1/LOW resolution, for two-band blending: low frequencies blend
    /// across a wide seam band, detail across a narrow one.
    low: Vec<f32>,
    /// 2x box-filtered levels below `px` (level 1, 2, ...), for sampling at lower zooms.
    mips: Vec<(Vec<f32>, usize, usize)>,
    /// Distance in pixels to plate frame remnants and defects, if there are any.
    frame: Option<Vec<u8>>,
    /// Inpainted fiducial centre (x, y, radius in pixels): other photos are preferred there.
    patch: Option<(f64, f64, f64)>,
    /// Distance in pixels to damage found by `crosscheck` (0 on it), if there is any. Unlike
    /// `frame`, damage doesn't limit the usable area: other photos are preferred there.
    damage: Option<Vec<u8>>,
    margin: f64,
    taper: f64,
    alpha_ramp: f64,
}

impl Pixels {
    /// Cleans a raw trimmed scan: removes the fiducial star and masks frame remnants and
    /// `defects` (255 usable, 0 defect; any size, resampled). With `factor` > 1 the cleaned
    /// scan is box-downsampled by that factor (for low zooms).
    pub fn clean(img: &image::GrayImage, defects: Option<&image::GrayImage>, factor: usize) -> Option<(Self, bool)> {
        let (fw, fh) = (img.width() as usize, img.height() as usize);
        let (w, h) = (fw / factor, fh / factor);
        if w < 4 * LOW || h < 4 * LOW {
            return None;
        }
        let raw: Vec<f32> = img.iter().map(|&v| v as f32).collect();
        // Frame remnants are found at full resolution (they're recognised by sharp steps).
        let mut mask = frame::detect(&raw, fw, fh);
        if let Some(d) = defects {
            let (dw, dh) = (d.width() as usize, d.height() as usize);
            let m = mask.get_or_insert_with(|| vec![false; fw * fh]);
            for y in 0..fh {
                for x in 0..fw {
                    if d.get_pixel((x * dw / fw) as u32, (y * dh / fh) as u32).0[0] < 128 {
                        m[y * fw + x] = true;
                    }
                }
            }
        }
        let mut raw = raw;
        let star = fiducials::remove(&mut raw, fw, fh);
        let px = if factor == 1 { raw } else { box_down(&raw, fw, fh, factor) };
        let frame = mask.map(|m| {
            let m = if factor == 1 {
                m
            } else {
                (0..w * h).map(|i| (0..factor * factor).any(|k| m[((i / w) * factor + k / factor) * fw + (i % w) * factor + k % factor])).collect()
            };
            frame::distance(&m, w, h)
        });
        let patch = star.as_ref().and_then(|s| Some((s.cx / factor as f64, s.cy / factor as f64, s.disk? / factor as f64)));
        Some((Self::with_parts(w, h, px, frame, patch), star.is_some()))
    }

    fn with_parts(w: usize, h: usize, px: Vec<f32>, frame: Option<Vec<u8>>, patch: Option<(f64, f64, f64)>) -> Self {
        let short = w.min(h) as f64;
        Self {
            w,
            h,
            px,
            low: Vec::new(),
            mips: Vec::new(),
            frame,
            patch,
            damage: None,
            margin: MARGIN * short,
            taper: TAPER * short,
            alpha_ramp: ALPHA_RAMP * short,
        }
    }

    /// With damage (`true` = damaged, at this size) from `crosscheck`.
    fn with_damage(mut self, damaged: Option<&[bool]>) -> Self {
        self.damage = damaged.filter(|d| d.iter().any(|&v| v)).map(|d| frame::distance(d, self.w, self.h));
        self
    }

    /// Memory held (bytes).
    fn bytes(&self) -> usize {
        4 * (self.px.len() + self.low.len() + self.mips.iter().map(|m| m.0.len()).sum::<usize>())
            + self.frame.as_ref().map_or(0, Vec::len)
            + self.damage.as_ref().map_or(0, Vec::len)
    }

    /// A 1/`factor` copy (box filtered, frame mask and damage carried over), for statistics.
    fn thumbnail(&self, factor: usize) -> Self {
        let (w, h) = (self.w / factor, self.h / factor);
        let shrink = |d: &Vec<u8>| -> Vec<bool> {
            (0..w * h).map(|i| (0..factor * factor).any(|k| d[((i / w) * factor + k / factor) * self.w + (i % w) * factor + k % factor] == 0)).collect()
        };
        let frame = self.frame.as_ref().map(|d| frame::distance(&shrink(d), w, h));
        let damage = self.damage.as_ref().map(shrink);
        Self::with_parts(w, h, box_down(&self.px, self.w, self.h, factor), frame, None).with_damage(damage.as_deref())
    }

    /// Whether the pixel at (x, y) is damage found by `crosscheck`.
    #[inline]
    fn damaged(&self, x: f64, y: f64) -> bool {
        self.damage.as_ref().is_some_and(|d| d[(y.max(0.0) as usize).min(self.h - 1) * self.w + (x.max(0.0) as usize).min(self.w - 1)] == 0)
    }

    /// Score penalty (metres) on and near damage: `full` on it, fading out over `fade` pixels.
    #[inline]
    fn damage_penalty(&self, x: f64, y: f64, full: f64, fade: f64) -> f64 {
        match &self.damage {
            Some(d) => {
                let dist = d[(y.max(0.0) as usize).min(self.h - 1) * self.w + (x.max(0.0) as usize).min(self.w - 1)] as f64;
                full * smoothstep(1.0 - dist / fade.max(1.0))
            }
            None => 0.0,
        }
    }

    /// Weight of each pixel in the photo's own statistics: 1, or `DAMAGE_WEIGHT` on damage.
    fn weights(&self) -> Option<Vec<f32>> {
        self.damage.as_ref().map(|d| d.iter().map(|&v| if v == 0 { DAMAGE_WEIGHT } else { 1.0 }).collect())
    }

    /// Distance in pixels from the usable area's edge (negative outside).
    #[inline]
    fn edge(&self, x: f64, y: f64) -> f64 {
        let (w, h, m) = (self.w as f64, self.h as f64, self.margin);
        let rect = (x - m).min(w - m - x).min(y - m).min(h - m - y);
        match &self.frame {
            Some(f) if rect > 0.0 => rect.min(f[(y as usize).min(self.h - 1) * self.w + (x as usize).min(self.w - 1)] as f64 - FRAME_MARGIN),
            _ => rect,
        }
    }

    /// Score penalty (metres) near an inpainted fiducial centre.
    #[inline]
    fn patch_penalty(&self, x: f64, y: f64) -> f64 {
        match self.patch {
            Some((cx, cy, r)) => PATCH_PENALTY_M * smoothstep(1.0 - ((x - cx).hypot(y - cy) - r) / r),
            None => 0.0,
        }
    }

    #[inline]
    fn in_stats_core(&self, x: f64, y: f64) -> bool {
        let (u, v) = self.norm(x, y);
        u.abs() <= STATS_CORE && v.abs() <= STATS_CORE
    }

    /// Normalised position, -1..1 across the image.
    #[inline]
    fn norm(&self, x: f64, y: f64) -> (f64, f64) {
        (2.0 * x / self.w as f64 - 1.0, 2.0 * y / self.h as f64 - 1.0)
    }

    /// Sample at pixel coordinates (pixel centres at +0.5) from mip `level`: bicubic at full
    /// resolution, bilinear below.
    #[inline]
    fn sample(&self, level: usize, x: f64, y: f64) -> f32 {
        match level.min(self.mips.len()) {
            0 => bicubic(&self.px, self.w, self.h, x - 0.5, y - 0.5),
            l => {
                let (px, w, h) = &self.mips[l - 1];
                let f = (1usize << l) as f64;
                bilinear(px, *w, *h, x / f - 0.5, y / f - 0.5)
            }
        }
    }

    /// Low-pass band at pixel coordinates.
    #[inline]
    fn sample_low(&self, x: f64, y: f64) -> f32 {
        bilinear(&self.low, self.w / LOW, self.h / LOW, x / LOW as f64 - 0.5, y / LOW as f64 - 0.5)
    }

    /// Flat field and dehaze (the corrections that need no other photos).
    fn normalise(&mut self, flat: &FlatField, min_range: f32) {
        flat.apply(self);
        dehaze(self, min_range);
    }

    /// Overlap correction, global tone curve, sharpening, low-pass band and mipmaps.
    fn finish(&mut self, c: &Correction, stretch: [f32; 2], sharpen_detail: bool) {
        let [lo, hi] = stretch;
        let k = (240.0 - 10.0) / (hi - lo).max(1.0);
        for y in 0..self.h {
            for x in 0..self.w {
                let (u, v) = self.norm(x as f64 + 0.5, y as f64 + 0.5);
                let i = y * self.w + x;
                let c = c.apply(self.px[i] as f64, u, v) as f32;
                // A mild gamma keeps water and shadows dark without crushing land.
                let t = (((c - lo) * k + 10.0) / 255.0).clamp(0.0, 1.0);
                self.px[i] = 255.0 * t.powf(GAMMA);
            }
        }
        if sharpen_detail {
            sharpen(&mut self.px, self.w, self.h);
        }
        let (lw, lh) = (self.w / LOW, self.h / LOW);
        let low = match &self.damage {
            // Damage is filled in from the pixels around it, so a blob's brightness neither
            // shows nor spreads into its surroundings.
            Some(d) => {
                let valid: Vec<f32> = d.iter().map(|&v| (v > 0) as u8 as f32).collect();
                let weighted: Vec<f32> = self.px.iter().zip(&valid).map(|(v, w)| v * w).collect();
                fill_holes(box_down(&weighted, self.w, self.h, LOW), box_down(&valid, self.w, self.h, LOW), lw, lh)
            }
            None => box_down(&self.px, self.w, self.h, LOW),
        };
        self.low = blur5(&low, lw, lh);
        self.mips.clear();
        let (mut cur, mut w, mut h) = (self.px.clone(), self.w, self.h);
        while w >= 32 && h >= 32 {
            cur = box_down(&cur, w, h, 2);
            (w, h) = (w / 2, h / 2);
            self.mips.push((cur.clone(), w, h));
        }
    }
}

/// Push-pull hole filling: `sum` / `weight` where there is enough weight, elsewhere filled
/// smoothly from coarser levels (2x2 sums of the finer ones), so holes of any size take the
/// brightness of their surroundings.
fn fill_holes(sum: Vec<f32>, weight: Vec<f32>, w: usize, h: usize) -> Vec<f32> {
    // Weight at which a cell is taken as it is, without help from coarser levels.
    const FULL: f32 = 0.5;
    if w < 2 || h < 2 {
        return sum.iter().zip(&weight).map(|(s, wt)| if *wt > 0.0 { s / wt } else { 0.0 }).collect();
    }
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let (mut csum, mut cweight) = (vec![0.0; cw * ch], vec![0.0; cw * ch]);
    for y in 0..h {
        for x in 0..w {
            let c = (y / 2) * cw + x / 2;
            csum[c] += sum[y * w + x] / 4.0;
            cweight[c] += weight[y * w + x] / 4.0;
        }
    }
    let coarse = fill_holes(csum, cweight, cw, ch);
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let up = bilinear(&coarse, cw, ch, (x as f64 + 0.5) / 2.0 - 0.5, (y as f64 + 0.5) / 2.0 - 0.5);
            let a = (weight[i] / FULL).min(1.0);
            if weight[i] > 0.0 { a * sum[i] / weight[i] + (1.0 - a) * up } else { up }
        })
        .collect()
}

/// `factor` x `factor` box downsample (the remainder at the right and bottom is dropped).
fn box_down(px: &[f32], w: usize, h: usize, factor: usize) -> Vec<f32> {
    let (ow, oh) = (w / factor, h / factor);
    let mut out = vec![0.0; ow * oh];
    for y in 0..oh {
        for x in 0..ow {
            let mut sum = 0.0;
            for dy in 0..factor {
                for dx in 0..factor {
                    sum += px[(y * factor + dy) * w + x * factor + dx];
                }
            }
            out[y * ow + x] = sum / (factor * factor) as f32;
        }
    }
    out
}

/// Lon/lat and SWEREF bounding boxes of a `w` x `h` image's usable area (inside the margin).
fn footprint(sim: &Similarity, w: usize, h: usize) -> ([f64; 4], [f64; 4]) {
    let margin = MARGIN * w.min(h) as f64;
    let (w, h) = (w as f64, h as f64);
    let corners = [(margin, margin), (w - margin, margin), (margin, h - margin), (w - margin, h - margin)];
    let g = corners.map(|(x, y)| sim.apply(x, y));
    let l = g.map(|(e, n)| sweref::to_lonlat(e, n));
    let bbox = |pts: &[(f64, f64)]| pts.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| [b[0].min(p.0), b[1].min(p.1), b[2].max(p.0), b[3].max(p.1)]);
    (bbox(&l), bbox(&g))
}

/// A photo placed on the ground.
struct Source {
    pix: Arc<Pixels>,
    sim: Similarity,
    /// Inverse transform coefficients (see `to_px`).
    ia: f64,
    ib: f64,
    scale: f64,
    /// Added to the selection score (metres): photos with less trusted placements lose.
    bias: f64,
    /// Lon/lat bounding box of the usable area: west, south, east, north.
    ll: [f64; 4],
    /// SWEREF bounding box of the usable area: min e, min n, max e, max n.
    grid: [f64; 4],
    /// Height model and flying height (m above sea), if `sim` is a sea-level transform
    /// whose ground points are to be corrected for relief (see `relief`).
    relief: Option<(Arc<relief::Dem>, f64)>,
}

impl Source {
    fn new(sim: Similarity, pix: Arc<Pixels>, bias: f64) -> Self {
        let d = sim.a * sim.a + sim.b * sim.b;
        let (ll, grid) = footprint(&sim, pix.w, pix.h);
        Self { pix, sim, ia: sim.a / d, ib: sim.b / d, scale: sim.scale(), bias, ll, grid, relief: None }
    }

    /// Reads `sim` as a sea-level transform and corrects ground points for the terrain
    /// height (the footprint stays the sea-level one, which contains the real one).
    fn with_relief(mut self, relief: Option<(Arc<relief::Dem>, f64)>) -> Self {
        self.relief = relief;
        self
    }

    /// Ground -> pixel (`Similarity::invert` with the division hoisted out, plus the relief
    /// displacement away from the image centre when there is a height model).
    #[inline]
    fn to_px(&self, e: f64, n: f64) -> (f64, f64) {
        let (de, dn) = (e - self.sim.tx, n - self.sim.ty);
        let (x, y) = (self.ia * de + self.ib * dn, self.ib * de - self.ia * dn);
        match &self.relief {
            Some((dem, altitude)) => {
                let k = altitude / (altitude - dem.height(e, n).min(altitude * 0.5));
                let (cx, cy) = (self.pix.w as f64 / 2.0, self.pix.h as f64 / 2.0);
                // Relief never pushes a point into the plate's fading rim (margin, alpha ramp and
                // frame margin): on high ground a plate really shows less than its sea-level
                // footprint, but where no other plate takes over, a slightly misplaced rim (as
                // without relief) beats a gap. vg-1935: 0.06% of the map's coverage lost
                // without this.
                let (dx, dy) = (x - cx, y - cy);
                let keep = |d: f64, half: f64| {
                    let inner = half - self.pix.margin - self.pix.alpha_ramp - FRAME_MARGIN;
                    if d.abs() * k <= inner { k } else { (inner / d.abs()).max(1.0) }
                };
                let k = k.min(keep(dx, cx)).min(keep(dy, cy));
                (cx + dx * k, cy + dy * k)
            }
            None => (x, y),
        }
    }

    /// Ground distance (metres) from the plate core, 0 inside it.
    #[inline]
    fn outside_core(&self, x: f64, y: f64) -> f64 {
        let (w, h) = (self.pix.w as f64, self.pix.h as f64);
        let dx = ((x - w / 2.0).abs() - CORE * w / 2.0).max(0.0);
        let dy = ((y - h / 2.0).abs() - CORE * h / 2.0).max(0.0);
        dx.hypot(dy) * self.scale
    }
}

/// Catmull-Rom bicubic sample (pixel centres at integer coordinates).
#[inline]
fn bicubic(px: &[f32], w: usize, h: usize, fx: f64, fy: f64) -> f32 {
    let fx = fx.clamp(0.0, (w - 1) as f64);
    let fy = fy.clamp(0.0, (h - 1) as f64);
    let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
    let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
    let weights = |t: f32| {
        let (t2, t3) = (t * t, t * t * t);
        [(-t3 + 2.0 * t2 - t) / 2.0, (3.0 * t3 - 5.0 * t2 + 2.0) / 2.0, (-3.0 * t3 + 4.0 * t2 + t) / 2.0, (t3 - t2) / 2.0]
    };
    let (wx, wy) = (weights(tx), weights(ty));
    let mut sum = 0.0;
    for (j, wyj) in wy.iter().enumerate() {
        let y = (y0 + j as i64 - 1).clamp(0, h as i64 - 1) as usize;
        let row = &px[y * w..(y + 1) * w];
        let mut r = 0.0;
        for (i, wxi) in wx.iter().enumerate() {
            r += wxi * row[(x0 + i as i64 - 1).clamp(0, w as i64 - 1) as usize];
        }
        sum += wyj * r;
    }
    sum
}

#[inline]
fn bilinear(px: &[f32], w: usize, h: usize, fx: f64, fy: f64) -> f32 {
    let fx = fx.clamp(0.0, (w - 1) as f64);
    let fy = fy.clamp(0.0, (h - 1) as f64);
    let (x0, y0) = (fx as usize, fy as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
    let top = px[y0 * w + x0] * (1.0 - tx) + px[y0 * w + x1] * tx;
    let bottom = px[y1 * w + x0] * (1.0 - tx) + px[y1 * w + x1] * tx;
    top * (1.0 - ty) + bottom * ty
}

#[inline]
fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------------------------
// Photometry

/// Multiplicative falloff shared by all plates, on a coarse grid over normalised image
/// coordinates. Estimated as the per-cell median (over photos) of cell mean / photo mean,
/// so scene content averages out.
struct FlatField {
    cells: Vec<f64>,
}

impl FlatField {
    /// One photo's contribution: cell mean / photo mean.
    fn photo_cells(s: &Pixels) -> Vec<f32> {
        let (gx, gy) = FLAT_GRID;
        let mut sum = vec![0.0f64; gx * gy];
        let mut cnt = vec![0.0f64; gx * gy];
        let wt = s.weights();
        for y in 0..s.h {
            let cy = y * gy / s.h;
            for x in 0..s.w {
                let c = cy * gx + x * gx / s.w;
                let i = y * s.w + x;
                let w = wt.as_ref().map_or(1.0, |wt| wt[i] as f64);
                sum[c] += w * s.px[i] as f64;
                cnt[c] += w;
            }
        }
        let means: Vec<f64> = sum.iter().zip(&cnt).map(|(s, &c)| if c > 0.0 { s / c } else { 0.0 }).collect();
        let mean = means.iter().sum::<f64>() / means.len() as f64;
        means.into_iter().map(|m| (m / mean.max(1.0)) as f32).collect()
    }

    fn estimate(per_photo: &[Vec<f32>]) -> Self {
        let (gx, gy) = FLAT_GRID;
        let mut cells: Vec<f64> = (0..gx * gy)
            .map(|c| {
                let mut v: Vec<f64> = per_photo.iter().map(|p| p[c] as f64).collect();
                v.sort_by(f64::total_cmp);
                v.get(v.len() / 2).copied().unwrap_or(1.0)
            })
            .collect();
        // Light 3x3 smoothing.
        let raw = cells.clone();
        for y in 0..gy {
            for x in 0..gx {
                let (mut s, mut n) = (0.0, 0.0);
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                        if xx >= 0 && yy >= 0 && (xx as usize) < gx && (yy as usize) < gy {
                            s += raw[yy as usize * gx + xx as usize];
                            n += 1.0;
                        }
                    }
                }
                cells[y * gx + x] = s / n;
            }
        }
        let mean = cells.iter().sum::<f64>() / cells.len() as f64;
        for c in &mut cells {
            *c = (*c / mean).clamp(0.5, 2.0);
        }
        Self { cells }
    }

    /// Gain at normalised position (u, v in 0..1).
    fn at(&self, u: f64, v: f64) -> f32 {
        let (gx, gy) = FLAT_GRID;
        let c: Vec<f32> = self.cells.iter().map(|&c| c as f32).collect();
        bilinear(&c, gx, gy, u * gx as f64 - 0.5, v * gy as f64 - 0.5)
    }

    /// Neutral (no falloff), or loaded cells if they have the right size.
    fn from_cells(cells: &[f64]) -> Self {
        let (gx, gy) = FLAT_GRID;
        Self { cells: if cells.len() == gx * gy { cells.to_vec() } else { vec![1.0; gx * gy] } }
    }

    fn apply(&self, s: &mut Pixels) {
        let (gx, gy) = FLAT_GRID;
        let c: Vec<f32> = self.cells.iter().map(|&c| c as f32).collect();
        for y in 0..s.h {
            let fy = (y as f64 + 0.5) / s.h as f64 * gy as f64 - 0.5;
            for x in 0..s.w {
                let fx = (x as f64 + 0.5) / s.w as f64 * gx as f64 - 0.5;
                s.px[y * s.w + x] /= bilinear(&c, gx, gy, fx, fy);
            }
        }
    }
}

/// Per-photo correction: v' = gain * (v - 128) + 128 + offset + gx * u + gy * v
/// (u, v normalised to -1..1 across the image).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Correction {
    pub gain: f64,
    pub offset: f64,
    pub gx: f64,
    pub gy: f64,
}

impl Default for Correction {
    fn default() -> Self {
        Self { gain: 1.0, offset: 0.0, gx: 0.0, gy: 0.0 }
    }
}

impl Correction {
    fn apply(&self, v: f64, u: f64, w: f64) -> f64 {
        self.gain * (v - 128.0) + 128.0 + self.offset + self.gx * u + self.gy * w
    }
}

/// Brightness samples where two photos overlap: (value_i, u_i, v_i, value_j, u_j, v_j),
/// at most `MAX_PAIR_SAMPLES` (evenly thinned), out of `total`.
struct Overlap {
    i: usize,
    j: usize,
    samples: Vec<[f32; 6]>,
    total: usize,
}

/// Samples kept per overlapping pair (memory: big areas have 100k+ pairs).
const MAX_PAIR_SAMPLES: usize = 200;

/// Overlap statistics between `sources`, whose pixels are low-resolution thumbnails
/// (placed with correspondingly scaled transforms).
fn overlaps(sources: &[Source]) -> Vec<Overlap> {
    // Candidate pairs via a coarse grid, so this stays fast for many thousands of photos.
    const CELL_M: f64 = 2000.0;
    let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (k, s) in sources.iter().enumerate() {
        for cx in (s.grid[0] / CELL_M).floor() as i64..=(s.grid[2] / CELL_M).floor() as i64 {
            for cy in (s.grid[1] / CELL_M).floor() as i64..=(s.grid[3] / CELL_M).floor() as i64 {
                cells.entry((cx, cy)).or_default().push(k);
            }
        }
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for ks in cells.values() {
        for (n, &i) in ks.iter().enumerate() {
            for &j in &ks[n + 1..] {
                let (i, j) = (i.min(j), i.max(j));
                let (a, b) = (&sources[i].grid, &sources[j].grid);
                if a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3] {
                    pairs.push((i, j));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    let at = |k: usize, x: f64, y: f64| {
        let p = &sources[k].pix;
        bilinear(&p.px, p.w, p.h, x - 0.5, y - 0.5) as f64
    };
    pairs
        .par_iter()
        .map(|&(i, j)| {
            let (a, b) = (&sources[i], &sources[j]);
            let (e0, n0) = (a.grid[0].max(b.grid[0]), a.grid[1].max(b.grid[1]));
            let (e1, n1) = (a.grid[2].min(b.grid[2]), a.grid[3].min(b.grid[3]));
            let mut samples = Vec::new();
            let mut n = n0;
            while n < n1 {
                let mut e = e0;
                while e < e1 {
                    let (xa, ya) = a.to_px(e, n);
                    let (xb, yb) = b.to_px(e, n);
                    // Stay clear of the faded edge zone, where scans are least reliable.
                    // Only plate cores: edges are the least reliable (vignetting, relief, glare).
                    let (pa, pb) = (&a.pix, &b.pix);
                    if pa.edge(xa, ya) > pa.taper * 0.5
                        && pb.edge(xb, yb) > pb.taper * 0.5
                        && pa.in_stats_core(xa, ya)
                        && pb.in_stats_core(xb, yb)
                        && !pa.damaged(xa, ya)
                        && !pb.damaged(xb, yb)
                    {
                        let (ua, va) = pa.norm(xa, ya);
                        let (ub, vb) = pb.norm(xb, yb);
                        samples.push([at(i, xa, ya), ua, va, at(j, xb, yb), ub, vb].map(|v| v as f32));
                    }
                    e += SAMPLE_STEP_M;
                }
                n += SAMPLE_STEP_M;
            }
            let total = samples.len();
            if total > MAX_PAIR_SAMPLES {
                let step = total as f64 / MAX_PAIR_SAMPLES as f64;
                samples = (0..MAX_PAIR_SAMPLES).map(|k| samples[(k as f64 * step) as usize]).collect();
            }
            Overlap { i, j, samples, total }
        })
        .filter(|o| o.total >= 30)
        .collect()
}

/// Sparse symmetric positive definite system with `k` unknowns per photo, built from
/// weighted least-squares equations and solved by Jacobi-preconditioned conjugate gradients.
struct Normal {
    k: usize,
    n: usize,
    diag: Vec<f64>,
    off: HashMap<(usize, usize), Vec<f64>>,
    rhs: Vec<f64>,
}

impl Normal {
    fn new(n: usize, k: usize) -> Self {
        Self { k, n, diag: vec![0.0; n * k * k], off: HashMap::new(), rhs: vec![0.0; n * k] }
    }

    /// Adds `w * (sum(coef * x[photo, param]) - rhs)^2`.
    fn add(&mut self, terms: &[(usize, usize, f64)], rhs: f64, w: f64) {
        let k = self.k;
        for &(pa, ka, ca) in terms {
            self.rhs[pa * k + ka] += w * ca * rhs;
            for &(pb, kb, cb) in terms {
                let v = w * ca * cb;
                if pa == pb {
                    self.diag[pa * k * k + ka * k + kb] += v;
                } else if pa < pb {
                    self.off.entry((pa, pb)).or_insert_with(|| vec![0.0; k * k])[ka * k + kb] += v;
                }
            }
        }
    }

    fn solve(&self) -> Vec<f64> {
        let (k, n) = (self.k, self.n);
        let off: Vec<(&(usize, usize), &Vec<f64>)> = self.off.iter().collect();
        let mul = |x: &[f64]| {
            let mut y = vec![0.0; n * k];
            for p in 0..n {
                for a in 0..k {
                    y[p * k + a] += (0..k).map(|b| self.diag[p * k * k + a * k + b] * x[p * k + b]).sum::<f64>();
                }
            }
            for &(&(i, j), m) in &off {
                for a in 0..k {
                    for b in 0..k {
                        y[i * k + a] += m[a * k + b] * x[j * k + b];
                        y[j * k + b] += m[a * k + b] * x[i * k + a];
                    }
                }
            }
            y
        };
        let pre: Vec<f64> = (0..n * k).map(|i| 1.0 / self.diag[(i / k) * k * k + (i % k) * (k + 1)].max(1e-12)).collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut x = vec![0.0; n * k];
        let mut r = self.rhs.clone();
        let mut z: Vec<f64> = r.iter().zip(&pre).map(|(r, p)| r * p).collect();
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let tol = dot(&self.rhs, &self.rhs) * 1e-20;
        for _ in 0..10 * n * k {
            if dot(&r, &r) <= tol {
                break;
            }
            let ap = mul(&p);
            let alpha = rz / dot(&p, &ap);
            for i in 0..n * k {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            z = r.iter().zip(&pre).map(|(r, p)| r * p).collect();
            let rz_new = dot(&r, &z);
            let beta = rz_new / rz;
            rz = rz_new;
            for i in 0..n * k {
                p[i] = z[i] + beta * p[i];
            }
        }
        x
    }
}

fn mean_std(v: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut n, mut s, mut s2) = (0.0f64, 0.0, 0.0);
    for x in v {
        n += 1.0;
        s += x;
        s2 += x * x;
    }
    let m = s / n.max(1.0);
    (m, (s2 / n.max(1.0) - m * m).max(0.0).sqrt())
}

/// Solves per-photo corrections so overlapping photos agree.
fn solve_corrections(n: usize, overlaps: &[Overlap]) -> Vec<Correction> {
    // Gains: overlap contrasts should agree. In log space a common scale is free, so the
    // prior (log gain 0) only decides the overall level and nothing collapses.
    let mut sys = Normal::new(n, 1);
    for p in 0..n {
        sys.add(&[(p, 0, 1.0)], 0.0, 1.0 / GAIN_SIGMA.powi(2));
    }
    for o in overlaps {
        let (_, si) = mean_std(o.samples.iter().map(|s| s[0] as f64));
        let (_, sj) = mean_std(o.samples.iter().map(|s| s[3] as f64));
        if si < 2.0 || sj < 2.0 {
            continue;
        }
        let w = GAIN_PAIR_WEIGHT * (o.total as f64 / 400.0).min(1.0);
        sys.add(&[(o.i, 0, 1.0), (o.j, 0, -1.0)], (sj / si).ln(), w);
    }
    let gains: Vec<f64> = sys.solve().into_iter().map(|g| g.exp().clamp(0.4, 2.5)).collect();

    // Offsets and gradients: per-sample least squares, reweighted (Huber-like) so
    // misregistered detail and sun glare don't dominate.
    let mut params = vec![0.0; n * 3];
    let mut weights: Vec<Vec<f64>> = overlaps.iter().map(|o| vec![1.0; o.samples.len()]).collect();
    for _round in 0..4 {
        let mut sys = Normal::new(n, 3);
        for p in 0..n {
            sys.add(&[(p, 0, 1.0)], 0.0, 1.0 / OFFSET_SIGMA.powi(2));
            sys.add(&[(p, 1, 1.0)], 0.0, 1.0 / GRADIENT_SIGMA.powi(2));
            sys.add(&[(p, 2, 1.0)], 0.0, 1.0 / GRADIENT_SIGMA.powi(2));
        }
        for (o, ws) in overlaps.iter().zip(&weights) {
            let base = 1.0 / NOISE.powi(2) * (PAIR_SAMPLES / o.samples.len() as f64).min(1.0);
            let (gi, gj) = (gains[o.i], gains[o.j]);
            for (s, w) in o.samples.iter().zip(ws) {
                let s = s.map(f64::from);
                let d = gj * (s[3] - 128.0) - gi * (s[0] - 128.0);
                let terms = [(o.i, 0, 1.0), (o.i, 1, s[1]), (o.i, 2, s[2]), (o.j, 0, -1.0), (o.j, 1, -s[4]), (o.j, 2, -s[5])];
                sys.add(&terms, d, base * w);
            }
        }
        params = sys.solve();
        for (o, ws) in overlaps.iter().zip(&mut weights) {
            let (gi, gj) = (gains[o.i], gains[o.j]);
            let (pi, pj) = (&params[o.i * 3..o.i * 3 + 3], &params[o.j * 3..o.j * 3 + 3]);
            for (s, w) in o.samples.iter().zip(ws.iter_mut()) {
                let s = s.map(f64::from);
                let vi = gi * (s[0] - 128.0) + pi[0] + pi[1] * s[1] + pi[2] * s[2];
                let vj = gj * (s[3] - 128.0) + pj[0] + pj[1] * s[4] + pj[2] * s[5];
                *w = 1.0 / ((vi - vj).abs() / 20.0).max(1.0);
            }
        }
    }
    let corr: Vec<Correction> =
        (0..n).map(|p| Correction { gain: gains[p], offset: params[p * 3], gx: params[p * 3 + 1], gy: params[p * 3 + 2] }).collect();
    let id = Correction { gain: 1.0, offset: 0.0, gx: 0.0, gy: 0.0 };
    let rms = |c: &dyn Fn(usize) -> Correction| {
        let (mut sum, mut cnt) = (0.0, 0.0);
        for o in overlaps {
            let (ci, cj) = (c(o.i), c(o.j));
            // Median absolute difference per pair, so misregistered detail doesn't dominate.
            let mut d: Vec<f64> = o.samples.iter().map(|s| s.map(f64::from)).map(|s| (ci.apply(s[0], s[1], s[2]) - cj.apply(s[3], s[4], s[5])).abs()).collect();
            d.sort_by(f64::total_cmp);
            sum += d[d.len() / 2].powi(2);
            cnt += 1.0;
        }
        (sum / cnt).sqrt()
    };
    tracing::info!("overlap disagreement (rms of pair medians): {:.1} before, {:.1} after", rms(&|_| id), rms(&|p| corr[p]));
    corr
}

/// Removes haze and uneven exposure within one plate: a smooth black level (low
/// percentile of the darkest nearby blocks) is subtracted and the local tonal range
/// (black to white level) is stretched to a common one. Sea and shadows end up dark,
/// land keeps its contrast. The range is never taken as less than `min_range`, so areas
/// of nothing but water aren't blown up into noise.
fn dehaze(s: &mut Pixels, min_range: f32) {
    let (nx, ny) = DEHAZE_GRID;
    let mut lo = vec![f32::NAN; nx * ny];
    let mut hi = vec![f32::NAN; nx * ny];
    for by in 0..ny {
        for bx in 0..nx {
            let mut v: Vec<f32> = Vec::new();
            for y in by * s.h / ny..(by + 1) * s.h / ny {
                for x in bx * s.w / nx..(bx + 1) * s.w / nx {
                    let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
                    if s.edge(fx, fy) > 0.0 && !s.damaged(fx, fy) {
                        v.push(s.px[y * s.w + x]);
                    }
                }
            }
            if v.len() < 50 {
                continue;
            }
            v.sort_by(f32::total_cmp);
            lo[by * nx + bx] = v[v.len() * 3 / 100];
            hi[by * nx + bx] = v[v.len() * 97 / 100];
        }
    }
    if lo.iter().all(|v| v.is_nan()) {
        return;
    }
    // Darkest / brightest over each block's neighbourhood (if spread), then smoothed.
    let spread = |g: &[f32], pick: fn(f32, f32) -> f32| -> Vec<f32> {
        let at = |x: i64, y: i64| (x >= 0 && y >= 0 && (x as usize) < nx && (y as usize) < ny).then(|| g[y as usize * nx + x as usize]).filter(|v| !v.is_nan());
        let mut out = vec![0.0; nx * ny];
        for y in 0..ny as i64 {
            for x in 0..nx as i64 {
                let r = DEHAZE_SPREAD;
                let vals: Vec<f32> = (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (dx, dy))).filter_map(|(dx, dy)| at(x + dx, y + dy)).collect();
                out[y as usize * nx + x as usize] = vals.iter().copied().reduce(pick).unwrap_or(f32::NAN);
            }
        }
        // Fill blocks without data, then box-smooth.
        let mean = out.iter().filter(|v| !v.is_nan()).sum::<f32>() / out.iter().filter(|v| !v.is_nan()).count().max(1) as f32;
        let filled: Vec<f32> = out.iter().map(|v| if v.is_nan() { mean } else { *v }).collect();
        (0..nx * ny)
            .map(|i| {
                let (x, y) = ((i % nx) as i64, (i / nx) as i64);
                let vals: Vec<f32> = (-1..=1)
                    .flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)))
                    .filter(|&(x, y)| x >= 0 && y >= 0 && (x as usize) < nx && (y as usize) < ny)
                    .map(|(x, y)| filled[y as usize * nx + x as usize])
                    .collect();
                vals.iter().sum::<f32>() / vals.len() as f32
            })
            .collect()
    };
    let (lo, hi) = (spread(&lo, f32::min), spread(&hi, f32::max));
    for y in 0..s.h {
        let fy = (y as f64 + 0.5) / s.h as f64 * ny as f64 - 0.5;
        for x in 0..s.w {
            let fx = (x as f64 + 0.5) / s.w as f64 * nx as f64 - 0.5;
            let (l, h) = (bilinear(&lo, nx, ny, fx, fy), bilinear(&hi, nx, ny, fx, fy));
            let i = y * s.w + x;
            s.px[i] = DEHAZE_BLACK + (s.px[i] - l) / (h - l).max(min_range) * (DEHAZE_WHITE - DEHAZE_BLACK);
        }
    }
}

/// Area-wide photometric parameters plus per-photo corrections, as solved by a batch
/// render and saved to `<area>/photometry.json` for the live renderer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Photometry {
    /// Flat field cells (`FLAT_GRID`, row-major).
    pub flat: Vec<f64>,
    /// Floor for local tonal ranges in `dehaze`.
    pub min_range: f32,
    /// Global stretch input range (low, high).
    pub stretch: [f32; 2],
    pub photos: BTreeMap<String, Correction>,
}

pub const PHOTOMETRY_FILE: &str = "photometry.json";

impl Default for Photometry {
    /// Typical values of the Tjörn areas, for photos no batch render has seen.
    fn default() -> Self {
        Self { flat: Vec::new(), min_range: 60.0, stretch: [-25.0, 290.0], photos: BTreeMap::new() }
    }
}

impl Photometry {
    /// Cleans, normalises and finishes one photo exactly as a batch render does.
    pub fn prepare(&self, bild_id: &str, img: &image::GrayImage, defects: Option<&image::GrayImage>, factor: usize) -> Option<Pixels> {
        let (mut pix, _) = Pixels::clean(img, defects, factor)?;
        pix.normalise(&FlatField::from_cells(&self.flat), self.min_range);
        pix.finish(&self.photos.get(bild_id).copied().unwrap_or_default(), self.stretch, factor == 1);
        Some(pix)
    }
}

/// Separable [1 4 6 4 1] / 16 blur (sigma about 1 px).
fn blur5(px: &[f32], w: usize, h: usize) -> Vec<f32> {
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let mut tmp = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = (0..5).map(|k| K[k] * px[y * w + (x + k).saturating_sub(2).min(w - 1)]).sum();
        }
    }
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (0..5).map(|k| K[k] * tmp[(y + k).saturating_sub(2).min(h - 1) * w + x]).sum();
        }
    }
    out
}

/// Unsharp mask on the source pixels. Differences below `SHARPEN_THRESHOLD` grey levels are
/// left alone (a soft threshold), so film grain and JPEG noise aren't amplified.
fn sharpen(px: &mut [f32], w: usize, h: usize) {
    let blurred = blur5(px, w, h);
    for (v, b) in px.iter_mut().zip(blurred) {
        let d = *v - b;
        let d = d.signum() * (d.abs() - SHARPEN_THRESHOLD).max(0.0);
        *v = (*v + SHARPEN_AMOUNT * d).clamp(0.0, 255.0);
    }
}

// ---------------------------------------------------------------------------------------------
// Tiles

fn tile_lon(x: f64, z: u8) -> f64 {
    x / (1u64 << z) as f64 * 360.0 - 180.0
}

fn tile_lat(y: f64, z: u8) -> f64 {
    (PI * (1.0 - 2.0 * y / (1u64 << z) as f64)).sinh().atan().to_degrees()
}

fn lon_tile(lon: f64, z: u8) -> u32 {
    let n = (1u64 << z) as f64;
    ((lon + 180.0) / 360.0 * n).floor().clamp(0.0, n - 1.0) as u32
}

fn lat_tile(lat: f64, z: u8) -> u32 {
    let n = (1u64 << z) as f64;
    let r = lat.to_radians();
    ((1.0 - (r.tan() + 1.0 / r.cos()).ln() / PI) / 2.0 * n).floor().clamp(0.0, n - 1.0) as u32
}

/// west, south, east, north of a tile.
fn tile_bounds(z: u8, x: u32, y: u32) -> [f64; 4] {
    [tile_lon(x as f64, z), tile_lat(y as f64 + 1.0, z), tile_lon(x as f64 + 1.0, z), tile_lat(y as f64, z)]
}

fn intersects(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// Gray (not premultiplied) and alpha, both 0..1 scale for alpha and 0..255 for gray.
type Tile = Vec<[f32; 2]>;

struct Renderer<'a> {
    sources: &'a [Source],
    index: HashMap<(u32, u32), Vec<usize>>,
    index_zoom: u8,
    zmin: u8,
    zmax: u8,
    out: &'a Path,
    written: AtomicUsize,
}

impl Renderer<'_> {
    fn touches(&self, b: &[f64; 4]) -> bool {
        self.sources.iter().any(|s| intersects(&s.ll, b))
    }

    fn build(&self, z: u8, x: u32, y: u32) -> Result<Option<Tile>> {
        let b = tile_bounds(z, x, y);
        if !self.touches(&b) {
            return Ok(None);
        }
        let tile = if z == self.zmax {
            self.leaf(x, y, &b)
        } else {
            let kids: Vec<Option<Tile>> =
                (0..4u32).into_par_iter().map(|k| self.build(z + 1, 2 * x + (k & 1), 2 * y + (k >> 1))).collect::<Result<_>>()?;
            if kids.iter().all(Option::is_none) { None } else { Some(merge(&kids)) }
        };
        if let Some(t) = &tile
            && z >= self.zmin
        {
            self.write(z, x, y, t)?;
        }
        Ok(tile)
    }

    fn write(&self, z: u8, x: u32, y: u32, t: &Tile) -> Result<()> {
        let Some(png) = encode(t) else { return Ok(()) };
        let dir = self.out.join(format!("{z}/{x}"));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(format!("{y}.png")), png).with_context(|| format!("writing tile {z}/{x}/{y}"))?;
        self.written.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn leaf(&self, x: u32, y: u32, b: &[f64; 4]) -> Option<Tile> {
        let shift = self.zmax - self.index_zoom;
        let cands: Vec<&Source> = self.index.get(&(x >> shift, y >> shift))?.iter().map(|&i| &self.sources[i]).filter(|s| intersects(&s.ll, b)).collect();
        render_leaf(self.zmax, x, y, &cands)
    }
}

/// Grey + alpha PNG of a tile, or `None` if it's fully transparent.
fn encode(t: &Tile) -> Option<Vec<u8>> {
    let mut buf = Vec::with_capacity(TILE * TILE * 2);
    for &[g, a] in t {
        buf.push(g.round().clamp(0.0, 255.0) as u8);
        buf.push((a * 255.0).round().clamp(0.0, 255.0) as u8);
    }
    if buf.chunks(2).all(|p| p[1] == 0) {
        return None;
    }
    let img = image::GrayAlphaImage::from_raw(TILE as u32, TILE as u32, buf).expect("tile size");
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png).expect("encoding PNG in memory");
    Some(out)
}

/// Renders one tile directly from the photos that may cover it.
fn render_leaf(z: u8, x: u32, y: u32, cands: &[&Source]) -> Option<Tile> {
    let b = tile_bounds(z, x, y);
    let cands: Vec<&Source> = cands.iter().copied().filter(|s| intersects(&s.ll, &b)).collect();
    if cands.is_empty() {
        return None;
    }
    // Exact projection on a coarse grid, interpolated in between (it's smooth at this scale).
    const STEP: usize = 16;
    const NODES: usize = TILE / STEP + 1;
    let mut grid = [[(0.0, 0.0); NODES]; NODES];
    for (j, row) in grid.iter_mut().enumerate() {
        for (i, node) in row.iter_mut().enumerate() {
            let lon = tile_lon(x as f64 + (i * STEP) as f64 / TILE as f64, z);
            let lat = tile_lat(y as f64 + (j * STEP) as f64 / TILE as f64, z);
            *node = sweref::to_grid(lon, lat);
        }
    }
    // Mip level per photo: about one source pixel per output pixel.
    let ground_px = (grid[0][1].0 - grid[0][0].0).hypot(grid[0][1].1 - grid[0][0].1) / STEP as f64;
    let levels: Vec<usize> = cands.iter().map(|s| (ground_px / s.scale).log2().floor().max(0.0) as usize).collect();
    let mut tile = vec![[0.0f32; 2]; TILE * TILE];
    let mut any = false;
    // (index, x, y, effective distance, edge weight, damage penalty for detail, for brightness)
    let mut hits: [(usize, f64, f64, f64, f64, f64, f64); MAX_CAND] = [(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0); MAX_CAND];
    for py in 0..TILE {
        let fy = (py as f64 + 0.5) / STEP as f64;
        let (j, ty) = ((fy as usize).min(NODES - 2), fy.fract());
        for px in 0..TILE {
            let fx = (px as f64 + 0.5) / STEP as f64;
            let (i, tx) = ((fx as usize).min(NODES - 2), fx.fract());
            let lerp = |a: (f64, f64), b: (f64, f64), t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
            let top = lerp(grid[j][i], grid[j][i + 1], tx);
            let bottom = lerp(grid[j + 1][i], grid[j + 1][i + 1], tx);
            let (e, n) = lerp(top, bottom, ty);

            let mut count = 0;
            let (mut least_damage, mut least_damage_low) = (f64::MAX, f64::MAX);
            let mut coverage: f64 = 0.0;
            for (k, s) in cands.iter().enumerate() {
                let (sx, sy) = s.to_px(e, n);
                let p = &s.pix;
                let edge = p.edge(sx, sy);
                if edge <= 0.0 || count == MAX_CAND {
                    continue;
                }
                let t = smoothstep(edge / p.taper);
                let d = (sx - p.w as f64 / 2.0).hypot(sy - p.h as f64 / 2.0) * s.scale
                    + CORE_SLOPE * s.outside_core(sx, sy)
                    + p.patch_penalty(sx, sy)
                    + EDGE_PENALTY_M * (1.0 - t)
                    + s.bias;
                let damage = p.damage_penalty(sx, sy, DAMAGE_PENALTY_M, DAMAGE_FADE_M / s.scale);
                let damage_low = p.damage_penalty(sx, sy, DAMAGE_LOW_PENALTY_M, DAMAGE_LOW_FADE_M / s.scale);
                least_damage = least_damage.min(damage);
                least_damage_low = least_damage_low.min(damage_low);
                coverage = coverage.max(smoothstep(edge / p.alpha_ramp));
                hits[count] = (k, sx, sy, d, t, damage, damage_low);
                count += 1;
            }
            if count == 0 {
                continue;
            }
            // Damage counts relative to the least damaged photo here: where every photo is
            // marked, they compete as if none were, so seams stay soft.
            let (mut best, mut best_low) = (f64::MAX, f64::MAX);
            for h in &mut hits[..count] {
                h.5 = h.3 + h.5 - least_damage;
                h.6 = h.3 + h.6 - least_damage_low;
                best = best.min(h.5);
                best_low = best_low.min(h.6);
            }
            // Two bands: brightness (low-pass) blends over a wide band so exposure
            // differences fade out; detail comes from (nearly) one photo, so slightly
            // misregistered neighbours don't get averaged into a blur.
            let (mut low, mut wlow, mut high, mut whigh) = (0.0, 0.0, 0.0, 0.0);
            for &(k, sx, sy, _, t, d, d_low) in &hits[..count] {
                let t = t.max(1e-3);
                let wide = smoothstep(1.0 - (d_low - best_low) / SEAM_BAND_M) * t;
                let narrow = smoothstep(1.0 - (d - best) / DETAIL_BAND_M) * t;
                if wide <= 0.0 && narrow <= 0.0 {
                    continue;
                }
                let p = &cands[k].pix;
                let l = p.sample_low(sx, sy) as f64;
                low += wide * l;
                wlow += wide;
                if narrow > 0.0 {
                    high += narrow * (p.sample(levels[k], sx, sy) as f64 - l);
                    whigh += narrow;
                }
            }
            let v = low / wlow + if whigh > 0.0 { high / whigh } else { 0.0 };
            tile[py * TILE + px] = [v.clamp(0.0, 255.0) as f32, coverage as f32];
            any = true;
        }
    }
    any.then_some(tile)
}

/// 2x2 box downsample of four children (index = dx + 2 * dy) into their parent.
fn merge(kids: &[Option<Tile>]) -> Tile {
    let mut out = vec![[0.0f32; 2]; TILE * TILE];
    let half = TILE / 2;
    for (k, kid) in kids.iter().enumerate() {
        let Some(kid) = kid else { continue };
        let (ox, oy) = ((k & 1) * half, (k >> 1) * half);
        for y in 0..half {
            for x in 0..half {
                let (mut ga, mut a) = (0.0, 0.0);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let [g, al] = kid[(2 * y + dy) * TILE + 2 * x + dx];
                    ga += g * al;
                    a += al;
                }
                if a > 0.0 {
                    out[(oy + y) * TILE + ox + x] = [ga / a, a / 4.0];
                }
            }
        }
    }
    out
}

/// Defect masks written by the QA step: `cache/stitch/masks/<bild_id>.png`, next to the areas.
fn defect_masks_dir(area_dir: &Path) -> std::path::PathBuf {
    area_dir.parent().unwrap_or(area_dir).join("masks")
}

/// A photo's defect mask (255 usable, 0 defect), if there is one.
fn load_defects(dir: &Path, bild_id: &str) -> Option<image::GrayImage> {
    let path = dir.join(format!("{bild_id}.png"));
    path.exists().then(|| image::open(&path).map(|i| i.to_luma8())).and_then(|r| r.map_err(|e| tracing::warn!("{}: {e}", path.display())).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_math_round_trips() {
        let (lon, lat) = (11.64, 58.04);
        let (x, y) = (lon_tile(lon, 14), lat_tile(lat, 14));
        let b = tile_bounds(14, x, y);
        assert!(b[0] <= lon && lon < b[2] && b[1] < lat && lat <= b[3]);
    }

    #[test]
    fn normal_equations_solve_simple_chain() {
        // x0 = 1 (prior), x1 - x0 = 2, x2 - x1 = 3.
        let mut s = Normal::new(3, 1);
        s.add(&[(0, 0, 1.0)], 1.0, 1e6);
        s.add(&[(1, 0, 1.0), (0, 0, -1.0)], 2.0, 1.0);
        s.add(&[(2, 0, 1.0), (1, 0, -1.0)], 3.0, 1.0);
        let x = s.solve();
        assert!((x[0] - 1.0).abs() < 1e-4 && (x[1] - 3.0).abs() < 1e-4 && (x[2] - 6.0).abs() < 1e-4, "{x:?}");
    }

    #[test]
    fn merge_averages_with_alpha() {
        let mut kid = vec![[0.0f32; 2]; TILE * TILE];
        kid[0] = [200.0, 1.0];
        kid[1] = [100.0, 1.0];
        let out = merge(&[Some(kid), None, None, None]);
        assert_eq!(out[0], [150.0, 0.5]);
        assert_eq!(out[TILE * TILE - 1], [0.0, 0.0]);
    }
}
