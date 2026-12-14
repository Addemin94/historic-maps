//! Trimming scans and rendering XYZ mosaic tiles from them.

use common::{Placement, sweref};
use image::{GrayAlphaImage, GrayImage, LumaA, imageops};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

pub const TILE_PX: u32 = 256;
/// Scan columns/rows brighter than this (on average) are paper margin outside the plate.
const PAPER: f64 = 190.0;
/// After removing paper, at least this fraction is trimmed from every side to drop the
/// plate frame, fiducial notches and handwritten numbers.
const FRAME_INSET: f64 = 0.075;
/// Extra inset past a detected inner frame edge (fraction of the scan side).
const FRAME_EXTRA: f64 = 0.015;
/// How deep (fraction of the scan side) the frame is searched for.
const FRAME_REACH: f64 = 0.35;
pub use common::TRIM_VERSION;

/// Facts about a trimmed scan, cached on disk so footprints don't need the pixels.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Meta {
    pub aspect: f64,
    pub mean: f64,
    pub std: f64,
}

pub struct Frame {
    pub img: GrayImage,
    pub meta: Meta,
}

/// Trims the paper margin and the plate frame off a preview scan.
pub fn trim(jpeg: &[u8]) -> anyhow::Result<Frame> {
    let img = image::load_from_memory(jpeg)?.to_luma8();
    let [x0, x1, y0, y1] = trim_box(&img);
    let img = imageops::crop_imm(&img, x0, y0, x1 - x0, y1 - y0).to_image();
    let n = img.len() as f64;
    let mean = img.iter().map(|&v| v as f64).sum::<f64>() / n;
    let std = (img.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
    let aspect = img.width() as f64 / img.height() as f64;
    Ok(Frame { img, meta: Meta { aspect, mean, std } })
}

/// The image area of a preview scan, `[x0, x1, y0, y1]` (exclusive ends).
///
/// Starts from the paper margin plus a fixed `FRAME_INSET`, and goes deeper on every side
/// where the plate frame reaches further in: the 1935 cameras (and some others) print a
/// wide frame of white paper, black bands, scale bars, frame numbers and letters around the
/// picture, on some sides 20% of the scan deep. Per side, lines parallel to the edge are
/// classified going inwards: frame lines are flat (black band, white paper), picture lines
/// have mid-tones and texture. The frame ends either
/// - at a sharp step from black-band lines to a sustained run of picture lines, or
/// - a fixed distance past the innermost scale bar (a short run of densely ticked lines with the black
///   band inside it and white paper or black band outside), which also works where dark
///   sea meets the black band.
///
/// Dark water along an edge has no sharp step into the picture and no scale bar, so it
/// is never mistaken for frame.
pub fn trim_box(img: &GrayImage) -> [u32; 4] {
    let (w, h) = img.dimensions();
    let px = |x: u32, y: u32| img.get_pixel(x, y).0[0] as f64;
    // Profiles over the central band, which avoids the corners and their notches.
    let col = |x: u32| (h * 3 / 10..h * 7 / 10).map(|y| px(x, y)).sum::<f64>() / (h * 4 / 10) as f64;
    let row = |y: u32| (w * 3 / 10..w * 7 / 10).map(|x| px(x, y)).sum::<f64>() / (w * 4 / 10) as f64;
    let skip = |n: u32, f: &dyn Fn(u32) -> f64, rev: bool| {
        let limit = n * 15 / 100;
        (0..limit).take_while(|&i| f(if rev { n - 1 - i } else { i }) > PAPER).count() as u32
    };
    let (mut x0, mut x1) = (skip(w, &col, false), w - skip(w, &col, true));
    let (mut y0, mut y1) = (skip(h, &row, false), h - skip(h, &row, true));
    let (dx, dy) = (((x1 - x0) as f64 * FRAME_INSET) as u32, ((y1 - y0) as f64 * FRAME_INSET) as u32);
    (x0, x1, y0, y1) = (x0 + dx, x1 - dx, y0 + dy, y1 - dy);

    // Black point of the scan.
    let mut hist = [0usize; 256];
    img.iter().for_each(|&v| hist[v as usize] += 1);
    let black = {
        let target = img.len() / 100;
        let mut acc = 0;
        hist.iter().position(|&c| {
            acc += c;
            acc > target
        })
        .unwrap_or(0) as f64
    };
    let extra = |n: u32| (n as f64 * FRAME_EXTRA) as u32;
    // (depth, along) -> pixel, per side.
    if let Some(d) = frame_depth(h, w, black, |d, i| px(i, d)) {
        y0 = y0.max(d + extra(h));
    }
    if let Some(d) = frame_depth(h, w, black, |d, i| px(i, h - 1 - d)) {
        y1 = y1.min(h.saturating_sub(d + extra(h)));
    }
    if let Some(d) = frame_depth(w, h, black, |d, i| px(d, i)) {
        x0 = x0.max(d + extra(w));
    }
    if let Some(d) = frame_depth(w, h, black, |d, i| px(w - 1 - d, i)) {
        x1 = x1.min(w.saturating_sub(d + extra(w)));
    }
    // Never crop to nothing.
    if x1 <= x0 + w / 4 || y1 <= y0 + h / 4 {
        return [dx, w - dx, dy, h - dy];
    }
    [x0, x1, y0, y1]
}

/// Depth (pixels from the edge) where the picture starts on one side, if a frame is found.
/// `at(d, i)` is the pixel at depth `d` and position `i` along a side `len` long; `depth`
/// is the scan size perpendicular to the side.
fn frame_depth(depth: u32, len: u32, black: f64, at: impl Fn(u32, u32) -> f64) -> Option<u32> {
    let reach = (depth as f64 * FRAME_REACH) as usize;
    let (i0, i1) = (len * 15 / 100, len * 85 / 100);
    if i1 < i0 + 8 {
        return None;
    }
    // Per line: mid-tone fraction + texture fraction (picture-likeness), texture, median.
    let mut score = Vec::with_capacity(reach);
    let mut tex = Vec::with_capacity(reach);
    let mut ticks = Vec::with_capacity(reach);
    let mut med = Vec::with_capacity(reach);
    let mut line = Vec::with_capacity((i1 - i0) as usize);
    for d in 0..reach as u32 {
        line.clear();
        line.extend((i0..i1).map(|i| at(d, i)));
        let n = line.len() as f64;
        let mid = line.iter().filter(|&&v| v > black + 25.0 && v < 200.0).count() as f64 / n;
        let t = line.windows(5).filter(|p| (p[4] - p[0]).abs() >= 12.0).count() as f64 / (n - 4.0);
        // High-contrast steps: the white ticks of a scale bar on the black band.
        let strong = line.windows(5).filter(|p| (p[4] - p[0]).abs() >= 40.0).count() as f64 / (n - 4.0);
        line.sort_unstable_by(f64::total_cmp);
        let m = if line.len() % 2 == 1 { line[line.len() / 2] } else { (line[line.len() / 2 - 1] + line[line.len() / 2]) / 2.0 };
        score.push(mid + t);
        tex.push(t);
        ticks.push(strong);
        med.push(m);
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let median = |v: &[f64]| {
        let mut v = v.to_vec();
        v.sort_unstable_by(f64::total_cmp);
        let k = v.len();
        if k % 2 == 1 { v[k / 2] } else { (v[k / 2 - 1] + v[k / 2]) / 2.0 }
    };

    // A sharp step from black-band lines into a sustained run of picture lines.
    let pre = 6;
    let run = ((depth as f64 * 0.04) as usize).max(4);
    let mut found = (pre..reach.saturating_sub(run)).find(|&d| {
        let before = mean(&score[d - pre..d]);
        before <= 0.4
            && median(&med[d - pre..d]) <= black + 20.0
            && mean(&score[d..d + run]) >= 0.6
            && score[d..d + run].iter().cloned().fold(f64::INFINITY, f64::min) >= 0.4
            && mean(&score[d..d + 4]) - before >= 0.4
    });

    // A scale bar: a short run of densely, sharply ticked lines with the flat black band inside it,
    // and white paper or more black band outside it. The picture starts a fixed distance past
    // the bar.
    let flat = |d: usize| tex[d] <= 0.12;
    let band_inside = |d: usize| flat(d) && med[d] <= black + 30.0;
    let band_outside = |d: usize| tex[d] <= 0.08 && med[d] <= black + 15.0;
    let (k4, k12) = ((depth as f64 * 0.04) as usize, (depth as f64 * 0.12) as usize);
    let mut d = 0;
    while d < reach {
        let paper = med[d.saturating_sub(k12)..d].iter().any(|&m| m >= 180.0) && (d.saturating_sub(k4)..d).any(flat);
        let outside = paper || (d.saturating_sub(k4)..d).any(band_outside);
        if tex[d] >= 0.25 && outside {
            let mut e = d;
            while e + 1 < reach && tex[e + 1] >= 0.2 {
                e += 1;
            }
            let peak = |v: &[f64]| v[d..=e].iter().cloned().fold(0.0, f64::max);
            if e - d <= (depth as f64 * 0.025) as usize
                && peak(&tex) >= 0.3
                && peak(&ticks) >= 0.15
                // (Inside paper the bar may sit in a short black box, with paper around it.)
                && (paper || (e + 1..(e + 1 + k4).min(reach)).any(band_inside))
            {
                let past = e + (depth as f64 * 0.03) as usize;
                // A tick row on the paper may lie outside the bar in the black band: the
                // picture starts past the innermost one.
                found = Some(found.map_or(past, |f| f.max(past)));
                d = e;
            }
        }
        d += 1;
    }
    found.map(|d| d as u32)
}

/// Web Mercator tile pixel -> lon/lat.
fn pixel_lonlat(z: u8, x: u32, y: u32, px: f64, py: f64) -> (f64, f64) {
    let n = (1u64 << z) as f64 * TILE_PX as f64;
    let gx = x as f64 * TILE_PX as f64 + px;
    let gy = y as f64 * TILE_PX as f64 + py;
    let lon = gx / n * 360.0 - 180.0;
    let lat = (PI * (1.0 - 2.0 * gy / n)).sinh().atan().to_degrees();
    (lon, lat)
}

/// SWEREF 99 TM bounding box (min_e, min_n, max_e, max_n) of a tile.
pub fn tile_grid_bbox(z: u8, x: u32, y: u32) -> (f64, f64, f64, f64) {
    let t = TILE_PX as f64;
    let pts = [(0.0, 0.0), (t, 0.0), (0.0, t), (t, t), (t / 2.0, 0.0), (t / 2.0, t)]
        .map(|(px, py)| pixel_lonlat(z, x, y, px, py))
        .map(|(lon, lat)| sweref::to_grid(lon, lat));
    let f = |sel: fn(&(f64, f64)) -> f64, pick: fn(f64, f64) -> f64, init: f64| pts.iter().map(sel).fold(init, pick);
    (
        f(|p| p.0, f64::min, f64::MAX),
        f(|p| p.1, f64::min, f64::MAX),
        f(|p| p.0, f64::max, f64::MIN),
        f(|p| p.1, f64::max, f64::MIN),
    )
}

/// Bilinear sample at normalised image coords (u, v in -1..1, v up).
fn sample(img: &GrayImage, u: f64, v: f64) -> f64 {
    let (w, h) = img.dimensions();
    let fx = ((u + 1.0) / 2.0 * (w - 1) as f64).clamp(0.0, (w - 1) as f64);
    let fy = ((1.0 - v) / 2.0 * (h - 1) as f64).clamp(0.0, (h - 1) as f64);
    let (x0, y0) = (fx.floor() as u32, fy.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
    let p = |x, y| img.get_pixel(x, y).0[0] as f64;
    let top = p(x0, y0) * (1.0 - tx) + p(x1, y0) * tx;
    let bottom = p(x0, y1) * (1.0 - tx) + p(x1, y1) * tx;
    top * (1.0 - ty) + bottom * ty
}

/// Pulls each photo halfway toward a common brightness and contrast, which
/// hides most seams without flattening genuinely dark (sea) photos.
fn normalise(v: f64, m: &Meta) -> f64 {
    let gain = (48.0 / m.std.max(1.0)).clamp(0.75, 1.5).sqrt();
    let target = (m.mean + 128.0) / 2.0;
    (v - m.mean) * gain + target
}

/// Renders one tile. Every pixel comes from the best-ranked photo covering it (lower
/// rank wins), and among those the one whose centre is nearest on the ground, so each
/// photo contributes its least distorted middle part.
pub fn render(z: u8, x: u32, y: u32, photos: &[(Placement, &Frame, u8)]) -> GrayAlphaImage {
    let mut out = GrayAlphaImage::new(TILE_PX, TILE_PX);
    if photos.is_empty() {
        return out;
    }
    for py in 0..TILE_PX {
        for px in 0..TILE_PX {
            let (lon, lat) = pixel_lonlat(z, x, y, px as f64 + 0.5, py as f64 + 0.5);
            let (e, n) = sweref::to_grid(lon, lat);
            let best = photos
                .iter()
                .filter_map(|(pl, f, rank)| {
                    let (u, v) = pl.to_image(e, n);
                    let d2 = (e - pl.e).powi(2) + (n - pl.n).powi(2);
                    (u.abs() <= 1.0 && v.abs() <= 1.0).then_some(((*rank, d2), u, v, *f))
                })
                .min_by(|a, b| a.0.0.cmp(&b.0.0).then(a.0.1.total_cmp(&b.0.1)));
            if let Some((_, u, v, f)) = best {
                let g = normalise(sample(&f.img, u, v), &f.meta).clamp(0.0, 255.0) as u8;
                out.put_pixel(px, py, LumaA([g, 255]));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_pixels_match_slippy_math() {
        // Tile 0/0/0 spans the whole world.
        let (lon, _) = pixel_lonlat(0, 0, 0, 0.0, 0.0);
        assert!((lon + 180.0).abs() < 1e-9);
        let (lon, lat) = pixel_lonlat(0, 0, 0, 128.0, 128.0);
        assert!(lon.abs() < 1e-9 && lat.abs() < 1e-9);
    }

    #[test]
    fn trims_paper_and_frame() {
        // 100x80 scan: white paper on the left 10 columns, grey plate elsewhere.
        let mut img = GrayImage::from_pixel(100, 80, image::Luma([120]));
        for y in 0..80 {
            for x in 0..10 {
                img.put_pixel(x, y, image::Luma([250]));
            }
        }
        let mut jpeg = Vec::new();
        image::DynamicImage::ImageLuma8(img)
            .write_to(&mut std::io::Cursor::new(&mut jpeg), image::ImageFormat::Png)
            .unwrap();
        let f = trim(&jpeg).unwrap();
        // 90 columns of plate minus 7.5% (6 px) each side; 80 rows minus 6 px each side.
        assert_eq!(f.img.dimensions(), (78, 68));
        assert!(f.img.iter().all(|&v| v == 120));
    }

    /// A 1935-style plate: white paper, then a black band with a ticked scale bar on the
    /// left, around a textured picture.
    #[test]
    fn trims_wide_frame_with_scale_bar() {
        let (w, h) = (400u32, 400u32);
        let mut state = 1u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };
        let img = GrayImage::from_fn(w, h, |x, y| {
            let v = if x < 40 {
                245 // paper
            } else if x < 90 {
                // black band with a ticked scale bar at x 60..64
                if (60..64).contains(&x) && (y / 3) % 2 == 0 { 230 } else { 30 }
            } else {
                // picture: blocks of texture
                60 + ((x / 7 + y / 5) % 5) as u8 * 30 + rnd() / 16
            };
            image::Luma([v])
        });
        let [x0, x1, y0, y1] = trim_box(&img);
        // The band ends at x = 90: the picture starts there (plus the extra inset), not
        // after the default 7.5% (34 px past the paper at x = 40).
        assert!((90..110).contains(&x0), "x0 {x0}");
        // No frame on the other sides: the default inset (7.5% of the 360 px wide plate
        // horizontally, of 400 px vertically).
        assert_eq!((x1, y0, y1), (w - 27, 30, h - 30));
    }
}
