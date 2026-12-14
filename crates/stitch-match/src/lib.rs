//! Feature matching between overlapping photos.
//!
//! SIFT keypoints (OpenCV) restricted to textured land, mutual nearest-neighbour matching
//! of RootSIFT descriptors with a ratio test, then RANSAC on a 4-DOF similarity in which a
//! correspondence only counts if its keypoint orientation and scale agree with the model
//! too. Acceptance is deliberately strict: a missed pair costs little, a wrong one can wreck
//! the global solve.

use engine::stitch::{PairMatch, StitchPhoto};
use image::GrayImage;
use opencv::{
    core::{KeyPoint, Mat, Size, Vector},
    features::SIFT,
    imgproc,
    prelude::*,
};
use std::collections::HashMap;

/// Exposure points closer than this are tried (they can be off by 1–2 km).
const CANDIDATE_RADIUS_M: f64 = 3000.0;
/// Frames this close in the same strip are always tried.
const CANDIDATE_FRAME_GAP: u32 = 2;

/// Strongest SIFT keypoints kept per image.
const MAX_FEATURES: usize = 2500;
/// Local standard deviation (grey levels, fiducial lines removed) below which an area
/// counts as featureless (water, glare).
const MIN_TEXTURE: f32 = 7.0;
/// Ignored strip along the image edges (scan borders, frame marks).
const BORDER_PX: i64 = 8;
/// Ignored disk around the image centre (where the fiducial lines meet).
const CENTRE_PX: f64 = 22.0;

/// Lowe's ratio test on descriptor distances.
const RATIO: f32 = 0.8;
const RANSAC_ITERS: usize = 4000;
/// Reprojection error for an inlier, pixels. Generous: hand-held, slightly tilted
/// cameras make the true relation a homography.
const INLIER_PX: f64 = 5.0;
/// Keypoint orientation must agree with the model rotation within this.
const ANGLE_TOL_DEG: f64 = 25.0;
/// Keypoint size ratio must agree with the model scale within this factor.
const SCALE_TOL: f64 = 1.7;
const MIN_SCALE: f64 = 0.5;
const MAX_SCALE: f64 = 2.0;
/// Minimum number of distinct inliers for a match.
const MIN_INLIERS: usize = 10;
/// Inliers must cover an area, not a line or a clump: minimum standard deviation along
/// the inlier cloud's minor and major axes, pixels.
const MIN_SPREAD_MINOR: f64 = 12.0;
const MIN_SPREAD_MAJOR: f64 = 30.0;
/// At most this many correspondences are returned, one per cell of a grid with
/// `GRID_CELLS` cells along the longer side of the inliers' bounding box.
const MAX_POINTS: usize = 40;
const GRID_CELLS: f64 = 8.0;
const MIN_CELL_PX: f64 = 12.0;

/// Pairs of photo indices worth trying to match (`i < j`). Exposure points are only a
/// rough guess (can be off by 1–2 km), so this is generous: everything within
/// [`CANDIDATE_RADIUS_M`], plus near frames of the same strip.
pub fn candidate_pairs(photos: &[StitchPhoto]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (i, a) in photos.iter().enumerate() {
        for (j, b) in photos.iter().enumerate().skip(i + 1) {
            let (a, b) = (&a.photo, &b.photo);
            let near = (a.e - b.e).hypot(a.n - b.n) <= CANDIDATE_RADIUS_M;
            let consecutive = a.strip == b.strip
                && matches!((a.number, b.number), (Some(x), Some(y)) if x.abs_diff(y) <= CANDIDATE_FRAME_GAP);
            if near || consecutive {
                out.push((i, j));
            }
        }
    }
    out
}

/// A SIFT keypoint in trimmed-pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    /// Diameter of the meaningful neighbourhood, pixels.
    pub size: f32,
    /// Orientation, degrees clockwise on screen (OpenCV convention).
    pub angle: f32,
}

/// Keypoints and descriptors of one image; compute once per image with [`features`].
pub struct Features {
    pub width: u32,
    pub height: u32,
    pub keypoints: Vec<Keypoint>,
    /// RootSIFT descriptors, quantised so each has an L2 norm of about 255.
    descriptors: Vec<[u8; 128]>,
}

/// Detects SIFT keypoints on the textured parts of `img`.
pub fn features(img: &GrayImage) -> anyhow::Result<Features> {
    features_masked(img, None)
}

/// Like [`features`], but no keypoints where `defects` (same size as `img`, 0 = defect, as
/// written by `stitch qa`) marks the plate as defective, so defects can't produce matches.
pub fn features_masked(img: &GrayImage, defects: Option<&GrayImage>) -> anyhow::Result<Features> {
    let (w, h) = img.dimensions();
    let src = Mat::new_rows_cols_with_data(h as i32, w as i32, img.as_raw())?;
    let mut mask_data = texture_mask(img);
    if let Some(d) = defects {
        anyhow::ensure!(d.dimensions() == (w, h), "defect mask is {:?}, image {:?}", d.dimensions(), (w, h));
        for (m, &d) in mask_data.iter_mut().zip(d.as_raw()) {
            if d < 128 {
                *m = 0;
            }
        }
    }
    let mask = Mat::new_rows_cols_with_data(h as i32, w as i32, &mask_data)?;
    // Local contrast equalisation evens out the very different exposures between plates.
    let mut equalized = Mat::default();
    imgproc::create_clahe(2.0, Size::new(8, 8))?.apply(&src, &mut equalized)?;

    let mut sift = SIFT::create(MAX_FEATURES as i32, 3, 0.03, 10.0, 1.6, false)?;
    let mut kps = Vector::<KeyPoint>::new();
    let mut desc = Mat::default();
    sift.detect_and_compute(&equalized, &mask, &mut kps, &mut desc, false)?;

    let mut keypoints = Vec::with_capacity(kps.len());
    let mut descriptors = Vec::with_capacity(kps.len());
    for (i, kp) in kps.iter().enumerate() {
        let row = desc.at_row::<f32>(i as i32)?;
        let sum: f32 = row.iter().sum();
        if sum <= 0.0 {
            continue;
        }
        let mut d = [0u8; 128];
        for (q, &v) in d.iter_mut().zip(row) {
            *q = ((v / sum).sqrt() * 255.0).round() as u8;
        }
        // OpenCV puts pixel centres at integers; we put them at +0.5.
        let pt = kp.pt();
        keypoints.push(Keypoint { x: pt.x + 0.5, y: pt.y + 0.5, size: kp.size(), angle: kp.angle() });
        descriptors.push(d);
    }
    Ok(Features { width: w, height: h, keypoints, descriptors })
}

/// 255 where keypoints may be detected: textured areas away from the image border and
/// the fiducial centre. Texture is measured after a grey opening, which removes the thin
/// bright fiducial lines, so lines crossing water don't count as texture.
fn texture_mask(img: &GrayImage) -> Vec<u8> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let opened = dilate(&erode(img.as_raw(), w, h, 3), w, h, 3);

    // Integral images of value and value² for a box mean/std.
    let mut s1 = vec![0f64; (w + 1) * (h + 1)];
    let mut s2 = vec![0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        let (mut r1, mut r2) = (0f64, 0f64);
        for x in 0..w {
            let v = opened[y * w + x] as f64;
            r1 += v;
            r2 += v * v;
            s1[(y + 1) * (w + 1) + x + 1] = s1[y * (w + 1) + x + 1] + r1;
            s2[(y + 1) * (w + 1) + x + 1] = s2[y * (w + 1) + x + 1] + r2;
        }
    }
    let r = 7usize;
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let mut mask = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let edge = (x as i64).min(y as i64).min((w - 1 - x) as i64).min((h - 1 - y) as i64);
            if edge < BORDER_PX || (x as f64 - cx).hypot(y as f64 - cy) < CENTRE_PX {
                continue;
            }
            let (x0, x1, y0, y1) = (x.saturating_sub(r), (x + r + 1).min(w), y.saturating_sub(r), (y + r + 1).min(h));
            let n = ((x1 - x0) * (y1 - y0)) as f64;
            let sum = |s: &[f64]| s[y1 * (w + 1) + x1] - s[y0 * (w + 1) + x1] - s[y1 * (w + 1) + x0] + s[y0 * (w + 1) + x0];
            let mean = sum(&s1) / n;
            let var = sum(&s2) / n - mean * mean;
            if var.max(0.0).sqrt() as f32 >= MIN_TEXTURE {
                mask[y * w + x] = 255;
            }
        }
    }
    mask
}

/// Square min filter of radius `r`, separable.
fn erode(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    filter(src, w, h, r, u8::min, u8::MAX)
}

/// Square max filter of radius `r`, separable.
fn dilate(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    filter(src, w, h, r, u8::max, u8::MIN)
}

fn filter(src: &[u8], w: usize, h: usize, r: usize, op: fn(u8, u8) -> u8, init: u8) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = (x.saturating_sub(r)..(x + r + 1).min(w)).fold(init, |m, i| op(m, src[y * w + i]));
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (y.saturating_sub(r)..(y + r + 1).min(h)).fold(init, |m, i| op(m, tmp[i * w + x]));
        }
    }
    out
}

/// Matches two trimmed scans. `None` if they don't overlap convincingly.
/// Convenience wrapper around [`features`] + [`match_features`].
pub fn match_pair(a_id: &str, a: &GrayImage, b_id: &str, b: &GrayImage) -> Option<PairMatch> {
    match_features(a_id, &features(a).ok()?, b_id, &features(b).ok()?)
}

/// Tentative correspondence between keypoint `ia` of image a and `ib` of image b.
#[derive(Clone, Copy)]
struct Cand {
    ia: usize,
    ib: usize,
}

/// Matches two images' features. Handles any relative rotation and scale differences of
/// 0.5–2x. `None` if they don't overlap convincingly.
pub fn match_features(a_id: &str, fa: &Features, b_id: &str, fb: &Features) -> Option<PairMatch> {
    if a_id > b_id {
        return match_features(b_id, fb, a_id, fa);
    }
    let cands = mutual_matches(fa, fb);
    let model = ransac(fa, fb, &cands)?;
    let mut inl = inliers(fa, fb, &cands, &model);
    let model = fit(fa, fb, &cands, &inl)?;
    inl = inliers(fa, fb, &cands, &model);
    let model = fit(fa, fb, &cands, &inl)?;
    inl = distinct(fa, fb, &cands, inliers(fa, fb, &cands, &model));

    let (scale, rot) = (model.scale, model.rot_deg);
    if inl.len() < MIN_INLIERS || !(MIN_SCALE..=MAX_SCALE).contains(&scale) {
        return None;
    }
    let pts: Vec<(f64, f64)> = inl.iter().map(|&k| pa(fa, cands[k])).collect();
    let (minor, major) = spread(&pts);
    if minor < MIN_SPREAD_MINOR || major < MIN_SPREAD_MAJOR {
        return None;
    }

    // One correspondence per cell of a grid over the inliers in image a (the best-fitting
    // one), best cells first.
    let extent = |f: fn(&(f64, f64)) -> f64| {
        let v = pts.iter().map(f);
        v.clone().fold(f64::MIN, f64::max) - v.fold(f64::MAX, f64::min)
    };
    let cell_px = (extent(|p| p.0).max(extent(|p| p.1)) / GRID_CELLS).max(MIN_CELL_PX);
    let mut cells: HashMap<(i64, i64), (f64, usize)> = HashMap::new();
    for &k in &inl {
        let (x, y) = pa(fa, cands[k]);
        let err = model.error(fa, fb, cands[k]);
        let cell = ((x / cell_px) as i64, (y / cell_px) as i64);
        let e = cells.entry(cell).or_insert((err, k));
        if err < e.0 {
            *e = (err, k);
        }
    }
    let mut best: Vec<(f64, usize)> = cells.into_values().collect();
    best.sort_by(|p, q| p.0.total_cmp(&q.0));
    let points = best
        .iter()
        .take(MAX_POINTS)
        .map(|&(_, k)| {
            let ((xa, ya), (xb, yb)) = (pa(fa, cands[k]), pb(fb, cands[k]));
            [xa, ya, xb, yb]
        })
        .collect();

    Some(PairMatch {
        a: a_id.to_string(),
        b: b_id.to_string(),
        points,
        inliers: inl.len(),
        candidates: cands.len(),
        scale,
        rotation_deg: rot.rem_euclid(360.0),
    })
}

fn pa(f: &Features, c: Cand) -> (f64, f64) {
    let k = &f.keypoints[c.ia];
    (k.x as f64, k.y as f64)
}

fn pb(f: &Features, c: Cand) -> (f64, f64) {
    let k = &f.keypoints[c.ib];
    (k.x as f64, k.y as f64)
}

fn dot(a: &[u8; 128], b: &[u8; 128]) -> u32 {
    a.iter().zip(b).map(|(&x, &y)| x as u32 * y as u32).sum()
}

/// Mutual nearest neighbours that also pass the ratio test in both directions.
fn mutual_matches(fa: &Features, fb: &Features) -> Vec<Cand> {
    // Best and second-best dot product (higher = closer) per keypoint in each image.
    let mut best_a = vec![(0u32, 0u32, usize::MAX); fa.descriptors.len()];
    let mut best_b = vec![(0u32, 0u32, usize::MAX); fb.descriptors.len()];
    for (i, da) in fa.descriptors.iter().enumerate() {
        for (j, db) in fb.descriptors.iter().enumerate() {
            let d = dot(da, db);
            for (slot, other) in [(&mut best_a[i], j), (&mut best_b[j], i)] {
                if d > slot.0 {
                    *slot = (d, slot.0, other);
                } else if d > slot.1 {
                    slot.1 = d;
                }
            }
        }
    }
    // Descriptors have norm ~255, so squared distance = 2*255² - 2*dot.
    let n2 = 2.0 * 255.0f32 * 255.0;
    let passes = |(d1, d2, _): (u32, u32, usize)| (n2 - 2.0 * d1 as f32) < RATIO * RATIO * (n2 - 2.0 * d2 as f32);
    best_a
        .iter()
        .enumerate()
        .filter(|&(i, &ba)| {
            ba.2 != usize::MAX && best_b[ba.2].2 == i && passes(ba) && passes(best_b[ba.2])
        })
        .map(|(i, &(_, _, j))| Cand { ia: i, ib: j })
        .collect()
}

/// Similarity taking b's pixels to a's, as complex numbers: z_a = c * z_b + t.
#[derive(Clone, Copy, Debug)]
struct Model {
    c: (f64, f64),
    t: (f64, f64),
    scale: f64,
    rot_deg: f64,
}

impl Model {
    fn new(c: (f64, f64), t: (f64, f64)) -> Self {
        Self { c, t, scale: c.0.hypot(c.1), rot_deg: c.1.atan2(c.0).to_degrees() }
    }

    fn apply(&self, (x, y): (f64, f64)) -> (f64, f64) {
        (self.c.0 * x - self.c.1 * y + self.t.0, self.c.1 * x + self.c.0 * y + self.t.1)
    }

    fn error(&self, fa: &Features, fb: &Features, c: Cand) -> f64 {
        let (x, y) = self.apply(pb(fb, c));
        let (xa, ya) = pa(fa, c);
        (x - xa).hypot(y - ya)
    }

    /// Whether the keypoints' own orientation and size agree with this model.
    fn consistent(&self, fa: &Features, fb: &Features, c: Cand) -> bool {
        let (ka, kb) = (&fa.keypoints[c.ia], &fb.keypoints[c.ib]);
        // Keypoint angles and the model rotation are both clockwise on screen (y down).
        let dang = (ka.angle as f64 - kb.angle as f64 - self.rot_deg).rem_euclid(360.0);
        let dang = dang.min(360.0 - dang);
        let ds = (ka.size as f64 / kb.size as f64) / self.scale;
        dang <= ANGLE_TOL_DEG && ds < SCALE_TOL && ds > 1.0 / SCALE_TOL
    }
}

fn inliers(fa: &Features, fb: &Features, cands: &[Cand], m: &Model) -> Vec<usize> {
    (0..cands.len())
        .filter(|&k| m.error(fa, fb, cands[k]) <= INLIER_PX && m.consistent(fa, fb, cands[k]))
        .collect()
}

/// Inliers with distinct keypoint positions in both images (SIFT reports a point once per
/// dominant orientation).
fn distinct(fa: &Features, fb: &Features, cands: &[Cand], inl: Vec<usize>) -> Vec<usize> {
    let mut kept: Vec<usize> = Vec::new();
    for k in inl {
        let ((xa, ya), (xb, yb)) = (pa(fa, cands[k]), pb(fb, cands[k]));
        let dup = kept.iter().any(|&q| {
            let ((qa, ra), (qb, rb)) = (pa(fa, cands[q]), pb(fb, cands[q]));
            (xa - qa).hypot(ya - ra) < 2.0 || (xb - qb).hypot(yb - rb) < 2.0
        });
        if !dup {
            kept.push(k);
        }
    }
    kept
}

/// Least-squares similarity through the given correspondences.
fn fit(fa: &Features, fb: &Features, cands: &[Cand], idx: &[usize]) -> Option<Model> {
    if idx.len() < 2 {
        return None;
    }
    let n = idx.len() as f64;
    let (mut ma, mut mb) = ((0.0, 0.0), (0.0, 0.0));
    for &k in idx {
        let (a, b) = (pa(fa, cands[k]), pb(fb, cands[k]));
        ma = (ma.0 + a.0 / n, ma.1 + a.1 / n);
        mb = (mb.0 + b.0 / n, mb.1 + b.1 / n);
    }
    // c = Σ (za - ma) conj(zb - mb) / Σ |zb - mb|²
    let (mut re, mut im, mut den) = (0.0, 0.0, 0.0);
    for &k in idx {
        let (a, b) = (pa(fa, cands[k]), pb(fb, cands[k]));
        let (ax, ay, bx, by) = (a.0 - ma.0, a.1 - ma.1, b.0 - mb.0, b.1 - mb.1);
        re += ax * bx + ay * by;
        im += ay * bx - ax * by;
        den += bx * bx + by * by;
    }
    if den <= 0.0 {
        return None;
    }
    let c = (re / den, im / den);
    let t = (ma.0 - (c.0 * mb.0 - c.1 * mb.1), ma.1 - (c.1 * mb.0 + c.0 * mb.1));
    Some(Model::new(c, t))
}

/// Best similarity from random two-point samples, by number of consistent inliers.
fn ransac(fa: &Features, fb: &Features, cands: &[Cand]) -> Option<Model> {
    if cands.len() < MIN_INLIERS {
        return None;
    }
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % n as u64) as usize
    };
    let mut best: Option<(usize, Model)> = None;
    let mut iters = RANSAC_ITERS;
    let mut it = 0;
    while it < iters {
        it += 1;
        let (i, j) = (next(cands.len()), next(cands.len()));
        let (a1, a2, b1, b2) = (pa(fa, cands[i]), pa(fa, cands[j]), pb(fb, cands[i]), pb(fb, cands[j]));
        let (vax, vay, vbx, vby) = (a2.0 - a1.0, a2.1 - a1.1, b2.0 - b1.0, b2.1 - b1.1);
        let lb = vbx * vbx + vby * vby;
        if lb < 20.0 * 20.0 {
            continue;
        }
        let c = ((vax * vbx + vay * vby) / lb, (vay * vbx - vax * vby) / lb);
        let m = Model::new(c, (a1.0 - (c.0 * b1.0 - c.1 * b1.1), a1.1 - (c.1 * b1.0 + c.0 * b1.1)));
        if !(MIN_SCALE..=MAX_SCALE).contains(&m.scale) || !m.consistent(fa, fb, cands[i]) || !m.consistent(fa, fb, cands[j]) {
            continue;
        }
        let n = inliers(fa, fb, cands, &m).len();
        if best.as_ref().is_none_or(|b| n > b.0) {
            best = Some((n, m));
            // Enough samples to draw an all-inlier pair with 99.9% probability.
            let w = n as f64 / cands.len() as f64;
            iters = iters.min(((0.001f64).ln() / (1.0 - w * w).max(1e-9).ln()).ceil() as usize + 50);
        }
    }
    best.filter(|b| b.0 >= MIN_INLIERS / 2).map(|b| b.1)
}

/// Standard deviations along the minor and major principal axes.
fn spread(pts: &[(f64, f64)]) -> (f64, f64) {
    let n = pts.len() as f64;
    let (mx, my) = pts.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for &(x, y) in pts {
        sxx += (x - mx) * (x - mx) / n;
        syy += (y - my) * (y - my) / n;
        sxy += (x - mx) * (y - my) / n;
    }
    let tr = sxx + syy;
    let disc = ((sxx - syy).powi(2) / 4.0 + sxy * sxy).sqrt();
    ((tr / 2.0 - disc).max(0.0).sqrt(), (tr / 2.0 + disc).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic multi-octave value noise with some blobs: enough texture for SIFT.
    fn terrain(seed: u64, w: u32, h: u32) -> GrayImage {
        let hash = |x: i64, y: i64, o: u64| {
            let mut v = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                ^ seed.wrapping_add(o).wrapping_mul(0x1656_67B1_9E37_79F9);
            v ^= v >> 29;
            v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            v ^= v >> 32;
            (v % 1000) as f64 / 1000.0
        };
        let noise = |x: f64, y: f64, cell: f64, o: u64| {
            let (fx, fy) = (x / cell, y / cell);
            let (ix, iy) = (fx.floor() as i64, fy.floor() as i64);
            let (tx, ty) = (fx - ix as f64, fy - iy as f64);
            let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
            let l = |a: f64, b: f64, t: f64| a + (b - a) * t;
            l(l(hash(ix, iy, o), hash(ix + 1, iy, o), sx), l(hash(ix, iy + 1, o), hash(ix + 1, iy + 1, o), sx), sy)
        };
        GrayImage::from_fn(w, h, |x, y| {
            let (x, y) = (x as f64, y as f64);
            let v = 0.45 * noise(x, y, 40.0, 1) + 0.3 * noise(x, y, 14.0, 2) + 0.25 * noise(x, y, 5.0, 3);
            image::Luma([(v * 255.0).clamp(0.0, 255.0) as u8])
        })
    }

    /// Samples `src` (bilinear) through a similarity taking output pixels to source pixels.
    fn warp(src: &GrayImage, w: u32, h: u32, m: &Model) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let (sx, sy) = m.apply((x as f64 + 0.5, y as f64 + 0.5));
            let (sx, sy) = (sx - 0.5, sy - 0.5);
            let (x0, y0) = (sx.floor(), sy.floor());
            let (tx, ty) = (sx - x0, sy - y0);
            let px = |dx: f64, dy: f64| {
                let (xi, yi) = ((x0 + dx) as i64, (y0 + dy) as i64);
                if xi < 0 || yi < 0 || xi >= src.width() as i64 || yi >= src.height() as i64 {
                    0.0
                } else {
                    src.get_pixel(xi as u32, yi as u32)[0] as f64
                }
            };
            let v = (px(0.0, 0.0) * (1.0 - tx) + px(1.0, 0.0) * tx) * (1.0 - ty)
                + (px(0.0, 1.0) * (1.0 - tx) + px(1.0, 1.0) * tx) * ty;
            image::Luma([v.round() as u8])
        })
    }

    fn similarity(scale: f64, rot_deg: f64, tx: f64, ty: f64) -> Model {
        let r = rot_deg.to_radians();
        Model::new((scale * r.cos(), scale * r.sin()), (tx, ty))
    }

    /// Similarity that takes the centre of a 600x400 image to (cx, cy).
    fn centred(scale: f64, rot_deg: f64, cx: f64, cy: f64) -> Model {
        let m = similarity(scale, rot_deg, 0.0, 0.0);
        let (x, y) = m.apply((300.0, 200.0));
        Model::new(m.c, (cx - x, cy - y))
    }

    #[test]
    fn recovers_rotation_scale_and_translation() {
        let world = terrain(1, 1400, 1400);
        // a: a straight crop of the world.
        let a = warp(&world, 600, 400, &similarity(1.0, 0.0, 300.0, 400.0));
        for (scale, rot) in [(1.0, 0.0), (1.25, 37.0), (0.7, 180.0), (1.5, 260.0)] {
            // b's pixels -> world pixels; then world -> a is a translation by (-300, -400).
            let b_to_world = centred(scale, rot, 720.0, 640.0);
            let b = warp(&world, 600, 400, &b_to_world);
            let m = match_pair("a", &a, "b", &b).unwrap_or_else(|| panic!("no match for {scale} {rot}"));
            assert!(m.inliers >= 30, "{scale} {rot}: {} inliers", m.inliers);
            assert!((m.scale - scale).abs() < 0.01 * scale, "{scale} {rot}: scale {}", m.scale);
            let dr = (m.rotation_deg - rot).rem_euclid(360.0);
            assert!(dr.min(360.0 - dr) < 0.5, "{scale} {rot}: rotation {}", m.rotation_deg);
            for p in &m.points {
                let (wx, wy) = b_to_world.apply((p[2], p[3]));
                assert!((wx - 300.0 - p[0]).hypot(wy - 400.0 - p[1]) < 3.0, "{p:?}");
            }
            assert!(m.points.len() >= 15 && m.points.len() <= MAX_POINTS);
        }
    }

    #[test]
    fn ids_are_ordered() {
        let world = terrain(2, 900, 900);
        let a = warp(&world, 600, 400, &similarity(1.0, 0.0, 100.0, 100.0));
        let to_world = centred(1.0, 90.0, 500.0, 350.0);
        let b = warp(&world, 600, 400, &to_world);
        let m = match_pair("z", &a, "y", &b).expect("match");
        assert_eq!((m.a.as_str(), m.b.as_str()), ("y", "z"));
        // points are (x_y, y_y, x_z, y_z): z = a is a translated crop, y = b rotated by 90°.
        for p in &m.points {
            let (wx, wy) = to_world.apply((p[0], p[1]));
            assert!((wx - 100.0 - p[2]).hypot(wy - 100.0 - p[3]) < 3.0, "{p:?}");
        }
    }

    #[test]
    fn unrelated_images_do_not_match() {
        let a = terrain(3, 600, 400);
        let b = terrain(4, 600, 400);
        assert!(match_pair("a", &a, "b", &b).is_none());
        // Same world, but the crops don't overlap.
        let world = terrain(5, 1600, 600);
        let a = warp(&world, 600, 400, &similarity(1.0, 0.0, 50.0, 100.0));
        let b = warp(&world, 600, 400, &centred(1.0, 30.0, 1100.0, 300.0));
        assert!(match_pair("a", &a, "b", &b).is_none());
    }
}
