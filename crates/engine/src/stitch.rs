//! Data shared by the offline stitching pipeline (`crates/stitch*`).
//!
//! On disk, an area lives in `cache/stitch/<area>/`:
//! - `photos.json`   `Vec<StitchPhoto>`: raw metadata + trimmed image path and size
//! - `anchors.json`  `Vec<Anchor>`: photos already matched against satellite imagery
//! - `images/<bild_id>.png`  trimmed scans (grayscale, lossless)
//! - `pairs/<a>__<b>.json`   `Option<PairMatch>` (a and b are bild ids, a < b)
//! - `solution.json` `Solution`
//! - `tiles/<z>/<x>/<y>.png` rendered XYZ tiles (Web Mercator)

use common::{Photo, Placement};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Maps trimmed-image pixel coordinates (x right, y down, origin top-left corner of the
/// top-left pixel) to SWEREF 99 TM metres:
///
/// ```text
/// e = tx + a*x + b*y
/// n = ty + b*x - a*y
/// ```
///
/// That is a rotation + uniform scale + translation (with the y-axis flip that turns
/// "image down" into "south"). It is linear in (a, b, tx, ty), so a global solve over
/// many photos is a linear least-squares problem.
/// `scale()` is metres per pixel; `rotation_deg()` is the direction of the image's top
/// edge, clockwise from grid north (same convention as `Photo::rotation_deg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Similarity {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity {
    pub fn new(scale: f64, rotation_deg: f64, tx: f64, ty: f64) -> Self {
        let t = rotation_deg.to_radians();
        Self { a: scale * t.cos(), b: -scale * t.sin(), tx, ty }
    }

    pub fn scale(&self) -> f64 {
        self.a.hypot(self.b)
    }

    pub fn rotation_deg(&self) -> f64 {
        (-self.b).atan2(self.a).to_degrees().rem_euclid(360.0)
    }

    /// Pixel -> ground.
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (self.tx + self.a * x + self.b * y, self.ty + self.b * x - self.a * y)
    }

    /// Ground -> pixel.
    pub fn invert(&self, e: f64, n: f64) -> (f64, f64) {
        let (de, dn) = (e - self.tx, n - self.ty);
        let d = self.a * self.a + self.b * self.b;
        ((self.a * de + self.b * dn) / d, (self.b * de - self.a * dn) / d)
    }

    /// The transform that puts an image of `w` x `h` pixels where `placement` says.
    pub fn from_placement(p: &Placement, w: u32, h: u32) -> Self {
        let scale = 2.0 * p.half_w / w as f64;
        let rot = p.up.0.atan2(p.up.1).to_degrees();
        let mut s = Self::new(scale, rot, 0.0, 0.0);
        let (ce, cn) = s.apply(w as f64 / 2.0, h as f64 / 2.0);
        s.tx = p.e - ce;
        s.ty = p.n - cn;
        s
    }
}

/// A photo in a stitching area.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StitchPhoto {
    /// Raw metadata: `e`/`n` are Lantmäteriet's exposure point (a rough guess only),
    /// `side_m`/`rotation_deg` the camera-based estimate.
    pub photo: Photo,
    /// Trimmed scan, relative to the area directory.
    pub image: String,
    pub width: u32,
    pub height: u32,
}

/// Point correspondences between two overlapping photos, in trimmed-pixel coordinates.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairMatch {
    /// Bild ids, `a < b`.
    pub a: String,
    pub b: String,
    /// RANSAC inliers: (xa, ya, xb, yb). Up to a few dozen, spread over the overlap.
    pub points: Vec<[f64; 4]>,
    /// Number of RANSAC inliers (may exceed `points.len()`).
    pub inliers: usize,
    /// Number of tentative descriptor matches before RANSAC.
    pub candidates: usize,
    /// Best-fit similarity taking b's pixels to a's pixels: (scale, rotation_deg, tx, ty)
    /// with x_a = s*(cos r * x_b - sin r * y_b) + tx, y_a = s*(sin r * x_b + cos r * y_b) + ty
    /// (rotation in image coordinates, y down, so positive r is clockwise on screen).
    pub scale: f64,
    pub rotation_deg: f64,
}

/// A photo whose ground placement is known independently (matched against satellite imagery).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Anchor {
    pub bild_id: String,
    pub transform: Similarity,
    /// Correlation score of the satellite match (higher is more trustworthy).
    pub ncc: f64,
}

/// Result of the global solve.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Solution {
    /// Bild id -> pixel-to-ground transform. Photos not connected to the anchored
    /// network are absent.
    pub transforms: HashMap<String, Similarity>,
    /// Bild id of the photo the map was grown from.
    pub root: String,
    /// Pair matches rejected as outliers during the solve, as (a, b).
    pub rejected_pairs: Vec<(String, String)>,
    /// RMS residual of accepted pair correspondences, metres.
    pub rms_m: f64,
    /// Photos left out of `transforms`, as (bild id, reason).
    #[serde(default)]
    pub excluded: Vec<(String, String)>,
    /// Placed photos grouped by the accepted matches joining them (bild ids), largest first.
    #[serde(default)]
    pub components: Vec<Vec<String>>,
    /// Height model the transforms were solved with (`relief`): they are then sea-level
    /// transforms, which `render` corrects for the terrain with the same model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relief: Option<std::path::PathBuf>,
    /// With `relief`: photos whose transforms are flat ones all the same, used without the
    /// relief correction (placements only a flat solve could make, see `stitch solve`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flat: Vec<String>,
}

/// Puts `p` where `s` says (centre, short side, rotation and aspect of a `w` x `h` image).
pub fn place_photo(p: &mut Photo, s: &Similarity, w: u32, h: u32) {
    (p.e, p.n) = s.apply(w as f64 / 2.0, h as f64 / 2.0);
    p.side_m = s.scale() * w.min(h) as f64;
    p.rotation_deg = s.rotation_deg();
    p.aspect = Some(w as f64 / h as f64);
    p.fit = common::Fit::Stitched;
}

/// Photos the user marked as unusable (bild ids), shared by all areas; relative to the cache dir.
pub const SKIP_FILE: &str = "stitch/skip.json";

pub fn load_skip(cache_dir: &Path) -> BTreeSet<String> {
    std::fs::read(cache_dir.join(SKIP_FILE)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Reason recorded in `Solution::excluded` for skipped photos.
pub const SKIPPED_REASON: &str = "manual: skipped by user";

/// Automatic plate assessment (`stitch qa`): `BTreeMap<bild id, Quality>`, shared by all
/// areas; relative to the cache dir.
pub const QUALITY_FILE: &str = "stitch/quality.json";

pub fn load_quality(cache_dir: &Path) -> BTreeMap<String, Quality> {
    std::fs::read(cache_dir.join(QUALITY_FILE)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Photos (bild ids) the user wants kept even though `stitch qa` flagged them as bad, shared
/// by all areas; relative to the cache dir.
pub const KEEP_FILE: &str = "stitch/keep.json";

pub fn load_keep(cache_dir: &Path) -> BTreeSet<String> {
    std::fs::read(cache_dir.join(KEEP_FILE)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Defect masks written by `stitch qa`, shared by all areas; relative to the cache dir.
/// `<bild_id>.png`: grayscale, same size as the trimmed scan, 255 = usable, 0 = defect. Only
/// plates with masked pixels have one.
pub const MASKS_DIR: &str = "stitch/masks";

pub fn mask_path(cache_dir: &Path, bild_id: &str) -> std::path::PathBuf {
    cache_dir.join(MASKS_DIR).join(format!("{bild_id}.png"))
}

/// The defect mask of a plate, if it has one.
pub fn load_mask(cache_dir: &Path, bild_id: &str) -> Option<image::GrayImage> {
    image::open(mask_path(cache_dir, bild_id)).ok().map(|m| m.to_luma8())
}

/// Prefix of the reason recorded in `Solution::excluded` for photos `stitch qa` flagged
/// (followed by the joined `Quality::reasons`).
pub const AUTO_REASON_PREFIX: &str = "auto: ";

/// Automatic quality assessment of one plate (see `crates/stitch-qa`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Quality {
    /// The plate is unusable as a whole (blurred, duplicate scan, or too little left after
    /// masking) and is left out of the solve (unless kept by the user).
    pub bad: bool,
    /// Human-readable defects found, masked ones included; empty for a clean plate.
    #[serde(default)]
    pub reasons: Vec<String>,
    #[serde(default)]
    pub metrics: QualityMetrics,
    /// Fraction of the plate's pixels masked out as defective (see `MASKS_DIR`).
    #[serde(default)]
    pub masked_fraction: f64,
}

/// The numbers behind `Quality`. Fractions are of the plate area (inside a thin border).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QualityMetrics {
    /// Large near-white, featureless regions (blown-out blobs, light leaks).
    pub blown_frac: f64,
    /// Largest such region not touching the plate edge (a white blob inside the plate).
    pub blown_spot: f64,
    /// Large regions clipped to pure black (missing image data, untrimmed scan border).
    pub black_frac: f64,
    /// Largest connected region that is bright with a compressed tonal range (veiled/fogged).
    pub washed_frac: f64,
    /// Sharp, straight brightness step running across the whole plate, grey levels (minimum
    /// over six strips across it).
    pub veil_step: f64,
    /// Area on the brighter side of that step.
    pub veil_frac: f64,
    /// Median ratio of 1-px to 4-px gradients at the strongest edges (about 2.5-4.4 when in
    /// focus, lower when blurred; 0 if there are too few edges to tell).
    pub edge_sharpness: f64,
    /// Brightness range (2nd to 98th percentile of 16 px block means), grey levels.
    pub contrast: f64,
}

/// Convenience lookup by bild id.
pub fn by_bild_id(photos: &[StitchPhoto]) -> HashMap<&str, &StitchPhoto> {
    photos.iter().map(|p| (p.photo.bild_id.as_str(), p)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_round_trip_and_angles() {
        let s = Similarity::new(2.0, 30.0, 1000.0, 5000.0);
        assert!((s.scale() - 2.0).abs() < 1e-12 && (s.rotation_deg() - 30.0).abs() < 1e-9);
        let (e, n) = s.apply(10.0, 20.0);
        let (x, y) = s.invert(e, n);
        assert!((x - 10.0).abs() < 1e-9 && (y - 20.0).abs() < 1e-9);
        // North-up image: moving down in the image goes south.
        let north_up = Similarity::new(1.0, 0.0, 0.0, 0.0);
        assert_eq!(north_up.apply(0.0, 1.0), (0.0, -1.0));
    }

    #[test]
    fn from_placement_matches_corners() {
        let p = Photo {
            id: "x".into(),
            bild_id: "x".into(),
            strip: "s".into(),
            number: None,
            year: 1929,
            e: 300_000.0,
            n: 6_440_000.0,
            side_m: 1000.0,
            aspect: Some(1.5),
            heading_deg: 0.0,
            rotation_deg: 40.0,
            fit: common::Fit::Matched,
            camera: None,
        };
        let pl = Placement::new(&p, 1.0, 0.0);
        let s = Similarity::from_placement(&pl, 600, 400);
        let (e, n) = s.apply(0.0, 0.0);
        let (ce, cn) = pl.to_ground(-1.0, 1.0);
        assert!((e - ce).abs() < 1e-6 && (n - cn).abs() < 1e-6);
        let (e, n) = s.apply(600.0, 400.0);
        let (ce, cn) = pl.to_ground(1.0, -1.0);
        assert!((e - ce).abs() < 1e-6 && (n - cn).abs() < 1e-6);
    }
}
