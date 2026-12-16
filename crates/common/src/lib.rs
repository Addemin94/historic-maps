//! Types and geometry shared between the server and the WASM frontend.

pub mod search;
pub mod sweref;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Version of the scan trimming (server side). Bump when trimming changes so cached metas,
/// trimmed images, mosaic tiles and browser-cached images are all refreshed.
pub const TRIM_VERSION: u32 = 3;

/// Ground side length used when camera data is missing.
pub const DEFAULT_SIDE_M: f64 = 2000.0;
/// Film side assumed when the camera type string doesn't give a plausible size.
const DEFAULT_FILM_CM: f64 = 18.0;

/// One aerial photo, as served by our backend.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Photo {
    /// Lantmäteriet object UUID.
    pub id: String,
    /// e.g. `O_29_L_145`; also the key for the preview image.
    pub bild_id: String,
    /// Flight strip, e.g. `O_29_L`.
    pub strip: String,
    pub number: Option<u32>,
    pub year: u16,
    /// Exposure point, SWEREF 99 TM.
    pub e: f64,
    pub n: f64,
    /// Estimated ground length of the image's short side, metres.
    pub side_m: f64,
    /// Width / height of the trimmed scan; `None` until the server has looked at the image.
    pub aspect: Option<f64>,
    /// Estimated flight direction, degrees clockwise from grid north.
    pub heading_deg: f64,
    /// Direction of the image's top edge, degrees clockwise from grid north.
    pub rotation_deg: f64,
    /// How `e`, `n`, `side_m` and `rotation_deg` were arrived at.
    #[serde(default)]
    pub fit: Fit,
    pub camera: Option<CameraInfo>,
}

/// Placement quality, best last.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Fit {
    /// Part of a stitched area but left out by the stitcher because its placement
    /// wasn't certain. Not drawn anywhere.
    Excluded,
    /// Registration hasn't run yet; exposure point and camera estimate only.
    #[default]
    Pending,
    /// Registration ran but found nothing usable in this strip.
    Estimated,
    /// Position interpolated from matched neighbours in the same strip.
    Interpolated,
    /// Matched against reference imagery.
    Matched,
    /// Placed by the offline stitcher (photo-to-photo matches, solved globally).
    Stitched,
}

/// Camera data for a strip (Lantmäteriet only returns it per image, we fetch one per strip).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct CameraInfo {
    pub altitude_m: Option<f64>,
    pub focal_mm: Option<f64>,
    pub camera: Option<String>,
    pub camera_type: Option<String>,
    pub film: Option<String>,
}

impl CameraInfo {
    /// Film side in cm parsed from e.g. "analog 13x13". Sizes under 10 cm are
    /// treated as garbage (1930 data says "analog 3x3").
    pub fn film_cm(&self) -> Option<f64> {
        let t = self.camera_type.as_deref()?;
        let size = t.split_whitespace().last()?.split('x').next()?.parse::<f64>().ok()?;
        (size >= 10.0).then_some(size)
    }

    /// Ground side = film side * altitude / focal length.
    pub fn ground_side_m(&self) -> f64 {
        match (self.altitude_m, self.focal_mm) {
            (Some(h), Some(f)) if h > 0.0 && f > 0.0 => {
                self.film_cm().unwrap_or(DEFAULT_FILM_CM) / 100.0 * h / (f / 1000.0)
            }
            _ => DEFAULT_SIDE_M,
        }
    }
}

/// Splits `O_29_L_145` into (`O_29_L`, Some(145)).
pub fn split_bild_id(bild_id: &str) -> (String, Option<u32>) {
    match bild_id.rsplit_once('_') {
        Some((strip, num)) => (strip.to_string(), num.parse().ok()),
        None => (bild_id.to_string(), None),
    }
}

/// Estimates each photo's heading from its neighbours along the same strip.
/// Photos with no usable neighbour keep their current heading.
pub fn assign_headings(photos: &mut [Photo]) {
    let mut strips: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, p) in photos.iter().enumerate() {
        if p.number.is_some() {
            strips.entry(p.strip.as_str()).or_default().push(i);
        }
    }
    let mut headings = Vec::new();
    for idx in strips.values() {
        let mut idx = idx.clone();
        idx.sort_by_key(|&i| photos[i].number);
        for (k, &i) in idx.iter().enumerate() {
            let p = &photos[i];
            // A neighbour is only trusted if it's a nearby frame (skips jumps between strip legs).
            let near = |j: usize| {
                let q = &photos[j];
                let gap = q.number.unwrap().abs_diff(p.number.unwrap());
                let d = (q.e - p.e).hypot(q.n - p.n);
                (gap <= 3 && d > 1.0 && d < 2.0 * p.side_m).then_some(q)
            };
            let prev = k.checked_sub(1).and_then(|k| near(idx[k]));
            let next = idx.get(k + 1).and_then(|&j| near(j));
            let (from, to) = match (prev, next) {
                (Some(a), Some(b)) => ((a.e, a.n), (b.e, b.n)),
                (Some(a), None) => ((a.e, a.n), (p.e, p.n)),
                (None, Some(b)) => ((p.e, p.n), (b.e, b.n)),
                (None, None) => continue,
            };
            let h = (to.0 - from.0).atan2(to.1 - from.1).to_degrees();
            headings.push((i, h.rem_euclid(360.0)));
        }
    }
    for (i, h) in headings {
        photos[i].heading_deg = h;
    }
}

/// Where a photo lies on the ground, in SWEREF 99 TM.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub e: f64,
    pub n: f64,
    /// Unit vectors (east, north) of the image's x axis and its up direction.
    pub right: (f64, f64),
    pub up: (f64, f64),
    /// Half width / half height in metres.
    pub half_w: f64,
    pub half_h: f64,
}

impl Placement {
    /// `rotation_deg` is clockwise from grid north for the image's top edge.
    pub fn new(p: &Photo, scale: f64, extra_rotation_deg: f64) -> Self {
        let rotation_deg = p.rotation_deg + extra_rotation_deg;
        let short = p.side_m * scale / 2.0;
        let a = p.aspect.unwrap_or(1.0);
        let (half_w, half_h) = if a >= 1.0 { (short * a, short) } else { (short, short / a) };
        let t = rotation_deg.to_radians();
        Self { e: p.e, n: p.n, right: (t.cos(), -t.sin()), up: (t.sin(), t.cos()), half_w, half_h }
    }

    /// Image coordinates of a ground point: u is -1 (left) to 1 (right), v is -1 (bottom) to 1 (top).
    pub fn to_image(&self, e: f64, n: f64) -> (f64, f64) {
        let (dx, dy) = (e - self.e, n - self.n);
        ((dx * self.right.0 + dy * self.right.1) / self.half_w, (dx * self.up.0 + dy * self.up.1) / self.half_h)
    }

    pub fn to_ground(&self, u: f64, v: f64) -> (f64, f64) {
        let (x, y) = (u * self.half_w, v * self.half_h);
        (self.e + x * self.right.0 + y * self.up.0, self.n + x * self.right.1 + y * self.up.1)
    }

    /// Radius of the circle around the centre that contains the whole image.
    pub fn radius(&self) -> f64 {
        self.half_w.hypot(self.half_h)
    }

    /// Corners [top-left, top-right, bottom-right, bottom-left] as lon/lat, the order
    /// MapLibre image sources expect.
    pub fn corners_lonlat(&self) -> [[f64; 2]; 4] {
        [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)].map(|(u, v)| {
            let (e, n) = self.to_ground(u, v);
            let (lon, lat) = sweref::to_lonlat(e, n);
            [lon, lat]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo(strip: &str, num: u32, e: f64, n: f64) -> Photo {
        Photo {
            id: format!("{strip}_{num}"),
            bild_id: format!("{strip}_{num}"),
            strip: strip.into(),
            number: Some(num),
            year: 1929,
            e,
            n,
            side_m: 2000.0,
            aspect: None,
            heading_deg: 0.0,
            rotation_deg: 0.0,
            fit: Fit::Pending,
            camera: None,
        }
    }

    #[test]
    fn parses_bild_id() {
        assert_eq!(split_bild_id("mO_30_ö1_906"), ("mO_30_ö1".into(), Some(906)));
        assert_eq!(split_bild_id("odd"), ("odd".into(), None));
    }

    #[test]
    fn ground_side() {
        let c = CameraInfo {
            altitude_m: Some(2500.0),
            focal_mm: Some(165.0),
            camera_type: Some("analog 13x13".into()),
            ..Default::default()
        };
        assert!((c.ground_side_m() - 1969.7).abs() < 1.0);
        let bad = CameraInfo { camera_type: Some("analog 3x3".into()), ..c };
        assert_eq!(bad.film_cm(), None);
    }

    #[test]
    fn headings_follow_strip() {
        // Strip flying east, frames 500 m apart; a far-away frame 10 must not affect frame 3.
        let mut ps = vec![
            photo("A", 1, 0.0, 0.0),
            photo("A", 2, 500.0, 0.0),
            photo("A", 3, 1000.0, 0.0),
            photo("A", 10, 1000.0, 50_000.0),
            photo("B", 7, 0.0, 0.0),
            photo("B", 8, 0.0, -500.0),
        ];
        assign_headings(&mut ps);
        for p in &ps[..3] {
            assert!((p.heading_deg - 90.0).abs() < 1e-9, "{p:?}");
        }
        assert_eq!(ps[3].heading_deg, 0.0);
        assert!((ps[4].heading_deg - 180.0).abs() < 1e-9);
    }

    #[test]
    fn footprint_corners() {
        let p = Photo { e: 305_210.0, n: 6_439_754.0, ..photo("A", 1, 0.0, 0.0) };
        let c = Placement::new(&p, 1.0, 0.0).corners_lonlat();
        let g: Vec<_> = c.iter().map(|c| sweref::to_grid(c[0], c[1])).collect();
        assert!((g[0].0 - (p.e - 1000.0)).abs() < 1e-3 && (g[0].1 - (p.n + 1000.0)).abs() < 1e-3);
        assert!((g[2].0 - (p.e + 1000.0)).abs() < 1e-3 && (g[2].1 - (p.n - 1000.0)).abs() < 1e-3);
        // Rotated 90° clockwise: the top-left corner moves to the north-east.
        let r = Placement::new(&p, 1.0, 90.0).corners_lonlat();
        let tl = sweref::to_grid(r[0][0], r[0][1]);
        assert!((tl.0 - (p.e + 1000.0)).abs() < 1e-3 && (tl.1 - (p.n + 1000.0)).abs() < 1e-3);
    }

    #[test]
    fn landscape_photo_round_trips() {
        let p = Photo { aspect: Some(1.5), ..photo("A", 1, 1000.0, 2000.0) };
        let pl = Placement::new(&p, 1.0, 37.0);
        assert_eq!((pl.half_w, pl.half_h), (1500.0, 1000.0));
        let (e, n) = pl.to_ground(0.3, -0.8);
        let (u, v) = pl.to_image(e, n);
        assert!((u - 0.3).abs() < 1e-9 && (v + 0.8).abs() < 1e-9);
    }
}
