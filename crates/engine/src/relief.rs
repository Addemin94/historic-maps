//! Terrain relief: a height model on the SWEREF 99 TM grid, and the displacement it causes
//! in a vertical aerial photo.
//!
//! A point at height z above sea level images further out from the photo's nadir than the
//! same point at sea level would: in a vertical photo taken from altitude H, by the factor
//! H / (H - z). A hill 100 m high at the edge of a 1929-35 plate (about 1 km from the nadir,
//! H 2500-3000 m) is displaced by 35-40 m, and two overlapping plates see it displaced in
//! different directions; flat (similarity) transforms can't follow that.
//!
//! With relief, photo transforms are sea-level transforms: they map sea-level image
//! coordinates q = c + (p - c) (H - z) / H (p the pixel, c the image centre, taken as the
//! nadir: the plates are near vertical, and a 2 degree tilt moves the nadir about 100 m,
//! which changes the correction by a few per cent) to the ground. `stitch solve --relief`
//! converts pair matches and anchors to sea-level coordinates and solves for these
//! transforms; `render` inverts the mapping for every ground point.
//!
//! Measured on vg-1935 with Lantmäteriet's Markhöjdmodell (bare ground, 25 m): pair
//! residuals under the flat solution follow the predicted relief displacement with a
//! coefficient of 0.86 (Copernicus GLO-30, a surface model with the trees, 0.73), and
//! removing it takes the residual RMS from 6.3 to 4.9 m.
//!
//! The height model file (`DEM1`): magic, then little-endian f64 min easting, max
//! northing, cell size (m), u32 width, height, then width x height f32 heights in rows
//! from north to south, cell centres at (e0 + (i + 0.5) cell, n0 - (j + 0.5) cell).

use crate::stitch::{Similarity, StitchPhoto};
use anyhow::{Context, Result, bail};
use std::path::Path;

/// Flying height used for photos without one in their camera data (m above sea).
pub const DEFAULT_ALTITUDE_M: f64 = 2750.0;
/// Sea-level image coordinates for a sea-level transform are found by fixed-point
/// iteration (the height depends on where the point lands); converges to millimetres.
const ITERATIONS: usize = 4;
/// Grid (per side) over which a flat transform is matched by a sea-level one.
const FIT_GRID: usize = 7;

pub struct Dem {
    e0: f64,
    n0: f64,
    cell: f64,
    w: usize,
    h: usize,
    z: Vec<f32>,
}

impl Dem {
    pub fn load(path: &Path) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        if b.len() < 36 || &b[..4] != b"DEM1" {
            bail!("{}: not a DEM1 height model", path.display());
        }
        let f = |i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        let (e0, n0, cell, w, h) = (f(4), f(12), f(20), u(28), u(32));
        let body = &b[36..];
        if w < 2 || h < 2 || body.len() != w * h * 4 {
            bail!("{}: expected {}x{} heights", path.display(), w, h);
        }
        let z = body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(Self { e0, n0, cell, w, h, z })
    }

    /// Height (m above sea) at a SWEREF point, bilinear; 0 (sea level) outside the model.
    pub fn height(&self, e: f64, n: f64) -> f64 {
        let x = (e - self.e0) / self.cell - 0.5;
        let y = (self.n0 - n) / self.cell - 0.5;
        if x < 0.0 || y < 0.0 || x >= (self.w - 1) as f64 || y >= (self.h - 1) as f64 {
            return 0.0;
        }
        let (x0, y0) = (x as usize, y as usize);
        let (tx, ty) = (x - x0 as f64, y - y0 as f64);
        let at = |i: usize, j: usize| self.z[j * self.w + i] as f64;
        let top = at(x0, y0) * (1.0 - tx) + at(x0 + 1, y0) * tx;
        let bottom = at(x0, y0 + 1) * (1.0 - tx) + at(x0 + 1, y0 + 1) * tx;
        top * (1.0 - ty) + bottom * ty
    }
}

/// Flying height of a photo (m above sea), from its camera data.
pub fn altitude(p: &StitchPhoto) -> f64 {
    p.photo.camera.as_ref().and_then(|c| c.altitude_m).filter(|&a| a > 500.0).unwrap_or(DEFAULT_ALTITUDE_M)
}

/// One photo's geometry for the relief correction.
#[derive(Clone, Copy)]
pub struct Camera {
    /// Image centre (nadir), pixels.
    pub cx: f64,
    pub cy: f64,
    /// Flying height, m above sea.
    pub altitude: f64,
}

impl Camera {
    pub fn of(p: &StitchPhoto) -> Self {
        Self { cx: p.width as f64 / 2.0, cy: p.height as f64 / 2.0, altitude: altitude(p) }
    }

    /// Factor from sea-level to real image distance from the nadir for ground height z
    /// (capped so heights near the flying height can't blow up).
    pub fn factor(&self, z: f64) -> f64 {
        self.altitude / (self.altitude - z.min(self.altitude * 0.5))
    }

    /// Pixel -> sea-level image coordinates, with ground positions from `sim`: a flat
    /// transform of the photo as it is (`sea_level` false) or a sea-level one.
    pub fn to_sea_level(&self, sim: &Similarity, sea_level: bool, dem: &Dem, x: f64, y: f64) -> (f64, f64) {
        let toward = |k: f64| (self.cx + (x - self.cx) / k, self.cy + (y - self.cy) / k);
        if !sea_level {
            let (e, n) = sim.apply(x, y);
            return toward(self.factor(dem.height(e, n)));
        }
        let mut q = (x, y);
        for _ in 0..ITERATIONS {
            let (e, n) = sim.apply(q.0, q.1);
            q = toward(self.factor(dem.height(e, n)));
        }
        q
    }

    /// The sea-level transform that best matches a flat one over the `w` x `h` image (least
    /// squares over a grid): for anchors, which are flat fits against reference imagery,
    /// and for photos only a flat solve could place.
    pub fn sea_level_transform(&self, flat: &Similarity, w: u32, h: u32, dem: &Dem) -> Similarity {
        let pts: Vec<Correspondence> = (0..FIT_GRID * FIT_GRID)
            .map(|k| {
                let t = |i: usize, size: u32| (0.1 + 0.8 * i as f64 / (FIT_GRID - 1) as f64) * size as f64;
                let (x, y) = (t(k % FIT_GRID, w), t(k / FIT_GRID, h));
                (self.to_sea_level(flat, false, dem, x, y), flat.apply(x, y))
            })
            .collect();
        fit_similarity(&pts)
    }

    /// The flat transform that best describes where this photo's pixels really are on the
    /// terrain (least squares over a grid; ground positions through the sea-level transform
    /// `sea` and the height model), with the RMS and largest distance (m) between it and
    /// the true positions over the grid: for consumers that can only use one similarity
    /// per photo, like the viewer's click-to-photo lookup.
    pub fn local_transform(&self, sea: &Similarity, w: u32, h: u32, dem: &Dem) -> (Similarity, f64, f64) {
        const GRID: usize = 9;
        let pts: Vec<Correspondence> = (0..GRID * GRID)
            .map(|k| {
                let t = |i: usize, size: u32| (0.05 + 0.9 * i as f64 / (GRID - 1) as f64) * size as f64;
                let (x, y) = (t(k % GRID, w), t(k / GRID, h));
                let q = self.to_sea_level(sea, true, dem, x, y);
                ((x, y), sea.apply(q.0, q.1))
            })
            .collect();
        let fit = fit_similarity(&pts);
        let d: Vec<f64> = pts.iter().map(|&((x, y), (e, n))| {
            let (fe, fn_) = fit.apply(x, y);
            (fe - e).hypot(fn_ - n)
        }).collect();
        let rms = (d.iter().map(|v| v * v).sum::<f64>() / d.len() as f64).sqrt();
        (fit, rms, d.iter().copied().fold(0.0, f64::max))
    }
}

/// A correspondence: (pixel x, y), (ground e, n).
pub type Correspondence = ((f64, f64), (f64, f64));

/// Least-squares e = tx + a x + b y, n = ty + b x - a y from (pixel, ground) pairs.
pub fn fit_similarity(pts: &[Correspondence]) -> Similarity {
    let m = pts.len() as f64;
    let mean = |f: &dyn Fn(&Correspondence) -> f64| pts.iter().map(f).sum::<f64>() / m;
    let (mx, my, me, mn) = (mean(&|p| p.0.0), mean(&|p| p.0.1), mean(&|p| p.1.0), mean(&|p| p.1.1));
    let (mut sa, mut sb, mut ss) = (0.0, 0.0, 0.0);
    for &((x, y), (e, n)) in pts {
        let (x, y, e, n) = (x - mx, y - my, e - me, n - mn);
        sa += x * e - y * n;
        sb += y * e + x * n;
        ss += x * x + y * y;
    }
    let (a, b) = (sa / ss, sb / ss);
    Similarity { a, b, tx: me - a * mx - b * my, ty: mn - b * mx + a * my }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_recovers_a_similarity() {
        let s = Similarity { a: 2.3, b: -1.1, tx: 300_000.0, ty: 6_400_000.0 };
        let pts: Vec<_> = [(0.0, 0.0), (500.0, 10.0), (20.0, 480.0), (300.0, 300.0)].iter().map(|&(x, y)| ((x, y), s.apply(x, y))).collect();
        let f = fit_similarity(&pts);
        assert!((f.a - s.a).abs() < 1e-9 && (f.b - s.b).abs() < 1e-9 && (f.tx - s.tx).abs() < 1e-6 && (f.ty - s.ty).abs() < 1e-6);
    }

    #[test]
    fn sea_level_round_trip() {
        // A tilted plane of heights; the sea-level coordinates of a pixel, mapped through the
        // sea-level transform and pushed back out by the relief factor, land on the pixel.
        let (w, h, cell) = (40, 40, 100.0);
        let z = (0..w * h).map(|i| ((i % w) as f32) * 5.0).collect();
        let dem = Dem { e0: 0.0, n0: 4000.0, cell, w, h, z };
        let sea = Similarity { a: 3.5, b: 0.0, tx: 500.0, ty: 3500.0 };
        let cam = Camera { cx: 300.0, cy: 300.0, altitude: 3000.0 };
        let (x, y) = (520.0, 80.0);
        let q = cam.to_sea_level(&sea, true, &dem, x, y);
        let (e, n) = sea.apply(q.0, q.1);
        let k = cam.factor(dem.height(e, n));
        assert!((cam.cx + (q.0 - cam.cx) * k - x).abs() < 1e-6 && (cam.cy + (q.1 - cam.cy) * k - y).abs() < 1e-6);
    }
}
