//! Damage found by comparing overlapping plates: scratches, white or black blobs, ink,
//! dust. Something that is on the ground shows on every plate of the same flight that sees
//! the spot; damage shows on one. A single plate can't tell a black blob from calm water or
//! a scratch from a road (see `stitch-qa`), but its neighbours can.
//!
//! Each plate is compared with the solved, overlapping plates of the same year (other scans
//! of the same negative, which share its damage, are left out), in local contrast units so
//! exposure and haze don't matter, at three scales:
//!
//! - **fine**: a pixel against its 60 m surroundings (ink, dust, small spots);
//! - **line**: the fine values averaged along a 70 m segment in the direction where that is
//!   strongest. Field and rock texture averages out, a straight scratch doesn't: the
//!   "fake road" on mO_30_v18_693 is about 2 local standard deviations per pixel, no more
//!   than the striped fields around it, but stands out clearly along its length;
//! - **coarse**: a 10 m patch against its 400 m surroundings (blobs, whose inside is
//!   featureless, and their halos).
//!
//! Local statistics leave out frame remnants and `qa` defects. The solved placements are off
//! by several metres in places (pair RMS 7.4 m), so each neighbour is first aligned to the
//! plate block by block (the shift within `SHIFT_M` that fits best, median-filtered over the
//! neighbouring blocks); without that, every road and coastline lights up.
//!
//! A neighbour disagrees at a pixel when the plate's value lies outside the range the aligned
//! neighbour shows within `TOLERANCE_M` (parallax of trees and buildings), and the plate is
//! the more extreme of the two there. That last condition makes the decision one-sided: of
//! two plates that disagree, only the one with the odd feature loses it, so a spot isn't
//! masked on every plate. A neighbour only testifies where it has at least `WITNESS_TEX` of
//! the plate's local texture: a fogged or glare-washed neighbour is featureless, and would
//! otherwise take islands away from a good plate (O_29_U_234 against O_29_T_230).
//!
//! Damage is where every neighbour testifying at a pixel disagrees, with hysteresis: regions
//! where all disagree at the weak thresholds are kept if they contain a pixel where all
//! disagree at the strong ones and are at least `MIN_REGION_PX`. Large regions (blobs) take
//! in the connected smooth pixels of their own brightness (inside the white blob on
//! O_31_s70c_93 the neighbour has a bright sand field), gaps are closed and enclosed holes
//! filled, and regions are grown by `GROW_PX` plus `GROW_FRAC` of their thickness (halos).
//! The masks are added to the `qa` masks by `render`.
//!
//! Besides damage this masks sun glint and glare-washed corners where a neighbour shows the
//! water or islands clearly, plate labels and the fiducial star's rays. Real changes between
//! flights of the same year (a ship that moved, a field that was mown) can be masked on one
//! plate; a neighbour that shows the spot is used there.

#[cfg(feature = "gpu")]
mod gpu;
/// Stand-in without the `gpu` feature: never available.
#[cfg(not(feature = "gpu"))]
mod gpu {
    pub struct Gpu {
        pub name: String,
    }

    impl Gpu {
        pub fn new() -> anyhow::Result<Self> {
            anyhow::bail!("built without the `gpu` feature")
        }

        pub fn votes(&self, _: &super::Plate, _: &[Option<Vec<usize>>], _: &[[Vec<f32>; 3]]) -> anyhow::Result<super::Votes> {
            unreachable!()
        }
    }
}

use crate::{MARGIN, frame, load_defects};
use anyhow::{Context, Result};
use engine::stitch::{Similarity, Solution, StitchPhoto};
use image::{GrayImage, Luma, Rgb, RgbImage};
use rayon::prelude::*;
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};

/// Directory (inside the area) of the masks written here.
pub const CROSSCHECK_DIR: &str = "crosscheck";

/// Fine scale: surroundings radius (m).
const FINE_M: f64 = 60.0;
/// Coarse scale: patch and surroundings radius (m).
const PATCH_M: f64 = 10.0;
const COARSE_M: f64 = 400.0;
/// Floor of the local standard deviation (grey levels), so flat water's noise isn't
/// blown up into contrast.
const STD_FLOOR: f32 = 8.0;
/// Neighbours whose centre is this close are scans of the same negative (m).
const SAME_NEGATIVE_M: f64 = 100.0;
/// Block size (pixels) and largest shift (m) of the local alignment.
const BLOCK: usize = 32;
const SHIFT_M: f64 = 25.0;
/// Search radius on the aligned neighbour (m): parallax and leftover misalignment.
const TOLERANCE_M: f64 = 7.0;
/// Disagreement thresholds (local standard deviations), strong and weak, at the fine and
/// coarse scale.
const FINE_T: [f32; 2] = [2.5, 1.5];
const COARSE_T: [f32; 2] = [1.5, 0.8];
/// Line filter: half length (m), directions, and disagreement thresholds (strong, weak).
const LINE_M: f64 = 35.0;
const LINE_DIRS: usize = 12;
const LINE_T: [f32; 2] = [1.0, 0.6];
/// A neighbour only counts at a pixel where its local standard deviation is at least this
/// fraction of the plate's.
const WITNESS_TEX: f32 = 0.35;
/// Quantisation step of the cached contrast values (local standard deviations).
const QUANT: f32 = 0.05;
/// How much more extreme the plate must be than its neighbour at the spot.
const EXTREME_MARGIN: f32 = 0.5;
/// Smallest damaged region kept (pixels, 8-connected).
const MIN_REGION_PX: usize = 25;
/// Regions of at least `BLOB_MIN_PX` take in connected smooth pixels within their
/// interquartile grey range widened by `BLOB_SLACK`, up to `BLOB_REACH` of their radius away.
const BLOB_MIN_PX: usize = 400;
const BLOB_SLACK: u8 = 10;
const BLOB_REACH: f64 = 0.5;
/// Growth of kept regions: fixed (pixels) plus a fraction of the region's thickness.
const GROW_PX: f64 = 2.0;
const GROW_FRAC: f64 = 0.3;

/// One plate prepared for comparison.
struct Plate {
    w: usize,
    h: usize,
    sim: Similarity,
    fine: Vec<f32>,
    coarse: Vec<f32>,
    /// Local standard deviation at the fine scale (grey levels).
    tex: Vec<f32>,
    /// Inside the margin, not a frame remnant and not masked by `qa`.
    valid: Vec<bool>,
    /// Strongest oriented line response of `fine` (see `Lines`) and its direction.
    line: Vec<f32>,
    line_dir: Vec<u8>,
    px: Vec<u8>,
}

/// Oriented line filter: the mean of `fine` along a short segment through a pixel, in
/// `LINE_DIRS` directions. Texture averages out along a segment; a straight scratch doesn't.
struct Lines {
    /// Sample offsets per direction.
    dirs: Vec<Vec<(isize, isize)>>,
    /// Largest offset in any direction: the border `Padded` needs.
    half: usize,
}

/// Values with a NaN border of `pad` on every side, so `Lines` can sample past the edge
/// without bounds checks (out-of-image samples are skipped like NaN ones).
struct Padded {
    v: Vec<f32>,
    pw: usize,
    pad: usize,
}

impl Padded {
    fn new(v: &[f32], w: usize, h: usize, pad: usize) -> Self {
        let pw = w + 2 * pad;
        let mut out = vec![f32::NAN; pw * (h + 2 * pad)];
        for y in 0..h {
            out[(y + pad) * pw + pad..][..w].copy_from_slice(&v[y * w..][..w]);
        }
        Self { v: out, pw, pad }
    }
}

impl Lines {
    fn new(scale: f64) -> Self {
        let half = (LINE_M / scale).round() as isize;
        let dirs = (0..LINE_DIRS)
            .map(|k| {
                let a = k as f64 * std::f64::consts::PI / LINE_DIRS as f64;
                (-half..=half).step_by(2).map(|s| ((s as f64 * a.cos()).round() as isize, (s as f64 * a.sin()).round() as isize)).collect()
            })
            .collect();
        Self { dirs, half: half as usize }
    }

    /// Mean of `v` along direction `k` through (x, y), if most samples are there. (x, y)
    /// may lie up to `v.pad - half` outside the image.
    fn at(&self, v: &Padded, x: isize, y: isize, k: usize) -> Option<f32> {
        let (mut sum, mut n) = (0.0, 0);
        let d = &self.dirs[k];
        let c = (y + v.pad as isize) * v.pw as isize + x + v.pad as isize;
        for &(dx, dy) in d {
            let s = v.v[(c + dy * v.pw as isize + dx) as usize];
            if !s.is_nan() {
                sum += s;
                n += 1;
            }
        }
        (n * 10 >= d.len() * 7).then(|| sum / n as f32)
    }
}

impl Plate {
    /// Loads a plate and computes its contrast values (no line filter, no pixels).
    fn prepare(area_dir: &Path, masks: &Path, p: &StitchPhoto, sim: Similarity) -> Result<Self> {
        let img = image::open(area_dir.join(&p.image)).with_context(|| p.image.clone())?.to_luma8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let px: Vec<f32> = img.iter().map(|&v| v as f32).collect();
        let frame = frame::detect(&px, w, h);
        let defects = load_defects(masks, &p.photo.bild_id);
        let margin = (MARGIN * w.min(h) as f64).ceil() as usize;
        let valid: Vec<bool> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let inside = x >= margin && y >= margin && x + margin < w && y + margin < h;
                let usable = defects.as_ref().is_none_or(|d| {
                    let (dw, dh) = (d.width() as usize, d.height() as usize);
                    d.get_pixel((x * dw / w) as u32, (y * dh / h) as u32).0[0] >= 128
                });
                inside && usable && !frame.as_ref().is_some_and(|f| f[i])
            })
            .collect();
        let m = sim.scale();
        let r = |metres: f64| ((metres / m).round() as usize).max(1);
        let ii = Integral::new(&px, &valid, w, h);
        let (mut fine, mut coarse, mut tex) = (vec![0.0; w * h], vec![0.0; w * h], vec![0.0; w * h]);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (mf, sf) = ii.mean_std(x, y, r(FINE_M)).unwrap_or((px[i], 0.0));
                tex[i] = sf;
                let (mc, sc) = ii.mean_std(x, y, r(COARSE_M)).unwrap_or((px[i], STD_FLOOR));
                let (mp, _) = ii.mean_std(x, y, r(PATCH_M)).unwrap_or((px[i], 0.0));
                fine[i] = (px[i] - mf) / sf.max(STD_FLOOR);
                coarse[i] = (mp - mc) / sc.max(STD_FLOOR);
            }
        }
        Ok(Self { w, h, sim, fine, coarse, tex, valid, line: Vec::new(), line_dir: Vec::new(), px: Vec::new() })
    }

    /// Contrast values quantised to `QUANT` (i8, `i8::MIN` = not valid), for the scratch cache.
    fn save(&self, path: &Path) -> Result<()> {
        let mut b = Vec::with_capacity(8 + 2 * self.w * self.h);
        b.extend_from_slice(&(self.w as u32).to_le_bytes());
        b.extend_from_slice(&(self.h as u32).to_le_bytes());
        for v in [&self.fine, &self.coarse] {
            b.extend(v.iter().zip(&self.valid).map(|(&x, &ok)| if ok { (x / QUANT).round().clamp(-127.0, 127.0) as i8 as u8 } else { i8::MIN as u8 }));
        }
        b.extend(self.tex.iter().map(|&t| t.round().clamp(0.0, 255.0) as u8));
        std::fs::write(path, b).with_context(|| format!("writing {}", path.display()))
    }

    fn restore(path: &Path, sim: Similarity) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let (w, h) = (u32::from_le_bytes(b[0..4].try_into()?) as usize, u32::from_le_bytes(b[4..8].try_into()?) as usize);
        let (f, rest) = b[8..].split_at(w * h);
        let (c, t) = rest.split_at(w * h);
        let valid = f.iter().map(|&v| v as i8 != i8::MIN).collect();
        let de = |v: &[u8]| v.iter().map(|&x| if x as i8 == i8::MIN { 0.0 } else { x as i8 as f32 * QUANT }).collect();
        Ok(Self { w, h, sim, fine: de(f), coarse: de(c), tex: t.iter().map(|&v| v as f32).collect(), valid, line: Vec::new(), line_dir: Vec::new(), px: Vec::new() })
    }

    /// The line filter's strongest response and direction at every pixel.
    fn add_lines(&mut self) {
        let (w, h) = (self.w, self.h);
        let lines = Lines::new(self.sim.scale());
        let masked: Vec<f32> = self.fine.iter().zip(&self.valid).map(|(&f, &v)| if v { f } else { f32::NAN }).collect();
        let masked = Padded::new(&masked, w, h, lines.half);
        (self.line, self.line_dir) = (vec![0.0; w * h], vec![0u8; w * h]);
        // A row at a time: for a direction, every pixel of the row samples the same offsets,
        // so the sums run along the row (each pixel still adds its samples in order).
        let (mut sum, mut cnt, mut best) = (vec![0.0f32; w], vec![0u32; w], vec![f32::NAN; w]);
        let need = |len: usize| (len * 7).div_ceil(10) as u32;
        for y in 0..h {
            best.fill(f32::NAN);
            for (k, d) in lines.dirs.iter().enumerate() {
                sum.fill(0.0);
                cnt.fill(0);
                for &(dx, dy) in d {
                    let start = (y as isize + dy + masked.pad as isize) as usize * masked.pw + (dx + masked.pad as isize) as usize;
                    for ((s, c), &v) in sum.iter_mut().zip(cnt.iter_mut()).zip(&masked.v[start..start + w]) {
                        let ok = !v.is_nan();
                        *s += if ok { v } else { 0.0 };
                        *c += ok as u32;
                    }
                }
                // The strongest direction; the last one wins ties (as `max_by` did).
                for x in 0..w {
                    if cnt[x] >= need(d.len()) {
                        let l = sum[x] / cnt[x] as f32;
                        if best[x].is_nan() || l.abs().total_cmp(&best[x].abs()) != std::cmp::Ordering::Less {
                            best[x] = l;
                            self.line[y * w + x] = l;
                            self.line_dir[y * w + x] = k as u8;
                        }
                    }
                }
            }
        }
    }

    /// Whether `q` covers a fair part of this plate (bounding boxes of rotated plates
    /// overlap far more often than the plates do).
    fn overlaps(&self, q: &Similarity, qw: u32, qh: u32) -> bool {
        const N: usize = 7;
        let inside = (0..N * N)
            .filter(|k| {
                let (x, y) = ((k % N) as f64 + 0.5, (k / N) as f64 + 0.5);
                let (e, n) = self.sim.apply(x * self.w as f64 / N as f64, y * self.h as f64 / N as f64);
                let (qx, qy) = q.invert(e, n);
                qx >= 0.0 && qy >= 0.0 && qx < qw as f64 && qy < qh as f64
            })
            .count();
        inside >= 2
    }

    /// Ground bounding box of the whole plate (min e, min n, max e, max n) and its centre.
    fn bbox(sim: &Similarity, w: u32, h: u32) -> ([f64; 4], (f64, f64)) {
        let (w, h) = (w as f64, h as f64);
        let bb = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].iter().map(|&(x, y)| sim.apply(x, y)).fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, (e, n)| {
            [b[0].min(e), b[1].min(n), b[2].max(e), b[3].max(n)]
        });
        (bb, sim.apply(w / 2.0, h / 2.0))
    }

    /// `q`'s fine and coarse values resampled onto this plate's pixels (NaN where `q` has
    /// nothing usable).
    fn warp(&self, q: &Plate) -> [Vec<f32>; 3] {
        let mut out = [vec![f32::NAN; self.w * self.h], vec![f32::NAN; self.w * self.h], vec![f32::NAN; self.w * self.h]];
        for y in 0..self.h {
            for x in 0..self.w {
                let (e, n) = self.sim.apply(x as f64 + 0.5, y as f64 + 0.5);
                let (qx, qy) = q.sim.invert(e, n);
                if qx < 0.0 || qy < 0.0 || qx >= q.w as f64 || qy >= q.h as f64 {
                    continue;
                }
                let j = qy as usize * q.w + qx as usize;
                if q.valid[j] {
                    out[0][y * self.w + x] = q.fine[j];
                    out[1][y * self.w + x] = q.coarse[j];
                    out[2][y * self.w + x] = q.tex[j];
                }
            }
        }
        out
    }

    /// Largest shift (pixels) the local alignment tries.
    fn max_shift(&self) -> isize {
        (SHIFT_M / self.sim.scale()).ceil() as isize
    }

    /// Sampled pixels (every second row and column, valid only) of alignment block `b`, or
    /// `None` if there are too few.
    fn block_points(&self, b: usize) -> Option<Vec<usize>> {
        let bw = self.w.div_ceil(BLOCK);
        let (x0, y0) = ((b % bw) * BLOCK, (b / bw) * BLOCK);
        let pts: Vec<usize> = (y0..(y0 + BLOCK).min(self.h))
            .step_by(2)
            .flat_map(|y| (x0..(x0 + BLOCK).min(self.w)).step_by(2).map(move |x| y * self.w + x))
            .filter(|&i| self.valid[i])
            .collect();
        (pts.len() >= BLOCK * BLOCK / 8).then_some(pts)
    }

    /// Every alignment block's sampled points (`block_points`), `None` for blocks with too few.
    fn blocks(&self) -> Vec<Option<Vec<usize>>> {
        (0..self.w.div_ceil(BLOCK) * self.h.div_ceil(BLOCK)).map(|b| self.block_points(b)).collect()
    }

    /// Fine values with a NaN border of `pad` (shifted reads need no bounds checks).
    fn pad(&self, v: &[f32], pad: usize) -> Vec<f32> {
        Padded::new(v, self.w, self.h, pad).v
    }

    /// Each block's best shift for the warped neighbour `warped` (see `best_shift`).
    fn block_shifts(&self, blocks: &[Option<Vec<usize>>], warped: &[Vec<f32>; 3]) -> Vec<Option<(isize, isize)>> {
        let s = self.max_shift();
        let side = 2 * s as usize + 1;
        let pw = self.w + 2 * s as usize;
        let padded = self.pad(&warped[0], s as usize);
        let (mut sums, mut counts) = (vec![0.0f32; side * side], vec![0u32; side * side]);
        blocks
            .iter()
            .map(|pts| {
                let pts = pts.as_ref()?;
                // Point by point over all shifts: every shift's sum still adds the points in
                // the same order, and the inner loop runs along a row.
                sums.fill(0.0);
                counts.fill(0);
                for &i in pts {
                    let f = self.fine[i];
                    let (x, y) = (i % self.w, i / self.w);
                    for dy in 0..side {
                        let row = &padded[(y + dy) * pw + x..][..side];
                        let (srow, crow) = (&mut sums[dy * side..][..side], &mut counts[dy * side..][..side]);
                        // Branch-free so it vectorises; adding 0 leaves a sum unchanged.
                        for ((&q, s), c) in row.iter().zip(srow.iter_mut()).zip(crow.iter_mut()) {
                            let ok = !q.is_nan();
                            *s += if ok { (f - q).abs().min(4.0) } else { 0.0 };
                            *c += ok as u32;
                        }
                    }
                }
                Self::best_shift(&sums, &counts, pts.len(), s)
            })
            .collect()
    }

    /// `warped` aligned block by block (see the module docs): moved by the median of the
    /// best shifts (`block_shifts`) of the 3x3 blocks around.
    fn shifted(&self, warped: &[Vec<f32>; 3], shifts: &[Option<(isize, isize)>]) -> [Vec<f32>; 3] {
        let bw = self.w.div_ceil(BLOCK);
        let at = |v: &[f32], x: isize, y: isize| if x < 0 || y < 0 || x >= self.w as isize || y >= self.h as isize { f32::NAN } else { v[y as usize * self.w + x as usize] };
        let smooth = self.smooth_shifts(shifts);
        let mut out = [vec![f32::NAN; self.w * self.h], vec![f32::NAN; self.w * self.h], vec![f32::NAN; self.w * self.h]];
        for y in 0..self.h {
            for x in 0..self.w {
                let (dx, dy) = smooth[(y / BLOCK) * bw + x / BLOCK];
                for k in 0..3 {
                    out[k][y * self.w + x] = at(&warped[k], x as isize + dx, y as isize + dy);
                }
            }
        }
        out
    }

    /// Each block's shift: the median of the best shifts of the 3x3 blocks around.
    fn smooth_shifts(&self, shifts: &[Option<(isize, isize)>]) -> Vec<(isize, isize)> {
        let (bw, bh) = (self.w.div_ceil(BLOCK), self.h.div_ceil(BLOCK));
        (0..bw * bh)
            .map(|b| {
                let (bx, by) = ((b % bw) as isize, (b / bw) as isize);
                let (mut xs, mut ys) = (Vec::new(), Vec::new());
                for (nx, ny) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (bx + dx, by + dy))) {
                    if nx >= 0 && ny >= 0 && nx < bw as isize && ny < bh as isize
                        && let Some((sx, sy)) = shifts[ny as usize * bw + nx as usize]
                    {
                        xs.push(sx);
                        ys.push(sy);
                    }
                }
                if xs.is_empty() {
                    return (0, 0);
                }
                xs.sort_unstable();
                ys.sort_unstable();
                (xs[xs.len() / 2], ys[ys.len() / 2])
            })
            .collect()
    }

    /// The shift with the lowest mean difference (`sums` / `counts`, row-major over shifts
    /// -s..=s) among those that see at least half of the block's `points`.
    fn best_shift(sums: &[f32], counts: &[u32], points: usize, s: isize) -> Option<(isize, isize)> {
        let side = 2 * s as usize + 1;
        let mut best: Option<(f32, (isize, isize))> = None;
        for dy in -s..=s {
            for dx in -s..=s {
                let k = (dy + s) as usize * side + (dx + s) as usize;
                let n = counts[k] as usize;
                if n * 2 >= points {
                    // Small preference for small shifts breaks ties in flat blocks.
                    let cost = sums[k] / n as f32 + 0.002 * (dx * dx + dy * dy) as f32;
                    if best.is_none_or(|b| cost < b.0) {
                        best = Some((cost, (dx, dy)));
                    }
                }
            }
        }
        best.map(|b| b.1)
    }
}

/// Summed-area tables of values, squares and counts over the valid pixels, for box means
/// and standard deviations.
struct Integral {
    w: usize,
    h: usize,
    s: Vec<f64>,
    s2: Vec<f64>,
    n: Vec<f64>,
}

impl Integral {
    fn new(px: &[f32], valid: &[bool], w: usize, h: usize) -> Self {
        let k = w + 1;
        let (mut s, mut s2, mut n) = (vec![0.0; k * (h + 1)], vec![0.0; k * (h + 1)], vec![0.0; k * (h + 1)]);
        for y in 0..h {
            let (mut row, mut row2, mut rown) = (0.0, 0.0, 0.0);
            for x in 0..w {
                if valid[y * w + x] {
                    let v = px[y * w + x] as f64;
                    row += v;
                    row2 += v * v;
                    rown += 1.0;
                }
                s[(y + 1) * k + x + 1] = s[y * k + x + 1] + row;
                s2[(y + 1) * k + x + 1] = s2[y * k + x + 1] + row2;
                n[(y + 1) * k + x + 1] = n[y * k + x + 1] + rown;
            }
        }
        Self { w, h, s, s2, n }
    }

    /// Mean and standard deviation of the valid pixels in the box of radius `r` around
    /// (x, y), if there are enough.
    fn mean_std(&self, x: usize, y: usize, r: usize) -> Option<(f32, f32)> {
        let (x0, y0, x1, y1) = (x.saturating_sub(r), y.saturating_sub(r), (x + r + 1).min(self.w), (y + r + 1).min(self.h));
        let k = self.w + 1;
        let sum = |t: &[f64]| t[y1 * k + x1] - t[y0 * k + x1] - t[y1 * k + x0] + t[y0 * k + x0];
        let n = sum(&self.n);
        if n < 0.1 * ((x1 - x0) * (y1 - y0)) as f64 || n < 4.0 {
            return None;
        }
        let mean = sum(&self.s) / n;
        let var = (sum(&self.s2) / n - mean * mean).max(0.0);
        Some((mean as f32, var.sqrt() as f32))
    }
}

/// `f32::min` (NaN only if both are), written as plain comparisons so loops vectorise
/// (`f32::min` becomes a call per element at the baseline x86-64 target).
#[inline]
fn nan_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b < a { b } else { a }
}

/// `f32::max` likewise.
#[inline]
fn nan_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b > a { b } else { a }
}

/// Minimum and maximum over the square of radius `r` (separable), ignoring NaN.
fn min_max(v: &[f32], w: usize, h: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
    // f32::min/max return the other operand when one is NaN. Both passes fold in index
    // order from the window's first element; the column pass runs a whole row at a time.
    let (mut lo, mut hi) = (vec![0.0; w * h], vec![0.0; w * h]);
    for y in 0..h {
        let row = &v[y * w..(y + 1) * w];
        let (lrow, hrow) = (&mut lo[y * w..(y + 1) * w], &mut hi[y * w..(y + 1) * w]);
        // Inside, the window is whole: fold the shifted row in, a whole row at a time.
        if w > 2 * r {
            let n = w - 2 * r;
            lrow[r..r + n].copy_from_slice(&row[..n]);
            hrow[r..r + n].copy_from_slice(&row[..n]);
            for d in 1..=2 * r {
                let s = &row[d..d + n];
                lrow[r..r + n].iter_mut().zip(s).for_each(|(a, &s)| *a = nan_min(*a, s));
                hrow[r..r + n].iter_mut().zip(s).for_each(|(a, &s)| *a = nan_max(*a, s));
            }
        }
        // Near the ends it's clipped.
        for x in (0..w).filter(|&x| x < r || x + r >= w) {
            let win = &row[x.saturating_sub(r)..=(x + r).min(w - 1)];
            let (mut a, mut b) = (win[0], win[0]);
            for &s in &win[1..] {
                (a, b) = (nan_min(a, s), nan_max(b, s));
            }
            (lrow[x], hrow[x]) = (a, b);
        }
    }
    let cols = |src: &[f32], min: bool| -> Vec<f32> {
        let mut out = vec![0.0; w * h];
        for y in 0..h {
            let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
            let dst = &mut out[y * w..(y + 1) * w];
            dst.copy_from_slice(&src[y0 * w..(y0 + 1) * w]);
            for k in y0 + 1..=y1 {
                let s = &src[k * w..(k + 1) * w];
                if min {
                    dst.iter_mut().zip(s).for_each(|(d, &s)| *d = nan_min(*d, s));
                } else {
                    dst.iter_mut().zip(s).for_each(|(d, &s)| *d = nan_max(*d, s));
                }
            }
        }
        out
    };
    (cols(&lo, true), cols(&hi, false))
}

/// Where and what `crosscheck` runs on.
#[derive(Default)]
pub struct CrosscheckOptions<'a> {
    /// Overlays (damage in red) into this directory, for these bild ids (all masked plates
    /// if empty).
    pub debug: Option<(&'a Path, &'a [String])>,
    /// Only check these plates and keep the other masks (for tuning).
    pub only: &'a [String],
    /// Masks go here instead of `<area>/crosscheck`.
    pub out: Option<PathBuf>,
    /// Scratch directory for the contrast cache instead of `<area>/.crosscheck-cache`.
    pub scratch: Option<PathBuf>,
    /// Run the alignment search on the GPU (needs the `gpu` feature; falls back to the CPU).
    pub gpu: bool,
}

#[derive(Debug, Default)]
pub struct CrosscheckStats {
    pub plates: usize,
    pub masked_plates: usize,
    /// Masked fraction of the most affected plates (p90, p99, max).
    pub masked_frac: [f64; 3],
}

/// Compares every solved plate with its neighbours and writes `<area>/crosscheck/<bild id>.png`
/// (255 usable, 0 damaged) for plates with damage. With `debug`, also writes an overlay
/// (damage in red) for each of `debug_ids` (all masked plates if empty) into that directory.
///
/// With `only`, just those plates are checked and the other masks are kept (for tuning).
pub fn crosscheck(area_dir: &Path, photos: &[StitchPhoto], solution: &Solution, opts: &CrosscheckOptions) -> Result<CrosscheckStats> {
    let (debug, only) = (opts.debug, opts.only);
    let masks = crate::defect_masks_dir(area_dir);
    type Placed<'a> = (&'a StitchPhoto, Similarity, [f64; 4], (f64, f64));
    let placed: Vec<Placed> = photos
        .iter()
        .filter_map(|p| {
            let sim = *solution.transforms.get(&p.photo.bild_id)?;
            let (bb, c) = Plate::bbox(&sim, p.width, p.height);
            Some((p, sim, bb, c))
        })
        .collect();
    let out = opts.out.clone().unwrap_or_else(|| area_dir.join(CROSSCHECK_DIR));
    if out.exists() && only.is_empty() {
        std::fs::remove_dir_all(&out)?;
    }
    std::fs::create_dir_all(&out)?;
    if let Some((d, _)) = debug {
        std::fs::create_dir_all(d)?;
    }
    // Contrast values of every plate once, parked on disk (about 1 MB each), since each
    // plate is a neighbour of several others.
    let cache = opts.scratch.clone().unwrap_or_else(|| area_dir.join(".crosscheck-cache"));
    std::fs::create_dir_all(&cache)?;
    let cached = |k: usize| cache.join(format!("{k}.bin"));
    let started = std::time::Instant::now();
    let only: std::collections::HashSet<&str> = only.iter().map(String::as_str).collect();
    let only_boxes: Vec<[f64; 4]> = placed.iter().filter(|(p, ..)| only.contains(p.photo.bild_id.as_str())).map(|(_, _, b, _)| *b).collect();
    let todo: Vec<usize> = (0..placed.len())
        .filter(|&k| {
            let (p, _, bb, _) = &placed[k];
            only.is_empty()
                || only.contains(p.photo.bild_id.as_str())
                || only_boxes.iter().any(|b| b[0] < bb[2] && bb[0] < b[2] && b[1] < bb[3] && bb[1] < b[3])
        })
        .collect();
    todo.par_iter().try_for_each(|&k| -> Result<()> {
        let (p, sim, ..) = &placed[k];
        match Plate::prepare(area_dir, &masks, p, *sim) {
            Ok(plate) => plate.save(&cached(k)),
            Err(e) => {
                tracing::warn!("{e:#}");
                Ok(())
            }
        }
    })?;
    tracing::info!("contrast of {} plates in {:.0?}", todo.len(), started.elapsed());

    let gpu = opts
        .gpu
        .then(gpu::Gpu::new)
        .transpose()
        .unwrap_or_else(|e| {
            tracing::warn!("no GPU, aligning on the CPU: {e:#}");
            None
        });
    if let Some(g) = &gpu {
        tracing::info!("aligning on the GPU ({})", g.name);
    }
    let done = AtomicUsize::new(0);
    let fracs: Vec<(usize, f64)> = (0..placed.len())
        .into_par_iter()
        .filter(|&k| only.is_empty() || only.contains(placed[k].0.photo.bild_id.as_str()))
        .map(|k| -> Result<(usize, f64)> {
            let (p, sim, bb, c) = &placed[k];
            let n = done.fetch_add(1, Ordering::Relaxed);
            if n.is_multiple_of(500) {
                tracing::info!("cross-checked {n} of {} plates ({:.0?})", placed.len(), started.elapsed());
            }
            let t0 = std::time::Instant::now();
            let Ok(mut plate) = Plate::restore(&cached(k), *sim) else { return Ok((k, 0.0)) };
            let img = image::open(area_dir.join(&p.image)).with_context(|| p.image.clone())?.to_luma8();
            plate.px = img.as_raw().clone();
            stage(0, t0);
            let t0 = std::time::Instant::now();
            plate.add_lines();
            stage(1, t0);
            let others: Vec<[Vec<f32>; 3]> = placed
                .iter()
                .enumerate()
                .filter(|(_, (q, s, b, qc))| {
                    q.photo.year == p.photo.year
                        && (qc.0 - c.0).hypot(qc.1 - c.1) > SAME_NEGATIVE_M
                        && b[0] < bb[2]
                        && bb[0] < b[2]
                        && b[1] < bb[3]
                        && bb[1] < b[3]
                        && plate.overlaps(s, q.width, q.height)
                })
                .filter_map(|(j, (_, s, ..))| {
                    let t0 = std::time::Instant::now();
                    let q = Plate::restore(&cached(j), *s).ok();
                    stage(2, t0);
                    q
                })
                .map(|q| {
                    let t0 = std::time::Instant::now();
                    let w = plate.warp(&q);
                    stage(3, t0);
                    w
                })
                .collect();
            let blocks = plate.blocks();
            let votes = match &gpu {
                Some(g) => {
                    let t0 = std::time::Instant::now();
                    let v = g.votes(&plate, &blocks, &others)?;
                    stage(4, t0);
                    v
                }
                None => {
                    let t0 = std::time::Instant::now();
                    let aligned: Vec<[Vec<f32>; 3]> = others.iter().map(|w| plate.shifted(w, &plate.block_shifts(&blocks, w))).collect();
                    stage(4, t0);
                    let t0 = std::time::Instant::now();
                    let v = votes(&plate, &aligned);
                    stage(5, t0);
                    v
                }
            };
            let mask = damage_mask(&plate, &votes);
            let t0 = std::time::Instant::now();
            let count = mask.iter().filter(|&&m| m).count();
            let frac = count as f64 / mask.len() as f64;
            let path = |dir: &Path| -> PathBuf { dir.join(format!("{}.png", p.photo.bild_id)) };
            let _ = std::fs::remove_file(path(&out));
            if count > 0 {
                GrayImage::from_fn(plate.w as u32, plate.h as u32, |x, y| Luma([if mask[y as usize * plate.w + x as usize] { 0 } else { 255 }]))
                    .save(path(&out))?;
            }
            if let Some((d, ids)) = debug
                && (if ids.is_empty() { count > 0 } else { ids.contains(&p.photo.bild_id) })
            {
                RgbImage::from_fn(plate.w as u32, plate.h as u32, |x, y| {
                    let i = y as usize * plate.w + x as usize;
                    let v = img.as_raw()[i];
                    if mask[i] { Rgb([v / 2 + 128, v / 3, v / 3]) } else { Rgb([v, v, v]) }
                })
                .save(path(d))?;
            }
            stage(6, t0);
            Ok((k, frac))
        })
        .collect::<Result<_>>()?;
    let secs: Vec<String> = STAGE_NAMES.iter().zip(&STAGES).map(|(n, t)| format!("{n} {:.1}", t.load(Ordering::Relaxed) as f64 * 1e-9)).collect();
    tracing::info!("compared in {:.0?} (thread-seconds: {})", started.elapsed(), secs.join(", "));

    // Never leave a spot without a usable plate: growth, filled holes and scans of the same
    // negative (which share damage) can mask a spot everywhere. Decided on the masks as
    // written, then applied.
    let mask_of = |k: usize| -> Option<GrayImage> { image::open(out.join(format!("{}.png", placed[k].0.photo.bild_id))).ok().map(|i| i.to_luma8()) };
    let restored: Vec<(usize, GrayImage, usize)> = fracs
        .par_iter()
        .filter(|(_, f)| *f > 0.0)
        .filter_map(|&(k, _)| {
            let (_, sim, bb, _) = &placed[k];
            let mut mask = mask_of(k)?;
            let plate = Plate::restore(&cached(k), *sim).ok()?;
            let others: Vec<(Plate, Option<GrayImage>)> = placed
                .iter()
                .enumerate()
                .filter(|&(j, (q, s, b, _))| j != k && b[0] < bb[2] && bb[0] < b[2] && b[1] < bb[3] && bb[1] < b[3] && plate.overlaps(s, q.width, q.height))
                .filter_map(|(j, (_, s, ..))| Some((Plate::restore(&cached(j), *s).ok()?, mask_of(j))))
                .collect();
            let mut freed = 0;
            for (x, y, v) in mask.enumerate_pixels_mut() {
                if v.0[0] >= 128 {
                    continue;
                }
                let (e, n) = sim.apply(x as f64 + 0.5, y as f64 + 0.5);
                let covered = others.iter().any(|(q, m)| {
                    let (qx, qy) = q.sim.invert(e, n);
                    if qx < 0.0 || qy < 0.0 || qx >= q.w as f64 || qy >= q.h as f64 {
                        return false;
                    }
                    let (qx, qy) = (qx as usize, qy as usize);
                    q.valid[qy * q.w + qx] && m.as_ref().is_none_or(|m| m.get_pixel(qx as u32, qy as u32).0[0] >= 128)
                });
                if !covered {
                    v.0[0] = 255;
                    freed += 1;
                }
            }
            (freed > 0).then_some((k, mask, freed))
        })
        .collect();
    let freed: usize = restored.iter().map(|r| r.2).sum();
    let mut fracs: std::collections::HashMap<usize, f64> = fracs.into_iter().collect();
    for (k, mask, _) in &restored {
        let path = out.join(format!("{}.png", placed[*k].0.photo.bild_id));
        let masked = mask.iter().filter(|&&v| v < 128).count();
        if masked == 0 {
            std::fs::remove_file(&path)?;
        } else {
            mask.save(&path)?;
        }
        fracs.insert(*k, masked as f64 / mask.len() as f64);
    }
    tracing::info!("unmasked {freed} pixels on {} plates that no other plate covers ({:.0?})", restored.len(), started.elapsed());
    std::fs::remove_dir_all(&cache)?;
    let mut sorted: Vec<f64> = fracs.into_values().collect();
    sorted.sort_by(f64::total_cmp);
    let q = |f: f64| sorted.get(((sorted.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0.0);
    Ok(CrosscheckStats { plates: sorted.len(), masked_plates: sorted.iter().filter(|&&f| f > 0.0).count(), masked_frac: [q(0.9), q(0.99), q(1.0)] })
}

/// Stages of the comparison, for the timing summary. On the GPU, "align" is the whole GPU
/// call (alignment and votes) and the last two are the time spent waiting for the GPU.
const STAGE_NAMES: [&str; 9] = ["load", "lines", "neighbours", "warp", "align", "votes", "write", "gpu align", "gpu votes"];

/// Thread time per stage (ns).
static STAGES: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

fn stage(k: usize, since: std::time::Instant) {
    STAGES[k].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Per pixel of a plate: how many neighbours testify there, and how many of them disagree
/// strongly and weakly.
struct Votes {
    seen: Vec<u8>,
    strong: Vec<u8>,
    weak: Vec<u8>,
}

impl Plate {
    /// Search radius on the aligned neighbour (pixels).
    fn tolerance(&self) -> usize {
        ((TOLERANCE_M / self.sim.scale()).round() as usize).max(1)
    }
}

/// The neighbours' votes on `p`, given the aligned neighbours (see the module docs).
fn votes(p: &Plate, others: &[[Vec<f32>; 3]]) -> Votes {
    let (w, h) = (p.w, p.h);
    let t = p.tolerance();
    let (mut seen, mut strong, mut weak) = (vec![0u8; w * h], vec![0u8; w * h], vec![0u8; w * h]);
    let lines = Lines::new(p.sim.scale());
    let ti = t as isize;
    // A neighbour's line response at a (position, direction) is wanted by up to (2t+1)^2
    // pixels' windows; it's computed on first use and remembered for that neighbour
    // (`stamp` marks the entries computed for the current one). The grid is padded by the
    // window, which reaches past the image edge.
    let (pw, ph) = (w + 2 * t, h + 2 * t);
    let (mut resp, mut stamp) = (vec![0.0f32; LINE_DIRS * pw * ph], vec![0u32; LINE_DIRS * pw * ph]);
    for (round, o) in (1u32..).zip(others) {
        let (flo, fhi) = min_max(&o[0], w, h, t);
        let (clo, chi) = min_max(&o[1], w, h, t);
        let of = Padded::new(&o[0], w, h, lines.half + t);
        let mut line_at = |x: isize, y: isize, k: usize| {
            let j = (k * ph + (y + ti) as usize) * pw + (x + ti) as usize;
            if stamp[j] != round {
                stamp[j] = round;
                resp[j] = lines.at(&of, x, y, k).unwrap_or(f32::NAN);
            }
            (!resp[j].is_nan()).then_some(resp[j])
        };
        for i in 0..w * h {
            // A neighbour with much less texture here (washed out, fogged, glare) can't
            // testify against the plate.
            if !p.valid[i] || o[0][i].is_nan() || o[2][i] < WITNESS_TEX * p.tex[i] {
                continue;
            }
            seen[i] += 1;
            let df = (p.fine[i] - fhi[i]).max(flo[i] - p.fine[i]);
            let dc = (p.coarse[i] - chi[i]).max(clo[i] - p.coarse[i]);
            let ef = p.fine[i].abs() - o[0][i].abs();
            let ec = p.coarse[i].abs() - o[1][i].abs();
            // Lines only where the plate has one: the neighbour's response in the same
            // direction, over the tolerance window.
            let (mut dl, mut el) = (f32::MIN, f32::MIN);
            if p.line[i].abs() > LINE_T[1] {
                let (x, y, k) = ((i % w) as isize, (i / w) as isize, p.line_dir[i] as usize);
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                for dy in -ti..=ti {
                    for dx in -ti..=ti {
                        if let Some(l) = line_at(x + dx, y + dy, k) {
                            (lo, hi) = (lo.min(l), hi.max(l));
                        }
                    }
                }
                if let Some(c) = line_at(x, y, k) {
                    dl = (p.line[i] - hi).max(lo - p.line[i]);
                    el = p.line[i].abs() - c.abs();
                }
            }
            let level = |k: usize, margin: f32| {
                (df > FINE_T[k] && ef > margin) || (dc > COARSE_T[k] && ec > margin) || (dl > LINE_T[k] && el > margin)
            };
            if level(0, EXTREME_MARGIN) {
                strong[i] += 1;
            }
            if level(1, 0.0) {
                weak[i] += 1;
            }
        }
    }
    Votes { seen, strong, weak }
}

/// The damage mask of `p` from its neighbours' votes (see the module docs).
fn damage_mask(p: &Plate, votes: &Votes) -> Vec<bool> {
    let (w, h) = (p.w, p.h);
    let Votes { seen, strong, weak } = votes;
    let seed: Vec<bool> = (0..w * h).map(|i| seen[i] > 0 && strong[i] == seen[i]).collect();
    let grow: Vec<bool> = (0..w * h).map(|i| seen[i] > 0 && weak[i] == seen[i]).collect();
    let mut mask = vec![false; w * h];
    for region in components(&grow, w, h) {
        if region.len() >= MIN_REGION_PX && region.iter().any(|&i| seed[i]) {
            for &i in &region {
                mask[i] = true;
            }
        }
    }
    // Large regions (blobs) take in the connected pixels that look like them: inside a blob
    // a neighbour can happen to be about as bright (a sand field under a white blob).
    for region in components(&mask, w, h) {
        if region.len() < BLOB_MIN_PX {
            continue;
        }
        let mut v: Vec<u8> = region.iter().map(|&i| p.px[i]).collect();
        v.sort_unstable();
        let (lo, hi) = (v[v.len() / 4].saturating_sub(BLOB_SLACK), v[v.len() * 3 / 4].saturating_add(BLOB_SLACK));
        let reach = (BLOB_REACH * (region.len() as f64 / std::f64::consts::PI).sqrt()) as usize;
        let mut front = region;
        for _ in 0..reach {
            let mut next = Vec::new();
            for &i in &front {
                let (x, y) = (i % w, i / w);
                for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                    if !mask[j] && p.valid[j] && (lo..=hi).contains(&p.px[j]) && p.fine[j].abs() < 1.0 {
                        mask[j] = true;
                        next.push(j);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            front = next;
        }
    }
    // Close gaps (1 px), then fill holes that neighbours cover.
    let closed = erode(&dilate(&mask, w, h, 1.0), w, h);
    let outside = reach_border(&closed, w, h);
    let mask: Vec<bool> = (0..w * h).map(|i| mask[i] || closed[i] || (!outside[i] && seen[i] > 0)).collect();
    // Grow each region by its own margin, a fraction of its thickness (area over half its
    // outline: the radius of a disc, the width of a line).
    let mut grown = mask.clone();
    let inner = |x: isize, y: isize| {
        [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().all(|&(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize && mask[ny as usize * w + nx as usize]
        })
    };
    for region in components(&mask, w, h) {
        let outline = region.iter().filter(|&&i| !inner((i % w) as isize, (i / w) as isize)).count().max(1);
        let r = GROW_PX + GROW_FRAC * 2.0 * region.len() as f64 / outline as f64;
        let ri = r.ceil() as isize;
        for &i in &region {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            // Only the region's outline needs growing.
            if inner(x, y) {
                continue;
            }
            for dy in -ri..=ri {
                for dx in -ri..=ri {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize && ((dx * dx + dy * dy) as f64) <= r * r {
                        grown[ny as usize * w + nx as usize] = true;
                    }
                }
            }
        }
    }
    grown
}

/// 8-connected components of `m`, as pixel index lists.
fn components(m: &[bool], w: usize, h: usize) -> Vec<Vec<usize>> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !m[start] || seen[start] {
            continue;
        }
        let mut region = vec![start];
        seen[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if m[j] && !seen[j] {
                    seen[j] = true;
                    region.push(j);
                    stack.push(j);
                }
            }
        }
        out.push(region);
    }
    out
}

fn dilate(m: &[bool], w: usize, h: usize, r: f64) -> Vec<bool> {
    let ri = r.ceil() as usize;
    let mut out = vec![false; w * h];
    for i in (0..w * h).filter(|&i| m[i]) {
        let (x, y) = (i % w, i / w);
        for yy in y.saturating_sub(ri)..=(y + ri).min(h - 1) {
            for xx in x.saturating_sub(ri)..=(x + ri).min(w - 1) {
                out[yy * w + xx] = true;
            }
        }
    }
    out
}

/// 3x3 erosion.
fn erode(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let inv: Vec<bool> = m.iter().map(|v| !v).collect();
    dilate(&inv, w, h, 1.0).iter().map(|v| !v).collect()
}

/// Pixels outside `m` connected (4-neighbours) to the image border without crossing `m`.
fn reach_border(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let mut stack: Vec<usize> = (0..w * h).filter(|&i| (i % w == 0 || i % w == w - 1 || i / w == 0 || i / w == h - 1) && !m[i]).collect();
    for &i in &stack {
        out[i] = true;
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        let mut push = |j: usize| {
            if !m[j] && !out[j] {
                out[j] = true;
                stack.push(j);
            }
        };
        if x > 0 {
            push(i - 1);
        }
        if x + 1 < w {
            push(i + 1);
        }
        if y > 0 {
            push(i - w);
        }
        if y + 1 < h {
            push(i + w);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `min_max` against the plain definition (NaN ignored, windows clipped at the edges).
    #[test]
    fn min_max_matches_definition() {
        let (w, h) = (37, 23);
        let mut s = 1u32;
        let v: Vec<f32> = (0..w * h)
            .map(|i| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 7 == 0 || (100..140).contains(&i) { f32::NAN } else { (s >> 8) as f32 / 1e6 - 8.0 }
            })
            .collect();
        for r in [1, 2, 4] {
            let (lo, hi) = min_max(&v, w, h, r);
            for y in 0..h {
                for x in 0..w {
                    let win: Vec<f32> = (y.saturating_sub(r)..=(y + r).min(h - 1))
                        .flat_map(|yy| (x.saturating_sub(r)..=(x + r).min(w - 1)).map(move |xx| yy * w + xx))
                        .map(|j| v[j])
                        .filter(|v| !v.is_nan())
                        .collect();
                    let i = y * w + x;
                    match (win.iter().copied().reduce(f32::min), win.iter().copied().reduce(f32::max)) {
                        (Some(a), Some(b)) => assert_eq!((lo[i], hi[i]), (a, b), "r {r} at ({x}, {y})"),
                        _ => assert!(lo[i].is_nan() && hi[i].is_nan(), "r {r} at ({x}, {y})"),
                    }
                }
            }
        }
    }
}
