//! `bykarta-georef`: places each village map by its control points.
//!
//! The fit maps the ground (SWEREF 99 TM, m) to the scan (px), which is what rendering needs:
//! Each part of a sheet (see `Part`) is fitted on its own:
//! 1. a similarity (scale, rotation, shift), refitted with Tukey weights so a wrong point
//!    can't drag it (points with zero weight are reported as outliers and left out after);
//!    with fewer than 5 points that is the final warp;
//! 2. an affine on the inliers (old surveys are often a little stretched one way), final
//!    with fewer than 8;
//! 3. a thin-plate spline on what the affine leaves, with a smoothing term so the map bends
//!    gently between points instead of passing through each one exactly. The smoothing is
//!    the part's `smooth`, or else the value of a fixed ladder with the least
//!    leave-one-out error.
//!
//! Residuals are given in metres on the ground: of the fit itself, leave-one-out (each point
//! predicted by a fit without it), and at the check points that are never fitted.

use super::{DirArgs, Part, Village, villages};
use anyhow::{Context, Result, bail};
use common::sweref;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Smoothing values tried by leave-one-out (normalised; 1 is already close to the affine).
const SMOOTH_LADDER: &[f64] = &[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0];
/// Above this many points, errors are cross-validated in `FOLDS` folds instead of one point
/// at a time, and the similarity doesn't reject outliers (automatic points are already
/// filtered, and a map bent far from any similarity would lose good points).
const DENSE: usize = 40;
const FOLDS: usize = 10;
/// Fewest fitted points for an affine and for a spline; below those a similarity or an
/// affine is used as is.
const MIN_AFFINE_POINTS: usize = 5;
const MIN_TPS_POINTS: usize = 8;
/// Tukey's biweight cut-off, in robust standard deviations.
const TUKEY_C: f64 = 4.685;

#[derive(clap::Args)]
pub struct GeorefArgs {
    #[command(flatten)]
    pub dirs: DirArgs,
    /// Only these villages (file stems, e.g. roro), comma separated.
    #[arg(long, value_delimiter = ',')]
    pub only: Vec<String>,
}

/// Ground → scan transform of one village map.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Warp {
    /// Normalisation of ground coordinates: (e − e0) / len, (n − n0) / len.
    pub e0: f64,
    pub n0: f64,
    pub len: f64,
    /// Affine in normalised ground coordinates: px = a[0] + a[1]·x + a[2]·y, py = a[3] + a[4]·x + a[5]·y.
    pub affine: [f64; 6],
    /// Spline nodes (normalised) and weights (px), empty for the affine alone.
    pub nodes: Vec<[f64; 2]>,
    pub weights: Vec<[f64; 2]>,
    /// Spline smoothing, if a spline.
    pub smooth: Option<f64>,
}

impl Warp {
    fn norm(&self, e: f64, n: f64) -> (f64, f64) {
        ((e - self.e0) / self.len, (n - self.n0) / self.len)
    }

    /// Scan pixel of a SWEREF 99 TM point.
    pub fn px(&self, e: f64, n: f64) -> [f64; 2] {
        let (x, y) = self.norm(e, n);
        let a = &self.affine;
        let mut p = [a[0] + a[1] * x + a[2] * y, a[3] + a[4] * x + a[5] * y];
        for (q, w) in self.nodes.iter().zip(&self.weights) {
            let u = kernel(x - q[0], y - q[1]);
            p[0] += w[0] * u;
            p[1] += w[1] * u;
        }
        p
    }

    /// Scan pixel of a WGS 84 point.
    pub fn px_lonlat(&self, lon: f64, lat: f64) -> [f64; 2] {
        let (e, n) = sweref::to_grid(lon, lat);
        self.px(e, n)
    }

    /// Ground metres per scan pixel (from the affine).
    pub fn m_per_px(&self) -> f64 {
        let a = &self.affine;
        self.len / (a[1] * a[5] - a[2] * a[4]).abs().sqrt()
    }
}

fn kernel(dx: f64, dy: f64) -> f64 {
    let r2 = dx * dx + dy * dy;
    if r2 < 1e-20 { 0.0 } else { 0.5 * r2 * r2.ln() }
}

/// What `bykarta-georef` writes per village (`<dir>/georef/<village>.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Placed {
    pub slug: String,
    pub name: String,
    pub year: u16,
    pub act: String,
    pub page: u32,
    pub parts: Vec<PlacedPart>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlacedPart {
    pub name: String,
    /// "similarity", "affine" or "spline".
    pub model: String,
    pub warp: Warp,
    /// Metres per scan pixel, and where grid north points on the scan (degrees clockwise
    /// from the scan's up).
    pub m_per_px: f64,
    pub north_deg: f64,
    pub stats: Stats,
    pub points: Vec<PointReport>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Stats {
    pub fitted: usize,
    pub outliers: usize,
    pub checks: usize,
    /// Median, 90th percentile and largest error (m).
    pub similarity: [f64; 3],
    pub affine: [f64; 3],
    pub fit: [f64; 3],
    pub leave_one_out: [f64; 3],
    pub held_out: [f64; 3],
    /// Largest difference between the final warp and the affine over the points' hull (m).
    pub bend: f64,
    /// Smallest ratio of the warp's local area scale to the affine's over the points' box
    /// (> 0: no fold-over; 1: as the affine).
    #[serde(default)]
    pub min_jacobian: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointReport {
    pub what: String,
    /// "fit", "check" or "outlier".
    pub role: String,
    /// Ground error (m) of the final fit, and leave-one-out for fitted points.
    pub error: f64,
    pub loo: Option<f64>,
}

pub fn load(dir: &Path, slug: &str) -> Result<Placed> {
    crate::read_json(&dir.join("georef").join(format!("{slug}.json"))).with_context(|| format!("{slug}: run bykarta-georef first"))
}

pub fn run(cache: &Path, args: &GeorefArgs) -> Result<()> {
    let dir = args.dirs.dir(cache);
    for v in villages(&args.dirs.villages)? {
        if !args.only.is_empty() && !args.only.contains(&v.slug) {
            continue;
        }
        let placed = place(&v)?;
        tracing::info!("{} {} ({}, page {}):", v.name, v.year, v.act, v.page);
        for part in &placed.parts {
            let s = &part.stats;
            tracing::info!(
                "  {}: {} {} points ({} outliers), {} checks; {:.2} m/px, north {:+.1}°, smoothing {:?}",
                part.name,
                s.fitted,
                part.model,
                s.outliers,
                s.checks,
                part.m_per_px,
                part.north_deg,
                part.warp.smooth
            );
            let f = |x: [f64; 3]| format!("{:.1} / {:.1} / {:.1}", x[0], x[1], x[2]);
            tracing::info!("    median / p90 / max (m): similarity {}, affine {}, final {}", f(s.similarity), f(s.affine), f(s.fit));
            tracing::info!(
                "    {} {}; held-out checks {}; bend {:.0} m; min Jacobian ratio {:.2}",
                if s.fitted > DENSE { "cross-validated" } else { "leave-one-out" },
                f(s.leave_one_out),
                f(s.held_out),
                s.bend,
                s.min_jacobian
            );
            for p in part.points.iter().filter(|p| p.what != "coast") {
                tracing::info!("    {:8} {:6.1} m (loo {}) {}", p.role, p.error, p.loo.map_or("-".into(), |l| format!("{l:.1}")), p.what);
            }
        }
        crate::write_json(&dir.join("georef").join(format!("{}.json", v.slug)), &placed)?;
    }
    Ok(())
}

/// One control point in the fit's terms.
#[derive(Clone, Copy)]
struct Pt {
    /// Normalised ground.
    g: [f64; 2],
    /// Scan pixel.
    p: [f64; 2],
}

pub fn place(v: &Village) -> Result<Placed> {
    let parts = v.parts.iter().map(|p| place_part(p).with_context(|| format!("{}: {}", v.slug, p.name))).collect::<Result<_>>()?;
    Ok(Placed { slug: v.slug.clone(), name: v.name.clone(), year: v.year, act: v.act.clone(), page: v.page, parts })
}

/// How a part is fitted, by its number of consistent points.
#[derive(Clone, Copy, PartialEq)]
enum Model {
    Similarity,
    Affine,
    Spline(f64),
}

fn place_part(v: &Part) -> Result<PlacedPart> {
    let ground: Vec<(f64, f64)> = v.points.iter().map(|c| sweref::to_grid(c.ll[0], c.ll[1])).collect();
    let fit_idx: Vec<usize> = (0..v.points.len()).filter(|&i| !v.points[i].check).collect();
    if fit_idx.len() < 3 {
        bail!("needs at least 3 control points");
    }
    let n = fit_idx.len() as f64;
    let e0 = fit_idx.iter().map(|&i| ground[i].0).sum::<f64>() / n;
    let n0 = fit_idx.iter().map(|&i| ground[i].1).sum::<f64>() / n;
    let len = (fit_idx.iter().map(|&i| (ground[i].0 - e0).powi(2) + (ground[i].1 - n0).powi(2)).sum::<f64>() / n).sqrt().max(1.0);
    let pt = |i: usize| Pt { g: [(ground[i].0 - e0) / len, (ground[i].1 - n0) / len], p: v.points[i].px };
    let all: Vec<Pt> = (0..v.points.len()).map(pt).collect();

    // 1. Robust similarity.
    let mut w = vec![1.0; fit_idx.len()];
    let mut sim = [0.0; 4];
    for _ in 0..20 {
        let pts: Vec<Pt> = fit_idx.iter().map(|&i| all[i]).collect();
        sim = similarity(&pts, &w).context("degenerate control points")?;
        let r: Vec<f64> = pts.iter().map(|q| dist(sim_px(&sim, q.g), q.p)).collect();
        let mut sorted = r.clone();
        sorted.sort_by(f64::total_cmp);
        // Robust spread; never below a few pixels so good points aren't down-weighted.
        let mad = (1.4826 * sorted[sorted.len() / 2]).max(5.0);
        w = r.iter().map(|&r| (1.0 - (r / (TUKEY_C * mad)).powi(2)).max(0.0).powi(2)).collect();
    }
    let dense = fit_idx.len() > DENSE;
    let inl: Vec<usize> = fit_idx.iter().zip(&w).filter(|&(_, &w)| dense || w > 0.0).map(|(&i, _)| i).collect();
    if inl.len() < 3 {
        bail!("too few consistent control points");
    }
    let outliers: Vec<usize> = fit_idx.iter().copied().filter(|i| !inl.contains(i)).collect();
    let sim_scale = (sim[0] * sim[0] + sim[1] * sim[1]).sqrt();
    let m_per_px = len / sim_scale;

    let pts: Vec<Pt> = inl.iter().map(|&i| all[i]).collect();
    // 2.–3. The model: a similarity for very few points, an affine for some, else a spline
    // whose smoothing is as given or the ladder value with the least leave-one-out error.
    let model = if pts.len() < MIN_AFFINE_POINTS {
        Model::Similarity
    } else if pts.len() < MIN_TPS_POINTS {
        Model::Affine
    } else if let Some(s) = v.smooth {
        Model::Spline(s)
    } else {
        let mut best = (f64::MAX, SMOOTH_LADDER[0]);
        for &s in SMOOTH_LADDER {
            let loo = leave_one_out(&pts, Model::Spline(s));
            let rms = (loo.iter().map(|e| e * e).sum::<f64>() / loo.len() as f64).sqrt();
            if rms < best.0 {
                best = (rms, s);
            }
        }
        Model::Spline(best.1)
    };
    // No fold-overs: stiffen the spline until its Jacobian keeps the affine's sign over the
    // points' area.
    let mut model = model;
    let mut warp = fit(&pts, model, (e0, n0, len)).context("fit failed")?;
    let mut min_jacobian = jacobian_ratio(&warp, &pts, (e0, n0, len));
    while min_jacobian <= MIN_JACOBIAN
        && let Model::Spline(s) = model
    {
        let next = SMOOTH_LADDER.iter().copied().find(|&x| x > s * 1.01);
        model = next.map_or(Model::Affine, Model::Spline);
        tracing::info!("    {}: fold-over at smoothing {s} (Jacobian ratio {min_jacobian:.2}); stiffer", v.name);
        warp = fit(&pts, model, (e0, n0, len)).context("fit failed")?;
        min_jacobian = jacobian_ratio(&warp, &pts, (e0, n0, len));
    }
    let to_m = |px_err: f64| px_err * m_per_px;
    let err = |w: &Warp, q: &Pt| to_m(dist(w.px(q.g[0] * len + e0, q.g[1] * len + n0), q.p));
    let loo = leave_one_out(&pts, model).into_iter().map(to_m).collect::<Vec<_>>();
    let affine_only = fit(&pts, if model == Model::Similarity { model } else { Model::Affine }, (e0, n0, len)).context("affine fit failed")?;
    let checks: Vec<usize> = (0..v.points.len()).filter(|&i| v.points[i].check).collect();

    // How far the spline bends the map away from the affine within the points' box.
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for q in &pts {
        for k in 0..2 {
            lo[k] = lo[k].min(q.g[k]);
            hi[k] = hi[k].max(q.g[k]);
        }
    }
    let mut bend: f64 = 0.0;
    for i in 0..=20 {
        for j in 0..=20 {
            let x = lo[0] + (hi[0] - lo[0]) * i as f64 / 20.0;
            let y = lo[1] + (hi[1] - lo[1]) * j as f64 / 20.0;
            let (e, n) = (x * len + e0, y * len + n0);
            bend = bend.max(to_m(dist(warp.px(e, n), affine_only.px(e, n))));
        }
    }

    let mut points = Vec::new();
    for (i, c) in v.points.iter().enumerate() {
        let role = if c.check {
            "check"
        } else if outliers.contains(&i) {
            "outlier"
        } else {
            "fit"
        };
        let l = inl.iter().position(|&k| k == i).map(|k| loo[k]);
        points.push(PointReport { what: c.what.clone(), role: role.into(), error: err(&warp, &all[i]), loo: l });
    }
    let sim_err: Vec<f64> = pts.iter().map(|q| to_m(dist(sim_px(&sim, q.g), q.p))).collect();
    let mut stats = Stats {
        fitted: pts.len(),
        outliers: outliers.len(),
        checks: checks.len(),
        similarity: percentiles(sim_err),
        affine: percentiles(pts.iter().map(|q| err(&affine_only, q)).collect()),
        fit: percentiles(pts.iter().map(|q| err(&warp, q)).collect()),
        leave_one_out: percentiles(loo),
        held_out: percentiles(checks.iter().map(|&i| err(&warp, &all[i])).collect()),
        bend,
        min_jacobian: 0.0,
    };
    stats.min_jacobian = min_jacobian;
    // Grid north on the scan: the direction of +n in pixels; "up" on the scan is −y.
    let north = [warp.affine[2], warp.affine[5]];
    let north_deg = north[0].atan2(-north[1]).to_degrees();
    Ok(PlacedPart {
        name: v.name.clone(),
        model: match model {
            Model::Similarity => "similarity",
            Model::Affine => "affine",
            Model::Spline(_) => "spline",
        }
        .into(),
        m_per_px: warp.m_per_px(),
        north_deg,
        warp,
        stats,
        points,
    })
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn percentiles(mut v: Vec<f64>) -> [f64; 3] {
    if v.is_empty() {
        return [0.0; 3];
    }
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    [at(0.5), at(0.9), v[v.len() - 1]]
}

/// px = a·x − b·y + c, py = b·x + a·y + d (with y pointing down on the scan, the rotation
/// part may be mirrored, so the general form is fitted: px = a x + b y + c, py = b x − a y + d).
fn sim_px(s: &[f64; 4], g: [f64; 2]) -> [f64; 2] {
    [s[0] * g[0] + s[1] * g[1] + s[2], s[1] * g[0] - s[0] * g[1] + s[3]]
}

/// Weighted least-squares similarity (scan y points down, ground n up: a reflection).
fn similarity(pts: &[Pt], w: &[f64]) -> Option<[f64; 4]> {
    let mut ata = [[0.0; 4]; 4];
    let mut atb = [0.0; 4];
    for (q, &w) in pts.iter().zip(w) {
        let rows = [([q.g[0], q.g[1], 1.0, 0.0], q.p[0]), ([-q.g[1], q.g[0], 0.0, 1.0], q.p[1])];
        for (r, b) in rows {
            for i in 0..4 {
                atb[i] += w * r[i] * b;
                for j in 0..4 {
                    ata[i][j] += w * r[i] * r[j];
                }
            }
        }
    }
    let flat: Vec<f64> = ata.iter().flatten().copied().collect();
    let x = solve(flat, atb.to_vec(), 4)?;
    Some([x[0], x[1], x[2], x[3]])
}

/// The warp of `model` through `pts`.
fn fit(pts: &[Pt], model: Model, (e0, n0, len): (f64, f64, f64)) -> Option<Warp> {
    let n = pts.len();
    if model == Model::Similarity || n < MIN_AFFINE_POINTS {
        let s = similarity(pts, &vec![1.0; n])?;
        // px = s0 x + s1 y + s2, py = s1 x − s0 y + s3.
        return Some(Warp { e0, n0, len, affine: [s[2], s[0], s[1], s[3], s[1], -s[0]], nodes: vec![], weights: vec![], smooth: None });
    }
    let smooth = match model {
        Model::Spline(s) if n >= MIN_TPS_POINTS => s,
        _ => f64::INFINITY,
    };
    if !smooth.is_finite() {
        // Least-squares affine.
        let mut ata = [[0.0; 3]; 3];
        let mut atb = [[0.0; 3]; 2];
        for q in pts {
            let r = [1.0, q.g[0], q.g[1]];
            for i in 0..3 {
                for k in 0..2 {
                    atb[k][i] += r[i] * q.p[k];
                }
                for j in 0..3 {
                    ata[i][j] += r[i] * r[j];
                }
            }
        }
        let flat: Vec<f64> = ata.iter().flatten().copied().collect();
        let x = solve(flat.clone(), atb[0].to_vec(), 3)?;
        let y = solve(flat, atb[1].to_vec(), 3)?;
        return Some(Warp { e0, n0, len, affine: [x[0], x[1], x[2], y[0], y[1], y[2]], nodes: vec![], weights: vec![], smooth: None });
    }
    // [K + λI  P] [w]   [v]
    // [Pᵀ      0] [a] = [0]
    let m = n + 3;
    let mut a = vec![0.0; m * m];
    for i in 0..n {
        for j in 0..n {
            a[i * m + j] = kernel(pts[i].g[0] - pts[j].g[0], pts[i].g[1] - pts[j].g[1]);
        }
        a[i * m + i] += smooth;
        let p = [1.0, pts[i].g[0], pts[i].g[1]];
        for k in 0..3 {
            a[i * m + n + k] = p[k];
            a[(n + k) * m + i] = p[k];
        }
    }
    let mut sol = [vec![], vec![]];
    for (k, s) in sol.iter_mut().enumerate() {
        let mut b = vec![0.0; m];
        for i in 0..n {
            b[i] = pts[i].p[k];
        }
        *s = solve(a.clone(), b, m)?;
    }
    Some(Warp {
        e0,
        n0,
        len,
        affine: [sol[0][n], sol[0][n + 1], sol[0][n + 2], sol[1][n], sol[1][n + 1], sol[1][n + 2]],
        nodes: pts.iter().map(|q| q.g).collect(),
        weights: (0..n).map(|i| [sol[0][i], sol[1][i]]).collect(),
        smooth: Some(smooth),
    })
}

/// Each point's error (px) when predicted by a fit without it, or (above `DENSE` points)
/// without its fold of `FOLDS` spread-out folds.
fn leave_one_out(pts: &[Pt], model: Model) -> Vec<f64> {
    use rayon::prelude::*;
    let k = if pts.len() > DENSE { FOLDS } else { pts.len() };
    let fold = |i: usize| if k == pts.len() { i } else { (i * 7919) % k };
    let per_fold: Vec<Vec<(usize, f64)>> = (0..k)
        .into_par_iter()
        .map(|f| {
            let rest: Vec<Pt> = pts.iter().enumerate().filter(|&(j, _)| fold(j) != f).map(|(_, q)| *q).collect();
            // Normalisation is the identity here: points are already normalised.
            let w = fit(&rest, model, (0.0, 0.0, 1.0));
            (0..pts.len())
                .filter(|&i| fold(i) == f)
                .map(|i| (i, w.as_ref().map_or(f64::NAN, |w| dist(w.px(pts[i].g[0], pts[i].g[1]), pts[i].p))))
                .collect()
        })
        .collect();
    let mut out = vec![f64::NAN; pts.len()];
    for (i, e) in per_fold.into_iter().flatten() {
        out[i] = e;
    }
    out
}

/// A fold-over is a local area scale this small relative to the affine's.
const MIN_JACOBIAN: f64 = 0.05;

/// Smallest ratio of the warp's Jacobian determinant to its affine part's over a grid on the
/// points' box (normalised ground; negative where the map folds over).
fn jacobian_ratio(w: &Warp, pts: &[Pt], (e0, n0, len): (f64, f64, f64)) -> f64 {
    if w.nodes.is_empty() {
        return 1.0;
    }
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for q in pts {
        for k in 0..2 {
            lo[k] = lo[k].min(q.g[k]);
            hi[k] = hi[k].max(q.g[k]);
        }
    }
    let a = &w.affine;
    let det_affine = a[1] * a[5] - a[2] * a[4];
    let h = 1.0 / len; // 1 m
    let n = 80;
    let mut worst = f64::MAX;
    for i in 0..=n {
        for j in 0..=n {
            let x = lo[0] + (hi[0] - lo[0]) * i as f64 / n as f64;
            let y = lo[1] + (hi[1] - lo[1]) * j as f64 / n as f64;
            let at = |dx: f64, dy: f64| w.px((x + dx) * len + e0, (y + dy) * len + n0);
            let (c, ex, ny) = (at(0.0, 0.0), at(h, 0.0), at(0.0, h));
            let det = ((ex[0] - c[0]) * (ny[1] - c[1]) - (ex[1] - c[1]) * (ny[0] - c[0])) / (h * h);
            worst = worst.min(det / det_affine);
        }
    }
    worst
}

/// Solves the dense system `a x = b` (row-major, `n` × `n`) by Gaussian elimination with
/// partial pivoting.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs()))?;
        if a[p * n + c].abs() < 1e-12 {
            return None;
        }
        if p != c {
            for k in 0..n {
                a.swap(c * n + k, p * n + k);
            }
            b.swap(c, p);
        }
        for r in c + 1..n {
            let f = a[r * n + c] / a[c * n + c];
            if f != 0.0 {
                for k in c..n {
                    a[r * n + k] -= f * a[c * n + k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| a[c * n + k] * x[k]).sum();
        x[c] = (b[c] - s) / a[c * n + c];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bykarta::Control;

    fn part(points: Vec<Control>) -> Part {
        Part { name: "main".into(), mask: vec![], mask_image: None, holes: vec![], points, smooth: None }
    }

    /// A rotated, scaled grid with one gross outlier: the similarity ignores the outlier and
    /// the spline reproduces the points.
    #[test]
    fn recovers_similarity() {
        let (lon0, lat0) = (11.6, 57.78);
        let (e0, n0) = sweref::to_grid(lon0, lat0);
        let (s, r): (f64, f64) = (2.5, 0.3);
        let mut pts = Vec::new();
        for i in 0..5 {
            for j in 0..4 {
                let (de, dn) = (i as f64 * 300.0, j as f64 * 250.0 + (i * j) as f64 * 7.0);
                let (lon, lat) = sweref::to_lonlat(e0 + de, n0 + dn);
                let px = [1000.0 + s * (r.cos() * de - r.sin() * dn), 3000.0 - s * (r.sin() * de + r.cos() * dn)];
                pts.push(Control { px, ll: [lon, lat], what: format!("{i},{j}"), check: false });
            }
        }
        pts[7].px[0] += 400.0;
        let p = place_part(&part(pts)).unwrap();
        assert_eq!(p.stats.outliers, 1);
        assert!((p.m_per_px - 1.0 / s).abs() < 0.01, "{}", p.m_per_px);
        assert!((p.north_deg + r.to_degrees()).abs() < 0.5, "{}", p.north_deg);
        assert!(p.stats.leave_one_out[1] < 2.0, "{:?}", p.stats);
    }
}
