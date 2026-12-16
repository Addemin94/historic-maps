//! The village maps' click index (`<dir>/photo-index.json`) and the scans it shows
//! (`<dir>/scans/<village>.webp`), in the format of a stitched map's photo index, so the
//! viewer opens the original sheet where one clicks.
//!
//! Per part: its footprint (the drawn area's outline in lon/lat, one ring per piece), a
//! similarity from the hosted scan's pixels to SWEREF 99 TM (only for the "you clicked
//! here" ring, so it is approximate where the map is bent), and the texts.

use super::{Village, fit::Warp};
use anyhow::Result;
use common::sweref;
use image::RgbImage;
use serde_json::{Value, json};
use std::path::Path;

/// Long side of the hosted scans (px) and their WebP quality.
const SCAN_SIDE: u32 = 2800;
const SCAN_QUALITY: f32 = 72.0;
/// Footprint outline cell (scan px) and simplification tolerance (cells).
const CELL: usize = 16;
const SIMPLIFY: f64 = 1.5;

/// One drawn part: its warp and its mask (`step` scan px per cell, `w` cells wide).
pub struct PartMask<'a> {
    pub warp: &'a Warp,
    pub mask: &'a [u8],
    pub w: usize,
    pub h: usize,
    pub step: f64,
}

/// Archive viewer link of an act.
pub fn viewer_url(v: &Village) -> String {
    let enc = |s: &str| s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect::<String>();
    let kind = title_case(&v.kind);
    format!(
        "https://historiskakartor.lantmateriet.se/hk/viewer/share/{}/{}/{}/REG/{}/{}",
        enc(&v.act),
        enc(v.ktun.as_deref().unwrap_or("")),
        enc(v.archive.as_deref().unwrap_or("lm14")),
        enc(&v.act),
        enc(&kind)
    )
}

fn title_case(s: &str) -> String {
    let l = s.to_lowercase();
    let mut c = l.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

/// Writes the village's downscaled scan and returns its index entries (one per part).
pub fn entries(dir: &Path, v: &Village, scan: &RgbImage, parts: &[PartMask]) -> Result<Vec<Value>> {
    let scale = (SCAN_SIDE as f64 / scan.width().max(scan.height()) as f64).min(1.0);
    let (w, h) = ((scan.width() as f64 * scale).round() as u32, (scan.height() as f64 * scale).round() as u32);
    let small = image::imageops::resize(scan, w, h, image::imageops::FilterType::Lanczos3);
    let file = format!("scans/{}.webp", v.slug);
    let path = dir.join(&file);
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(&path, &*webp::Encoder::from_rgb(small.as_raw(), w, h).encode(SCAN_QUALITY))?;
    let title = format!("{}, {} {}", v.name, v.kind.to_lowercase(), v.year);
    let mut out = Vec::new();
    for p in parts {
        let rings = footprint(p);
        if rings.is_empty() {
            continue;
        }
        out.push(json!({
            "id": v.act,
            "year": v.year,
            "crop": [0, 0, w, h],
            "orig": [w, h],
            "t": similarity(p, scale),
            "title": title,
            "image": format!("maps/{}/{file}", super::KEY),
            "link": viewer_url(v),
            "footprint": rings,
        }));
    }
    Ok(out)
}

/// Least-squares e = tx + a·x + b·y, n = ty + b·x − a·y from hosted-scan pixels (x, y) to
/// SWEREF 99 TM, over the part's drawn area.
fn similarity(p: &PartMask, scale: f64) -> [f64; 4] {
    let mut ata = [[0.0; 4]; 4];
    let mut atb = [0.0; 4];
    let stride = (p.w.max(p.h) / 40).max(1);
    for cy in (0..p.h).step_by(stride) {
        for cx in (0..p.w).step_by(stride) {
            if p.mask[cy * p.w + cx] < 128 {
                continue;
            }
            let sp = [(cx as f64 + 0.5) * p.step, (cy as f64 + 0.5) * p.step];
            let Some((e, n)) = invert(p.warp, sp) else { continue };
            let (x, y) = (sp[0] * scale, sp[1] * scale);
            // Unknowns a, b, tx, ty.
            for (row, rhs) in [([x, y, 1.0, 0.0], e), ([-y, x, 0.0, 1.0], n)] {
                for i in 0..4 {
                    atb[i] += row[i] * rhs;
                    for j in 0..4 {
                        ata[i][j] += row[i] * row[j];
                    }
                }
            }
        }
    }
    solve4(ata, atb).unwrap_or([1.0, 0.0, 0.0, 0.0])
}

fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for c in 0..4 {
        let p = (c..4).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..4 {
            let f = a[r][c] / a[c][c];
            for k in c..4 {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; 4];
    for c in (0..4).rev() {
        x[c] = (b[c] - (c + 1..4).map(|k| a[c][k] * x[k]).sum::<f64>()) / a[c][c];
    }
    Some(x)
}

/// The ground point (SWEREF 99 TM) the warp sends to scan pixel `p`, by Newton's method
/// from the affine part's inverse.
pub fn invert(w: &Warp, p: [f64; 2]) -> Option<(f64, f64)> {
    let a = &w.affine;
    let det = a[1] * a[5] - a[2] * a[4];
    let (dx, dy) = (p[0] - a[0], p[1] - a[3]);
    let (mut e, mut n) = (((a[5] * dx - a[2] * dy) / det) * w.len + w.e0, ((-a[4] * dx + a[1] * dy) / det) * w.len + w.n0);
    for _ in 0..30 {
        let q = w.px(e, n);
        let (rx, ry) = (q[0] - p[0], q[1] - p[1]);
        if rx.abs() < 0.05 && ry.abs() < 0.05 {
            return Some((e, n));
        }
        let (qe, qn) = (w.px(e + 1.0, n), w.px(e, n + 1.0));
        let j = [[qe[0] - q[0], qn[0] - q[0]], [qe[1] - q[1], qn[1] - q[1]]];
        let d = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if d.abs() < 1e-12 {
            return None;
        }
        e -= (j[1][1] * rx - j[0][1] * ry) / d;
        n -= (-j[1][0] * rx + j[0][0] * ry) / d;
    }
    let q = w.px(e, n);
    ((q[0] - p[0]).hypot(q[1] - p[1]) < 2.0).then_some((e, n))
}

/// The outlines (lon/lat rings) of the part's drawn area: every piece bigger than a few cells.
fn footprint(p: &PartMask) -> Vec<Vec<[f64; 2]>> {
    let k = (CELL as f64 / p.step).round().max(1.0) as usize;
    let (cw, ch) = (p.w.div_ceil(k), p.h.div_ceil(k));
    // A cell is inside if most of its mask is.
    let mut grid = vec![false; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let (mut inside, mut all) = (0, 0);
            for y in cy * k..((cy + 1) * k).min(p.h) {
                for x in cx * k..((cx + 1) * k).min(p.w) {
                    all += 1;
                    inside += usize::from(p.mask[y * p.w + x] >= 128);
                }
            }
            grid[cy * cw + cx] = inside * 2 > all;
        }
    }
    let at = |x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < cw && (y as usize) < ch && grid[y as usize * cw + x as usize];
    let mut seen = vec![false; cw * ch];
    let mut rings = Vec::new();
    for start in 0..cw * ch {
        if !grid[start] || seen[start] {
            continue;
        }
        // Flood the piece (to mark it and measure it).
        let mut stack = vec![start];
        let mut cells = Vec::new();
        seen[start] = true;
        while let Some(c) = stack.pop() {
            cells.push(c);
            let (x, y) = ((c % cw) as i64, (c / cw) as i64);
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (x + dx, y + dy);
                if at(nx, ny) && !seen[ny as usize * cw + nx as usize] {
                    seen[ny as usize * cw + nx as usize] = true;
                    stack.push(ny as usize * cw + nx as usize);
                }
            }
        }
        if cells.len() < 12 {
            continue;
        }
        // Trace its outer boundary along cell corners, starting at its topmost-leftmost cell.
        let first = *cells.iter().min().unwrap();
        let ring = trace(&at, ((first % cw) as i64, (first / cw) as i64));
        let ring = simplify(&ring, SIMPLIFY);
        let ll: Vec<[f64; 2]> = ring
            .iter()
            .filter_map(|&(x, y)| {
                let sp = [x as f64 * k as f64 * p.step, y as f64 * k as f64 * p.step];
                let (e, n) = invert(p.warp, sp)?;
                let (lon, lat) = sweref::to_lonlat(e, n);
                Some([(lon * 1e6).round() / 1e6, (lat * 1e6).round() / 1e6])
            })
            .collect();
        if ll.len() >= 3 {
            rings.push(ll);
        }
    }
    rings
}

/// Outer boundary of the piece containing cell `start` (its top-left cell), as cell-corner
/// points, walking with the inside on the right.
fn trace(at: &impl Fn(i64, i64) -> bool, start: (i64, i64)) -> Vec<(i64, i64)> {
    // Directions: 0 right, 1 down, 2 left, 3 up; position is a corner.
    let d = [(1, 0), (0, 1), (-1, 0), (0, -1)];
    // Cell to the right of an edge leaving corner (x, y) in direction dir.
    let right = |x: i64, y: i64, dir: usize| match dir {
        0 => at(x, y),
        1 => at(x - 1, y),
        2 => at(x - 1, y - 1),
        _ => at(x, y - 1),
    };
    let left = |x: i64, y: i64, dir: usize| match dir {
        0 => at(x, y - 1),
        1 => at(x, y),
        2 => at(x - 1, y),
        _ => at(x - 1, y - 1),
    };
    let (sx, sy) = start;
    let (mut x, mut y, mut dir) = (sx, sy, 0usize);
    let mut out = vec![(x, y)];
    for _ in 0..1_000_000 {
        // Prefer turning left, then straight, then right, keeping inside on the right.
        for turn in [3usize, 0, 1, 2] {
            let nd = (dir + turn) % 4;
            if right(x, y, nd) && !left(x, y, nd) {
                dir = nd;
                break;
            }
        }
        x += d[dir].0;
        y += d[dir].1;
        if (x, y) == (sx, sy) {
            break;
        }
        out.push((x, y));
    }
    out
}

/// Douglas–Peucker on a closed ring.
fn simplify(ring: &[(i64, i64)], tol: f64) -> Vec<(i64, i64)> {
    if ring.len() < 8 {
        return ring.to_vec();
    }
    fn dp(pts: &[(i64, i64)], tol: f64, out: &mut Vec<(i64, i64)>) {
        let (a, b) = (pts[0], pts[pts.len() - 1]);
        let (dx, dy) = ((b.0 - a.0) as f64, (b.1 - a.1) as f64);
        let len = dx.hypot(dy).max(1e-9);
        let (mut worst, mut at) = (0.0, 0);
        for (i, p) in pts.iter().enumerate().skip(1).take(pts.len().saturating_sub(2)) {
            let dist = ((p.0 - a.0) as f64 * dy - (p.1 - a.1) as f64 * dx).abs() / len;
            if dist > worst {
                (worst, at) = (dist, i);
            }
        }
        if worst > tol {
            dp(&pts[..=at], tol, out);
            out.pop();
            dp(&pts[at..], tol, out);
        } else {
            out.push(a);
            out.push(b);
        }
    }
    let half = ring.len() / 2;
    let mut out = Vec::new();
    dp(&ring[..=half], tol, &mut out);
    out.pop();
    let mut tail: Vec<(i64, i64)> = ring[half..].to_vec();
    tail.push(ring[0]);
    dp(&tail, tol, &mut out);
    out.pop();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traces_square() {
        let grid = [[false, false, false, false], [false, true, true, false], [false, true, true, false], [false, false, false, false]];
        let at = |x: i64, y: i64| x >= 0 && y >= 0 && x < 4 && y < 4 && grid[y as usize][x as usize];
        let ring = trace(&at, (1, 1));
        assert_eq!(ring, vec![(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (1, 2)]);
    }
}
