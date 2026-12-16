//! The neatline of a scanned map sheet: the thin frame line the printed map ends at, with
//! the sheet's margin (cream paper, labels, legend) outside it.
//!
//! The map is the largest region of pixels that are neither paper nor the scanner's white
//! background (found at quarter resolution, eroded
//! so labels and frame lines next to it come off); each scanline's outermost map pixel is
//! then refined at full resolution, and a straight line is fitted robustly to each side
//! (labels touching the frame and the corner ticks end up as outliers). The corners are the
//! sides' intersections.

use anyhow::{Result, bail};
use image::RgbImage;
use serde::{Deserialize, Serialize};

/// Downsampling factor of the coarse pass.
const COARSE: u32 = 4;
/// Erosion radius (coarse pixels) that separates labels and frame lines from the map.
const ERODE: usize = 2;
/// A side's outermost map pixel must have at least this many paper pixels outside it.
const PAPER_RUN: u32 = 6;
/// Samples this close to a side's ends (fraction of its length) are left out: corner ticks.
const END_MARGIN: f64 = 0.04;
/// Inlier distance of the line fit, pixels.
const INLIER_PX: f64 = 1.5;
/// Least fraction of a side's samples on its line: bright bare rock along a side reads as
/// paper and pulls samples inwards, but the frame stays the largest straight set. (The scans
/// aren't always rectangular, so sides are fitted on their own; `histmap-georef` checks the
/// corners' aspect against the graticule's.)
const MIN_INLIERS: f64 = 0.25;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Neatline {
    /// Image pixel positions of the corners: north-west, north-east, south-west, south-east.
    pub corners: [[f64; 2]; 4],
    /// Per side (west, east, north, south): fraction of samples on the fitted line and their
    /// RMS distance from it (pixels).
    pub inliers: [f64; 4],
    pub rms: [f64; 4],
}

/// Typical paper colour: the median of the bright pixels that aren't the scanner's white
/// background (the margins are the largest such area; the map's highlights are bare paper
/// too).
fn paper_colour(img: &RgbImage) -> Option<[i32; 3]> {
    let (w, h) = img.dimensions();
    let mut ch: [Vec<u8>; 3] = Default::default();
    for y in (0..h).step_by(7) {
        for x in (0..w).step_by(7) {
            let p = img.get_pixel(x, y).0;
            if p.iter().map(|&v| v as u32).sum::<u32>() > 600 && !p.iter().all(|&v| v >= 235) {
                for c in 0..3 {
                    ch[c].push(p[c]);
                }
            }
        }
    }
    if ch[0].len() < 100 {
        return None;
    }
    Some(std::array::from_fn(|c| {
        ch[c].sort_unstable();
        ch[c][ch[c].len() / 2] as i32
    }))
}

pub fn detect(img: &RgbImage) -> Result<Neatline> {
    let Some(paper) = paper_colour(img) else { bail!("no paper in the scan") };
    // Paper, or the scanner's white background around it.
    let is_paper = |x: u32, y: u32| {
        let p = img.get_pixel(x, y).0;
        p.iter().all(|&v| v >= 235)
            || ((p[0] as i32 - paper[0]).abs() <= 30 && (p[1] as i32 - paper[1]).abs() <= 30 && (p[2] as i32 - paper[2]).abs() <= 35)
    };
    let (w, h) = img.dimensions();
    let (cw, ch) = ((w / COARSE) as usize, (h / COARSE) as usize);
    // Coarse non-paper mask: a cell is map if most of its pixels aren't paper.
    let mut map = vec![false; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let mut n = 0;
            for dy in 0..COARSE {
                for dx in 0..COARSE {
                    n += !is_paper(cx as u32 * COARSE + dx, cy as u32 * COARSE + dy) as u32;
                }
            }
            map[cy * cw + cx] = n * 2 >= COARSE * COARSE;
        }
    }
    let eroded = morph(&map, cw, ch, ERODE, false);
    let main = largest_component(&eroded, cw, ch);
    let region = morph(&main, cw, ch, ERODE, true);

    // Outermost map pixel of each coarse row/column, refined at full resolution.
    let paper_run = |x: i64, y: i64, dx: i64, dy: i64| (1..=PAPER_RUN as i64).all(|k| {
        let (px, py) = (x + k * dx, y + k * dy);
        px < 0 || py < 0 || px >= w as i64 || py >= h as i64 || is_paper(px as u32, py as u32)
    });
    let refine = |coarse: i64, along: i64, outward: i64, vertical_side: bool| -> Option<f64> {
        // Walk inwards from just outside the coarse edge; the first non-paper pixel with paper
        // outside it is the edge.
        let span = 4 * COARSE as i64;
        for k in 0..2 * span {
            let pos = coarse + outward * (span - k);
            let (x, y) = if vertical_side { (pos, along) } else { (along, pos) };
            if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
                continue;
            }
            let (dx, dy) = if vertical_side { (outward, 0) } else { (0, outward) };
            if !is_paper(x as u32, y as u32) && paper_run(x, y, dx, dy) {
                return Some(pos as f64);
            }
        }
        None
    };
    let c = COARSE as i64;
    let mut sides: [Vec<(f64, f64)>; 4] = Default::default();
    for cy in 0..ch {
        let row = &region[cy * cw..(cy + 1) * cw];
        let (Some(x0), Some(x1)) = (row.iter().position(|&m| m), row.iter().rposition(|&m| m)) else { continue };
        let y = cy as i64 * c + c / 2;
        if let Some(x) = refine(x0 as i64 * c, y, -1, true) {
            sides[0].push((y as f64, x));
        }
        if let Some(x) = refine(x1 as i64 * c + c - 1, y, 1, true) {
            sides[1].push((y as f64, x));
        }
    }
    for cx in 0..cw {
        let col = |cy: usize| region[cy * cw + cx];
        let (Some(y0), Some(y1)) = ((0..ch).find(|&cy| col(cy)), (0..ch).rev().find(|&cy| col(cy))) else { continue };
        let x = cx as i64 * c + c / 2;
        if let Some(y) = refine(y0 as i64 * c, x, -1, false) {
            sides[2].push((x as f64, y));
        }
        if let Some(y) = refine(y1 as i64 * c + c - 1, x, 1, false) {
            sides[3].push((x as f64, y));
        }
    }
    // The map spans the sides' common range; leave its ends (corner ticks) out.
    let inner: Vec<Vec<(f64, f64)>> = sides
        .iter()
        .enumerate()
        .map(|(k, s)| {
            if s.len() < 50 {
                bail!("side {k}: only {} edge samples", s.len());
            }
            let (lo, hi) = (s.iter().map(|p| p.0).fold(f64::MAX, f64::min), s.iter().map(|p| p.0).fold(f64::MIN, f64::max));
            let m = (hi - lo) * END_MARGIN;
            Ok(s.iter().copied().filter(|p| p.0 > lo + m && p.0 < hi - m).collect())
        })
        .collect::<Result<_>>()?;
    let lines: Vec<(Line, f64, f64)> = inner.iter().map(|s| fit_line(s)).collect::<Result<_>>()?;
    for (k, l) in lines.iter().enumerate() {
        if l.1 < MIN_INLIERS {
            bail!("side {k}: only {:.0}% of the edge samples lie on a line", l.1 * 100.0);
        }
    }
    let corner = |vertical: &Line, horizontal: &Line| {
        // x = a1 y + b1, y = a2 x + b2.
        let x = (vertical.a * horizontal.b + vertical.b) / (1.0 - vertical.a * horizontal.a);
        [x, horizontal.a * x + horizontal.b]
    };
    let corners = [corner(&lines[0].0, &lines[2].0), corner(&lines[1].0, &lines[2].0), corner(&lines[0].0, &lines[3].0), corner(&lines[1].0, &lines[3].0)];
    let nl = Neatline { corners, inliers: std::array::from_fn(|k| lines[k].1), rms: std::array::from_fn(|k| lines[k].2) };
    Ok(nl)
}

/// `y = a x + b` (for the west and east sides x and y are swapped).
#[derive(Clone, Copy, Debug)]
struct Line {
    a: f64,
    b: f64,
}

/// RANSAC then least squares on the inliers; returns the line, inlier fraction and RMS.
fn fit_line(pts: &[(f64, f64)]) -> Result<(Line, f64, f64)> {
    if pts.len() < 20 {
        bail!("too few edge samples");
    }
    let dist = |l: &Line, p: &(f64, f64)| (p.1 - (l.a * p.0 + l.b)).abs() / (1.0 + l.a * l.a).sqrt();
    let lsq = |idx: &[&(f64, f64)]| -> Line {
        let n = idx.len() as f64;
        let (sx, sy) = idx.iter().fold((0.0, 0.0), |(sx, sy), p| (sx + p.0, sy + p.1));
        let (mx, my) = (sx / n, sy / n);
        let (sxx, sxy) = idx.iter().fold((0.0, 0.0), |(a, b), p| (a + (p.0 - mx).powi(2), b + (p.0 - mx) * (p.1 - my)));
        let a = if sxx > 0.0 { sxy / sxx } else { 0.0 };
        Line { a, b: my - a * mx }
    };
    // Deterministic sampling.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let mut best = (0, Line { a: 0.0, b: pts[0].1 });
    for _ in 0..400 {
        let (p, q) = (pts[next(pts.len())], pts[next(pts.len())]);
        if (q.0 - p.0).abs() < 100.0 {
            continue;
        }
        let a = (q.1 - p.1) / (q.0 - p.0);
        let l = Line { a, b: p.1 - a * p.0 };
        let n = pts.iter().filter(|p| dist(&l, p) <= 2.0 * INLIER_PX).count();
        if n > best.0 {
            best = (n, l);
        }
    }
    let mut line = best.1;
    for _ in 0..3 {
        let inl: Vec<&(f64, f64)> = pts.iter().filter(|p| dist(&line, p) <= INLIER_PX).collect();
        if inl.len() < 10 {
            bail!("no line through the edge samples");
        }
        line = lsq(&inl);
    }
    let inl: Vec<f64> = pts.iter().map(|p| dist(&line, p)).filter(|&d| d <= INLIER_PX).collect();
    let rms = (inl.iter().map(|d| d * d).sum::<f64>() / inl.len().max(1) as f64).sqrt();
    Ok((line, inl.len() as f64 / pts.len() as f64, rms))
}

/// Square erosion (`grow` false) or dilation of a mask.
fn morph(m: &[bool], w: usize, h: usize, r: usize, grow: bool) -> Vec<bool> {
    // Separable: rows, then columns.
    let pass = |src: &[bool], horizontal: bool| -> Vec<bool> {
        let mut out = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let (lo, hi, at) = if horizontal { (x.saturating_sub(r), (x + r).min(w - 1), y) } else { (y.saturating_sub(r), (y + r).min(h - 1), x) };
                let get = |k: usize| if horizontal { src[at * w + k] } else { src[k * w + at] };
                out[y * w + x] = if grow { (lo..=hi).any(get) } else { (lo..=hi).all(get) };
            }
        }
        out
    };
    pass(&pass(m, true), false)
}

/// The largest 4-connected set of `true` cells.
fn largest_component(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut label = vec![0u32; w * h];
    let (mut best, mut best_size, mut next) = (0, 0, 0);
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !m[start] || label[start] != 0 {
            continue;
        }
        next += 1;
        let mut size = 0;
        label[start] = next;
        stack.push(start);
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if m[j] && label[j] == 0 {
                    label[j] = next;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        if size > best_size {
            (best, best_size) = (next, size);
        }
    }
    label.iter().map(|&l| l == best && best != 0).collect()
}

/// For a sheet whose printed map stops short of its frame (the county boundary runs through
/// it and the rest is left blank): finds the frame line itself on the blank paper for the one
/// side that makes the corners' aspect `want`. The candidate positions are within
/// `REPAIR_PX` of where the aspect puts that side; the one where a thin dark line runs along
/// most of the side wins.
pub fn repair(img: &RgbImage, nl: &Neatline, want: f64) -> Option<Neatline> {
    let (w, h) = img.dimensions();
    let grey = |x: f64, y: f64| -> f64 {
        if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
            return 255.0;
        }
        let p = img.get_pixel(x as u32, y as u32).0;
        0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64
    };
    type P = [f64; 2];
    let sub = |a: P, b: P| [a[0] - b[0], a[1] - b[1]];
    let len = |a: P| a[0].hypot(a[1]);
    let unit = |a: P| [a[0] / len(a), a[1] / len(a)];
    let along = |a: P, u: P, t: f64| [a[0] + u[0] * t, a[1] + u[1] * t];
    let [nw, ne, sw, se] = nl.corners;
    let (u_w, u_e, u_n, u_s) = (unit(sub(sw, nw)), unit(sub(se, ne)), unit(sub(ne, nw)), unit(sub(se, sw)));
    let width = (len(sub(ne, nw)) + len(sub(se, sw))) / 2.0;
    let height = (len(sub(sw, nw)) + len(sub(se, ne))) / 2.0;
    // Fraction of the segment a→b along which a thin dark line runs (normal `n`).
    let dark = |a: P, b: P, n: P| {
        let steps = (len(sub(b, a)) / 3.0) as usize;
        let hits = (0..steps)
            .filter(|&i| {
                let t = (i as f64 + 0.5) / steps as f64;
                let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                let g = (-1..=1).map(|k| grey(p[0] + n[0] * k as f64, p[1] + n[1] * k as f64)).fold(f64::MAX, f64::min);
                let side = grey(p[0] + n[0] * 5.0, p[1] + n[1] * 5.0).min(grey(p[0] - n[0] * 5.0, p[1] - n[1] * 5.0));
                g < 190.0 && g + 25.0 < side
            })
            .count();
        hits as f64 / steps.max(1) as f64
    };
    let mut best: Option<(f64, Neatline)> = None;
    for side in 0..4 {
        // Corners with this side moved to distance `d` from the opposite one.
        let place = |d: f64| -> [P; 4] {
            match side {
                0 => [along(ne, u_n, -d), ne, along(se, u_s, -d), se],
                1 => [nw, along(nw, u_n, d), sw, along(sw, u_s, d)],
                2 => [along(sw, u_w, -d), along(se, u_e, -d), sw, se],
                _ => [nw, ne, along(nw, u_w, d), along(ne, u_e, d)],
            }
        };
        let expect = if side < 2 { height * want } else { width / want };
        let mut found = (0.0, expect);
        let mut d = expect - REPAIR_PX;
        while d <= expect + REPAIR_PX {
            let c = place(d);
            let (a, b, n) = match side {
                0 => (c[0], c[2], u_n),
                1 => (c[1], c[3], u_n),
                2 => (c[0], c[1], u_w),
                _ => (c[2], c[3], u_w),
            };
            let f = dark(a, b, n);
            if f > found.0 {
                found = (f, d);
            }
            d += 0.5;
        }
        if found.0 >= 0.5 && best.as_ref().is_none_or(|b| found.0 > b.0) {
            best = Some((found.0, Neatline { corners: place(found.1), inliers: nl.inliers, rms: nl.rms }));
        }
    }
    best.map(|b| b.1)
}

/// How far from the aspect's prediction `repair` looks for a side (pixels; paper shrinks
/// unevenly, and the other sides' lengths are measured on partial maps).
const REPAIR_PX: f64 = 150.0;
