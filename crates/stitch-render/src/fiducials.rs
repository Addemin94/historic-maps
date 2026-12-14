//! Removes the fiducial star many plates carry: a bright mark near the image centre with
//! thin bright (often dashed) rays running out from it to the edges.
//!
//! Thin bright structures are isolated with a white top-hat (image minus its grey opening).
//! Strong straight lines among those pixels are found with a Hough transform; the star
//! centre is the point near the image middle that most of them pass through, and rays
//! are peaks of a radial angle histogram around it. Ray pixels are then pulled down
//! towards the opened image (which removes the bright line but keeps darker detail
//! underneath) and a small disk at the centre is inpainted.

use std::f64::consts::PI;

/// Grey erosion or dilation with a (2r+1)^2 square, separably.
fn morph(px: &[f32], w: usize, h: usize, r: usize, max: bool) -> Vec<f32> {
    let pick = |a: f32, b: f32| if max { a.max(b) } else { a.min(b) };
    let mut tmp = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(r), (x + r).min(w - 1));
            tmp[y * w + x] = (x0..=x1).map(|xx| px[y * w + xx]).reduce(pick).unwrap();
        }
    }
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            out[y * w + x] = (y0..=y1).map(|yy| tmp[yy * w + x]).reduce(pick).unwrap();
        }
    }
    out
}

fn opening(px: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    morph(&morph(px, w, h, r, false), w, h, r, true)
}

/// Top-hat response (grey levels) of a candidate ray pixel.
const PT_MIN: f32 = 10.0;
/// Most share of top-hat responses around a candidate ray pixel (a ray alone gives ~0.3).
const QUIET: f32 = 0.45;

/// Mean over a (2r+1)^2 square.
fn box_mean(px: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(r), (x + r).min(w - 1));
            tmp[y * w + x] = (x0..=x1).map(|xx| px[y * w + xx]).sum::<f32>() / (x1 - x0 + 1) as f32;
        }
    }
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            out[y * w + x] = (y0..=y1).map(|yy| tmp[yy * w + x]).sum::<f32>() / (y1 - y0 + 1) as f32;
        }
    }
    out
}

/// How far from the image middle (fraction of the short side) the star may be.
const CENTRE_REACH: f64 = 0.2;

/// Half-width of the band cleaned along a ray, pixels.
const BAND: f64 = 2.5;

/// Votes above background (as a fraction of the short side) of a ray that proves a star.
const STRONG_RAY: f64 = 0.18;

/// Angle bins of the radial histogram (0.25°).
const BINS: usize = 1440;
/// Pixels this close to a candidate centre don't vote (their angle is meaningless).
const MIN_R: f64 = 12.0;

fn histogram(pts: &[(f32, f32)], cx: f64, cy: f64, bins: usize) -> Vec<f32> {
    let mut hist = vec![0.0f32; bins];
    for &(x, y) in pts {
        let (dx, dy) = (x as f64 - cx, y as f64 - cy);
        if dx * dx + dy * dy < MIN_R * MIN_R {
            continue;
        }
        let a = dy.atan2(dx).rem_euclid(std::f64::consts::TAU);
        hist[((a / std::f64::consts::TAU * bins as f64) as usize).min(bins - 1)] += 1.0;
    }
    hist
}

/// Lines (theta, rho, votes) through the points, by a standard Hough transform with the
/// origin at the image centre.
fn lines(pts: &[(f32, f32)], w: usize, h: usize) -> Vec<(f64, f64, f32)> {
    const THETAS: usize = 720;
    let (ox, oy) = (w as f64 / 2.0, h as f64 / 2.0);
    let rmax = ox.hypot(oy).ceil() as usize + 1;
    let nr = 2 * rmax + 1;
    let trig: Vec<(f64, f64)> = (0..THETAS).map(|t| (t as f64 * PI / THETAS as f64).sin_cos()).collect();
    let mut acc = vec![0.0f32; THETAS * nr];
    for &(x, y) in pts {
        let (dx, dy) = (x as f64 - ox, y as f64 - oy);
        for (t, &(s, c)) in trig.iter().enumerate() {
            // Split between the two nearest rho bins, so diagonals don't alias.
            let r = dx * c + dy * s + rmax as f64;
            let (r0, f) = (r.floor() as usize, (r - r.floor()) as f32);
            acc[t * nr + r0] += 1.0 - f;
            acc[t * nr + r0 + 1] += f;
        }
    }
    // Oriented texture (wave ripples, field furrows) raises a whole theta column; only what
    // stands out within its column counts.
    let reach = (0.3 * w.min(h) as f64) as usize;
    for t in 0..THETAS {
        let col = &mut acc[t * nr..(t + 1) * nr];
        let mut near: Vec<f32> = col[rmax - reach..=rmax + reach].to_vec();
        near.sort_by(f32::total_cmp);
        let bg = near[near.len() / 2];
        for v in col.iter_mut() {
            *v -= bg;
        }
    }
    let min_votes = (0.08 * w.min(h) as f64) as f32;
    let centre_reach = (CENTRE_REACH * 1.5 * w.min(h) as f64) as usize;
    let mut peaks = Vec::new();
    for t in 0..THETAS {
        // Only lines that can pass through the star (see `centre`) matter.
        for r in rmax - centre_reach..=rmax + centre_reach {
            let v = acc[t * nr + r];
            if v < min_votes {
                continue;
            }
            // Local maximum over ±1.5° and ±3 px (theta wraps with rho mirrored).
            let is_max = (-6i64..=6).all(|dt| {
                (-3i64..=3).all(|dr| {
                    let (mut tt, mut rr) = (t as i64 + dt, r as i64 + dr);
                    if tt < 0 || tt >= THETAS as i64 {
                        tt = tt.rem_euclid(THETAS as i64);
                        rr = nr as i64 - 1 - rr;
                    }
                    let o = acc[tt as usize * nr + rr.clamp(0, nr as i64 - 1) as usize];
                    (dt, dr) == (0, 0) || o < v || (o == v && (dt, dr) > (0, 0))
                })
            });
            if is_max {
                peaks.push((t as f64 * PI / THETAS as f64, r as f64 - rmax as f64, v));
            }
        }
    }
    peaks.sort_by(|a, b| b.2.total_cmp(&a.2));
    peaks.truncate(24);
    peaks
}

/// The star centre: the point near the image middle that most strong lines pass through.
fn centre(pts: &[(f32, f32)], w: usize, h: usize) -> Option<(f64, f64)> {
    let ls = lines(pts, w, h);
    let (ox, oy) = (w as f64 / 2.0, h as f64 / 2.0);
    let reach = CENTRE_REACH * w.min(h) as f64;
    let dist = |l: &(f64, f64, f32), x: f64, y: f64| ((x - ox) * l.0.cos() + (y - oy) * l.0.sin() - l.1).abs();
    // Rays through one point have distinct directions; a fan of near-parallel lines
    // (oriented texture) only counts once.
    let support = |x: f64, y: f64| {
        let mut best = [0.0f32; 18];
        for l in ls.iter().filter(|l| dist(l, x, y) < 2.5) {
            let k = ((l.0.to_degrees() / 10.0) as usize).min(17);
            best[k] = best[k].max(l.2);
        }
        best.iter().sum::<f32>()
    };
    let mut best: Option<(f32, f64, f64)> = None;
    for (i, a) in ls.iter().enumerate() {
        for b in &ls[i + 1..] {
            // Intersection of x cos a + y sin a = r (relative to the image centre).
            let det = (b.0 - a.0).sin();
            if det.abs() < 0.05 {
                continue;
            }
            let x = (a.1 * b.0.sin() - b.1 * a.0.sin()) / det + ox;
            let y = (b.1 * a.0.cos() - a.1 * b.0.cos()) / det + oy;
            if (x - ox).abs() > reach || (y - oy).abs() > reach {
                continue;
            }
            let s = support(x, y);
            if best.is_none_or(|b| s > b.0) {
                best = Some((s, x, y));
            }
        }
    }
    let (_, x, y) = best?;
    // Least-squares point of the lines through it.
    let near: Vec<_> = ls.iter().filter(|l| dist(l, x, y) < 3.0).collect();
    if near.len() < 3 {
        return None;
    }
    let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for l in &near {
        let (s, c) = l.0.sin_cos();
        let r = l.1 + ox * c + oy * s;
        (a11, a12, a22, b1, b2) = (a11 + c * c, a12 + c * s, a22 + s * s, b1 + c * r, b2 + s * r);
    }
    let det = a11 * a22 - a12 * a12;
    if det.abs() < 1e-9 {
        return Some((x, y));
    }
    Some(((a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det))
}

/// Detected star: centre and ray angles (radians, image coordinates, y down).
#[derive(Debug)]
pub struct Star {
    pub cx: f64,
    pub cy: f64,
    /// Angle and votes above background of each ray.
    pub rays: Vec<(f64, f32)>,
    /// Radius of the inpainted disk at the centre, if there was a centre mark.
    pub disk: Option<f64>,
}

/// Finds and removes the fiducial star in place. Returns what was removed, if anything.
pub fn remove(px: &mut [f32], w: usize, h: usize) -> Option<Star> {
    if w < 64 || h < 64 {
        return None;
    }
    let open = opening(px, w, h, 2);
    let th: Vec<f32> = px.iter().zip(&open).map(|(p, o)| p - o).collect();
    // Thin bright pixels in otherwise quiet surroundings (water, fields): on textured land
    // everything responds to the top-hat, so rays are only detected where they stand out.
    // "Busy" is the share of top-hat responses around a pixel, which a thin ray alone keeps
    // low. Isolated speckles (wave glitter, grain) are dropped by asking the 3x3 mean, which
    // a line keeps but a single bright pixel doesn't, to respond as well.
    let hits: Vec<f32> = th.iter().map(|&v| if v > PT_MIN { 1.0 } else { 0.0 }).collect();
    let busy = box_mean(&hits, w, h, 4);
    let near = box_mean(&th, w, h, 1);
    let pts: Vec<(f32, f32)> = (0..w * h)
        .filter(|&i| th[i] > PT_MIN && near[i] > 0.6 * PT_MIN && busy[i] < QUIET)
        .map(|i| ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5))
        .collect();
    if pts.len() < 200 {
        return None;
    }

    let short = w.min(h) as f64;
    let (cx, cy) = centre(&pts, w, h)?;

    // Rays: histogram bins standing well above their angular neighbourhood.
    let hist = histogram(&pts, cx, cy, BINS);
    let smooth: Vec<f32> = (0..BINS).map(|i| hist[(i + BINS - 1) % BINS] * 0.5 + hist[i] + hist[(i + 1) % BINS] * 0.5).collect();
    let min_votes = (0.04 * short) as f32;
    let mut rays = Vec::new();
    for i in 0..BINS {
        let v = smooth[i];
        let is_peak = (1..=3).all(|d| v >= smooth[(i + d) % BINS] && v > smooth[(i + BINS - d) % BINS]);
        if !is_peak {
            continue;
        }
        let mut around: Vec<f32> = (12..=40).flat_map(|d| [smooth[(i + d) % BINS], smooth[(i + BINS - d) % BINS]]).collect();
        around.sort_by(f32::total_cmp);
        let bg = around[around.len() / 2];
        if v - bg > min_votes && v > 2.0 * bg {
            rays.push(((i as f64 + 0.5) / BINS as f64 * std::f64::consts::TAU, v - bg));
        }
    }
    // A real star has several long, clear rays; weaker ones are only trusted alongside them.
    if rays.iter().filter(|r| r.1 > (STRONG_RAY * short) as f32).count() < 3 {
        return None;
    }

    // Rays don't quite meet in one point and aren't perfectly straight over the whole plate,
    // so each gets its own line fit: offset from the nominal ray = a + b * distance along it.
    let fits: Vec<(f64, f64, f64, f64)> = rays
        .iter()
        .map(|&(ang, _)| {
            let (s, c) = ang.sin_cos();
            let (mut sw, mut st, mut stt, mut sp, mut stp) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &(x, y) in &pts {
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                let (t, p) = (dx * c + dy * s, dy * c - dx * s);
                if t > MIN_R && p.abs() < 6.0 {
                    (sw, st, stt, sp, stp) = (sw + 1.0, st + t, stt + t * t, sp + p, stp + t * p);
                }
            }
            let det = sw * stt - st * st;
            let (a, b) = if sw >= 20.0 && det > 1e-6 { ((stt * sp - st * stp) / det, (sw * stp - st * sp) / det) } else { (0.0, 0.0) };
            (s, c, a.clamp(-4.0, 4.0), b.clamp(-0.02, 0.02))
        })
        .collect();
    // Signed offset from the nearest ray line and that ray's normal.
    let nearest = |x: f64, y: f64| {
        let (dx, dy) = (x - cx, y - cy);
        fits.iter()
            .filter_map(|&(s, c, a, b)| {
                let t = dx * c + dy * s;
                (t >= -2.0).then(|| (dy * c - dx * s - a - b * t, (-s, c)))
            })
            .min_by(|p, q| p.0.abs().total_cmp(&q.0.abs()))
    };
    let ray_dist = |x: f64, y: f64| nearest(x, y).map_or(f64::MAX, |n| n.0.abs());
    // How bright the rays are where they were detected. On busy land no more than a bit
    // over that is taken off, so bright detail under a ray survives.
    let mut strength: Vec<f32> = pts.iter().filter(|p| ray_dist(p.0 as f64, p.1 as f64) < 1.5).map(|p| th[p.1 as usize * w + p.0 as usize]).collect();
    strength.sort_by(f32::total_cmp);
    let cap = strength.get(strength.len() / 2).map_or(20.0, |m| m * 1.5);
    let mut busy_th: Vec<f32> = (0..w * h).step_by(7).filter(|&i| busy[i] >= QUIET).map(|i| th[i]).collect();
    busy_th.sort_by(f32::total_cmp);
    let busy_th = busy_th.get(busy_th.len() / 2).copied().unwrap_or(0.0);

    // Quiet areas: bridge the band by interpolating between its two sides. Busy areas:
    // take off only the top-hat excess over what the texture typically has.
    let orig = px.to_vec();
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
            let Some((p, (nx, ny))) = nearest(fx, fy) else { continue };
            if p.abs() > BAND {
                continue;
            }
            let i = y * w + x;
            if busy[i] < QUIET {
                let side = |d: f64| bilinear(&orig, w, h, fx + nx * (d - p) - 0.5, fy + ny * (d - p) - 0.5);
                let (a, b) = (side(BAND + 1.5), side(-BAND - 1.5));
                px[i] = b + (a - b) * ((p + BAND + 1.5) / (2.0 * BAND + 3.0)) as f32;
            } else {
                px[i] -= (th[i] - busy_th).clamp(0.0, cap);
            }
        }
    }
    // The centre mark itself, if there is a bright one.
    let r = 0.015 * short + 4.0;
    let (x0, y0) = ((cx - 4.0).max(0.0) as usize, (cy - 4.0).max(0.0) as usize);
    let blob: Vec<f32> = (y0..(y0 + 9).min(h)).flat_map(|y| (x0..(x0 + 9).min(w)).map(move |x| y * w + x)).map(|i| th[i]).collect();
    let disk = (blob.iter().filter(|&&v| v > PT_MIN).count() * 4 > blob.len()).then_some(r);
    if let Some(r) = disk {
        fill_disk(px, w, h, cx, cy, r);
    }
    Some(Star { cx, cy, rays, disk })
}

/// Inpaints a disk smoothly from its surroundings (Laplace fill by relaxation).
fn fill_disk(px: &mut [f32], w: usize, h: usize, cx: f64, cy: f64, r: f64) {
    let x0 = ((cx - r).floor().max(1.0)) as usize;
    let y0 = ((cy - r).floor().max(1.0)) as usize;
    let x1 = ((cx + r).ceil() as usize).min(w - 2);
    let y1 = ((cy + r).ceil() as usize).min(h - 2);
    let inside: Vec<usize> = (y0..=y1)
        .flat_map(|y| (x0..=x1).map(move |x| (x, y)))
        .filter(|&(x, y)| (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy) < r)
        .map(|(x, y)| y * w + x)
        .collect();
    if inside.is_empty() {
        return;
    }
    // Start from the mean of the ring just outside.
    let ring: Vec<f32> = (y0 - 1..=y1 + 1)
        .flat_map(|y| (x0 - 1..=x1 + 1).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let d = (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy);
            d >= r && d < r + 1.5
        })
        .map(|(x, y)| px[y * w + x])
        .collect();
    let start = ring.iter().sum::<f32>() / ring.len().max(1) as f32;
    for &i in &inside {
        px[i] = start;
    }
    for _ in 0..(4.0 * r) as usize * 4 {
        for &i in &inside {
            px[i] = (px[i - 1] + px[i + 1] + px[i - w] + px[i + w]) / 4.0;
        }
    }
}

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
