//! Finds plate frame remnants the trim left at the image edges: dark number strips with a
//! straight inner edge, and white corner marks. Sea can be as dark as a strip, so a strip
//! is recognised by its shape: a sharp dark-to-bright step at the same depth from the edge
//! along a long stretch, which coastlines don't have.

type EdgeIndex = Box<dyn Fn(usize, usize) -> usize>;

/// Frame remnant pixels, or `None` if the plate has none.
pub fn detect(px: &[f32], w: usize, h: usize) -> Option<Vec<bool>> {
    let mut frame = vec![false; w * h];
    let short = w.min(h);
    let reach = short * 12 / 100;
    let mut found = false;

    // Edges as (length, map from (position along, depth in) to pixel index).
    let edges: [(usize, EdgeIndex); 4] = [
        (w, Box::new(move |i, d| d * w + i)),
        (w, Box::new(move |i, d| (h - 1 - d) * w + i)),
        (h, Box::new(move |i, d| i * w + d)),
        (h, Box::new(move |i, d| i * w + w - 1 - d)),
    ];
    for (len, at) in &edges {
        let depth: Vec<Option<usize>> = (0..*len)
            .map(|i| {
                // A bright line right at the cut is common; look a few pixels in.
                let mut first: Vec<f32> = (0..4).map(|d| px[at(i, d)]).collect();
                first.sort_by(f32::total_cmp);
                let v0 = (first[1] + first[2]) / 2.0;
                if v0 > 70.0 {
                    return None;
                }
                // Strip edges are printed: dark to bright within one pixel.
                (2..reach).find(|&d| px[at(i, d)] - px[at(i, d - 1)] > 50.0 && px[at(i, d)] > v0 + 60.0)
            })
            .collect();
        // Median over a window, so digits printed inside a strip don't break it up.
        let smooth: Vec<Option<usize>> = (0..*len)
            .map(|i| {
                let mut v: Vec<usize> = (i.saturating_sub(7)..(i + 8).min(*len)).filter_map(|j| depth[j]).collect();
                if v.len() < 10 {
                    return None;
                }
                v.sort_unstable();
                Some(v[v.len() / 2])
            })
            .collect();
        // Runs of (nearly) constant depth.
        let mut i = 0;
        while i < *len {
            let Some(d0) = smooth[i] else {
                i += 1;
                continue;
            };
            let mut j = i;
            while j < *len && smooth[j].is_some_and(|d| d.abs_diff(d0) <= 1) {
                j += 1;
            }
            if j - i >= 40 {
                found = true;
                let dmax = smooth[i..j].iter().flatten().max().copied().unwrap_or(d0);
                for k in i.saturating_sub(6)..(j + 6).min(*len) {
                    for d in 0..(dmax + 3).min(reach) {
                        frame[at(k, d)] = true;
                    }
                }
            }
            i = j.max(i + 1);
        }
    }

    // White corner marks (and glare in corners, which is no loss): near-white pixels in a
    // small box at each corner, grown a little.
    let corner = short * 7 / 100;
    for (x0, y0) in [(0, 0), (w - corner, 0), (0, h - corner), (w - corner, h - corner)] {
        let hits: Vec<(usize, usize)> =
            (y0..y0 + corner).flat_map(|y| (x0..x0 + corner).map(move |x| (x, y))).filter(|&(x, y)| px[y * w + x] >= 225.0).collect();
        if hits.len() < 20 {
            continue;
        }
        found = true;
        for (x, y) in hits {
            for yy in y.saturating_sub(3)..(y + 4).min(h) {
                for xx in x.saturating_sub(3)..(x + 4).min(w) {
                    frame[yy * w + xx] = true;
                }
            }
        }
    }
    found.then_some(frame)
}

/// Chamfer (3-4) distance to the nearest `true` pixel, in pixels, capped at 255.
pub fn distance(mask: &[bool], w: usize, h: usize) -> Vec<u8> {
    const INF: u32 = 255 * 3;
    let mut d: Vec<u32> = mask.iter().map(|&m| if m { 0 } else { INF }).collect();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + 3);
            }
            if y > 0 {
                v = v.min(d[i - w] + 3);
                if x > 0 {
                    v = v.min(d[i - w - 1] + 4);
                }
                if x + 1 < w {
                    v = v.min(d[i - w + 1] + 4);
                }
            }
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w {
                v = v.min(d[i + 1] + 3);
            }
            if y + 1 < h {
                v = v.min(d[i + w] + 3);
                if x + 1 < w {
                    v = v.min(d[i + w + 1] + 4);
                }
                if x > 0 {
                    v = v.min(d[i + w - 1] + 4);
                }
            }
            d[i] = v;
        }
    }
    d.into_iter().map(|v| (v / 3).min(255) as u8).collect()
}
