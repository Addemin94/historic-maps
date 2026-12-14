//! Automatic detection of defective plates, and per-plate masks of the defective parts so
//! the rest of a plate stays usable.
//!
//! Each check looks for a defect that natural scenes (sea, fields, beaches, haze, the
//! camera's strong vignetting) don't produce, and the thresholds sit in clear gaps of the
//! metric distributions over all 1378 plates of `tjorn-1930` (1929 and 1930 flights):
//!
//! - **Blown-out regions**: near-white (mean >= 238), featureless 4 px cells, after a 3x3
//!   opening (drops fiducial lines, roads, bright roofs and rocks). A region inside the plate
//!   must be clipped (>= 80% of pixels at the scan's white point) and >= 100 grey levels
//!   brighter than its surroundings (true blobs 145-205, often with a dark halo; bright
//!   fields, sand and rock in high-contrast 1933-35 scans 17-62); one touching the edge (a
//!   light leak) must cover >= 3% of the plate and be >= 50% clipped. Reported if connected
//!   regions of at least 0.3% of the plate cover >= 1.5% (flagged plates 2.1-29%, the next
//!   0.65%), or if one lies wholly inside the plate (a white chemical blob rather than glare
//!   at an edge) and covers >= 0.3% (0.49% flagged, next 0.18%). Masked on such plates: every
//!   blown-out region of at least 0.05%, grown into the bright, smooth glow around it, plus
//!   the dark smooth halo around sharp-edged blobs, plus a margin. On other plates only white
//!   blobs inside the plate of at least 0.1% with dark surroundings are masked (bright rocks
//!   among bright rocks are not).
//! - **Clipped black**: regions of pure black (mean <= 4) covering >= 2% (an untrimmed scan
//!   border at 33%; dark water never clips: the next plate has 0.5%). Masked with a margin.
//! - **Washed out**: 32 px blocks whose darkest pixels are still bright (5th percentile >= 150)
//!   with a compressed range (95th - 5th <= 60); reported and masked if one connected region of
//!   them covers >= 45% of the plate (flagged 63-75%; light-leak edges and haze top out at 39%).
//! - **Veil step**: a straight, sharp step in the black level running across the whole
//!   plate (a fogged/double-exposed part with a straight boundary). The 10th-percentile
//!   brightness profile across the plate is computed in six strips; the step is the
//!   minimum over the strips of the jump at one position (after a 7-sample running median,
//!   so thin straight lines don't count), so coastlines (which wander) don't produce one.
//!   Reported and masked if >= 32 grey levels (flagged 34-92; plates without a defect <= 30).
//!   The bright side is masked (veil, fogged band), unless the dark side is a small strip
//!   with less fine detail (a frame remnant left at the edge) or clipped black.
//! - **Blur**: median ratio of the largest 1 px step to the 4 px gradient at the strongest
//!   edges. Plates in focus have 2.5-4.4 (one clearly defocused plate: 1.79); bad below 2.0.
//!   Edges next to blown-out regions are ignored (blob rims are soft).
//!
//! A plate is `bad` (left out entirely) if it is blurred or if less than `MIN_USABLE` of it
//! is left after masking; otherwise it stays in with its mask.
//!
//! Not detected: low contrast on its own (the lowest-contrast plates are open sea), strong
//! brightness gradients without clipping (vignetting, sun glint, haze), and dark damage
//! (indistinguishable from calm water in a single plate).

pub use engine::stitch::{Quality, QualityMetrics};
use image::GrayImage;

/// Cell size (pixels) for the blown-out / black checks.
const CELL: usize = 4;
/// Minimum mean of a blown-out cell.
const BLOWN_LEVEL: f32 = 238.0;
/// Maximum fine detail (mean |pixel - 3x3 mean|) of a blown-out cell.
const BLOWN_DETAIL: f32 = 1.2;
/// Maximum mean of a clipped-black cell.
const BLACK_LEVEL: f32 = 4.0;
/// Smallest region (fraction of the plate) counted as blown out / black.
const MIN_REGION: f64 = 0.003;
/// Smallest blown-out region (fraction of the plate) that is masked on a plate with a
/// blown-out defect.
const MIN_MASKED_REGION: f64 = 0.0005;
/// On other plates, a blown-out region inside the plate is masked if it is at least this
/// big (fraction of the plate).
const MIN_ISOLATED_BLOB: f64 = 0.001;
/// Pixels this close to the scan's white point (or at 250 and above) count as clipped...
const CLIP_MARGIN: f32 = 2.0;
/// ...and a white blob inside the plate is at least this clipped (blobs: 96-99%)...
const MIN_CLIPPED: f32 = 0.8;
/// ...and at least this much brighter than the median of its surroundings (blobs: 145-205;
/// bright fields among bright land in high-contrast 1933-35 scans: 17-62).
const MIN_BLOB_CONTRAST: f32 = 100.0;
/// A blown-out band touching the plate edge (light leak) covers at least this much of the
/// plate (leaks: 3-29%; bright fields at the edge: up to 2.3%)...
const MIN_BAND: f64 = 0.03;
/// ...and is largely clipped (leaks: about 50-80%, with their gradient).
const MIN_BAND_CLIPPED: f32 = 0.5;
/// Glow around blown-out regions that is masked with them: cells at least this bright...
const GLOW_LEVEL: f32 = 225.0;
/// ...and at most this detailed.
const GLOW_DETAIL: f32 = 1.5;
/// ...within this many region radii.
const GLOW_REACH: f64 = 1.0;
/// Dark halo around blobs: cells darker than this percentile of the plate's cells...
const HALO_PERCENTILE: f64 = 0.10;
/// ...with at most this much detail...
const HALO_DETAIL: f32 = 1.0;
/// ...within this many blob radii...
const HALO_REACH: f64 = 1.0;
/// ...beyond the blob's soft rim, this many cells wide.
const HALO_RIM: usize = 3;
/// Margin (cells) added around masked regions.
const MASK_MARGIN: usize = 3;
/// Block size (pixels) for the washed-out check.
const WASH_BLOCK: usize = 32;
/// Minimum 5th percentile of a washed-out block.
const WASH_DARK: f32 = 150.0;
/// Maximum 95th - 5th percentile of a washed-out block.
const WASH_RANGE: f32 = 60.0;
/// The dark side of a brightness step is masked instead of the bright side if it is at most
/// this fraction of the plate and flatter (a frame remnant at the edge).
const MAX_REMNANT: f64 = 0.25;
/// Strips across the plate for the veil-step check.
const VEIL_STRIPS: usize = 6;
/// Half distance (pixels) over which a veil step is measured.
const VEIL_HALF: usize = 6;

pub const MAX_BLOWN_FRAC: f64 = 0.015;
pub const MAX_BLOWN_SPOT: f64 = 0.003;
pub const MAX_BLACK_FRAC: f64 = 0.02;
pub const MAX_WASHED_FRAC: f64 = 0.45;
pub const MAX_VEIL_STEP: f64 = 32.0;
pub const MIN_EDGE_SHARPNESS: f64 = 2.0;
/// Plates with less than this fraction usable after masking are left out entirely.
pub const MIN_USABLE: f64 = 0.45;

/// One plate's assessment and its defect mask.
pub struct Assessment {
    pub quality: Quality,
    /// Same size as the image, 255 = usable, 0 = defect; `None` if nothing is masked.
    pub mask: Option<GrayImage>,
}

/// Assesses one trimmed plate scan.
pub fn assess(img: &GrayImage) -> Quality {
    assess_masked(img).quality
}

/// Assesses one trimmed plate scan and masks its defective parts.
pub fn assess_masked(img: &GrayImage) -> Assessment {
    let (metrics, defect) = measure(img);
    let masked = defect.iter().filter(|&&d| d).count();
    let masked_fraction = masked as f64 / defect.len().max(1) as f64;
    let (bad, reasons) = judge(&metrics, masked_fraction);
    let mask = (masked > 0).then(|| {
        GrayImage::from_raw(img.width(), img.height(), defect.iter().map(|&d| if d { 0 } else { 255 }).collect()).expect("mask size")
    });
    Assessment { quality: Quality { bad, reasons, metrics, masked_fraction }, mask }
}

/// Whether a plate with these metrics and this masked fraction is unusable, and every defect
/// found (masked ones too).
pub fn judge(m: &QualityMetrics, masked_fraction: f64) -> (bool, Vec<String>) {
    let pct = |f: f64| 100.0 * f;
    let mut r = Vec::new();
    let mut bad = false;
    if m.blown_frac >= MAX_BLOWN_FRAC {
        r.push(format!("blown-out region ({:.0}% of plate)", pct(m.blown_frac)));
    } else if m.blown_spot >= MAX_BLOWN_SPOT {
        r.push(format!("white blob ({:.1}% of plate)", pct(m.blown_spot)));
    }
    if m.black_frac >= MAX_BLACK_FRAC {
        r.push(format!("clipped black region ({:.0}% of plate)", pct(m.black_frac)));
    }
    if m.washed_frac >= MAX_WASHED_FRAC {
        r.push(format!("washed out ({:.0}% of plate)", pct(m.washed_frac)));
    }
    if m.veil_step >= MAX_VEIL_STEP {
        r.push(format!("straight brightness step across plate ({:.0} grey levels, {:.0}% on the bright side)", m.veil_step, pct(m.veil_frac)));
    }
    if m.edge_sharpness > 0.0 && m.edge_sharpness < MIN_EDGE_SHARPNESS {
        r.push(format!("blurred (edge sharpness {:.2})", m.edge_sharpness));
        bad = true;
    }
    if 1.0 - masked_fraction < MIN_USABLE {
        r.push(format!("too little usable after masking defects ({:.0}% left)", pct(1.0 - masked_fraction)));
        bad = true;
    }
    (bad, r)
}

/// Computes all metrics of one plate, and which pixels are defective.
fn measure(img: &GrayImage) -> (QualityMetrics, Vec<bool>) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w < 64 || h < 64 {
        return (QualityMetrics::default(), vec![false; w * h]);
    }
    let px: Vec<f32> = img.as_raw().iter().map(|&v| v as f32).collect();
    let smooth = box3(&px, w, h);
    let detail: Vec<f32> = px.iter().zip(&smooth).map(|(a, b)| (a - b).abs()).collect();

    let g = Grid::new(w, h, CELL);
    let mean = g.means(&px);
    let fine = g.means(&detail);
    let inside = g.interior(w.min(h));
    let n_inside = inside.iter().filter(|&&b| b).count().max(1) as f64;
    let border = dilate(&inside.iter().map(|b| !b).collect::<Vec<_>>(), g.w, g.h);
    // Defective cells (4 px).
    let mut defect = vec![false; g.w * g.h];

    let blown_raw: Vec<bool> = mean.iter().zip(&fine).map(|(&m, &d)| m >= BLOWN_LEVEL && d <= BLOWN_DETAIL).collect();
    let blown = opened(&blown_raw, &inside, g.w, g.h);
    let min_cells = MIN_REGION * n_inside;
    // Clipping: pixels at the scan's white point (its brightest cell; scans clip anywhere
    // from 244 to 255), or at 250 and above.
    let white = mean.iter().cloned().fold(0.0, f32::max);
    let clip_level = (white - CLIP_MARGIN).min(250.0);
    let clip = g.means(&px.iter().map(|&v| if v >= clip_level { 1.0 } else { 0.0 }).collect::<Vec<_>>());
    // A white blob inside the plate is clipped through and through and much brighter than
    // its surroundings (it usually has a dark halo); bright fields, sand and rock border on
    // bright land. A light leak at the edge is a big, mostly clipped band; bright fields at
    // the edge are smaller.
    let regions: Vec<Region> = components(&blown, &border, g.w, g.h)
        .into_iter()
        .filter(|r| {
            let n = r.cells.len() as f32;
            let clipped = r.cells.iter().map(|&i| clip[i]).sum::<f32>() / n;
            if r.touches {
                return n as f64 >= MIN_BAND * n_inside && clipped >= MIN_BAND_CLIPPED;
            }
            if clipped < MIN_CLIPPED {
                return false;
            }
            // Surroundings: 2-3 cells out, past the blob's soft rim.
            let near = grow(&r.cells, g.w, g.h, 1, |_| true);
            let mut skip = vec![false; g.w * g.h];
            near.iter().for_each(|&i| skip[i] = true);
            let mut ring: Vec<f32> = grow(&near, g.w, g.h, 2, |_| true).into_iter().filter(|&i| !skip[i]).map(|i| mean[i]).collect();
            let level = r.cells.iter().map(|&i| mean[i]).sum::<f32>() / n;
            level - percentile(&mut ring, 0.5) >= MIN_BLOB_CONTRAST
        })
        .collect();
    let blown_frac = regions.iter().filter(|r| r.cells.len() as f64 >= min_cells).map(|r| r.cells.len()).sum::<usize>() as f64 / n_inside;
    let blown_spot = regions.iter().filter(|r| !r.touches).map(|r| r.cells.len()).max().unwrap_or(0) as f64 / n_inside;
    let halo_level = {
        let mut v: Vec<f32> = mean.iter().zip(&inside).filter(|(_, b)| **b).map(|(m, _)| *m).collect();
        percentile(&mut v, HALO_PERCENTILE)
    };
    let blown_reported = blown_frac >= MAX_BLOWN_FRAC || blown_spot >= MAX_BLOWN_SPOT;
    let masked_region = |r: &Region| {
        let n = r.cells.len() as f64;
        if blown_reported { n >= MIN_MASKED_REGION * n_inside } else { !r.touches && n >= MIN_ISOLATED_BLOB * n_inside }
    };
    for r in regions.iter().filter(|r| masked_region(r)) {
        // The glow around it, within about the region's own radius.
        let radius = (r.cells.len() as f64 / std::f64::consts::PI).sqrt();
        let glow_reach = (GLOW_REACH * radius).ceil().max(3.0) as usize;
        let glow = grow(&r.cells, g.w, g.h, glow_reach, |i| mean[i] >= GLOW_LEVEL && fine[i] <= GLOW_DETAIL);
        let mut cells = glow.clone();
        // Sharp-edged blobs (chemical damage) have dark halos; light leaks fade out in a glow
        // and often border on dark sea, which must stay.
        if glow.len() * 2 < r.cells.len() * 3 {
            let reach = (HALO_REACH * radius).ceil().max(3.0) as usize;
            // Start past the blob's soft rim, which is neither bright nor dark.
            let rim = grow(&glow, g.w, g.h, HALO_RIM, |_| true);
            cells = grow(&rim, g.w, g.h, reach, |i| mean[i] <= halo_level && fine[i] <= HALO_DETAIL);
        }
        for i in cells {
            defect[i] = true;
        }
    }

    let black_cells = |i: usize| mean[i] <= BLACK_LEVEL;
    let black = opened(&(0..g.w * g.h).map(black_cells).collect::<Vec<_>>(), &inside, g.w, g.h);
    let black_regions: Vec<Region> = components(&black, &border, g.w, g.h).into_iter().filter(|r| r.cells.len() as f64 >= min_cells).collect();
    let black_frac = black_regions.iter().map(|r| r.cells.len()).sum::<usize>() as f64 / n_inside;
    for r in black_regions.iter().filter(|_| black_frac >= MAX_BLACK_FRAC) {
        // Grown to the plate edge, which the interior leaves out.
        for i in grow(&r.cells, g.w, g.h, usize::MAX, |i| mean[i] <= BLACK_LEVEL + 6.0) {
            defect[i] = true;
        }
    }

    let (washed_frac, washed_blocks) = washed(&px, w, h);
    if washed_frac >= MAX_WASHED_FRAC {
        let k = WASH_BLOCK / CELL;
        for (bx, by) in washed_blocks {
            for gy in by * k..((by + 1) * k).min(g.h) {
                for gx in bx * k..((bx + 1) * k).min(g.w) {
                    defect[gy * g.w + gx] = true;
                }
            }
        }
    }

    for _ in 0..MASK_MARGIN {
        defect = dilate(&defect, g.w, g.h);
    }
    let mut out: Vec<bool> = (0..w * h).map(|i| defect[((i / w) / CELL).min(g.h - 1) * g.w + ((i % w) / CELL).min(g.w - 1)]).collect();

    let step = veil(&px, w, h);
    if step.step >= MAX_VEIL_STEP {
        // The defect is the bright side (a veil, a fogged band), unless the dark side is a
        // small strip with less fine detail (a frame remnant left at the edge) or clipped
        // black (an untrimmed scan border).
        let pad = VEIL_HALF + 2;
        let t_of = |x: usize, y: usize| if step.vertical { x } else { y };
        let on_bright = |t: usize| if step.bright_after { t + pad >= step.pos } else { t <= step.pos + pad };
        let on_dark = |t: usize| if step.bright_after { t <= step.pos + pad } else { t + pad >= step.pos };
        let (mut sum, mut n) = ([0f64; 2], [0usize; 2]);
        let (mut dark, mut clipped) = (0usize, 0usize);
        for y in 0..h {
            for x in 0..w {
                let t = t_of(x, y);
                if on_dark(t) {
                    dark += 1;
                    clipped += usize::from(px[y * w + x] <= BLACK_LEVEL);
                }
                // Away from the step itself.
                if t + 2 * pad < step.pos || t > step.pos + 2 * pad {
                    let k = usize::from(on_bright(t));
                    sum[k] += detail[y * w + x] as f64;
                    n[k] += 1;
                }
            }
        }
        let (dark_detail, bright_detail) = (sum[0] / n[0].max(1) as f64, sum[1] / n[1].max(1) as f64);
        let mask_dark = (dark as f64) < MAX_REMNANT * (w * h) as f64 && dark_detail < bright_detail || clipped as f64 >= 0.3 * dark as f64;
        let masked_side = |t: usize| if mask_dark { on_dark(t) } else { on_bright(t) };
        for y in 0..h {
            for x in 0..w {
                if masked_side(t_of(x, y)) {
                    out[y * w + x] = true;
                }
            }
        }
    }

    // Pixels near blown-out cells don't count as edges for the blur check.
    let mut near_blown = blown_raw.clone();
    for _ in 0..3 {
        near_blown = dilate(&near_blown, g.w, g.h);
    }
    let metrics = QualityMetrics {
        blown_frac,
        blown_spot,
        black_frac,
        washed_frac,
        veil_step: step.step,
        veil_frac: step.frac,
        edge_sharpness: edge_sharpness(&px, &smooth, w, h, |x, y| g.at(x, y).is_some_and(|i| near_blown[i])),
        contrast: contrast(&px, w, h),
    };
    (metrics, out)
}

/// Cells reachable from `seeds` (8-connected) through cells where `ok` holds, at most `reach`
/// steps away; includes the seeds.
fn grow(seeds: &[usize], w: usize, h: usize, reach: usize, ok: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut dist = vec![usize::MAX; w * h];
    let mut queue = std::collections::VecDeque::new();
    for &s in seeds {
        dist[s] = 0;
        queue.push_back(s);
    }
    let mut out = seeds.to_vec();
    while let Some(i) = queue.pop_front() {
        if dist[i] >= reach {
            continue;
        }
        let (x, y) = ((i % w) as isize, (i / w) as isize);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (xx, yy) = (x + dx, y + dy);
                if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                    continue;
                }
                let j = yy as usize * w + xx as usize;
                if dist[j] == usize::MAX && ok(j) {
                    dist[j] = dist[i] + 1;
                    out.push(j);
                    queue.push_back(j);
                }
            }
        }
    }
    out
}

/// A grid of square cells over the image (partial cells at the right/bottom are dropped).
struct Grid {
    c: usize,
    w: usize,
    h: usize,
    /// Image width, pixels.
    iw: usize,
}

impl Grid {
    fn new(w: usize, h: usize, c: usize) -> Self {
        Self { c, w: w / c, h: h / c, iw: w }
    }

    fn means(&self, px: &[f32]) -> Vec<f32> {
        let iw = self.iw;
        let mut out = vec![0f32; self.w * self.h];
        for gy in 0..self.h {
            for y in gy * self.c..(gy + 1) * self.c {
                let row = &px[y * iw..y * iw + self.w * self.c];
                for (gx, chunk) in row.chunks_exact(self.c).enumerate() {
                    out[gy * self.w + gx] += chunk.iter().sum::<f32>();
                }
            }
        }
        let n = (self.c * self.c) as f32;
        out.iter_mut().for_each(|v| *v /= n);
        out
    }

    fn at(&self, x: usize, y: usize) -> Option<usize> {
        let (gx, gy) = (x / self.c, y / self.c);
        (gx < self.w && gy < self.h).then_some(gy * self.w + gx)
    }

    /// Cells away from the plate edge (4% of the short side) and corners (8%), where frame
    /// remnants (number strips, corner marks) live.
    fn interior(&self, short: usize) -> Vec<bool> {
        let s = short as f64 / self.c as f64;
        let b = ((s * 0.04).round() as usize).max(1);
        let k = (s * 0.08).round() as usize;
        let mut m = vec![false; self.w * self.h];
        for y in b..self.h.saturating_sub(b) {
            for x in b..self.w.saturating_sub(b) {
                let in_corner = (x < k || x >= self.w.saturating_sub(k)) && (y < k || y >= self.h.saturating_sub(k));
                m[y * self.w + x] = !in_corner;
            }
        }
        m
    }
}

/// 3x3 box mean with replicated edges.
fn box3(px: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (a, b) = (x.saturating_sub(1), (x + 1).min(w - 1));
            tmp[y * w + x] = px[y * w + a] + px[y * w + x] + px[y * w + b];
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        let (a, b) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            out[y * w + x] = (tmp[a * w + x] + tmp[y * w + x] + tmp[b * w + x]) / 9.0;
        }
    }
    out
}

fn erode(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    morph(m, w, h, true)
}

fn dilate(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    morph(m, w, h, false)
}

/// 3x3 erosion (`all`) or dilation; outside the grid counts as `false`.
fn morph(m: &[bool], w: usize, h: usize, all: bool) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let mut v = all;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (xx, yy) = (x + dx, y + dy);
                    let s = xx >= 0 && yy >= 0 && xx < w as isize && yy < h as isize && m[yy as usize * w + xx as usize];
                    v = if all { v && s } else { v || s };
                }
            }
            out[y as usize * w + x as usize] = v;
        }
    }
    out
}

/// Morphological opening (removes features narrower than 3 cells), restricted to `inside`.
fn opened(m: &[bool], inside: &[bool], w: usize, h: usize) -> Vec<bool> {
    dilate(&erode(m, w, h), w, h).iter().zip(inside).map(|(&a, &b)| a && b).collect()
}

/// A connected region of grid cells.
struct Region {
    cells: Vec<usize>,
    /// Whether it touches the `border` cells.
    touches: bool,
}

/// 8-connected components of `m`.
fn components(m: &[bool], border: &[bool], w: usize, h: usize) -> Vec<Region> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !m[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut r = Region { cells: Vec::new(), touches: false };
        while let Some(i) = stack.pop() {
            r.cells.push(i);
            r.touches |= border[i];
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                        continue;
                    }
                    let j = yy as usize * w + xx as usize;
                    if m[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        out.push(r);
    }
    out
}

/// Percentile (linear interpolation, like numpy's default); sorts `v`.
fn percentile(v: &mut [f32], q: f64) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable_by(f32::total_cmp);
    let pos = q * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let t = (pos - lo as f64) as f32;
    v[lo] + (v[hi] - v[lo]) * t
}

/// Largest connected region of washed-out blocks: (fraction of all blocks, its blocks as
/// (column, row)).
fn washed(px: &[f32], w: usize, h: usize) -> (f64, Vec<(usize, usize)>) {
    let (bw, bh) = (w / WASH_BLOCK, h / WASH_BLOCK);
    if bw == 0 || bh == 0 {
        return (0.0, Vec::new());
    }
    let mut mask = vec![false; bw * bh];
    let mut buf = Vec::with_capacity(WASH_BLOCK * WASH_BLOCK);
    for by in 0..bh {
        for bx in 0..bw {
            buf.clear();
            for y in by * WASH_BLOCK..(by + 1) * WASH_BLOCK {
                buf.extend_from_slice(&px[y * w + bx * WASH_BLOCK..y * w + (bx + 1) * WASH_BLOCK]);
            }
            let p5 = percentile(&mut buf, 0.05);
            let p95 = percentile(&mut buf, 0.95);
            mask[by * bw + bx] = p5 >= WASH_DARK && p95 - p5 <= WASH_RANGE;
        }
    }
    let none = vec![false; bw * bh];
    let largest = components(&mask, &none, bw, bh).into_iter().max_by_key(|r| r.cells.len()).map(|r| r.cells).unwrap_or_default();
    (largest.len() as f64 / (bw * bh) as f64, largest.iter().map(|&i| (i % bw, i / bw)).collect())
}

/// A straight black-level step across the plate.
#[derive(Clone, Copy, Debug, Default)]
struct Step {
    /// Grey levels.
    step: f64,
    /// Fraction of the plate on the bright side.
    frac: f64,
    /// Position (pixels) along the profile: x if `vertical`, else y.
    pos: usize,
    /// The boundary runs top to bottom.
    vertical: bool,
    /// The bright side is at larger x (or y).
    bright_after: bool,
}

/// Strongest straight black-level step across the plate, in either direction.
fn veil(px: &[f32], w: usize, h: usize) -> Step {
    let margin = (w.min(h) as f64 * 0.06) as usize;
    // Boundary running top to bottom: profile along x, strips of rows.
    let v = Step { vertical: true, ..veil_dir(|along, across| px[across * w + along], w, h, margin) };
    // Boundary running left to right: profile along y, strips of columns.
    let hz = veil_dir(|along, across| px[along * w + across], h, w, margin);
    if v.step >= hz.step { v } else { hz }
}

fn veil_dir(at: impl Fn(usize, usize) -> f32, along: usize, across: usize, margin: usize) -> Step {
    if across <= 2 * margin + VEIL_STRIPS || along <= 2 * (margin + VEIL_HALF) {
        return Step::default();
    }
    // Strips of (nearly) equal size, like numpy's array_split.
    let rows: Vec<usize> = (margin..across - margin).collect();
    let (q, r) = (rows.len() / VEIL_STRIPS, rows.len() % VEIL_STRIPS);
    let mut profiles = Vec::with_capacity(VEIL_STRIPS);
    let mut start = 0;
    let mut col = Vec::new();
    for k in 0..VEIL_STRIPS {
        let len = q + usize::from(k < r);
        let strip = &rows[start..start + len];
        start += len;
        let raw: Vec<f32> = (0..along)
            .map(|i| {
                col.clear();
                col.extend(strip.iter().map(|&j| at(i, j)));
                percentile(&mut col, 0.10)
            })
            .collect();
        // 7-sample running median: removes thin straight lines (fiducial rays, roads,
        // scratches) but keeps steps sharp.
        let mut window = Vec::with_capacity(7);
        let filtered: Vec<f32> = (0..along)
            .map(|i| {
                window.clear();
                window.extend((i.saturating_sub(3)..(i + 4).min(along)).map(|j| raw[j]));
                percentile(&mut window, 0.5)
            })
            .collect();
        profiles.push(filtered);
    }
    let mut best = Step::default();
    for x in margin + VEIL_HALF..along - margin - VEIL_HALF {
        let jumps: Vec<f32> = profiles.iter().map(|p| p[x + VEIL_HALF] - p[x - VEIL_HALF]).collect();
        for sign in [1.0f32, -1.0] {
            let step = jumps.iter().map(|j| sign * j).fold(f32::INFINITY, f32::min) as f64;
            if step <= 0.0 {
                continue;
            }
            let frac = if sign > 0.0 { (along - x) as f64 / along as f64 } else { x as f64 / along as f64 };
            if step > best.step || (step == best.step && frac > best.frac) {
                best = Step { step, frac, pos: x, vertical: false, bright_after: sign > 0.0 };
            }
        }
    }
    best
}

/// Median ratio of the largest 1 px step to the mean gradient over 4 px, at the 1% strongest
/// (4 px) gradients away from the plate edge and from `skip`ped pixels. 0 if there are too few
/// edges to tell.
fn edge_sharpness(px: &[f32], smooth: &[f32], w: usize, h: usize, skip: impl Fn(usize, usize) -> bool) -> f64 {
    let m = (w.min(h) as f64 * 0.08) as usize;
    let mut coarse = Vec::new();
    let mut fine = Vec::new();
    for y in m..h - m {
        for x in m..w - m {
            if skip(x, y) {
                continue;
            }
            for (dx, dy) in [(1, 0), (0, 1)] {
                let (x4, y4) = (x + 4 * dx, y + 4 * dy);
                if x4 >= w - m || y4 >= h - m {
                    continue;
                }
                let g = (smooth[y4 * w + x4] - smooth[y * w + x]).abs() / 4.0;
                let f = (0..4)
                    .map(|k| {
                        let (xa, ya) = (x + k * dx, y + k * dy);
                        (px[(ya + dy) * w + xa + dx] - px[ya * w + xa]).abs()
                    })
                    .fold(0.0f32, f32::max);
                coarse.push(g);
                fine.push(f);
            }
        }
    }
    if coarse.is_empty() {
        return 0.0;
    }
    let threshold = percentile(&mut coarse.clone(), 0.99).max(3.0);
    let mut ratios: Vec<f32> = coarse.iter().zip(&fine).filter(|(g, _)| **g >= threshold).map(|(g, f)| f / g).collect();
    if ratios.len() < 50 {
        return 0.0;
    }
    percentile(&mut ratios, 0.5) as f64
}

/// 98th - 2nd percentile of 16 px block means away from the edges.
fn contrast(px: &[f32], w: usize, h: usize) -> f64 {
    let g = Grid::new(w, h, 16);
    let inside = g.interior(w.min(h));
    let mut v: Vec<f32> = g.means(px).into_iter().zip(&inside).filter(|(_, b)| **b).map(|(m, _)| m).collect();
    if v.is_empty() {
        return 0.0;
    }
    let lo = percentile(&mut v, 0.02);
    let hi = percentile(&mut v, 0.98);
    (hi - lo) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random numbers in 0..1.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// Land-like texture: fields/forest blobs at a few scales plus film grain, mean ~120.
    fn texture(w: u32, h: u32, seed: u64) -> Vec<f32> {
        let mut rng = Lcg(seed);
        let mut px = vec![120.0f32; (w * h) as usize];
        for (cell, amp) in [(48u32, 40.0f32), (16, 25.0), (5, 18.0)] {
            let (cw, ch) = (w / cell + 2, h / cell + 2);
            let field: Vec<f32> = (0..cw * ch).map(|_| rng.next() * 2.0 - 1.0).collect();
            for y in 0..h {
                for x in 0..w {
                    px[(y * w + x) as usize] += amp * field[((y / cell) * cw + x / cell) as usize];
                }
            }
        }
        for v in px.iter_mut() {
            *v += (rng.next() - 0.5) * 12.0;
        }
        px
    }

    fn to_image(px: &[f32], w: u32, h: u32) -> GrayImage {
        GrayImage::from_raw(w, h, px.iter().map(|v| v.clamp(0.0, 255.0).round() as u8).collect()).unwrap()
    }

    #[test]
    fn normal_texture_is_ok() {
        let (w, h) = (600, 400);
        let a = assess_masked(&to_image(&texture(w, h, 1), w, h));
        let q = &a.quality;
        assert!(!q.bad && q.reasons.is_empty() && a.mask.is_none(), "{q:?}");
        assert!(q.metrics.edge_sharpness > MIN_EDGE_SHARPNESS, "{q:?}");
    }

    #[test]
    fn blown_out_blob_is_masked() {
        let (w, h) = (600, 600);
        let mut px = texture(w, h, 2);
        // A saturated blob covering ~1/8 of the plate, like mO_30_n4_278.
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = ((x as f32 - 170.0) / 120.0, (y as f32 - 180.0) / 140.0);
                if dx * dx + dy * dy < 1.0 {
                    px[(y * w + x) as usize] = 255.0;
                }
            }
        }
        let a = assess_masked(&to_image(&px, w, h));
        let q = &a.quality;
        assert!(q.reasons.iter().any(|r| r.starts_with("blown-out")), "{q:?}");
        // Masked (blob ~14% plus a margin), the rest stays usable.
        assert!(!q.bad && q.masked_fraction > 0.14 && q.masked_fraction < 0.25, "{q:?}");
        let m = a.mask.unwrap();
        assert_eq!(m.get_pixel(170, 180)[0], 0);
        assert_eq!(m.get_pixel(170, 180 + 140 + 6)[0], 0, "margin");
        assert_eq!(m.get_pixel(450, 450)[0], 255);
    }

    #[test]
    fn small_bright_features_are_ok() {
        let (w, h) = (600, 600);
        let mut px = texture(w, h, 3);
        // Thin white lines (fiducial rays, roads) and small white rocks/roofs.
        for i in 0..w {
            px[(300 * w + i) as usize] = 255.0;
            px[(i * w + 300) as usize] = 255.0;
            px[(i * w + i) as usize] = 255.0;
        }
        for (cx, cy) in [(100, 100), (450, 200), (200, 480), (500, 500)] {
            for y in cy - 4..cy + 4 {
                for x in cx - 4..cx + 4 {
                    px[(y * w + x) as usize] = 255.0;
                }
            }
        }
        let a = assess_masked(&to_image(&px, w, h));
        assert!(!a.quality.bad && a.quality.reasons.is_empty() && a.mask.is_none(), "{:?}", a.quality);
    }

    #[test]
    fn bright_field_among_bright_land_is_ok() {
        let (w, h) = (600, 600);
        let mut px: Vec<f32> = texture(w, h, 10).iter().map(|v| v + 60.0).collect();
        let mut rng = Lcg(11);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if (200..320).contains(&x) && (250..330).contains(&y) {
                    // A bright, smooth field just below the clip level...
                    px[i] = 244.0 + rng.next() * 4.0;
                } else if (440..446).contains(&x) && (100..106).contains(&y) {
                    // ...in a scan that clips at 255 elsewhere (a small white roof).
                    px[i] = 255.0;
                }
            }
        }
        let a = assess_masked(&to_image(&px, w, h));
        assert!(a.quality.reasons.iter().all(|r| !r.starts_with("blown") && !r.starts_with("white blob")), "{:?}", a.quality);
        assert!(a.mask.is_none(), "{:?}", a.quality);
    }

    #[test]
    fn mostly_dark_water_with_islands_is_ok() {
        let (w, h) = (600, 600);
        let land = texture(w, h, 4);
        let mut rng = Lcg(5);
        let islands = [(150.0, 140.0, 60.0), (420.0, 200.0, 45.0), (300.0, 450.0, 80.0), (520.0, 520.0, 30.0)];
        let px: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                if islands.iter().any(|&(cx, cy, r)| (x - cx).hypot(y - cy) < r) {
                    land[i as usize] + 40.0
                } else {
                    // Calm, dark sea with a gentle gradient and grain.
                    28.0 + 10.0 * y / h as f32 + (rng.next() - 0.5) * 4.0
                }
            })
            .collect();
        let a = assess_masked(&to_image(&px, w, h));
        assert!(!a.quality.bad && a.quality.reasons.is_empty() && a.mask.is_none(), "{:?}", a.quality);
    }

    #[test]
    fn washed_out_and_veiled_plate_is_bad() {
        let (w, h) = (600, 600);
        let mut px = texture(w, h, 6);
        // The bottom 3/4 fogged: black level lifted, range compressed (like mO_30_n9_208).
        for y in 150..h {
            for x in 0..w {
                let v = &mut px[(y * w + x) as usize];
                *v = 175.0 + (*v - 120.0) * 0.3;
            }
        }
        let a = assess_masked(&to_image(&px, w, h));
        let q = &a.quality;
        assert!(q.reasons.iter().any(|r| r.starts_with("washed out")), "{q:?}");
        assert!(q.reasons.iter().any(|r| r.starts_with("straight brightness step")), "{q:?}");
        // Only the top quarter is usable: too little.
        assert!(q.bad && q.masked_fraction > 0.7, "{q:?}");
        let m = a.mask.unwrap();
        assert_eq!(m.get_pixel(300, 100)[0], 255);
        assert_eq!(m.get_pixel(300, 160)[0], 0);
    }

    #[test]
    fn veiled_edge_strip_is_masked() {
        let (w, h) = (600, 600);
        let mut px = texture(w, h, 9);
        // The left fifth fogged with a straight boundary (like mO_30_n2_2_521).
        for y in 0..h {
            for x in 0..120 {
                let v = &mut px[(y * w + x) as usize];
                *v = 170.0 + (*v - 120.0) * 0.4;
            }
        }
        let a = assess_masked(&to_image(&px, w, h));
        let q = &a.quality;
        assert!(!q.bad && q.reasons.iter().any(|r| r.starts_with("straight brightness step")), "{q:?}");
        assert!(q.masked_fraction > 0.2 && q.masked_fraction < 0.25, "{q:?}");
        let m = a.mask.unwrap();
        assert_eq!(m.get_pixel(60, 300)[0], 0);
        assert_eq!(m.get_pixel(160, 300)[0], 255);
    }

    #[test]
    fn clipped_black_border_is_masked() {
        let (w, h) = (600, 400);
        let mut px = texture(w, h, 7);
        for y in 0..h {
            for x in 0..200 {
                px[(y * w + x) as usize] = 0.0;
            }
        }
        let a = assess_masked(&to_image(&px, w, h));
        let q = &a.quality;
        assert!(!q.bad && q.metrics.black_frac > 0.2, "{q:?}");
        // The black side is masked, not the bright side of the step.
        let m = a.mask.unwrap();
        assert_eq!(m.get_pixel(100, 200)[0], 0);
        assert_eq!(m.get_pixel(400, 200)[0], 255);
        assert!(q.masked_fraction > 0.33 && q.masked_fraction < 0.4, "{q:?}");
    }

    #[test]
    fn blur_is_bad() {
        let (w, h) = (600, 600);
        let mut px = texture(w, h, 8);
        for _ in 0..3 {
            px = box3(&px, w as usize, h as usize);
        }
        let q = assess(&to_image(&px, w, h));
        assert!(q.metrics.edge_sharpness < MIN_EDGE_SHARPNESS, "{q:?}");
        assert!(q.bad, "{q:?}");
    }
}
