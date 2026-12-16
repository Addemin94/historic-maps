//! `bykarta-tiles`: all placed village maps as one layer of colour WebP XYZ tiles,
//! transparent outside each map's drawn area (`<dir>/tiles`, `<dir>/meta.json`).
//!
//! Each output pixel goes WGS 84 → SWEREF 99 TM → the village's warp (exactly on a 17 × 17
//! grid per tile, bilinear in between) → its scan. The drawn area (`mask` minus `holes`) is
//! rasterised at a quarter of the scan's resolution and sampled bilinearly, which gives the
//! edge a soft border of a few pixels. Where two villages overlap, the later one is on top.
//! The title cartouche, if given, is saved as `<dir>/cartouche/<village>.jpg`, and the
//! click index with the downscaled scans as `<dir>/photo-index.json` and `<dir>/scans/`.

use super::{
    DirArgs, Part, Village, index, page_path,
    fit::{self, PlacedPart},
    villages,
};
use crate::ortho::{
    tile_lonlat,
    tiles::{Rgba, encode, parents},
};
use anyhow::{Context, Result, bail};
use common::sweref;
use image::RgbImage;
use rayon::prelude::*;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
    sync::Mutex,
};

const TILE: usize = 256;
/// Grid nodes per tile side for the exact transform.
const NODES: usize = 17;
/// The mask raster is this many times coarser than the scan.
const MASK_STEP: f64 = 4.0;

#[derive(clap::Args)]
pub struct TilesArgs {
    #[command(flatten)]
    pub dirs: DirArgs,
    #[arg(long, default_value_t = 13)]
    pub minzoom: u8,
    /// Leaf zoom (z17 ≈ 0.64 m here; the scans are about 0.3–0.5 m per pixel).
    #[arg(long, default_value_t = 17)]
    pub maxzoom: u8,
    #[arg(long, default_value_t = 80.0)]
    pub quality: f32,
}

/// One part of a village map ready to draw.
struct Drawn {
    /// Index of the village.
    village: usize,
    placed: PlacedPart,
    scan: std::sync::Arc<RgbImage>,
    /// Drawn-area mask, `MASK_STEP` scan pixels per cell, 0–255.
    mask: Vec<u8>,
    mw: usize,
    mh: usize,
    /// lon/lat box of the drawn area.
    bounds: [f64; 4],
}

impl Drawn {
    fn new(village: usize, v: &Part, placed: PlacedPart, scan: std::sync::Arc<RgbImage>, assets: &Path) -> Result<Self> {
        if v.mask.len() < 3 && v.mask_image.is_none() {
            bail!("{}: no mask", v.name);
        }
        let mw = (scan.width() as f64 / MASK_STEP).ceil() as usize;
        let mh = (scan.height() as f64 / MASK_STEP).ceil() as usize;
        let mut inside = vec![v.mask.len() < 3; mw * mh];
        if v.mask.len() >= 3 {
            fill(&mut inside, mw, mh, &v.mask, true);
        }
        if let Some(file) = &v.mask_image {
            let img = image::open(assets.join(file)).with_context(|| format!("{}: {file}", v.name))?.to_luma8();
            let (sx, sy) = (img.width() as f64 / scan.width() as f64, img.height() as f64 / scan.height() as f64);
            for row in 0..mh {
                for col in 0..mw {
                    let x = (((col as f64 + 0.5) * MASK_STEP * sx) as u32).min(img.width() - 1);
                    let y = (((row as f64 + 0.5) * MASK_STEP * sy) as u32).min(img.height() - 1);
                    inside[row * mw + col] &= img.get_pixel(x, y).0[0] >= 128;
                }
            }
        }
        for h in &v.holes {
            fill(&mut inside, mw, mh, h, false);
        }
        let mask = inside.iter().map(|&b| if b { 255 } else { 0 }).collect();
        // The drawn area's ground box: invert the warp numerically at the mask's corners by
        // searching the box of points that land inside the scan.
        let bounds = ground_box(&placed, &extent(&inside, mw));
        Ok(Self { village, placed, scan, mask, mw, mh, bounds })
    }

    /// Colour and coverage (0–1) at a scan pixel.
    fn sample(&self, p: [f64; 2]) -> Option<([f32; 3], f32)> {
        let (mx, my) = (p[0] / MASK_STEP - 0.5, p[1] / MASK_STEP - 0.5);
        if mx < -1.0 || my < -1.0 || mx >= self.mw as f64 || my >= self.mh as f64 {
            return None;
        }
        let (x0, y0) = (mx.floor() as i64, my.floor() as i64);
        let (fx, fy) = (mx - x0 as f64, my - y0 as f64);
        let m = |x: i64, y: i64| -> f64 {
            if x < 0 || y < 0 || x >= self.mw as i64 || y >= self.mh as i64 { 0.0 } else { f64::from(self.mask[y as usize * self.mw + x as usize]) }
        };
        let a = (m(x0, y0) * (1.0 - fx) + m(x0 + 1, y0) * fx) * (1.0 - fy) + (m(x0, y0 + 1) * (1.0 - fx) + m(x0 + 1, y0 + 1) * fx) * fy;
        if a <= 0.0 {
            return None;
        }
        Some((bilinear(&self.scan, p[0] - 0.5, p[1] - 0.5), (a / 255.0) as f32))
    }
}

fn bilinear(img: &RgbImage, x: f64, y: f64) -> [f32; 3] {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let (x0, y0) = (x.floor() as i64, y.floor() as i64);
    let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let px = |x: i64, y: i64| img.get_pixel(x.clamp(0, w - 1) as u32, y.clamp(0, h - 1) as u32).0;
    let (a, b, c, d) = (px(x0, y0), px(x0 + 1, y0), px(x0, y0 + 1), px(x0 + 1, y0 + 1));
    std::array::from_fn(|k| {
        let top = f32::from(a[k]) * (1.0 - fx) + f32::from(b[k]) * fx;
        let bot = f32::from(c[k]) * (1.0 - fx) + f32::from(d[k]) * fx;
        top * (1.0 - fy) + bot * fy
    })
}

/// The box (scan pixels) of the cells inside, as a polygon.
fn extent(inside: &[bool], w: usize) -> Vec<[f64; 2]> {
    let (mut lo, mut hi) = ([usize::MAX; 2], [0; 2]);
    for (i, _) in inside.iter().enumerate().filter(|(_, b)| **b) {
        let (x, y) = (i % w, i / w);
        lo = [lo[0].min(x), lo[1].min(y)];
        hi = [hi[0].max(x + 1), hi[1].max(y + 1)];
    }
    let s = MASK_STEP;
    vec![[lo[0] as f64 * s, lo[1] as f64 * s], [hi[0] as f64 * s, lo[1] as f64 * s], [hi[0] as f64 * s, hi[1] as f64 * s], [lo[0] as f64 * s, hi[1] as f64 * s]]
}

/// Sets the cells whose centres are inside `poly` (scan pixels, even-odd rule) to `value`.
fn fill(cells: &mut [bool], w: usize, h: usize, poly: &[[f64; 2]], value: bool) {
    for row in 0..h {
        let y = (row as f64 + 0.5) * MASK_STEP;
        let mut xs: Vec<f64> = Vec::new();
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            if (a[1] <= y) != (b[1] <= y) {
                xs.push(a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
            }
        }
        xs.sort_by(f64::total_cmp);
        for pair in xs.chunks_exact(2) {
            let from = ((pair[0] / MASK_STEP - 0.5).ceil().max(0.0)) as usize;
            let to = ((pair[1] / MASK_STEP - 0.5).floor().min(w as f64 - 1.0)) as i64;
            for col in from as i64..=to {
                cells[row * w + col as usize] = value;
            }
        }
    }
}

/// lon/lat box of the ground that the warp sends into the mask's box (searched on a grid
/// around the affine's inverse, padded by a margin).
fn ground_box(p: &PlacedPart, mask: &[[f64; 2]]) -> [f64; 4] {
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for q in mask {
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    // Invert the affine part for a first box in SWEREF.
    let w = &p.warp;
    let a = &w.affine;
    let det = a[1] * a[5] - a[2] * a[4];
    let inv = |px: f64, py: f64| {
        let (dx, dy) = (px - a[0], py - a[3]);
        let x = (a[5] * dx - a[2] * dy) / det;
        let y = (-a[4] * dx + a[1] * dy) / det;
        (x * w.len + w.e0, y * w.len + w.n0)
    };
    let corners = [inv(lo[0], lo[1]), inv(hi[0], lo[1]), inv(lo[0], hi[1]), inv(hi[0], hi[1])];
    let pad = 0.25 * (hi[0] - lo[0]).max(hi[1] - lo[1]) * p.m_per_px;
    let e = (corners.iter().map(|c| c.0).fold(f64::MAX, f64::min) - pad, corners.iter().map(|c| c.0).fold(f64::MIN, f64::max) + pad);
    let n = (corners.iter().map(|c| c.1).fold(f64::MAX, f64::min) - pad, corners.iter().map(|c| c.1).fold(f64::MIN, f64::max) + pad);
    // Keep the part of that box which actually lands in the mask's box.
    let (mut blo, mut bhi) = ([f64::MAX; 2], [f64::MIN; 2]);
    let steps = 200;
    for i in 0..=steps {
        for j in 0..=steps {
            let ge = e.0 + (e.1 - e.0) * i as f64 / steps as f64;
            let gn = n.0 + (n.1 - n.0) * j as f64 / steps as f64;
            let q = w.px(ge, gn);
            if q[0] >= lo[0] && q[0] <= hi[0] && q[1] >= lo[1] && q[1] <= hi[1] {
                let (lon, lat) = sweref::to_lonlat(ge, gn);
                blo = [blo[0].min(lon), blo[1].min(lat)];
                bhi = [bhi[0].max(lon), bhi[1].max(lat)];
            }
        }
    }
    // One grid step of slack.
    let s = [(bhi[0] - blo[0]) / steps as f64, (bhi[1] - blo[1]) / steps as f64];
    [blo[0] - 2.0 * s[0], blo[1] - 2.0 * s[1], bhi[0] + 2.0 * s[0], bhi[1] + 2.0 * s[1]]
}

/// One leaf tile with `sup` × `sup` samples per pixel, villages composited in order; `None`
/// if none covers any of it. Also returns which villages contributed.
fn render_leaf(drawn: &[Drawn], z: u8, x: u32, y: u32, sup: usize) -> Option<(Rgba, BTreeSet<usize>)> {
    let b = tile_lonlat(z, x, y);
    let mut acc = vec![[0f32; 4]; TILE * TILE];
    let mut used = BTreeSet::new();
    for d in drawn {
        if b[0] > d.bounds[2] || b[2] < d.bounds[0] || b[1] > d.bounds[3] || b[3] < d.bounds[1] {
            continue;
        }
        let n = f64::from(1u32 << z);
        let grid: Vec<[f64; 2]> = (0..NODES * NODES)
            .map(|k| {
                let mx = (x as f64 + (k % NODES) as f64 / (NODES - 1) as f64) / n;
                let my = (y as f64 + (k / NODES) as f64 / (NODES - 1) as f64) / n;
                let lon = mx * 360.0 - 180.0;
                let lat = (std::f64::consts::PI * (1.0 - 2.0 * my)).sinh().atan().to_degrees();
                d.placed.warp.px_lonlat(lon, lat)
            })
            .collect();
        let step = TILE as f64 / (NODES - 1) as f64;
        let at = |fx: f64, fy: f64| {
            let i = (fx as usize).min(NODES - 2);
            let j = (fy as usize).min(NODES - 2);
            let (tx, ty) = (fx - i as f64, fy - j as f64);
            let lerp = |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            let top = lerp(grid[j * NODES + i], grid[j * NODES + i + 1], tx);
            let bot = lerp(grid[(j + 1) * NODES + i], grid[(j + 1) * NODES + i + 1], tx);
            lerp(top, bot, ty)
        };
        let mut any = false;
        for py in 0..TILE {
            for px in 0..TILE {
                let (mut c, mut a) = ([0f32; 3], 0f32);
                for sy in 0..sup {
                    for sx in 0..sup {
                        let fx = (px as f64 + (sx as f64 + 0.5) / sup as f64) / step;
                        let fy = (py as f64 + (sy as f64 + 0.5) / sup as f64) / step;
                        if let Some((col, cov)) = d.sample(at(fx, fy)) {
                            for k in 0..3 {
                                c[k] += col[k] * cov;
                            }
                            a += cov;
                        }
                    }
                }
                if a > 0.0 {
                    any = true;
                    let alpha = a / (sup * sup) as f32;
                    let o = &mut acc[py * TILE + px];
                    // "over": this village on top of what's there (colours premultiplied).
                    for k in 0..3 {
                        o[k] = c[k] / (sup * sup) as f32 + o[k] * (1.0 - alpha);
                    }
                    o[3] = alpha + o[3] * (1.0 - alpha);
                }
            }
        }
        if any {
            used.insert(d.village);
        }
    }
    if used.is_empty() {
        return None;
    }
    let mut out = vec![0u8; TILE * TILE * 4];
    for (i, o) in acc.iter().enumerate() {
        if o[3] > 0.0 {
            for k in 0..3 {
                out[i * 4 + k] = (o[k] / o[3]).round().clamp(0.0, 255.0) as u8;
            }
            out[i * 4 + 3] = (o[3] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    Some((out, used))
}

fn write(root: &Path, z: u8, x: u32, y: u32, bytes: &[u8]) -> Result<()> {
    let d = root.join(format!("{z}/{x}"));
    std::fs::create_dir_all(&d)?;
    std::fs::write(d.join(format!("{y}.webp")), bytes).with_context(|| d.display().to_string())
}

/// A leaf tile kept on disk between villages: raw RGBA, gzip'd.
fn leaf_path(dir: &Path, x: u32, y: u32) -> std::path::PathBuf {
    dir.join(format!("{x}_{y}.rgba.gz"))
}

fn read_leaf(path: &Path) -> Result<Rgba> {
    use std::io::Read;
    let mut out = Vec::with_capacity(TILE * TILE * 4);
    flate2::read::GzDecoder::new(std::fs::File::open(path)?).read_to_end(&mut out)?;
    Ok(out)
}

fn write_leaf(path: &Path, t: &Rgba) -> Result<()> {
    use std::io::Write;
    let mut e = flate2::write::GzEncoder::new(std::fs::File::create(path)?, flate2::Compression::fast());
    e.write_all(t)?;
    e.finish()?;
    Ok(())
}

/// `top` over `bottom`, straight-alpha RGBA.
fn over(top: &Rgba, bottom: &Rgba) -> Rgba {
    let mut out = vec![0u8; TILE * TILE * 4];
    for i in 0..TILE * TILE {
        let (ta, ba) = (f32::from(top[i * 4 + 3]) / 255.0, f32::from(bottom[i * 4 + 3]) / 255.0);
        let a = ta + ba * (1.0 - ta);
        if a > 0.0 {
            for k in 0..3 {
                let c = (f32::from(top[i * 4 + k]) * ta + f32::from(bottom[i * 4 + k]) * ba * (1.0 - ta)) / a;
                out[i * 4 + k] = c.round().clamp(0.0, 255.0) as u8;
            }
            out[i * 4 + 3] = (a * 255.0).round() as u8;
        }
    }
    out
}

/// Renders village by village (only one scan in memory), keeping the leaves on disk, then
/// builds the pyramid block by block.
pub fn run(cache: &Path, args: &TilesArgs) -> Result<()> {
    if args.minzoom > args.maxzoom {
        bail!("--minzoom is above --maxzoom");
    }
    let started = std::time::Instant::now();
    let dir = args.dirs.dir(cache);
    let vs: Vec<Village> = villages(&args.dirs.villages)?;
    let mut photo_index: Vec<serde_json::Value> = Vec::new();
    for d in ["scans", "leaves", "tiles"] {
        if dir.join(d).exists() {
            std::fs::remove_dir_all(dir.join(d))?;
        }
    }
    let leaves_dir = dir.join("leaves");
    std::fs::create_dir_all(&leaves_dir)?;
    let z = args.maxzoom;
    let nz = f64::from(1u32 << z);
    let tx = |lon: f64| ((lon + 180.0) / 360.0 * nz).floor() as u32;
    let ty = |lat: f64| ((1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * nz).floor() as u32;
    let mut users: HashMap<(u32, u32), BTreeSet<usize>> = HashMap::new();
    let mut village_bounds = vec![[f64::MAX, f64::MAX, f64::MIN, f64::MIN]; vs.len()];
    for (vi, v) in vs.iter().enumerate() {
        let placed = match fit::load(&dir, &v.slug) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("{}: {e:#}; left out", v.slug);
                continue;
            }
        };
        let path = page_path(&dir, v);
        let scan = std::sync::Arc::new(image::open(&path).with_context(|| format!("{}: run bykarta-fetch first", path.display()))?.to_rgb8());
        if let Some(c) = v.cartouche {
            let (x0, y0) = (c[0].max(0.0) as u32, c[1].max(0.0) as u32);
            let (x1, y1) = ((c[2] as u32).min(scan.width()), (c[3] as u32).min(scan.height()));
            let crop = image::imageops::crop_imm(scan.as_ref(), x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)).to_image();
            let path = dir.join("cartouche").join(format!("{}.jpg", v.slug));
            std::fs::create_dir_all(path.parent().unwrap())?;
            crop.save(&path)?;
        }
        let mut drawn = Vec::new();
        for part in &v.parts {
            let Some(p) = placed.parts.iter().find(|p| p.name == part.name) else {
                tracing::warn!("{}: {} not placed; run bykarta-georef", v.slug, part.name);
                continue;
            };
            let d = Drawn::new(vi, part, p.clone(), scan.clone(), &args.dirs.villages)?;
            let b = &mut village_bounds[vi];
            *b = [b[0].min(d.bounds[0]), b[1].min(d.bounds[1]), b[2].max(d.bounds[2]), b[3].max(d.bounds[3])];
            drawn.push(d);
        }
        let masks: Vec<index::PartMask> = drawn.iter().map(|d| index::PartMask { warp: &d.placed.warp, mask: &d.mask, w: d.mw, h: d.mh, step: MASK_STEP }).collect();
        photo_index.extend(index::entries(&dir, v, &scan, &masks)?);
        let mut todo: BTreeSet<(u32, u32)> = BTreeSet::new();
        for d in &drawn {
            for y in ty(d.bounds[3])..=ty(d.bounds[1]) {
                for x in tx(d.bounds[0])..=tx(d.bounds[2]) {
                    todo.insert((x, y));
                }
            }
        }
        let done: Vec<(u32, u32)> = todo
            .par_iter()
            .map(|&(x, y)| -> Result<Option<(u32, u32)>> {
                let Some((t, _)) = render_leaf(&drawn, z, x, y, 2) else { return Ok(None) };
                let path = leaf_path(&leaves_dir, x, y);
                let t = if path.exists() { over(&t, &read_leaf(&path)?) } else { t };
                write_leaf(&path, &t)?;
                Ok(Some((x, y)))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();
        for k in &done {
            users.entry(*k).or_default().insert(vi);
        }
        tracing::info!("{} {} ({}): {} leaves", v.name, v.year, v.act, done.len());
    }
    // The pyramid, one block of leaves (a tile at `block` zoom) at a time.
    let block = args.minzoom.max(z.saturating_sub(4));
    let shift = z - block;
    let mut blocks: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
    let mut bounds = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for &(x, y) in users.keys() {
        blocks.entry((x >> shift, y >> shift)).or_default().push((x, y));
        let b = tile_lonlat(z, x, y);
        bounds = [bounds[0].min(b[0]), bounds[1].min(b[1]), bounds[2].max(b[2]), bounds[3].max(b[3])];
    }
    let out = dir.join("tiles");
    let per_zoom: Mutex<BTreeMap<u8, (usize, u64)>> = Mutex::default();
    let per_village: Mutex<Vec<(usize, u64)>> = Mutex::new(vec![(0, 0); vs.len()]);
    let emit = |zz: u8, level: &HashMap<(u32, u32), Rgba>, us: &HashMap<(u32, u32), BTreeSet<usize>>| -> Result<()> {
        for (&(x, y), t) in level {
            let bytes = encode(t, true, args.quality);
            write(&out, zz, x, y, &bytes)?;
            let mut pz = per_zoom.lock().unwrap();
            let e = pz.entry(zz).or_default();
            e.0 += 1;
            e.1 += bytes.len() as u64;
            if let Some(u) = us.get(&(x, y)) {
                let mut pv = per_village.lock().unwrap();
                for &vi in u {
                    pv[vi].0 += 1;
                    pv[vi].1 += bytes.len() as u64 / u.len() as u64;
                }
            }
        }
        Ok(())
    };
    let tops: Vec<((u32, u32), Rgba, BTreeSet<usize>)> = blocks
        .par_iter()
        .map(|(&bk, keys)| -> Result<_> {
            let mut level: HashMap<(u32, u32), Rgba> = HashMap::new();
            let mut us: HashMap<(u32, u32), BTreeSet<usize>> = HashMap::new();
            for &k in keys {
                level.insert(k, read_leaf(&leaf_path(&leaves_dir, k.0, k.1))?);
                us.insert(k, users[&k].clone());
            }
            let mut zz = z;
            loop {
                emit(zz, &level, &us)?;
                if zz == block {
                    break;
                }
                level = parents(&level);
                let mut up: HashMap<(u32, u32), BTreeSet<usize>> = HashMap::new();
                for (&(x, y), u) in &us {
                    up.entry((x / 2, y / 2)).or_default().extend(u);
                }
                us = up;
                zz -= 1;
            }
            let t = level.remove(&bk).unwrap_or_else(|| vec![0; TILE * TILE * 4]);
            Ok((bk, t, us.remove(&bk).unwrap_or_default()))
        })
        .collect::<Result<_>>()?;
    let mut level: HashMap<(u32, u32), Rgba> = HashMap::new();
    let mut us: HashMap<(u32, u32), BTreeSet<usize>> = HashMap::new();
    for (k, t, u) in tops {
        level.insert(k, t);
        us.insert(k, u);
    }
    let mut zz = block;
    while zz > args.minzoom {
        level = parents(&level);
        let mut up: HashMap<(u32, u32), BTreeSet<usize>> = HashMap::new();
        for (&(x, y), u) in &us {
            up.entry((x / 2, y / 2)).or_default().extend(u);
        }
        us = up;
        zz -= 1;
        emit(zz, &level, &us)?;
    }
    std::fs::remove_dir_all(&leaves_dir)?;
    let per_zoom = per_zoom.into_inner().unwrap();
    let per_village = per_village.into_inner().unwrap();
    let (count, bytes) = per_zoom.values().fold((0, 0), |a, t| (a.0 + t.0, a.1 + t.1));
    for (z, (n, b)) in &per_zoom {
        tracing::info!("z{z}: {n} tiles, {:.2} MB", *b as f64 / 1e6);
    }
    for (v, (n, b)) in vs.iter().zip(&per_village) {
        tracing::info!("{} {}: {n} tiles, {:.2} MB", v.name, v.year, *b as f64 / 1e6);
    }
    tracing::info!("{count} tiles, {:.2} MB in {:.0?}", bytes as f64 / 1e6, started.elapsed());
    let years: BTreeSet<u16> = vs.iter().zip(&per_village).filter(|(_, p)| p.0 > 0).map(|(v, _)| v.year).collect();
    let meta = json!({
        "key": super::KEY,
        "label": match (years.first(), years.last()) {
            (Some(a), Some(b)) if a != b => format!("{} {a}–{:02}", super::LABEL, b % 100),
            (Some(a), _) => format!("{} {a}", super::LABEL),
            _ => super::LABEL.to_string(),
        },
        "attribution": super::ATTRIBUTION,
        "bounds": bounds,
        "minzoom": args.minzoom,
        "maxzoom": args.maxzoom,
        "tiles": count,
        "bytes": bytes,
        "years": [years.first(), years.last()],
        "zooms": per_zoom.iter().map(|(z, (n, b))| (z.to_string(), json!({ "tiles": n, "bytes": b }))).collect::<serde_json::Map<_, _>>(),
        "villages": vs.iter().zip(&per_village).zip(&village_bounds).filter(|((_, p), _)| p.0 > 0).map(|((v, (n, b)), bb)| {
            json!({ "slug": v.slug, "name": v.name, "year": v.year, "act": v.act, "page": v.page, "bounds": bb, "tiles": n, "bytes": b })
        }).collect::<Vec<_>>(),
    });
    crate::write_json(&dir.join("meta.json"), &meta)?;
    std::fs::write(dir.join("photo-index.json"), serde_json::to_vec(&photo_index)?)?;
    Ok(())
}
