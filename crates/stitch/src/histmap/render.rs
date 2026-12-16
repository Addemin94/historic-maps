//! `histmap-tiles`: the placed sheets as colour WebP XYZ tiles, and `histmap-check`: how far
//! they are from the 1960s orthophotos and a stitched map.
//!
//! Each output pixel goes WGS 84 → RT 90 → + correction field → the sheets' Bessel lon/lat
//! (exactly on a 17 × 17 grid per tile, bilinear in between) → the sheet whose graticule cell
//! holds it → its scan. Pixels outside every fetched sheet are transparent.
//!
//! The finest zoom (z16, about the scans' 1 m) is only made near the sea (`--coast-km`):
//! the coast and the islands, where the map is looked at closely. Inland the tiles stop at
//! z15 and the viewer magnifies those. The sea is the printed flat tint in large connected
//! areas (lakes don't count).
//!
//! Work goes by bands of z12 rows (each holds only the scans it touches, ~40 at most) and,
//! within a band, by z12 cell with that cell's pyramid up to z12; the levels above come from
//! the z12 tiles at the end.

use super::{
    MapArgs, Series, SheetId, cell_bounds, cell_of,
    georef::{self, Georef, Layer, OrthoRef, Reference, Stitched},
    series,
};
use crate::ortho::{
    tile_lonlat,
    tiles::{Rgba, encode, parents},
};
use anyhow::{Context, Result, bail};
use common::sweref::{self, RT90, RT90_BESSEL};
use rayon::prelude::*;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
    sync::Mutex,
};

const TILE: usize = 256;
const CELL_ZOOM: u8 = 12;
/// Grid nodes per tile side for the exact transform.
const NODES: usize = 17;
/// Leaves are made at this zoom inland, and one deeper near the sea.
const BASE_ZOOM: u8 = 15;
/// Spacing (m) of the sea mask, a water area's least size to count as sea (km²), and the
/// flatness (grey spread) of the printed water tint.
const SEA_STEP: f64 = 60.0;
const SEA_MIN_KM2: f64 = 10.0;
const SEA_FLAT: f64 = 8.0;
/// How close (per channel, after the colour balance) a water sample is to the sea's tint.
const SEA_TINT: f32 = 30.0;

#[derive(clap::Args)]
pub struct TilesArgs {
    #[command(flatten)]
    pub map: MapArgs,
    #[arg(long, default_value_t = 8)]
    pub minzoom: u8,
    /// Leaf zoom near the sea (z16 ≈ 1.3 m here, about the scans' resolution).
    #[arg(long, default_value_t = 16)]
    pub maxzoom: u8,
    /// Make `--maxzoom` only within this distance of the sea (km); further inland the tiles
    /// stop at z15. Negative: everywhere.
    #[arg(long, default_value_t = -1.0)]
    pub coast_km: f64,
    /// WebP quality.
    #[arg(long, default_value_t = 75.0)]
    pub quality: f32,
    /// Only write the sea mask (`<dir>/sea-mask.png`), for checking it.
    #[arg(long)]
    pub mask_only: bool,
}

/// The placement, and the scans of the sheets currently needed.
pub struct Placed {
    pub layer: Layer,
    pub geo: Georef,
}

impl Placed {
    /// The sheets' Bessel lon/lat of a WGS 84 lon/lat.
    #[inline]
    pub fn bessel(&self, lon: f64, lat: f64) -> (f64, f64) {
        let (e, n) = RT90.to_grid(lon, lat);
        let d = self.geo.field.at(e, n);
        RT90_BESSEL.to_lonlat(e + d[0], n + d[1])
    }

    /// WGS 84 bounds of a sheet cell: west, south, east, north (through the field's inverse,
    /// one fixed-point step: the field is smooth and ~10 m).
    fn cell_wgs84(&self, cell: (i32, i32)) -> [f64; 4] {
        let b = cell_bounds(cell);
        [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])]
            .map(|(lon, lat)| {
                let (e, n) = RT90_BESSEL.to_grid(lon, lat);
                let mut t = (e, n);
                for _ in 0..3 {
                    let d = self.geo.field.at(t.0, t.1);
                    t = (e - d[0], n - d[1]);
                }
                RT90.to_lonlat(t.0, t.1)
            })
            .iter()
            .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |r, &(lon, lat)| [r[0].min(lon), r[1].min(lat), r[2].max(lon), r[3].max(lat)])
    }

    /// Loads the scans of the given cells and drops the others.
    fn keep(&mut self, dir: &Path, series: &Series, cells: &BTreeSet<(i32, i32)>) -> Result<()> {
        self.layer.sheets.retain(|c, _| cells.contains(c));
        let missing: Vec<georef::SheetGeo> =
            self.geo.sheets.iter().filter(|g| SheetId::parse(&g.id).and_then(|id| id.cell(series)).is_ok_and(|c| cells.contains(&c) && !self.layer.sheets.contains_key(&c))).cloned().collect();
        self.layer.sheets.extend(georef::load_layer(dir, series, &missing)?.sheets);
        Ok(())
    }
}

/// One leaf tile at zoom `z` with `sup` × `sup` samples per pixel; `None` if no sheet covers
/// any of it.
fn render_leaf(p: &Placed, z: u8, x: u32, y: u32, sup: usize) -> Option<Rgba> {
    let n = f64::from(1u32 << z);
    let node = |i: usize, j: usize| {
        let mx = (x as f64 + i as f64 / (NODES - 1) as f64) / n;
        let my = (y as f64 + j as f64 / (NODES - 1) as f64) / n;
        let lon = mx * 360.0 - 180.0;
        let lat = (std::f64::consts::PI * (1.0 - 2.0 * my)).sinh().atan().to_degrees();
        p.bessel(lon, lat)
    };
    let grid: Vec<(f64, f64)> = (0..NODES * NODES).map(|k| node(k % NODES, k / NODES)).collect();
    let step = TILE as f64 / (NODES - 1) as f64;
    let at = |fx: f64, fy: f64| {
        let (i, tx) = ((fx as usize).min(NODES - 2), fx - (fx as usize).min(NODES - 2) as f64);
        let (j, ty) = ((fy as usize).min(NODES - 2), fy - (fy as usize).min(NODES - 2) as f64);
        let lerp = |a: (f64, f64), b: (f64, f64), t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        let top = lerp(grid[j * NODES + i], grid[j * NODES + i + 1], tx);
        let bot = lerp(grid[(j + 1) * NODES + i], grid[(j + 1) * NODES + i + 1], tx);
        lerp(top, bot, ty)
    };
    let mut px = vec![0u8; TILE * TILE * 4];
    let mut any = false;
    for py in 0..TILE {
        for pxi in 0..TILE {
            let (mut acc, mut hits) = ([0f32; 3], 0);
            for sy in 0..sup {
                for sx in 0..sup {
                    let fx = (pxi as f64 + (sx as f64 + 0.5) / sup as f64) / step;
                    let fy = (py as f64 + (sy as f64 + 0.5) / sup as f64) / step;
                    let (lon, lat) = at(fx, fy);
                    if let Some(c) = p.layer.sample(lon, lat) {
                        for k in 0..3 {
                            acc[k] += c[k];
                        }
                        hits += 1;
                    }
                }
            }
            if hits > 0 {
                let o = (py * TILE + pxi) * 4;
                for k in 0..3 {
                    px[o + k] = (acc[k] / hits as f32).round().clamp(0.0, 255.0) as u8;
                }
                px[o + 3] = (255 * hits / (sup * sup)) as u8;
                any = true;
            }
        }
    }
    any.then_some(px)
}

fn write(root: &Path, z: u8, x: u32, y: u32, bytes: &[u8]) -> Result<()> {
    let d = root.join(format!("{z}/{x}"));
    std::fs::create_dir_all(&d)?;
    std::fs::write(d.join(format!("{y}.webp")), bytes).with_context(|| d.display().to_string())
}

/// Distance to the sea (m) on a grid in RT 90, from the sheets' printed water tint.
struct SeaDistance {
    e0: f64,
    n0: f64,
    nx: usize,
    ny: usize,
    dist: Vec<f32>,
}

impl SeaDistance {
    fn build(dir: &Path, series: &Series, geo: &Georef, jobs: usize) -> Result<Self> {
        let started = std::time::Instant::now();
        let cells: Vec<((i32, i32), &georef::SheetGeo)> = geo.sheets.iter().map(|g| Ok((SheetId::parse(&g.id)?.cell(series)?, g))).collect::<Result<_>>()?;
        let boxes: Vec<[f64; 4]> = cells.iter().map(|(c, _)| georef::cell_rt90(*c)).collect();
        let (e0, n0) = (boxes.iter().map(|b| b[0]).fold(f64::MAX, f64::min) - 2000.0, boxes.iter().map(|b| b[1]).fold(f64::MAX, f64::min) - 2000.0);
        let nx = ((boxes.iter().map(|b| b[2]).fold(f64::MIN, f64::max) + 2000.0 - e0) / SEA_STEP) as usize + 1;
        let ny = ((boxes.iter().map(|b| b[3]).fold(f64::MIN, f64::max) + 2000.0 - n0) / SEA_STEP) as usize + 1;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
        // One tint for the whole layer, after the colour balance: the median of the sheets
        // that show plenty of sea (a sheet's own guess can be a lake or a flat field).
        let tints: Vec<[f32; 3]> = pool.install(|| {
            cells
                .par_iter()
                .filter_map(|&(cell, g)| {
                    let layer = georef::load_layer(dir, series, std::slice::from_ref(g)).ok()?;
                    let sheet = &layer.sheets[&cell];
                    let (tint, sea, blocks) = georef::sea_of(&sheet.img, &sheet.corners)?;
                    (sea.len() * 4 >= blocks).then(|| std::array::from_fn(|k| tint[k] * g.colour[k][0] as f32 + g.colour[k][1] as f32))
                })
                .collect()
        });
        if tints.is_empty() {
            bail!("no sheet shows enough sea to know its tint");
        }
        let tint: [f32; 3] = std::array::from_fn(|k| {
            let mut v: Vec<f32> = tints.iter().map(|t| t[k]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        });
        tracing::info!("sea tint {:.0}/{:.0}/{:.0} (from {} sheets)", tint[0], tint[1], tint[2], tints.len());
        // 1: water (nominal positions: the field's ~10 m doesn't matter at this scale).
        let water: Mutex<Vec<u8>> = Mutex::new(vec![0; nx * ny]);
        pool.install(|| {
            cells.par_iter().try_for_each(|&(cell, g)| -> Result<()> {
                let layer = georef::load_layer(dir, series, std::slice::from_ref(g))?;
                let b = georef::cell_rt90(cell);
                let (i0, i1) = (((b[0] - e0) / SEA_STEP) as usize, ((b[2] - e0) / SEA_STEP) as usize);
                let (j0, j1) = (((b[1] - n0) / SEA_STEP) as usize, ((b[3] - n0) / SEA_STEP) as usize);
                let mut found = Vec::new();
                for j in j0..=j1.min(ny - 1) {
                    for i in i0..=i1.min(nx - 1) {
                        let (e, n) = (e0 + i as f64 * SEA_STEP, n0 + j as f64 * SEA_STEP);
                        let (lon, lat) = RT90_BESSEL.to_lonlat(e, n);
                        if cell_of(lon, lat) != cell {
                            continue;
                        }
                        // Flat and of the water tint, over a 3 × 3 patch 8 m apart.
                        let mut v = Vec::with_capacity(9);
                        for (dx, dy) in (-1..=1).flat_map(|a| (-1..=1).map(move |b| (a, b))) {
                            let (lon, lat) = RT90_BESSEL.to_lonlat(e + dx as f64 * 8.0, n + dy as f64 * 8.0);
                            let Some(c) = layer.sample(lon, lat) else { break };
                            v.push(c);
                        }
                        if v.len() < 9 {
                            continue;
                        }
                        let grey: Vec<f32> = v.iter().map(|c| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]).collect();
                        let mean: [f32; 3] = std::array::from_fn(|k| v.iter().map(|c| c[k]).sum::<f32>() / 9.0);
                        if georef::std_dev(&grey) < SEA_FLAT && (0..3).all(|k| (mean[k] - tint[k]).abs() < SEA_TINT) {
                            found.push(j * nx + i);
                        }
                    }
                }
                let mut w = water.lock().unwrap();
                for k in found {
                    w[k] = 1;
                }
                Ok(())
            })
        })?;
        let water = water.into_inner().unwrap();
        // Sea: connected water areas of at least SEA_MIN_KM2.
        let min_cells = (SEA_MIN_KM2 * 1e6 / (SEA_STEP * SEA_STEP)) as usize;
        let mut label = vec![0u32; nx * ny];
        let mut sea = vec![false; nx * ny];
        let mut next = 0;
        for start in 0..nx * ny {
            if water[start] == 0 || label[start] != 0 {
                continue;
            }
            next += 1;
            let (mut stack, mut members) = (vec![start], vec![]);
            label[start] = next;
            while let Some(i) = stack.pop() {
                members.push(i);
                let (x, y) = (i % nx, i / nx);
                for j in [(x > 0).then(|| i - 1), (x + 1 < nx).then(|| i + 1), (y > 0).then(|| i - nx), (y + 1 < ny).then(|| i + nx)].into_iter().flatten() {
                    if water[j] == 1 && label[j] == 0 {
                        label[j] = next;
                        stack.push(j);
                    }
                }
            }
            if members.len() >= min_cells {
                for i in members {
                    sea[i] = true;
                }
            }
        }
        // Chamfer distance transform (3-4 weights), in metres.
        let mut dist: Vec<f32> = sea.iter().map(|&s| if s { 0.0 } else { f32::MAX }).collect();
        let (a, d) = (SEA_STEP as f32, SEA_STEP as f32 * std::f32::consts::SQRT_2);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let mut v = dist[i];
                if x > 0 {
                    v = v.min(dist[i - 1] + a);
                }
                if y > 0 {
                    v = v.min(dist[i - nx] + a);
                    if x > 0 {
                        v = v.min(dist[i - nx - 1] + d);
                    }
                    if x + 1 < nx {
                        v = v.min(dist[i - nx + 1] + d);
                    }
                }
                dist[i] = v;
            }
        }
        for y in (0..ny).rev() {
            for x in (0..nx).rev() {
                let i = y * nx + x;
                let mut v = dist[i];
                if x + 1 < nx {
                    v = v.min(dist[i + 1] + a);
                }
                if y + 1 < ny {
                    v = v.min(dist[i + nx] + a);
                    if x + 1 < nx {
                        v = v.min(dist[i + nx + 1] + d);
                    }
                    if x > 0 {
                        v = v.min(dist[i + nx - 1] + d);
                    }
                }
                dist[i] = v;
            }
        }
        // The mask as an image, for checking (white: sea, grey: other water).
        let img = image::GrayImage::from_fn(nx as u32, ny as u32, |x, y| {
            let i = (ny - 1 - y as usize) * nx + x as usize;
            image::Luma([if sea[i] { 255 } else if water[i] == 1 { 120 } else { 0 }])
        });
        img.save(dir.join("sea-mask.png"))?;
        tracing::info!("sea mask: {:.0} km² of sea on a {nx} × {ny} grid in {:.0?}", sea.iter().filter(|&&s| s).count() as f64 * SEA_STEP * SEA_STEP / 1e6, started.elapsed());
        Ok(Self { e0, n0, nx, ny, dist })
    }

    /// Whether any grid point of a tile is within `km` of the sea.
    fn near(&self, z: u8, x: u32, y: u32, km: f64) -> bool {
        let b = tile_lonlat(z, x, y);
        let pts = [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])].map(|(lon, lat)| RT90.to_grid(lon, lat));
        let (i0, i1) = (pts.iter().map(|p| p.0).fold(f64::MAX, f64::min), pts.iter().map(|p| p.0).fold(f64::MIN, f64::max));
        let (j0, j1) = (pts.iter().map(|p| p.1).fold(f64::MAX, f64::min), pts.iter().map(|p| p.1).fold(f64::MIN, f64::max));
        let idx = |v: f64, o: f64, n: usize| (((v - o) / SEA_STEP).max(0.0) as usize).min(n - 1);
        let limit = (km * 1000.0) as f32;
        (idx(j0, self.n0, self.ny)..=idx(j1, self.n0, self.ny)).any(|j| (idx(i0, self.e0, self.nx)..=idx(i1, self.e0, self.nx)).any(|i| self.dist[j * self.nx + i] <= limit))
    }
}

pub fn tiles(cache: &Path, args: &TilesArgs) -> Result<()> {
    if args.maxzoom < BASE_ZOOM || args.minzoom > CELL_ZOOM {
        bail!("zooms must straddle {CELL_ZOOM} and reach {BASE_ZOOM}");
    }
    let started = std::time::Instant::now();
    let series = series(&args.map.map)?;
    let dir = args.map.dir(cache);
    let mut placed = Placed { geo: georef::load(&dir)?, layer: Layer { sheets: HashMap::new() } };
    let deep = args.maxzoom - BASE_ZOOM;
    let sea = (args.coast_km >= 0.0 && deep > 0).then(|| SeaDistance::build(&dir, series, &placed.geo, 8)).transpose()?;
    if args.mask_only {
        return Ok(());
    }
    // Base tiles touching any sheet, by z12 cell; each sheet's cell box.
    let nz = f64::from(1u32 << BASE_ZOOM);
    let tx = |lon: f64| ((lon + 180.0) / 360.0 * nz).floor() as u32;
    let ty = |lat: f64| ((1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * nz).floor() as u32;
    let mut cells: BTreeMap<(u32, u32), BTreeSet<(u32, u32)>> = BTreeMap::new();
    let mut sheet_boxes: Vec<((i32, i32), [f64; 4])> = Vec::new();
    for s in &placed.geo.sheets {
        let cell = SheetId::parse(&s.id)?.cell(series)?;
        let b = placed.cell_wgs84(cell);
        sheet_boxes.push((cell, b));
        for y in ty(b[3])..=ty(b[1]) {
            for x in tx(b[0])..=tx(b[2]) {
                let k = BASE_ZOOM - CELL_ZOOM;
                cells.entry((x >> k, y >> k)).or_default().insert((x, y));
            }
        }
    }
    let out = dir.join("tiles");
    if out.exists() {
        std::fs::remove_dir_all(&out)?;
    }
    let per_sheet: Mutex<BTreeMap<String, (usize, u64)>> = Mutex::default();
    // Tiles and bytes per zoom.
    let totals: Mutex<BTreeMap<u8, (usize, u64)>> = Mutex::default();
    let bounds = Mutex::new([f64::MAX, f64::MAX, f64::MIN, f64::MIN]);
    let emit = |z: u8, x: u32, y: u32, t: &Rgba| -> Result<u64> {
        let bytes = encode(t, true, args.quality);
        write(&out, z, x, y, &bytes)?;
        let mut tot = totals.lock().unwrap();
        let e = tot.entry(z).or_default();
        e.0 += 1;
        e.1 += bytes.len() as u64;
        Ok(bytes.len() as u64)
    };
    // A leaf's bytes go to the sheet under its centre.
    let account = |placed: &Placed, z: u8, x: u32, y: u32, bytes: u64| {
        let b = tile_lonlat(z, x, y);
        let (lon, lat) = placed.bessel((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
        let sheet = placed.layer.sheets.get(&cell_of(lon, lat)).map_or("(edge)".to_string(), |s| s.id.name());
        let mut ps = per_sheet.lock().unwrap();
        let e = ps.entry(sheet).or_default();
        e.0 += 1;
        e.1 += bytes;
        let mut bb = bounds.lock().unwrap();
        *bb = [bb[0].min(b[0]), bb[1].min(b[1]), bb[2].max(b[2]), bb[3].max(b[3])];
    };
    // Bands of z12 rows, north to south, each with only the scans it touches.
    let mut rows: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    for &c in cells.keys() {
        rows.entry(c.1).or_default().push(c);
    }
    let mut tops: Vec<((u32, u32), Rgba)> = Vec::new();
    for (row, band) in &rows {
        let b = tile_lonlat(CELL_ZOOM, 0, *row);
        let need: BTreeSet<(i32, i32)> = sheet_boxes.iter().filter(|(_, s)| s[1] <= b[3] + 0.01 && s[3] >= b[1] - 0.01).map(|(c, _)| *c).collect();
        placed.keep(&dir, series, &need)?;
        let placed = &placed;
        let made: Vec<((u32, u32), Option<Rgba>)> = band
            .par_iter()
            .map(|&cell| -> Result<_> {
                let mut level: HashMap<(u32, u32), Rgba> = HashMap::new();
                for &(x, y) in &cells[&cell] {
                    // Near the sea: the deeper leaves (all of them, so the base tile is whole),
                    // writing those near the sea; inland: the base tile itself, finely sampled.
                    let kids: Vec<(u32, u32)> = (0..1u32 << deep).flat_map(|dy| (0..1u32 << deep).map(move |dx| ((x << deep) + dx, (y << deep) + dy))).collect();
                    let coastal: Vec<bool> = kids.iter().map(|&(kx, ky)| deep > 0 && sea.as_ref().is_none_or(|s| s.near(args.maxzoom, kx, ky, args.coast_km))).collect();
                    let tile = if coastal.iter().any(|&c| c) {
                        let mut lv: HashMap<(u32, u32), Rgba> = HashMap::new();
                        for (&(kx, ky), &c) in kids.iter().zip(&coastal) {
                            if let Some(t) = render_leaf(placed, args.maxzoom, kx, ky, 2) {
                                if c {
                                    let n = emit(args.maxzoom, kx, ky, &t)?;
                                    account(placed, args.maxzoom, kx, ky, n);
                                }
                                lv.insert((kx, ky), t);
                            }
                        }
                        let mut z = args.maxzoom;
                        while z > BASE_ZOOM {
                            lv = parents(&lv);
                            z -= 1;
                        }
                        lv.remove(&(x, y))
                    } else {
                        render_leaf(placed, BASE_ZOOM, x, y, 4)
                    };
                    if let Some(t) = tile {
                        let n = emit(BASE_ZOOM, x, y, &t)?;
                        if !coastal.iter().any(|&c| c) {
                            account(placed, BASE_ZOOM, x, y, n);
                        }
                        level.insert((x, y), t);
                    }
                }
                let mut z = BASE_ZOOM;
                while z > CELL_ZOOM {
                    level = parents(&level);
                    z -= 1;
                    for (&(x, y), t) in &level {
                        emit(z, x, y, t)?;
                    }
                }
                Ok((cell, level.remove(&cell)))
            })
            .collect::<Result<_>>()?;
        tops.extend(made.into_iter().filter_map(|(c, t)| Some((c, t?))));
        let tot = totals.lock().unwrap();
        tracing::info!("z12 row {row}: {} sheets loaded; {} tiles, {:.1} MB so far", placed.layer.sheets.len(), tot.values().map(|t| t.0).sum::<usize>(), tot.values().map(|t| t.1).sum::<u64>() as f64 / 1e6);
    }
    placed.layer.sheets.clear();
    let mut level: HashMap<(u32, u32), Rgba> = tops.into_iter().collect();
    let mut zz = CELL_ZOOM;
    while zz > args.minzoom {
        level = parents(&level);
        zz -= 1;
        for (&(x, y), t) in &level {
            emit(zz, x, y, t)?;
        }
    }
    let totals = totals.into_inner().unwrap();
    let (count, bytes) = totals.values().fold((0, 0), |a, t| (a.0 + t.0, a.1 + t.1));
    let per_sheet = per_sheet.into_inner().unwrap();
    for (z, (n, b)) in &totals {
        tracing::info!("z{z}: {n} tiles, {:.1} MB", *b as f64 / 1e6);
    }
    tracing::info!("{count} tiles, {:.1} MB in {:.0?}", bytes as f64 / 1e6, started.elapsed());
    let meta = json!({
        "key": series.key,
        "label": series.label,
        "years": series.years,
        "attribution": series.attribution,
        "bounds": *bounds.lock().unwrap(),
        "minzoom": args.minzoom,
        "maxzoom": args.maxzoom,
        "coast_km": args.coast_km,
        "tiles": count,
        "bytes": bytes,
        "zooms": totals.iter().map(|(z, (n, b))| (z.to_string(), json!({ "tiles": n, "bytes": b }))).collect::<serde_json::Map<_, _>>(),
        "sheets": per_sheet.iter().map(|(s, (n, b))| (s.clone(), json!({ "tiles": n, "bytes": b }))).collect::<serde_json::Map<_, _>>(),
    });
    crate::write_json(&dir.join("meta.json"), &meta)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// histmap-check

#[derive(clap::Args)]
pub struct CheckArgs {
    #[command(flatten)]
    pub map: MapArgs,
    /// Named points to report, `name:lon,lat` separated by `;`.
    #[arg(long, default_value = "")]
    pub points: String,
    /// Spacing of the grid of check points, km.
    #[arg(long, default_value_t = 1.0)]
    pub grid_km: f64,
    /// Stitched map to compare with (its z15 tiles).
    #[arg(long, default_value = "vg-1935")]
    pub area: String,
    /// Same as `histmap-georef --ref-url`: 1960s tiles around the named points are fetched
    /// so they can be measured; empty for none.
    #[arg(long, default_value = "https://historic-maps-ortho.historic-maps.workers.dev/60/{z}/{x}/{y}.jpg")]
    pub ref_url: String,
}

/// Patch, resolution and search radius of the check.
const CHECK: (usize, f64, usize) = (128, 2.5, 16);
/// Named places are measured at the best-matching point this close, on this grid.
const NAMED_RADIUS_M: f64 = 500.0;
const NAMED_STEP_M: f64 = 250.0;

/// Our own z15 tiles around one area, decoded up front.
struct Ours {
    tiles: HashMap<(u32, u32), image::RgbaImage>,
}

impl Ours {
    fn load(dir: &Path, b: [f64; 4]) -> Self {
        let n = f64::from(1u32 << BASE_ZOOM);
        let tx = |lon: f64| ((lon + 180.0) / 360.0 * n) as u32;
        let ty = |lat: f64| ((1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * n) as u32;
        let mut tiles = HashMap::new();
        for y in ty(b[3])..=ty(b[1]) {
            for x in tx(b[0])..=tx(b[2]) {
                let Ok(bytes) = std::fs::read(dir.join(format!("{BASE_ZOOM}/{x}/{y}.webp"))) else { continue };
                if let Some(img) = webp::Decoder::new(&bytes).decode() {
                    tiles.insert((x, y), img.to_image().to_rgba8());
                }
            }
        }
        Self { tiles }
    }

    fn grey(&self, lon: f64, lat: f64) -> Option<f32> {
        let n = f64::from(1u32 << BASE_ZOOM) * TILE as f64;
        let gx = (lon + 180.0) / 360.0 * n - 0.5;
        let gy = (1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * n - 0.5;
        let (x0, y0) = (gx.floor(), gy.floor());
        let (fx, fy) = ((gx - x0) as f32, (gy - y0) as f32);
        let mut v = [0f32; 4];
        for (k, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
            let (px, py) = ((x0 as i64 + dx) as u32, (y0 as i64 + dy) as u32);
            let p = self.tiles.get(&(px / TILE as u32, py / TILE as u32))?.get_pixel(px % TILE as u32, py % TILE as u32).0;
            if p[3] < 255 {
                return None;
            }
            v[k] = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        }
        Some((v[0] * (1.0 - fx) + v[1] * fx) * (1.0 - fy) + (v[2] * (1.0 - fx) + v[3] * fx) * fy)
    }
}

type Shift = Option<(f64, f64, f64)>;

pub async fn check(cache: &Path, args: &CheckArgs) -> Result<()> {
    let series = series(&args.map.map)?;
    let dir = args.map.dir(cache);
    let geo = georef::load(&dir)?;
    let placed = Placed { geo, layer: Layer { sheets: HashMap::new() } };
    let cells: Vec<(i32, i32)> = placed.geo.sheets.iter().map(|g| SheetId::parse(&g.id)?.cell(series)).collect::<Result<_>>()?;
    let wgs: Vec<[f64; 4]> = cells.iter().map(|&c| placed.cell_wgs84(c)).collect();
    let b = wgs.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |r, c| [r[0].min(c[0]), r[1].min(c[1]), r[2].max(c[2]), r[3].max(c[3])]);
    let boxes: Vec<[f64; 4]> = cells.iter().map(|&c| georef::cell_rt90(c)).map(|b| [b[0] - 500.0, b[1] - 500.0, b[2] + 500.0, b[3] + 500.0]).collect();
    let tiles = dir.join("tiles");
    let stitched = crate::area_dir(cache, &args.area)?.join("tiles");

    // Named points, then a grid in SWEREF 99 TM (inside the sheets).
    let mut points: Vec<(String, f64, f64)> = Vec::new();
    for p in args.points.split(';').map(str::trim).filter(|p| !p.is_empty()) {
        let (name, ll) = p.split_once(':').context("points look like name:lon,lat")?;
        let (lon, lat) = ll.split_once(',').context("points look like name:lon,lat")?;
        points.push((name.to_string(), lon.trim().parse()?, lat.trim().parse()?));
    }
    let named = points.len();
    // 1960s tiles around the named points, so each can be measured.
    if let Some(url) = Some(args.ref_url.as_str()).filter(|u| !u.is_empty()) {
        let want: BTreeSet<(u32, u32)> = points
            .iter()
            .flat_map(|(_, lon, lat)| {
                let (e, n) = RT90.to_grid(*lon, *lat);
                georef::tiles_around(e, n, NAMED_RADIUS_M + 400.0)
            })
            .collect();
        georef::fetch_ref_tiles(&dir.join("ref60"), url, &want.into_iter().collect::<Vec<_>>()).await?;
    }
    let cogs = tokio::task::block_in_place(|| OrthoRef::cogs(cache, "60", &boxes))?;
    let tile_dir = dir.join("ref60");
    let (e0, n0) = sweref::to_grid(b[0], b[1]);
    let (e1, n1) = sweref::to_grid(b[2], b[3]);
    let step = args.grid_km * 1000.0;
    let mut n = (n0 / step).ceil() * step;
    while n < n1 {
        let mut e = (e0 / step).ceil() * step;
        while e < e1 {
            let (lon, lat) = sweref::to_lonlat(e, n);
            if wgs.iter().any(|c| c[0] <= lon && lon <= c[2] && c[1] <= lat && lat <= c[3]) {
                points.push((String::new(), lon, lat));
            }
            e += step;
        }
        n += step;
    }

    let (w, res, r) = CHECK;
    // Our offset from each reference at a point (SWEREF 99 TM), with the tiles around it.
    let measure = |e: f64, n: f64, ours: &Ours, vg: &Stitched, reference: &OrthoRef| -> (Shift, Shift) {
        let ours_grid = georef::grid(e, n, w, w, res, |e, n| {
            georef::box_average(e, n, res, |e, n| {
                let (lon, lat) = sweref::to_lonlat(e, n);
                ours.grey(lon, lat)
            })
        });
        let shift = |f: &(dyn Fn(f64, f64) -> Option<f32> + Sync)| -> Shift {
            let patch = ours_grid.as_ref()?;
            if georef::std_dev(patch) < 10.0 {
                return None;
            }
            let win = georef::grid(e, n, w + 2 * r, w + 2 * r, res, |e, n| georef::box_average(e, n, res, f))?;
            if georef::std_dev(&win) < 5.0 {
                return None;
            }
            let (sx, sy, s, second) = georef::ncc_search(patch, w, &win, r)?;
            // Where the reference shows what we show at the centre, relative to us.
            (s >= 0.4 && s - second >= 0.05).then_some((sx * res, -sy * res, s))
        };
        let vs_ortho = shift(&|e, n| {
            let (lon, lat) = sweref::to_lonlat(e, n);
            let (er, nr) = RT90.to_grid(lon, lat);
            reference.grey(er, nr, 1.0)
        });
        let vs_stitched = shift(&|e, n| {
            let (lon, lat) = sweref::to_lonlat(e, n);
            vg.grey_lonlat(lon, lat)
        });
        (vs_ortho, vs_stitched)
    };
    let around = |lon: f64, lat: f64, m: f64| {
        let (dlat, dlon) = (m / 111_000.0, m / (111_000.0 * lat.to_radians().cos()));
        [lon - dlon, lat - dlat, lon + dlon, lat + dlat]
    };
    let results: Vec<(String, f64, f64, Shift, Shift)> = tokio::task::block_in_place(|| {
        points
            .par_iter()
            .map(|(name, lon, lat)| {
                let (e, n) = sweref::to_grid(*lon, *lat);
                let reach = if name.is_empty() { 400.0 } else { NAMED_RADIUS_M + 400.0 };
                let ours = Ours::load(&tiles, around(*lon, *lat, reach));
                let vg = Stitched::load(&stitched, around(*lon, *lat, reach));
                let (re, rn) = RT90.to_grid(*lon, *lat);
                let reach_rt90 = reach + 200.0;
                let reference = OrthoRef::around(&cogs, &[[re - reach_rt90, rn - reach_rt90, re + reach_rt90, rn + reach_rt90]], &tile_dir);
                if name.is_empty() {
                    let (o, s) = measure(e, n, &ours, &vg, &reference);
                    return (name.clone(), *lon, *lat, o, s);
                }
                // Village centres are mostly printed names and field colour, which match
                // nothing: a named place reports the best match within NAMED_RADIUS_M.
                let k = (NAMED_RADIUS_M / NAMED_STEP_M) as i32;
                let best = |a: Shift, b: Shift| match (a, b) {
                    (Some(x), Some(y)) => Some(if y.2 > x.2 { y } else { x }),
                    (x, y) => x.or(y),
                };
                let (mut o, mut s) = (None, None);
                for dy in -k..=k {
                    for dx in -k..=k {
                        let (mo, ms) = measure(e + dx as f64 * NAMED_STEP_M, n + dy as f64 * NAMED_STEP_M, &ours, &vg, &reference);
                        (o, s) = (best(o, mo), best(s, ms));
                    }
                }
                (name.clone(), *lon, *lat, o, s)
            })
            .collect()
    });

    let stats = |k: usize| {
        let mut v: Vec<f64> = results[named..].iter().filter_map(|r| if k == 0 { r.3 } else { r.4 }).map(|s| s.0.hypot(s.1)).collect();
        v.sort_by(f64::total_cmp);
        if v.is_empty() {
            return json!({ "points": 0 });
        }
        json!({ "points": v.len(), "median_m": v[v.len() / 2], "p90_m": v[(v.len() * 9 / 10).min(v.len() - 1)], "max_m": v[v.len() - 1] })
    };
    let fmt = |s: &Shift| s.map_or("no match".to_string(), |s| format!("{:5.1} m ({:+.1} E, {:+.1} N, ncc {:.2})", s.0.hypot(s.1), s.0, s.1, s.2));
    for (name, lon, lat, o, st) in &results[..named] {
        tracing::info!("{name} ({lon:.4}, {lat:.4}): vs 1960s ortho {}; vs {} {}", fmt(o), args.area, fmt(st));
    }
    let (so, ss) = (stats(0), stats(1));
    tracing::info!("grid every {} km ({} points): vs 1960s ortho {so}; vs {} {ss}", args.grid_km, results.len() - named, args.area);
    let out = json!({
        "grid_km": args.grid_km,
        "vs_ortho60": so,
        "vs_stitched": ss,
        "stitched": args.area,
        "points": results.iter().map(|(name, lon, lat, o, s)| json!({
            "name": name, "lon": lon, "lat": lat,
            "vs_ortho60": o.map(|s| json!({ "e": s.0, "n": s.1, "ncc": s.2 })),
            "vs_stitched": s.map(|s| json!({ "e": s.0, "n": s.1, "ncc": s.2 })),
        })).collect::<Vec<_>>(),
    });
    crate::write_json(&dir.join("check.json"), &out)?;
    Ok(())
}
