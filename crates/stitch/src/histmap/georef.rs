//! `histmap-georef`: places a series' sheets on the ground.
//!
//! 1. Each sheet's scan: the newer whole-sheet scan (the larger image; the older one is
//!    sometimes filed under the wrong sheet) unless only the other one matches the ground.
//!    Its neatline corners are the printed graticule's corners (`neatline`), so a point's
//!    Bessel lon/lat gives its pixel bilinearly. These "nominal" positions, taken to RT 90
//!    by the grid's own Bessel definition, are what the matching starts from.
//! 2. Blocks of every sheet (192 m, every 200 m, grey) are matched by normalised
//!    cross-correlation against the 1960s orthophotos (the local COGs of `ortho-fetch`, in
//!    RT 90), after a coarse per-sheet search (512 m blocks, ±200 m) for the datum offset.
//! 3. One smooth correction field over the whole layer (a bilinear grid, `--step` metres,
//!    membrane-regularised, Huber-robust) is fitted to the block offsets: nominal position =
//!    true position + field(true position). It is shared by all sheets, so their joins stay
//!    seamless. A checkerboard of 1 km squares held out in turn measures the error between
//!    matched points.
//! 4. A gain and offset per sheet and channel evens out the print's tone steps between
//!    sheets: the strips along each shared edge should have the same tone distribution.
//!
//! Writes `<dir>/georef.json`.

use super::{MapArgs, Series, SheetId, cell_bounds, cell_of, fetched_sheets, load_pages, neatline, parse_sheets, series, sheet_dir};
use crate::ortho::{self, cog};
use anyhow::{Context, Result, bail};
use common::sweref::RT90_BESSEL;
use image::RgbImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

/// The orthophoto layer matched against (`ortho::LAYERS`).
const REFERENCE: &str = "60";
/// Edge band (pixels inside the neatline) filled by reflecting the content just inside it,
/// so the line itself never shows while the geometry stays exact.
const INSET_PX: f64 = 5.0;

/// Coarse pass: block size and resolution, search radius, grid step.
const COARSE: (usize, f64, usize, f64) = (64, 8.0, 25, 400.0);
/// Fine pass.
const FINE: (usize, f64, usize, f64) = (96, 2.0, 15, 200.0);
/// Acceptance: correlation, margin over the best peak elsewhere, patch contrast (grey std).
const MIN_NCC: f64 = 0.4;
const MIN_MARGIN: f64 = 0.06;
const MIN_STD: f64 = 10.0;
/// Field fit: Huber scale (m), residual (m) beyond which a block counts as a mismatch.
const HUBER_M: f64 = 3.0;
const OUTLIER_M: f64 = 15.0;
/// Size of the held-out squares.
const HOLDOUT_M: f64 = 1000.0;

#[derive(clap::Args)]
pub struct GeorefArgs {
    #[command(flatten)]
    pub map: MapArgs,
    /// Quarter sheets (default: all fetched).
    #[arg(long, value_delimiter = ',')]
    pub sheets: Vec<String>,
    /// Node spacing of the correction field, metres.
    #[arg(long, default_value_t = 500.0)]
    pub step: f64,
    /// Smoothness weight of the correction field (relative to one matched block).
    #[arg(long, default_value_t = 2.0)]
    pub smooth: f64,
    /// 1960s orthophoto tiles for where no COG is on disk: the `ortho-proxy` worker
    /// (`{z}/{x}/{y}`, 512 px); empty to use the COGs only.
    #[arg(long, default_value = "https://historic-maps-ortho.historic-maps.workers.dev/60/{z}/{x}/{y}.jpg")]
    pub ref_url: String,
    /// Stitched map used where there is no orthophoto (weighted down).
    #[arg(long, default_value = "vg-1935")]
    pub stitched: String,
    /// Sheets processed at a time (each holds its scans, ~120 MB apiece).
    #[arg(long, default_value_t = 12)]
    pub jobs: usize,
}

/// A placed sheet.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SheetGeo {
    pub id: String,
    /// Scan used (`page<k>.jpg`).
    pub page: String,
    pub width: u32,
    pub height: u32,
    pub neatline: neatline::Neatline,
    /// Coarse datum offset found for this sheet (nominal − true, metres east/north) and the
    /// number of blocks behind it; fine blocks accepted; median fine correlation.
    pub coarse: [f64; 2],
    pub coarse_blocks: usize,
    pub blocks: usize,
    pub ncc: f64,
    #[serde(default)]
    pub notes: Vec<String>,
    /// Colour balance (gain, offset per channel) that evens out tone steps between sheets.
    #[serde(default = "identity_colour")]
    pub colour: [[f64; 2]; 3],
    /// Gain map that flattens the print's uneven tone (from its flat sea tint).
    #[serde(default)]
    pub shading: Option<Shading>,
}

/// Per-channel gains on an `nx` × `ny` grid over the (cropped) scan, nodes at cell centres.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Shading {
    pub nx: usize,
    pub ny: usize,
    pub gains: Vec<[f32; 3]>,
}

impl Shading {
    /// Bilinear gain at a position given as fractions of the scan's width and height.
    #[inline]
    fn gain(&self, fx: f64, fy: f64) -> [f32; 3] {
        let gx = (fx * self.nx as f64 - 0.5).clamp(0.0, (self.nx - 1) as f64);
        let gy = (fy * self.ny as f64 - 0.5).clamp(0.0, (self.ny - 1) as f64);
        let (x0, y0) = (gx as usize, gy as usize);
        let (x1, y1) = ((x0 + 1).min(self.nx - 1), (y0 + 1).min(self.ny - 1));
        let (tx, ty) = ((gx - x0 as f64) as f32, (gy - y0 as f64) as f32);
        let g = |x: usize, y: usize| self.gains[y * self.nx + x];
        std::array::from_fn(|c| (g(x0, y0)[c] * (1.0 - tx) + g(x1, y0)[c] * tx) * (1.0 - ty) + (g(x0, y1)[c] * (1.0 - tx) + g(x1, y1)[c] * tx) * ty)
    }
}

fn identity_colour() -> [[f64; 2]; 3] {
    [[1.0, 0.0]; 3]
}

/// nominal RT 90 = true RT 90 + field(true), bilinear on a grid of nodes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Field {
    /// RT 90 of node (0, 0), the south-west one.
    pub e0: f64,
    pub n0: f64,
    pub step: f64,
    pub nx: usize,
    pub ny: usize,
    /// Row-major from the south; metres east, north.
    pub d: Vec<[f64; 2]>,
}

impl Field {
    /// Bilinear weights of the nodes around (e, n), clamped to the grid.
    fn weights(&self, e: f64, n: f64) -> [(usize, f64); 4] {
        let fx = ((e - self.e0) / self.step).clamp(0.0, (self.nx - 1) as f64 - 1e-9);
        let fy = ((n - self.n0) / self.step).clamp(0.0, (self.ny - 1) as f64 - 1e-9);
        let (ix, iy) = (fx as usize, fy as usize);
        let (tx, ty) = (fx - ix as f64, fy - iy as f64);
        let i = iy * self.nx + ix;
        [(i, (1.0 - tx) * (1.0 - ty)), (i + 1, tx * (1.0 - ty)), (i + self.nx, (1.0 - tx) * ty), (i + self.nx + 1, tx * ty)]
    }

    pub fn at(&self, e: f64, n: f64) -> [f64; 2] {
        self.weights(e, n).iter().fold([0.0; 2], |acc, &(i, w)| [acc[0] + w * self.d[i][0], acc[1] + w * self.d[i][1]])
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Stats {
    /// Blocks matched against the orthophotos (all statistics are over these).
    pub blocks: usize,
    /// Blocks matched against the stitched 1929–35 map (in the fit, weighted down).
    #[serde(default)]
    pub stitched_blocks: usize,
    pub outliers: usize,
    /// Residuals of the accepted blocks after the fit (m): median, 90th percentile, max.
    pub residual: [f64; 3],
    /// Error at blocks held out of the fit (checkerboard of 1 km squares): median, p90, max.
    pub holdout: [f64; 3],
    /// Offset of the corners-only placement (before the field): median, max.
    pub nominal: [f64; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Georef {
    pub sheets: Vec<SheetGeo>,
    pub field: Field,
    pub stats: Stats,
}

pub fn load(dir: &Path) -> Result<Georef> {
    crate::read_json(&dir.join("georef.json")).context("run histmap-georef first")
}

// ---------------------------------------------------------------------------------------------
// The sheets as one layer

/// A sheet's scan, placed by its neatline.
pub struct Sheet {
    pub id: SheetId,
    pub img: RgbImage,
    /// Bessel lon/lat of its graticule cell: west, south, east, north.
    pub bounds: [f64; 4],
    pub corners: [[f64; 2]; 4],
    /// Width of the reflected edge band in cell units (u, v).
    inset: (f64, f64),
    pub colour: [[f32; 2]; 3],
    pub shading: Option<Shading>,
}

impl Sheet {
    pub fn new(series: &Series, id: SheetId, img: RgbImage, corners: [[f64; 2]; 4]) -> Result<Self> {
        Ok(Self::at(id, id.cell(series)?, img, corners))
    }

    /// The sheet placed in a given graticule cell (its own, or a trial one).
    pub fn at(id: SheetId, cell: (i32, i32), img: RgbImage, corners: [[f64; 2]; 4]) -> Self {
        let d = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
        let (w, h) = ((d(corners[0], corners[1]) + d(corners[2], corners[3])) / 2.0, (d(corners[0], corners[2]) + d(corners[1], corners[3])) / 2.0);
        Self { id, img, bounds: cell_bounds(cell), corners, inset: (INSET_PX / w, INSET_PX / h), colour: [[1.0, 0.0]; 3], shading: None }
    }

    /// Image pixel of a Bessel lon/lat inside the cell (bilinear between the corners).
    fn pixel(&self, lon: f64, lat: f64) -> (f64, f64) {
        let b = &self.bounds;
        // The neatline's own pixels are replaced by the content just inside them, mirrored.
        let reflect = |t: f64, band: f64| {
            if t < band {
                2.0 * band - t
            } else if t > 1.0 - band {
                2.0 * (1.0 - band) - t
            } else {
                t
            }
        };
        let u = reflect((lon - b[0]) / (b[2] - b[0]), self.inset.0);
        let v = reflect((b[3] - lat) / (b[3] - b[1]), self.inset.1);
        let c = &self.corners;
        let x = (1.0 - u) * (1.0 - v) * c[0][0] + u * (1.0 - v) * c[1][0] + (1.0 - u) * v * c[2][0] + u * v * c[3][0];
        let y = (1.0 - u) * (1.0 - v) * c[0][1] + u * (1.0 - v) * c[1][1] + (1.0 - u) * v * c[2][1] + u * v * c[3][1];
        (x, y)
    }

    /// Bilinear RGB at an image pixel position.
    #[inline]
    fn rgb(&self, x: f64, y: f64) -> [f32; 3] {
        let (w, h) = (self.img.width() as usize, self.img.height() as usize);
        let (x, y) = ((x - 0.5).clamp(0.0, (w - 1) as f64), (y - 0.5).clamp(0.0, (h - 1) as f64));
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let raw = self.img.as_raw();
        let at = |xx: usize, yy: usize, c: usize| raw[(yy * w + xx) * 3 + c] as f32;
        let shade = self.shading.as_ref().map_or([1.0; 3], |s| s.gain(x / w as f64, y / h as f64));
        std::array::from_fn(|c| {
            let top = at(x0, y0, c) * (1.0 - fx) + at(x1, y0, c) * fx;
            let bot = at(x0, y1, c) * (1.0 - fx) + at(x1, y1, c) * fx;
            let [g, o] = self.colour[c];
            (top * (1.0 - fy) + bot * fy) * shade[c] * g + o
        })
    }
}

/// All placed sheets, by graticule cell.
pub struct Layer {
    pub sheets: HashMap<(i32, i32), Sheet>,
}

impl Layer {
    /// RGB at a Bessel lon/lat; `None` outside the sheets.
    #[inline]
    pub fn sample(&self, lon: f64, lat: f64) -> Option<[f32; 3]> {
        let s = self.sheets.get(&cell_of(lon, lat))?;
        let (x, y) = s.pixel(lon, lat);
        Some(s.rgb(x, y))
    }

    /// Grey at a nominal RT 90 position, averaged over a `res` square.
    fn grey_nominal(&self, e: f64, n: f64, res: f64) -> Option<f32> {
        box_average(e, n, res, |e, n| {
            let (lon, lat) = RT90_BESSEL.to_lonlat(e, n);
            self.sample(lon, lat).map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2])
        })
    }
}

/// Loads the scans of the georeferenced sheets.
pub fn load_layer(dir: &Path, series: &Series, geo: &[SheetGeo]) -> Result<Layer> {
    let sheets: Vec<Sheet> = geo
        .par_iter()
        .map(|g| {
            let id = SheetId::parse(&g.id)?;
            let path = sheet_dir(dir, series, id).join(&g.page);
            let img = image::open(&path).with_context(|| path.display().to_string())?.to_rgb8();
            // Only the map inside the neatline is ever sampled.
            let c = g.neatline.corners;
            let x0 = (c.iter().map(|p| p[0]).fold(f64::MAX, f64::min) - 8.0).max(0.0) as u32;
            let y0 = (c.iter().map(|p| p[1]).fold(f64::MAX, f64::min) - 8.0).max(0.0) as u32;
            let x1 = ((c.iter().map(|p| p[0]).fold(f64::MIN, f64::max) + 8.0) as u32).min(img.width());
            let y1 = ((c.iter().map(|p| p[1]).fold(f64::MIN, f64::max) + 8.0) as u32).min(img.height());
            let img = image::imageops::crop_imm(&img, x0, y0, x1 - x0, y1 - y0).to_image();
            let mut sheet = Sheet::new(series, id, img, c.map(|p| [p[0] - x0 as f64, p[1] - y0 as f64]))?;
            sheet.colour = g.colour.map(|[g, o]| [g as f32, o as f32]);
            sheet.shading = g.shading.clone();
            Ok(sheet)
        })
        .collect::<Result<_>>()?;
    Ok(Layer { sheets: sheets.into_iter().map(|s| (s.id.cell(series).unwrap(), s)).collect() })
}

// ---------------------------------------------------------------------------------------------
// Reference: the orthophotos' COGs, and the worker's tiles where none is on disk

/// Zoom and size of the worker's tiles (512 px: ~1.3 m here).
const REF_TILE_ZOOM: u8 = 15;
const REF_TILE_PX: u32 = 512;

/// The orthophoto COGs on disk, decoded once and shared (in order of preference).
pub type Cogs = Arc<Vec<(ortho::Item, Arc<cog::Raster>)>>;

pub struct OrthoRef {
    rasters: Cogs,
    /// Grey web-mercator tiles at `REF_TILE_ZOOM`, by x and y.
    tiles: HashMap<(u32, u32), image::GrayImage>,
}

/// Global web-mercator pixel at `REF_TILE_ZOOM` with `REF_TILE_PX` tiles.
fn tile_px(lon: f64, lat: f64) -> (f64, f64) {
    let n = f64::from(1u32 << REF_TILE_ZOOM) * f64::from(REF_TILE_PX);
    ((lon + 180.0) / 360.0 * n, (1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * n)
}

/// The worker tiles (`REF_TILE_ZOOM` x, y) touching an RT 90 box.
fn tiles_in(rt90: &[f64; 4]) -> impl Iterator<Item = (u32, u32)> {
    let corners = [(rt90[0], rt90[1]), (rt90[2], rt90[1]), (rt90[0], rt90[3]), (rt90[2], rt90[3])].map(|(e, n)| tile_px_rt90(e, n));
    let t = f64::from(REF_TILE_PX);
    let (x0, x1) = (corners.iter().map(|c| c.0).fold(f64::MAX, f64::min) / t, corners.iter().map(|c| c.0).fold(f64::MIN, f64::max) / t);
    let (y0, y1) = (corners.iter().map(|c| c.1).fold(f64::MAX, f64::min) / t, corners.iter().map(|c| c.1).fold(f64::MIN, f64::max) / t);
    (y0 as u32..=y1 as u32).flat_map(move |y| (x0 as u32..=x1 as u32).map(move |x| (x, y)))
}

/// The worker tiles within `radius` m of an RT 90 point.
pub fn tiles_around(e: f64, n: f64, radius: f64) -> Vec<(u32, u32)> {
    tiles_in(&[e - radius, n - radius, e + radius, n + radius]).collect()
}

/// RT 90 corners of a worker tile.
fn tile_rt90(x: u32, y: u32) -> [(f64, f64); 4] {
    let b = crate::ortho::tile_lonlat(REF_TILE_ZOOM, x, y);
    [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])].map(|(lon, lat)| common::sweref::RT90.to_grid(lon, lat))
}

impl OrthoRef {
    /// The finest fetched level of every COG of `layer` touching the RT 90 boxes.
    pub fn cogs(cache: &Path, layer: &str, boxes: &[[f64; 4]]) -> Result<Cogs> {
        let touches = |r: &[f64; 4]| boxes.iter().any(|b| r[0] < b[2] && b[0] < r[2] && r[1] < b[3] && b[1] < r[3]);
        let layer = ortho::layer(layer)?;
        let mut items = Vec::new();
        for (rank, collection) in layer.collections.iter().enumerate() {
            for item in ortho::load_items(cache, collection)? {
                if !touches(&item.rt90) {
                    continue;
                }
                let level = (0..8).find_map(|k| {
                    let (meta, slab) = ortho::level_paths(cache, collection, &item.id, k);
                    let m: cog::Level = serde_json::from_slice(&std::fs::read(&meta).ok()?).ok()?;
                    std::fs::metadata(&slab).ok().filter(|s| s.len() == m.slab.1 - m.slab.0)?;
                    Some((m, slab))
                });
                if let Some((m, slab)) = level {
                    items.push((rank, item, m, slab));
                }
            }
        }
        items.sort_by_key(|(rank, item, _, _)| (*rank, std::cmp::Reverse(item.year)));
        let rasters = items.into_par_iter().map(|(_, item, m, slab)| Ok((item, Arc::new(cog::decode(&m, &slab)?)))).collect::<Result<Vec<_>>>()?;
        tracing::info!("reference {}: {} orthophoto COGs on disk", layer.key, rasters.len());
        Ok(Arc::new(rasters))
    }

    /// The COGs and every worker tile cached in `tile_dir` touching the RT 90 boxes.
    pub fn around(rasters: &Cogs, boxes: &[[f64; 4]], tile_dir: &Path) -> Self {
        let wanted: std::collections::BTreeSet<(u32, u32)> = boxes.iter().flat_map(tiles_in).collect();
        let tiles = wanted
            .par_iter()
            .filter_map(|&(x, y)| {
                let img = image::open(tile_dir.join(format!("{REF_TILE_ZOOM}/{x}_{y}.jpg"))).ok()?;
                Some(((x, y), img.to_luma8()))
            })
            .collect::<HashMap<_, _>>();
        Self { rasters: rasters.clone(), tiles }
    }

    fn tile_grey(&self, e: f64, n: f64) -> Option<f32> {
        let (gx, gy) = tile_px_rt90(e, n);
        let t = f64::from(REF_TILE_PX);
        let img = self.tiles.get(&((gx / t) as u32, (gy / t) as u32))?;
        let (x, y) = ((gx % t - 0.5).clamp(0.0, t - 1.0), (gy % t - 0.5).clamp(0.0, t - 1.0));
        let (x0, y0) = (x as u32, y as u32);
        let (x1, y1) = ((x0 + 1).min(REF_TILE_PX - 1), (y0 + 1).min(REF_TILE_PX - 1));
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let at = |xx, yy| img.get_pixel(xx, yy).0[0] as f32;
        Some((at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy) + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy)
    }
}

/// Worker tiles fetched at a time.
const REF_CONCURRENCY: usize = 8;

/// Fetches worker tiles not yet cached, `REF_CONCURRENCY` at a time, each retried with growing
/// pauses on 429/5xx.
pub async fn fetch_ref_tiles(tile_dir: &Path, url: &str, tiles: &[(u32, u32)]) -> Result<()> {
    use futures::StreamExt;
    let path = |&(x, y): &(u32, u32)| tile_dir.join(format!("{REF_TILE_ZOOM}/{x}_{y}.jpg"));
    let todo: Vec<(u32, u32)> = tiles.iter().copied().filter(|k| !path(k).exists()).collect();
    if todo.is_empty() {
        return Ok(());
    }
    tracing::info!("fetching {} reference tiles from the worker", todo.len());
    std::fs::create_dir_all(tile_dir.join(REF_TILE_ZOOM.to_string()))?;
    let client = reqwest::Client::builder().user_agent(super::USER_AGENT).timeout(std::time::Duration::from_secs(120)).build()?;
    let (done, throttled) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
    let total = todo.len();
    futures::stream::iter(todo)
        .map(|k| {
            let (client, path, done, throttled) = (&client, &path, &done, &throttled);
            async move {
                let u = url.replace("{z}", &REF_TILE_ZOOM.to_string()).replace("{x}", &k.0.to_string()).replace("{y}", &k.1.to_string());
                let mut wait = std::time::Duration::from_secs(2);
                for _ in 0..5 {
                    // The worker answers local pages only.
                    let Ok(r) = client.get(&u).header("Origin", "http://localhost").send().await else {
                        tokio::time::sleep(wait).await;
                        wait *= 2;
                        continue;
                    };
                    let status = r.status();
                    if status.as_u16() == 429 || status.is_server_error() {
                        throttled.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        tokio::time::sleep(wait).await;
                        wait *= 2;
                        continue;
                    }
                    match r.bytes().await {
                        Ok(bytes) if status.is_success() && image::load_from_memory(&bytes).is_ok() => {
                            let _ = std::fs::write(path(&k), &bytes);
                        }
                        _ => tracing::warn!("{u}: HTTP {status}"),
                    }
                    break;
                }
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n % 200 == 0 || n == total {
                    tracing::info!("{n}/{total} reference tiles");
                }
            }
        })
        .buffer_unordered(REF_CONCURRENCY)
        .collect::<Vec<_>>()
        .await;
    let throttled = throttled.load(std::sync::atomic::Ordering::Relaxed);
    if throttled > 0 {
        tracing::warn!("{throttled} reference requests were 429 or 5xx and retried after a pause");
    }
    Ok(())
}

/// Grey imagery in RT 90 to match against.
pub trait Reference: Sync {
    /// Grey at RT 90 (e, n), averaged over a `res` square; `None` where there is none.
    fn grey(&self, e: f64, n: f64, res: f64) -> Option<f32>;
}

impl Reference for OrthoRef {
    fn grey(&self, e: f64, n: f64, res: f64) -> Option<f32> {
        let mut v = [0f32; 3];
        box_average(e, n, res, |e, n| match self.rasters.iter().any(|(_, r)| r.sample(e, n, &mut v)) {
            true => Some(v[0]),
            false => self.tile_grey(e, n),
        })
    }
}

/// A stitched map's z15 tiles (grey + alpha) around one area, all loaded up front.
pub struct Stitched {
    tiles: HashMap<(u32, u32), image::GrayAlphaImage>,
}

pub const STITCHED_ZOOM: u8 = 15;

impl Stitched {
    /// The tiles of `<tiles>/15` touching a WGS 84 box (west, south, east, north).
    pub fn load(tiles: &Path, b: [f64; 4]) -> Self {
        let n = f64::from(1u32 << STITCHED_ZOOM);
        let tx = |lon: f64| ((lon + 180.0) / 360.0 * n) as u32;
        let ty = |lat: f64| ((1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * n) as u32;
        let keys: Vec<(u32, u32)> = (ty(b[3])..=ty(b[1])).flat_map(|y| (tx(b[0])..=tx(b[2])).map(move |x| (x, y))).collect();
        let tiles = keys
            .par_iter()
            .filter_map(|&(x, y)| Some(((x, y), image::open(tiles.join(format!("{STITCHED_ZOOM}/{x}/{y}.png"))).ok()?.to_luma_alpha8())))
            .collect();
        Self { tiles }
    }

    /// Bilinear grey at a WGS 84 lon/lat; `None` where the map has no (opaque) data.
    pub fn grey_lonlat(&self, lon: f64, lat: f64) -> Option<f32> {
        let n = f64::from(1u32 << STITCHED_ZOOM) * 256.0;
        let gx = (lon + 180.0) / 360.0 * n - 0.5;
        let gy = (1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * n - 0.5;
        let (x0, y0) = (gx.floor(), gy.floor());
        let (fx, fy) = ((gx - x0) as f32, (gy - y0) as f32);
        let mut v = [0f32; 4];
        for (k, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
            let (px, py) = ((x0 as i64 + dx) as u32, (y0 as i64 + dy) as u32);
            let p = self.tiles.get(&(px / 256, py / 256))?.get_pixel(px % 256, py % 256).0;
            if p[1] < 255 {
                return None;
            }
            v[k] = p[0] as f32;
        }
        Some((v[0] * (1.0 - fx) + v[1] * fx) * (1.0 - fy) + (v[2] * (1.0 - fx) + v[3] * fx) * fy)
    }
}

impl Reference for Stitched {
    fn grey(&self, e: f64, n: f64, res: f64) -> Option<f32> {
        box_average(e, n, res, |e, n| {
            let (lon, lat) = common::sweref::RT90.to_lonlat(e, n);
            self.grey_lonlat(lon, lat)
        })
    }
}

fn tile_px_rt90(e: f64, n: f64) -> (f64, f64) {
    let (lon, lat) = common::sweref::RT90.to_lonlat(e, n);
    tile_px(lon, lat)
}

// ---------------------------------------------------------------------------------------------
// Matching

/// Mean of `f` over a `res` square around (e, n), sampled about every 2 m (at least 2 × 2);
/// `None` if any sample is.
pub fn box_average(e: f64, n: f64, res: f64, mut f: impl FnMut(f64, f64) -> Option<f32>) -> Option<f32> {
    let k = ((res / 2.0).round() as usize).max(2);
    let mut sum = 0.0;
    for j in 0..k {
        for i in 0..k {
            sum += f(e + ((i as f64 + 0.5) / k as f64 - 0.5) * res, n + ((j as f64 + 0.5) / k as f64 - 0.5) * res)?;
        }
    }
    Some(sum / (k * k) as f32)
}

/// A `w` × `h` grid sampled around (e, n) at `res`, north up; `None` if any cell is missing.
pub fn grid(e: f64, n: f64, w: usize, h: usize, res: f64, f: impl Fn(f64, f64) -> Option<f32>) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(w * h);
    for r in 0..h {
        for c in 0..w {
            out.push(f(e + (c as f64 - w as f64 / 2.0 + 0.5) * res, n - (r as f64 - h as f64 / 2.0 + 0.5) * res)?);
        }
    }
    Some(out)
}

pub fn std_dev(v: &[f32]) -> f64 {
    let n = v.len() as f64;
    let m = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    (v.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / n).sqrt()
}

/// Best placement of a `w`² patch inside a `(w + 2r)`² window: offset of the patch centre
/// from the window centre (pixels, x right, y down, sub-pixel), its correlation, and the
/// best correlation more than 3 pixels away.
pub fn ncc_search(patch: &[f32], w: usize, win: &[f32], r: usize) -> Option<(f64, f64, f64, f64)> {
    let ww = w + 2 * r;
    let n = (w * w) as f64;
    let mean = patch.iter().map(|&v| v as f64).sum::<f64>() / n;
    let norm = patch.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>().sqrt();
    if norm <= 0.0 {
        return None;
    }
    let p: Vec<f32> = patch.iter().map(|&v| ((v as f64 - mean) / norm) as f32).collect();
    // Integral images of the window for its sums and sums of squares.
    let mut s1 = vec![0f64; (ww + 1) * (ww + 1)];
    let mut s2 = vec![0f64; (ww + 1) * (ww + 1)];
    for y in 0..ww {
        for x in 0..ww {
            let v = win[y * ww + x] as f64;
            let i = (y + 1) * (ww + 1) + x + 1;
            s1[i] = v + s1[i - 1] + s1[i - ww - 1] - s1[i - ww - 2];
            s2[i] = v * v + s2[i - 1] + s2[i - ww - 1] - s2[i - ww - 2];
        }
    }
    let rect = |s: &[f64], x: usize, y: usize| s[(y + w) * (ww + 1) + x + w] - s[y * (ww + 1) + x + w] - s[(y + w) * (ww + 1) + x] + s[y * (ww + 1) + x];
    let side = 2 * r + 1;
    let mut score = vec![f64::MIN; side * side];
    for oy in 0..side {
        for ox in 0..side {
            let (a, b) = (rect(&s1, ox, oy), rect(&s2, ox, oy));
            let var = b - a * a / n;
            if var <= 1e-6 {
                continue;
            }
            let mut dot = 0f32;
            for y in 0..w {
                let row = &win[(oy + y) * ww + ox..(oy + y) * ww + ox + w];
                let pr = &p[y * w..(y + 1) * w];
                dot += row.iter().zip(pr).map(|(a, b)| a * b).sum::<f32>();
            }
            score[oy * side + ox] = dot as f64 / var.sqrt();
        }
    }
    let (best, &s) = score.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    let (bx, by) = (best % side, best / side);
    let second = score
        .iter()
        .enumerate()
        .filter(|(i, _)| (i % side).abs_diff(bx) > 3 || (i / side).abs_diff(by) > 3)
        .map(|(_, &v)| v)
        .fold(f64::MIN, f64::max);
    // Sub-pixel: parabola through the neighbours (not at the search's rim).
    let sub = |m: f64, c: f64, p: f64| {
        let d = m - 2.0 * c + p;
        if d < 0.0 { ((m - p) / (2.0 * d)).clamp(-0.5, 0.5) } else { 0.0 }
    };
    let dx = if bx > 0 && bx + 1 < side { sub(score[by * side + bx - 1], s, score[by * side + bx + 1]) } else { 0.0 };
    let dy = if by > 0 && by + 1 < side { sub(score[(by - 1) * side + bx], s, score[(by + 1) * side + bx]) } else { 0.0 };
    let at_rim = bx == 0 || by == 0 || bx + 1 == side || by + 1 == side;
    if at_rim {
        return None;
    }
    Some((bx as f64 + dx - r as f64, by as f64 + dy - r as f64, s, second))
}

/// One matched block: where its centre is on the sheet (nominal) and on the ground (true).
#[derive(Clone, Copy, Debug)]
struct Obs {
    nominal: (f64, f64),
    truth: (f64, f64),
    ncc: f64,
    sheet: usize,
    /// 0: the orthophotos, 1: the stitched 1929–35 map (less accurate, weighted down).
    source: u8,
    weight: f64,
}

impl Obs {
    fn d(&self) -> [f64; 2] {
        [self.nominal.0 - self.truth.0, self.nominal.1 - self.truth.1]
    }
}

/// Nominal RT 90 box of a cell: min e, min n, max e, max n.
pub fn cell_rt90(cell: (i32, i32)) -> [f64; 4] {
    let b = cell_bounds(cell);
    let pts = [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])].map(|(lon, lat)| RT90_BESSEL.to_grid(lon, lat));
    pts.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |r, &(e, n)| [r[0].min(e), r[1].min(n), r[2].max(e), r[3].max(n)])
}

/// A reference with its source id (see `Obs`) and weight.
type Refs<'a> = [(&'a dyn Reference, u8, f64)];

/// Matches blocks of one sheet's cell against the references, searching around `prior`
/// (nominal − true). `pass` is (block px, resolution, search radius px, step m). A block uses
/// the first reference that has its whole search window (the orthophotos win where both do).
fn match_blocks(layer: &Layer, refs: &Refs, cell: (i32, i32), sheet: usize, prior: [f64; 2], pass: (usize, f64, usize, f64)) -> Vec<Obs> {
    let (w, res, r, step) = pass;
    let b = cell_rt90(cell);
    let half = w as f64 * res / 2.0;
    let mut centres = Vec::new();
    let mut n = b[1] + half;
    while n <= b[3] - half {
        let mut e = b[0] + half;
        while e <= b[2] - half {
            centres.push((e, n));
            e += step;
        }
        n += step;
    }
    centres
        .into_par_iter()
        .filter_map(|(e, n)| {
            // Only blocks within this sheet's own cell (neighbours aren't loaded).
            let (lon, lat) = RT90_BESSEL.to_lonlat(e, n);
            if cell_of(lon, lat) != cell {
                return None;
            }
            let patch = grid(e, n, w, w, res, |e, n| layer.grey_nominal(e, n, res))?;
            if std_dev(&patch) < MIN_STD {
                return None;
            }
            let (ce, cn) = (e - prior[0], n - prior[1]);
            let (win, source, weight) = refs.iter().find_map(|&(rf, source, weight)| Some((grid(ce, cn, w + 2 * r, w + 2 * r, res, |e, n| rf.grey(e, n, res))?, source, weight)))?;
            if std_dev(&win) < MIN_STD / 2.0 {
                return None;
            }
            let (sx, sy, s, second) = ncc_search(&patch, w, &win, r)?;
            (s >= MIN_NCC && s - second >= MIN_MARGIN).then_some(Obs { nominal: (e, n), truth: (ce + sx * res, cn - sy * res), ncc: s, sheet, source, weight })
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn percentiles(mut v: Vec<f64>) -> [f64; 3] {
    if v.is_empty() {
        return [f64::NAN; 3];
    }
    v.sort_by(f64::total_cmp);
    [v[v.len() / 2], v[(v.len() * 9 / 10).min(v.len() - 1)], v[v.len() - 1]]
}

// ---------------------------------------------------------------------------------------------
// Shading: the print's uneven tone

/// Blocks (pixels) the scan is measured in, and the gain grid's size.
const SHADE_BLOCK: u32 = 16;
const SHADE_GRID: usize = 12;
/// A block is flat tint if its grey spread is below this.
const FLAT_STD: f64 = 5.0;
/// Sheets with less sea than this (fraction of blocks) are left as they are.
const MIN_SEA: f64 = 0.15;
const SHADE_LIMITS: (f32, f32) = (0.85, 1.2);

/// A flat block of a scan: centre (fractions of the scan's width and height) and colour.
type Block = (f64, f64, [f32; 3]);

/// The sea's printed tint on a scan, the flat blocks of that tint, and the number of blocks
/// looked at; `None` if the scan has no flat tint to speak of.
pub fn sea_of(img: &RgbImage, corners: &[[f64; 2]; 4]) -> Option<([f32; 3], Vec<Block>, usize)> {
    let (w, h) = img.dimensions();
    let margin = 30.0;
    let x0 = (corners.iter().map(|p| p[0]).fold(f64::MAX, f64::min) + margin).max(0.0) as u32;
    let y0 = (corners.iter().map(|p| p[1]).fold(f64::MAX, f64::min) + margin).max(0.0) as u32;
    let x1 = ((corners.iter().map(|p| p[0]).fold(f64::MIN, f64::max) - margin) as u32).min(w);
    let y1 = ((corners.iter().map(|p| p[1]).fold(f64::MIN, f64::max) - margin) as u32).min(h);
    // Flat blocks: centre and mean colour.
    let mut blocks: Vec<(f64, f64, [f32; 3], bool)> = Vec::new();
    let mut by = y0;
    while by + SHADE_BLOCK <= y1 {
        let mut bx = x0;
        while bx + SHADE_BLOCK <= x1 {
            let (mut sum, mut g1, mut g2, mut n) = ([0f64; 3], 0f64, 0f64, 0f64);
            for y in (by..by + SHADE_BLOCK).step_by(2) {
                for x in (bx..bx + SHADE_BLOCK).step_by(2) {
                    let p = img.get_pixel(x, y).0;
                    let g = 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
                    for c in 0..3 {
                        sum[c] += p[c] as f64;
                    }
                    (g1, g2, n) = (g1 + g, g2 + g * g, n + 1.0);
                }
            }
            let std = (g2 / n - (g1 / n).powi(2)).max(0.0).sqrt();
            let half = SHADE_BLOCK as f64 / 2.0;
            blocks.push(((bx as f64 + half) / w as f64, (by as f64 + half) / h as f64, sum.map(|v| (v / n) as f32), std < FLAT_STD));
            bx += SHADE_BLOCK;
        }
        by += SHADE_BLOCK;
    }
    // The sea tint: the commonest grey among flat blocks, then its median colour.
    let grey = |c: &[f32; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let mut hist = [0usize; 256];
    for b in blocks.iter().filter(|b| b.3) {
        hist[grey(&b.2).clamp(0.0, 255.0) as usize] += 1;
    }
    let peak = (0..256usize).max_by_key(|&i| hist[i.saturating_sub(2)..(i + 3).min(256)].iter().sum::<usize>())? as f32;
    let near: Vec<&[f32; 3]> = blocks.iter().filter(|b| b.3 && (grey(&b.2) - peak).abs() < 8.0).map(|b| &b.2).collect();
    if near.is_empty() {
        return None;
    }
    let tint: [f32; 3] = std::array::from_fn(|c| {
        let mut v: Vec<f32> = near.iter().map(|p| p[c]).collect();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    });
    let sea: Vec<Block> = blocks.iter().filter(|b| b.3 && (0..3).all(|c| (b.2[c] - tint[c]).abs() < 25.0)).map(|b| (b.0, b.1, b.2)).collect();
    Some((tint, sea, blocks.len()))
}

/// The sea is printed as one flat tint, so where it is darker or lighter the print or scan
/// is: gains that make the sea even, smooth over ~400 m, interpolated over land.
fn shading_of(img: &RgbImage, corners: &[[f64; 2]; 4]) -> Option<Shading> {
    let (tint, sea, blocks) = sea_of(img, corners)?;
    if (sea.len() as f64) < MIN_SEA * blocks as f64 {
        return None;
    }
    // Median sea colour per grid cell, holes filled from their neighbours, then smoothed.
    let n = SHADE_GRID;
    let mut cells: Vec<Vec<[f32; 3]>> = vec![Vec::new(); n * n];
    for b in &sea {
        let (cx, cy) = (((b.0 * n as f64) as usize).min(n - 1), ((b.1 * n as f64) as usize).min(n - 1));
        cells[cy * n + cx].push(b.2);
    }
    let val: Vec<Option<[f32; 3]>> = cells
        .iter()
        .map(|v| {
            (v.len() >= 8).then(|| {
                std::array::from_fn(|c| {
                    let mut x: Vec<f32> = v.iter().map(|p| p[c]).collect();
                    x.sort_by(f32::total_cmp);
                    x[x.len() / 2]
                })
            })
        })
        .collect();
    let known: Vec<bool> = val.iter().map(Option::is_some).collect();
    let mut grid: Vec<[f32; 3]> = val.iter().map(|v| v.unwrap_or(tint)).collect();
    let neighbours = |i: usize| {
        let (x, y) = (i % n, i / n);
        [(x > 0).then(|| i - 1), (x + 1 < n).then(|| i + 1), (y > 0).then(|| i - n), (y + 1 < n).then(|| i + n)].into_iter().flatten()
    };
    for _ in 0..200 {
        for i in 0..n * n {
            if !known[i] {
                let (sum, k) = neighbours(i).fold(([0f32; 3], 0), |(s, k), j| ([s[0] + grid[j][0], s[1] + grid[j][1], s[2] + grid[j][2]], k + 1));
                grid[i] = sum.map(|v| v / k as f32);
            }
        }
    }
    for _ in 0..2 {
        grid = (0..n * n)
            .map(|i| {
                let (sum, k) = neighbours(i).chain([i]).fold(([0f32; 3], 0), |(s, k), j| ([s[0] + grid[j][0], s[1] + grid[j][1], s[2] + grid[j][2]], k + 1));
                sum.map(|v| v / k as f32)
            })
            .collect();
    }
    let gains = grid.iter().map(|g| std::array::from_fn(|c| (tint[c] / g[c].max(1.0)).clamp(SHADE_LIMITS.0, SHADE_LIMITS.1))).collect();
    Some(Shading { nx: n, ny: n, gains })
}

// ---------------------------------------------------------------------------------------------
// Colour balance

/// Width of the strips compared along a shared edge (pixels from the edge, past the inset).
const STRIP_PX: (f64, f64) = (12.0, 80.0);
/// Quantiles of the strips that should agree across an edge.
const QUANTILES: [f64; 5] = [0.1, 0.25, 0.5, 0.75, 0.9];
/// Pull of each sheet towards no change (keeps the whole layer's tone).
const BALANCE_PRIOR: f64 = 0.3;

/// Tone quantiles (per channel) of the strips just inside a sheet's four edges: west, east,
/// south, north. Sampled from the sheet alone, so sheets can be processed one at a time.
pub type Strips = [[[f64; QUANTILES.len()]; 3]; 4];

fn edge_strips(s: &Sheet) -> Strips {
    let b = s.bounds;
    // Pixel size in degrees, from the sheet's size in pixels.
    let (dlon, dlat) = ((b[2] - b[0]) * s.inset.0 / INSET_PX, (b[3] - b[1]) * s.inset.1 / INSET_PX);
    std::array::from_fn(|side| {
        let mut v: [Vec<f32>; 3] = Default::default();
        for k in 0..400 {
            let t = (k as f64 + 0.5) / 400.0;
            let mut d = STRIP_PX.0;
            while d < STRIP_PX.1 {
                let (lon, lat) = match side {
                    0 => (b[0] + d * dlon, b[1] + t * (b[3] - b[1])),
                    1 => (b[2] - d * dlon, b[1] + t * (b[3] - b[1])),
                    2 => (b[0] + t * (b[2] - b[0]), b[1] + d * dlat),
                    _ => (b[0] + t * (b[2] - b[0]), b[3] - d * dlat),
                };
                let (x, y) = s.pixel(lon, lat);
                let c = s.rgb(x, y);
                for ch in 0..3 {
                    v[ch].push(c[ch]);
                }
                d += 4.0;
            }
        }
        std::array::from_fn(|ch| {
            v[ch].sort_by(f32::total_cmp);
            QUANTILES.map(|p| v[ch][((v[ch].len() - 1) as f64 * p) as usize] as f64 / 100.0)
        })
    })
}

/// Per-sheet gain and offset per channel so that the strips along every shared edge have the
/// same tone distribution on both sides (least squares over their quantiles).
fn colour_balance(strips: &HashMap<(i32, i32), Strips>) -> HashMap<(i32, i32), [[f64; 2]; 3]> {
    let cells: Vec<(i32, i32)> = strips.keys().copied().collect();
    let index: HashMap<(i32, i32), usize> = cells.iter().enumerate().map(|(i, c)| (*c, i)).collect();
    // (sheet, its side, neighbour, the neighbour's facing side): east (col − 1) and north (row + 1).
    let mut pairs = Vec::new();
    for (&c, &i) in &index {
        for (other, side, facing) in [((c.0 - 1, c.1), 1, 0), ((c.0, c.1 + 1), 3, 2)] {
            if let Some(&j) = index.get(&other) {
                pairs.push((i, side, j, facing));
            }
        }
    }
    let n = cells.len();
    let mut out: HashMap<(i32, i32), [[f64; 2]; 3]> = cells.iter().map(|c| (*c, identity_colour())).collect();
    if pairs.is_empty() {
        return out;
    }
    for ch in 0..3 {
        // Normal equations of: g_i q_i + o_i − g_j q_j − o_j = 0 for each quantile, plus the
        // prior g = 1, o = 0 (offsets in units of 100 grey levels for conditioning).
        let m = 2 * n;
        let mut ata = vec![0.0; m * m];
        let mut atb = vec![0.0; m];
        let mut add = |row: &[(usize, f64)], rhs: f64, w: f64| {
            for &(i, a) in row {
                for &(j, b) in row {
                    ata[i * m + j] += w * a * b;
                }
                atb[i] += w * a * rhs;
            }
        };
        for &(i, side, j, facing) in &pairs {
            let (a, b) = (strips[&cells[i]][side][ch], strips[&cells[j]][facing][ch]);
            for q in 0..QUANTILES.len() {
                add(&[(2 * i, a[q]), (2 * i + 1, 1.0), (2 * j, -b[q]), (2 * j + 1, -1.0)], 0.0, 1.0);
            }
        }
        for i in 0..n {
            add(&[(2 * i, 1.0)], 1.0, BALANCE_PRIOR);
            add(&[(2 * i + 1, 1.0)], 0.0, BALANCE_PRIOR);
        }
        let x = solve_dense(ata, atb, m);
        // The same affine map after every sheet's keeps them in agreement: pick the one that
        // makes the average sheet unchanged (the fit alone drifts towards less contrast).
        let (g, o) = ((0..n).map(|i| x[2 * i]).sum::<f64>() / n as f64, (0..n).map(|i| x[2 * i + 1]).sum::<f64>() / n as f64);
        for (i, c) in cells.iter().enumerate() {
            out.get_mut(c).unwrap()[ch] = [x[2 * i] / g, (x[2 * i + 1] - o) / g * 100.0];
        }
    }
    out
}

/// Gaussian elimination with partial pivoting (small systems).
fn solve_dense(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for col in 0..n {
        let piv = (col..n).max_by(|&r, &s| a[r * n + col].abs().total_cmp(&a[s * n + col].abs())).unwrap();
        if piv != col {
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        let d = a[col * n + col];
        for r in col + 1..n {
            let f = a[r * n + col] / d;
            if f != 0.0 {
                for k in col..n {
                    a[r * n + k] -= f * a[col * n + k];
                }
                b[r] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        x[r] = (b[r] - (r + 1..n).map(|k| a[r * n + k] * x[k]).sum::<f64>()) / a[r * n + r];
    }
    x
}

// ---------------------------------------------------------------------------------------------
// The correction field

/// Fits the field to the observations with weights `w` (0 leaves one out); returns the field
/// and the final per-observation robust weights.
fn fit_field(obs: &[Obs], keep: &[bool], frame: &Field, smooth: f64) -> (Field, Vec<f64>) {
    let mut field = frame.clone();
    let nodes = field.nx * field.ny;
    let used: Vec<usize> = (0..obs.len()).filter(|&k| keep[k]).collect();
    let prior = {
        let ds: Vec<[f64; 2]> = used.iter().map(|&k| obs[k].d()).collect();
        [median(ds.iter().map(|d| d[0]).collect()), median(ds.iter().map(|d| d[1]).collect())]
    };
    let prior = if prior[0].is_nan() { [0.0, 0.0] } else { prior };
    let wts: Vec<[(usize, f64); 4]> = obs.iter().map(|o| field.weights(o.truth.0, o.truth.1)).collect();
    let mut robust = vec![1.0; obs.len()];
    let mut x: [Vec<f64>; 2] = [vec![prior[0]; nodes], vec![prior[1]; nodes]];
    const ANCHOR: f64 = 1e-3;
    for iter in 0..8 {
        let weight: Vec<f64> = (0..obs.len()).map(|k| if keep[k] { robust[k] * obs[k].ncc * obs[k].weight } else { 0.0 }).collect();
        let apply = |v: &[f64], out: &mut [f64]| {
            out.iter_mut().zip(v).for_each(|(o, &vi)| *o = ANCHOR * vi);
            for &k in &used {
                if weight[k] == 0.0 {
                    continue;
                }
                let bv: f64 = wts[k].iter().map(|&(i, w)| w * v[i]).sum();
                for &(i, w) in &wts[k] {
                    out[i] += weight[k] * w * bv;
                }
            }
            for y in 0..field.ny {
                for xx in 0..field.nx {
                    let i = y * field.nx + xx;
                    for j in [(xx + 1 < field.nx).then_some(i + 1), (y + 1 < field.ny).then_some(i + field.nx)].into_iter().flatten() {
                        let diff = smooth * (v[i] - v[j]);
                        out[i] += diff;
                        out[j] -= diff;
                    }
                }
            }
        };
        for c in 0..2 {
            let mut b = vec![ANCHOR * prior[c]; nodes];
            for &k in &used {
                for &(i, w) in &wts[k] {
                    b[i] += weight[k] * w * obs[k].d()[c];
                }
            }
            conjugate_gradient(&apply, &b, &mut x[c]);
        }
        field.d = (0..nodes).map(|i| [x[0][i], x[1][i]]).collect();
        // Huber weights; clear mismatches drop out after a few rounds.
        for &k in &used {
            let p = field.at(obs[k].truth.0, obs[k].truth.1);
            let d = obs[k].d();
            let res = (p[0] - d[0]).hypot(p[1] - d[1]);
            robust[k] = if iter >= 3 && res > OUTLIER_M { 0.0 } else if res > HUBER_M { HUBER_M / res } else { 1.0 };
        }
    }
    (field, robust)
}

fn conjugate_gradient(apply: &dyn Fn(&[f64], &mut [f64]), b: &[f64], x: &mut [f64]) {
    let n = b.len();
    let mut ax = vec![0.0; n];
    apply(x, &mut ax);
    let mut r: Vec<f64> = b.iter().zip(&ax).map(|(b, a)| b - a).collect();
    let mut p = r.clone();
    let mut rr: f64 = r.iter().map(|v| v * v).sum();
    let tol = 1e-12 * b.iter().map(|v| v * v).sum::<f64>().max(1e-9);
    let mut ap = vec![0.0; n];
    for _ in 0..4 * n.max(100) {
        if rr <= tol {
            break;
        }
        apply(&p, &mut ap);
        let alpha = rr / p.iter().zip(&ap).map(|(a, b)| a * b).sum::<f64>();
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rr2: f64 = r.iter().map(|v| v * v).sum();
        for i in 0..n {
            p[i] = r[i] + rr2 / rr * p[i];
        }
        rr = rr2;
    }
}

// ---------------------------------------------------------------------------------------------

/// Chooses a sheet's scan and finds its neatline (cached in the sheet's directory).
fn neatline_of(dir: &Path, series: &Series, id: SheetId, page: &super::Page) -> Result<neatline::Neatline> {
    let sdir = sheet_dir(dir, series, id);
    let cache = sdir.join(format!("{}.neatline.json", page.file.trim_end_matches(".jpg")));
    if let Ok(n) = crate::read_json(&cache) {
        return Ok(n);
    }
    let img = image::open(sdir.join(&page.file))?.to_rgb8();
    let n = neatline::detect(&img).with_context(|| format!("{} {}", id.name(), page.file))?;
    // The corners' aspect must be the graticule cell's (paper shrinks a little, unevenly).
    let b = cell_bounds(id.cell(series)?);
    let g = |lon: f64, lat: f64| RT90_BESSEL.to_grid(lon, lat);
    let d = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1);
    let want = (d(g(b[0], b[1]), g(b[2], b[1])) + d(g(b[0], b[3]), g(b[2], b[3]))) / (2.0 * d(g(b[0], b[1]), g(b[0], b[3])));
    let c = n.corners;
    let px = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let aspect = |c: &[[f64; 2]; 4]| (px(c[0], c[1]) + px(c[2], c[3])) / (px(c[0], c[2]) + px(c[1], c[3]));
    let mut n = n;
    let got = aspect(&c);
    if (got / want - 1.0).abs() > 0.01 {
        // The printed map may stop short of the frame (a county boundary runs through it).
        match neatline::repair(&img, &n, want).filter(|r| (aspect(&r.corners) / want - 1.0).abs() <= 0.01) {
            Some(r) => {
                tracing::info!("{} {}: map stops short of the frame (aspect {got:.3}); frame line found on the blank paper", id.name(), page.file);
                n = r;
            }
            None => bail!("{} {}: neatline aspect {got:.4}, the graticule's is {want:.4}", id.name(), page.file),
        }
    }
    crate::write_json(&cache, &n)?;
    Ok(n)
}

/// A worker tile is fetched for a sheet where its scan shows this much grey spread (land or
/// shore; open water matches nothing).
const LAND_STD: f64 = 12.0;
/// Weight of a block matched against the stitched 1929–35 map (10–27 m off in places) rather
/// than the orthophotos.
const STITCHED_WEIGHT: f64 = 0.25;
/// Coarse matches that settle a scan's place (its other scans aren't tried then).
const CLEAR_MATCH: usize = 6;
/// Blocks with texture a sheet needs before a failed match makes us look for it nearby.
const LAND_BLOCKS: usize = 10;

/// A scan with its neatline.
type Scan = (super::Page, neatline::Neatline);

pub async fn run(cache: &Path, args: &GeorefArgs) -> Result<()> {
    let series = series(&args.map.map)?;
    let dir = args.map.dir(cache);
    let ids = if args.sheets.is_empty() { fetched_sheets(&dir, series) } else { parse_sheets(series, &args.sheets)? };
    if ids.is_empty() {
        bail!("no sheets (run histmap-fetch first)");
    }
    // Each cell with a margin for the search (not the whole box: the layer may have holes).
    let boxes: Vec<[f64; 4]> = ids
        .iter()
        .map(|id| cell_rt90(id.cell(series).unwrap()))
        .map(|b| [b[0] - 500.0, b[1] - 500.0, b[2] + 500.0, b[3] + 500.0])
        .collect();
    let area = boxes.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]);
    let url = Some(args.ref_url.as_str()).filter(|u| !u.is_empty());
    let tile_dir = dir.join(format!("ref{REFERENCE}"));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(args.jobs.max(1)).build()?;

    // Pass 1: every scan's neatline, and where the orthophotos on disk don't cover a sheet, a
    // few textured spots to fetch from the worker.
    let cogs = tokio::task::block_in_place(|| OrthoRef::cogs(cache, REFERENCE, &boxes))?;
    // Per sheet: its scans and the worker tiles it wants (`None`: no usable scan).
    type First = Option<(SheetId, Vec<Scan>, Vec<(u32, u32)>)>;
    let first: Vec<First> = tokio::task::block_in_place(|| {
        pool.install(|| {
            ids.par_iter()
                .map(|&id| -> Result<_> {
                    let mut pages = load_pages(&dir, series, id)?;
                    pages.sort_by_key(|p| std::cmp::Reverse(p.width as u64 * p.height as u64));
                    let mut list = Vec::new();
                    for p in pages {
                        match neatline_of(&dir, series, id, &p) {
                            Ok(n) => list.push((p, n)),
                            Err(e) => tracing::warn!("{}: {e:#}", id.name()),
                        }
                    }
                    if list.is_empty() {
                        tracing::warn!("{}: no scan with a usable neatline; left out", id.name());
                        return Ok(None);
                    }
                    let spots = if url.is_some() { land_tiles(&cogs, &dir, series, id, &list[0])? } else { Vec::new() };
                    Ok(Some((id, list, spots)))
                })
                .collect::<Result<Vec<_>>>()
        })
    })?;
    let first: Vec<_> = first.into_iter().flatten().collect();
    let wanted: Vec<(u32, u32)> = first.iter().flat_map(|f| f.2.iter().copied()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    if let Some(url) = url {
        fetch_ref_tiles(&tile_dir, url, &wanted).await?;
    }

    let stitched = crate::area_dir(cache, &args.stitched)?.join("tiles");
    let first: Vec<(SheetId, Vec<Scan>)> = first.into_iter().map(|(id, l, _)| (id, l)).collect();
    let reference = (cogs, tile_dir);
    tokio::task::block_in_place(|| place(args, series, &dir, first, area, &reference, &stitched, &pool))
}

/// The worker tiles in a sheet's cell that show land or shore and that the COGs on disk
/// don't cover.
fn land_tiles(cogs: &Cogs, dir: &Path, series: &Series, id: SheetId, scan: &Scan) -> Result<Vec<(u32, u32)>> {
    let cell = id.cell(series)?;
    let inside = |&(x, y): &(u32, u32)| {
        let c = tile_rt90(x, y);
        let (e, n) = ((c[0].0 + c[3].0) / 2.0, (c[0].1 + c[3].1) / 2.0);
        let (lon, lat) = RT90_BESSEL.to_lonlat(e, n);
        cell_of(lon, lat) == cell
    };
    let in_cog = |e: f64, n: f64| cogs.iter().any(|(i, _)| i.rt90[0] <= e && e <= i.rt90[2] && i.rt90[1] <= n && n <= i.rt90[3]);
    let tiles: Vec<(u32, u32)> = tiles_in(&cell_rt90(cell)).filter(inside).filter(|&(x, y)| !tile_rt90(x, y).iter().all(|&(e, n)| in_cog(e, n))).collect();
    if tiles.is_empty() {
        return Ok(Vec::new());
    }
    let img = image::open(sheet_dir(dir, series, id).join(&scan.0.file))?.to_rgb8();
    let layer = Layer { sheets: HashMap::from([(cell, Sheet::at(id, cell, img, scan.1.corners))]) };
    // Texture: grey spread on a 16 × 16 grid over the tile (nominal ≈ true within ~20 m).
    Ok(tiles
        .into_par_iter()
        .filter(|&(x, y)| {
            let c = tile_rt90(x, y);
            let v: Vec<f32> = (0..16 * 16)
                .filter_map(|k| {
                    let (fx, fy) = ((k % 16) as f64 / 15.0, (k / 16) as f64 / 15.0);
                    let e = c[0].0 + (c[1].0 - c[0].0) * fx;
                    let n = c[0].1 + (c[2].1 - c[0].1) * fy;
                    layer.grey_nominal(e, n, 8.0)
                })
                .collect();
            v.len() >= 64 && std_dev(&v) >= LAND_STD
        })
        .collect())
}

/// WGS 84 box around a cell (and `margin` cells around it): west, south, east, north.
fn cell_wgs84(cell: (i32, i32), margin: i32) -> [f64; 4] {
    let (a, b) = (cell_bounds((cell.0 + margin, cell.1 - margin)), cell_bounds((cell.0 - margin, cell.1 + margin)));
    let corners = [(a[0], a[1]), (b[2], a[1]), (a[0], b[3]), (b[2], b[3])].map(|(lon, lat)| {
        let (e, n) = RT90_BESSEL.to_grid(lon, lat);
        common::sweref::RT90.to_lonlat(e, n)
    });
    let pad = 0.01;
    [
        corners.iter().map(|c| c.0).fold(f64::MAX, f64::min) - pad,
        corners.iter().map(|c| c.1).fold(f64::MAX, f64::min) - pad,
        corners.iter().map(|c| c.0).fold(f64::MIN, f64::max) + pad,
        corners.iter().map(|c| c.1).fold(f64::MIN, f64::max) + pad,
    ]
}

/// What pass 2 finds for one sheet.
struct Placement {
    geo: SheetGeo,
    strips: Strips,
    obs: Vec<Obs>,
}

/// Pass 2 for one sheet: picks the scan by the coarse match (looking in the neighbouring cells
/// if a sheet with land matches nowhere), measures its tone, and matches its blocks (around
/// `fallback` if it has too few coarse matches of its own).
/// The COGs and where the worker tiles are cached.
type RefSource = (Cogs, PathBuf);

#[allow(clippy::too_many_arguments)]
fn place_sheet(k: usize, id: SheetId, list: Vec<Scan>, series: &Series, dir: &Path, source: &RefSource, stitched: &Path, fallback: Option<[f64; 2]>) -> Result<Placement> {
    let cell = id.cell(series)?;
    // This cell's (and its neighbours', for the search below) reference tiles only.
    let near = |m: i32| {
        let b = cell_rt90((cell.0 + m, cell.1 - m));
        let c = cell_rt90((cell.0 - m, cell.1 + m));
        [b[0] - 500.0, b[1] - 500.0, c[2] + 500.0, c[3] + 500.0]
    };
    let orthos = OrthoRef::around(&source.0, &[near(0)], &source.1);
    let reference = &orthos;
    let vg = Stitched::load(stitched, cell_wgs84(cell, 0));
    let refs: [(&dyn Reference, u8, f64); 2] = [(reference, 0, 1.0), (&vg, 1, STITCHED_WEIGHT)];
    // The newest scan first; the others only if it doesn't clearly match its place.
    let mut tried = Vec::new();
    for (page, nl) in list {
        if tried.first().is_some_and(|t: &(super::Page, neatline::Neatline, Vec<Obs>, Layer)| t.2.len() >= CLEAR_MATCH) {
            break;
        }
        let img = image::open(sheet_dir(dir, series, id).join(&page.file))?.to_rgb8();
        let layer = Layer { sheets: HashMap::from([(cell, Sheet::at(id, cell, img, nl.corners))]) };
        let coarse = match_blocks(&layer, &refs, cell, k, [0.0, 0.0], COARSE);
        tried.push((page, nl, coarse, layer));
    }
    let best = tried.iter().map(|t| t.2.len()).max().unwrap_or(0);
    let mut notes = Vec::new();
    let pick = if tried[0].2.len() * 2 >= best || best < 3 { 0 } else { tried.iter().position(|t| t.2.len() == best).unwrap() };
    if pick != 0 {
        notes.push(format!("{} doesn't match its place; used {}", tried[0].0.file, tried[pick].0.file));
    }
    for (i, t) in tried.iter().enumerate() {
        if i != pick && t.2.len() < 3 && best >= 6 {
            notes.push(format!("{} doesn't match this sheet's place (mis-filed?)", t.0.file));
        }
    }
    let (page, nl, coarse, mut layer) = tried.swap_remove(pick);
    drop(tried);
    if coarse.len() < 3 {
        let land = textured_blocks(&layer, cell);
        if land >= LAND_BLOCKS {
            // A sheet with land that matches nowhere: is it in another cell?
            let vg3 = Stitched::load(stitched, cell_wgs84(cell, 1));
            let orthos3 = OrthoRef::around(&source.0, &[near(1)], &source.1);
            let refs3: [(&dyn Reference, u8, f64); 2] = [(&orthos3, 0, 1.0), (&vg3, 1, STITCHED_WEIGHT)];
            let sheet = layer.sheets.remove(&cell).unwrap();
            let mut img = Some(sheet.img);
            for (dc, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                let c = (cell.0 + dc, cell.1 + dr);
                let trial = Layer { sheets: HashMap::from([(c, Sheet::at(id, c, img.take().unwrap(), nl.corners))]) };
                let n = match_blocks(&trial, &refs3, c, k, [0.0, 0.0], COARSE).len();
                img = Some(trial.sheets.into_values().next().unwrap().img);
                if n >= 6 && n >= 3 * coarse.len().max(1) {
                    notes.push(format!("matches {n} blocks {} column(s) east and {} row(s) north of its place: check the sheet table", -dc, dr));
                }
            }
            layer.sheets.insert(cell, Sheet::at(id, cell, img.unwrap(), nl.corners));
        }
        notes.push(format!("only {} coarse matches ({land} textured blocks): its place isn't checked", coarse.len()));
    }
    // The coarse offset: from the orthophotos if they give enough, else from everything.
    let from = |v: Vec<&Obs>| (v.len() >= 3).then(|| [median(v.iter().map(|o| o.d()[0]).collect()), median(v.iter().map(|o| o.d()[1]).collect())]);
    let own = from(coarse.iter().filter(|o| o.source == 0).collect()).or_else(|| from(coarse.iter().collect()));
    let sheet = layer.sheets.get_mut(&cell).unwrap();
    let shading = shading_of(&sheet.img, &sheet.corners);
    sheet.shading = shading.clone();
    let strips = edge_strips(sheet);
    let prior = own.or(fallback);
    let obs = prior.map_or_else(Vec::new, |p| match_blocks(&layer, &refs, cell, k, p, FINE));
    let geo = SheetGeo {
        id: id.name(),
        page: page.file.clone(),
        width: page.width,
        height: page.height,
        neatline: nl,
        coarse: prior.unwrap_or([f64::NAN; 2]),
        coarse_blocks: coarse.len(),
        blocks: obs.len(),
        ncc: if obs.is_empty() { 0.0 } else { median(obs.iter().map(|o| o.ncc).collect()) },
        notes,
        colour: identity_colour(),
        shading,
    };
    Ok(Placement { geo, strips, obs })
}

/// Coarse blocks of a cell with enough texture to match.
fn textured_blocks(layer: &Layer, cell: (i32, i32)) -> usize {
    let (w, res, _, step) = COARSE;
    let b = cell_rt90(cell);
    let half = w as f64 * res / 2.0;
    let mut n = b[1] + half;
    let mut count = 0;
    while n <= b[3] - half {
        let mut e = b[0] + half;
        while e <= b[2] - half {
            if grid(e, n, w, w, res, |e, n| layer.grey_nominal(e, n, res)).is_some_and(|p| std_dev(&p) >= MIN_STD) {
                count += 1;
            }
            e += step;
        }
        n += step;
    }
    count
}

#[allow(clippy::too_many_arguments)]
fn place(args: &GeorefArgs, series: &Series, dir: &Path, first: Vec<(SheetId, Vec<Scan>)>, area: [f64; 4], reference: &RefSource, stitched: &Path, pool: &rayon::ThreadPool) -> Result<()> {
    let dir = dir.to_path_buf();
    let total = first.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    // Pass 2, a few sheets at a time (a scan is ~120 MB).
    let mut placed: Vec<Placement> = pool.install(|| {
        first
            .par_iter()
            .enumerate()
            .map(|(k, (id, list))| {
                let p = place_sheet(k, *id, list.clone(), series, &dir, reference, stitched, None)?;
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                tracing::info!(
                    "{n}/{total} {}: {} coarse, {} fine blocks ({} on the 1929–35 map), {}",
                    p.geo.id,
                    p.geo.coarse_blocks,
                    p.obs.len(),
                    p.obs.iter().filter(|o| o.source == 1).count(),
                    p.geo.page
                );
                Ok(p)
            })
            .collect::<Result<Vec<_>>>()
    })?;
    // Sheets without an offset of their own: the median of the others'.
    let offsets: Vec<[f64; 2]> = placed.iter().map(|p| p.geo.coarse).filter(|c| !c[0].is_nan()).collect();
    let overall = [median(offsets.iter().map(|d| d[0]).collect()), median(offsets.iter().map(|d| d[1]).collect())];
    if overall[0].is_nan() {
        bail!("no sheet matches the references at all");
    }
    tracing::info!("median coarse offset (nominal − true): {:.1} m E, {:.1} m N", overall[0], overall[1]);
    for (k, (id, list)) in first.iter().enumerate() {
        if placed[k].geo.coarse[0].is_nan() {
            placed[k] = place_sheet(k, *id, list.clone(), series, &dir, reference, stitched, Some(overall))?;
        }
    }
    let strips: HashMap<(i32, i32), Strips> = placed.iter().map(|p| (SheetId::parse(&p.geo.id).unwrap().cell(series).unwrap(), p.strips)).collect();
    let balance = colour_balance(&strips);
    let mut geo = Vec::new();
    let mut obs: Vec<Obs> = Vec::new();
    for p in placed {
        let mut g = p.geo;
        g.colour = balance[&SheetId::parse(&g.id)?.cell(series)?];
        geo.push(g);
        obs.extend(p.obs);
    }
    if obs.len() < 10 {
        bail!("only {} matched blocks", obs.len());
    }

    // The field's frame: all cells plus a node of margin.
    let s = args.step;
    let (e0, n0) = ((area[0] / s).floor() * s - s, (area[1] / s).floor() * s - s);
    let frame = Field { e0, n0, step: s, nx: ((area[2] - e0) / s).ceil() as usize + 2, ny: ((area[3] - n0) / s).ceil() as usize + 2, d: Vec::new() };
    let all = vec![true; obs.len()];
    let (field, robust) = fit_field(&obs, &all, &frame, args.smooth);
    let residual = |f: &Field, o: &Obs| {
        let p = f.at(o.truth.0, o.truth.1);
        (p[0] - o.d()[0]).hypot(p[1] - o.d()[1])
    };
    // Accuracy is measured on the orthophoto blocks only.
    let inliers: Vec<usize> = (0..obs.len()).filter(|&k| robust[k] > 0.0 && obs[k].source == 0).collect();
    // Checkerboard of squares, each half held out in turn.
    let square = |o: &Obs| (((o.truth.0 / HOLDOUT_M).floor() + (o.truth.1 / HOLDOUT_M).floor()) as i64).rem_euclid(2);
    let mut held = Vec::new();
    for parity in 0..2 {
        let keep: Vec<bool> = obs.iter().map(|o| square(o) != parity).collect();
        let (f, _) = fit_field(&obs, &keep, &frame, args.smooth);
        held.extend(inliers.iter().filter(|&&k| square(&obs[k]) == parity).map(|&k| residual(&f, &obs[k])));
    }
    let ortho_blocks = obs.iter().filter(|o| o.source == 0).count();
    let stats = Stats {
        blocks: ortho_blocks,
        stitched_blocks: obs.len() - ortho_blocks,
        outliers: ortho_blocks - inliers.len(),
        residual: percentiles(inliers.iter().map(|&k| residual(&field, &obs[k])).collect()),
        holdout: percentiles(held),
        nominal: {
            let v: Vec<f64> = inliers.iter().map(|&k| obs[k].d()[0].hypot(obs[k].d()[1])).collect();
            [median(v.clone()), v.iter().copied().fold(0.0, f64::max)]
        },
    };
    tracing::info!(
        "{} orthophoto blocks ({} mismatches) and {} on the 1929–35 map; corners only: {:.1} m median, {:.1} m max; after the field: {:.1} m median, {:.1} m p90, {:.1} m max; held out: {:.1} m median, {:.1} m p90, {:.1} m max",
        stats.blocks,
        stats.outliers,
        stats.stitched_blocks,
        stats.nominal[0],
        stats.nominal[1],
        stats.residual[0],
        stats.residual[1],
        stats.residual[2],
        stats.holdout[0],
        stats.holdout[1],
        stats.holdout[2]
    );
    // Per-sheet residuals, for spotting a sheet that doesn't fit.
    for (k, g) in geo.iter().enumerate() {
        let r: Vec<f64> = inliers.iter().filter(|&&i| obs[i].sheet == k).map(|&i| residual(&field, &obs[i])).collect();
        tracing::info!("{}: residual median {:.1} m over {} blocks", g.id, median(r.clone()), r.len());
        for n in &g.notes {
            tracing::warn!("{}: {n}", g.id);
        }
    }
    // The matched blocks, for inspection.
    let dump: Vec<serde_json::Value> = obs
        .iter()
        .zip(&robust)
        .map(|(o, w)| serde_json::json!({ "sheet": geo[o.sheet].id, "nominal": [o.nominal.0, o.nominal.1], "true": [o.truth.0, o.truth.1], "ncc": o.ncc, "weight": w, "source": o.source }))
        .collect();
    crate::write_json(&dir.join("blocks.json"), &dump)?;
    crate::write_json(&dir.join("georef.json"), &Georef { sheets: geo, field, stats })?;
    Ok(())
}
