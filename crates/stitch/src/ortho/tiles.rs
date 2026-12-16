//! `stitch ortho-tiles`: one PMTiles archive of web-mercator WebP tiles per orthophoto layer,
//! for the tiles a stitched area covers.
//!
//! Leaf tiles (`--maxzoom`) are sampled bilinearly from the COG level `ortho-fetch` kept for
//! that zoom (RT90 positions from an exact transform on a 17 × 17 grid per tile, bilinear in
//! between: well under a centimetre). Where several COGs cover a pixel the layer's preferred
//! collection wins, then the newest flight. Work goes by z12 cell; each cell's pyramid up to
//! z12 is built from its own leaves (2 × 2 averages, alpha-weighted), the rest of the pyramid
//! from the z12 tiles at the end. Area outside every COG is transparent.

use super::{Item, LAYERS, Layer, cog, layer, level_paths, load_items, pmtiles, tile_lonlat, tiles_at};
use anyhow::{Context, Result, bail};
use common::sweref::RT90;
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

const TILE: usize = 256;
const CELL_ZOOM: u8 = 12;
/// Grid nodes per tile side for the RT90 transform.
const NODES: usize = 17;
/// Decoded COG levels kept around (a 1 m grey level is 25 MB, colour 75 MB).
const RASTER_CACHE: usize = 40;

#[derive(clap::Args)]
pub struct TilesArgs {
    /// Stitched area whose tiles the orthophoto tiles cover.
    #[arg(long, default_value = "vg-1935")]
    area: String,
    /// Layers, comma separated.
    #[arg(long, value_delimiter = ',', default_value = "60,75,95,01,05,85")]
    layers: Vec<String>,
    /// Only the part inside west,south,east,north (degrees), e.g. a test area.
    #[arg(long, value_delimiter = ',')]
    bbox: Option<Vec<f64>>,
    #[arg(long, default_value_t = 8)]
    minzoom: u8,
    /// Leaf zoom; must match the `--maxzoom` the COGs were fetched for.
    #[arg(long, default_value_t = 16)]
    maxzoom: u8,
    /// WebP quality.
    #[arg(long, default_value_t = 78.0)]
    quality: f32,
    /// Output directory for `<key>.pmtiles` and `layers.json`.
    #[arg(long)]
    out: Option<PathBuf>,
}

/// Leaf tiles by z12 cell.
type Leaves = BTreeMap<(u32, u32), Vec<(u32, u32)>>;

/// One layer's archive, as listed in `layers.json`.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct Archive {
    pub key: String,
    /// "1956–64" etc.: the flight years actually used.
    pub years: String,
    pub file: String,
    pub bytes: u64,
    pub tiles: usize,
    pub minzoom: u8,
    pub maxzoom: u8,
    pub bounds: [f64; 4],
    pub colour: bool,
}

pub fn run(cache: &Path, args: &TilesArgs) -> Result<()> {
    if args.maxzoom < CELL_ZOOM || args.minzoom > CELL_ZOOM {
        bail!("zooms must straddle {CELL_ZOOM}");
    }
    let limit = match args.bbox.as_deref() {
        None => None,
        Some(&[w, s, e, n]) => Some([w, s, e, n]),
        Some(_) => bail!("--bbox takes west,south,east,north"),
    };
    let out = args.out.clone().unwrap_or_else(|| cache.join("ortho-pmtiles"));
    std::fs::create_dir_all(&out)?;
    let leaves = leaf_tiles(cache, &args.area, args.maxzoom, limit)?;
    tracing::info!("{} z{} tiles in {} z{CELL_ZOOM} cells", leaves.values().map(Vec::len).sum::<usize>(), args.maxzoom, leaves.len());
    let index = out.join("layers.json");
    let mut archives: Vec<Archive> = std::fs::read(&index).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    for key in &args.layers {
        let a = tile_layer(cache, layer(key)?, &leaves, args, &out)?;
        archives.retain(|x| x.key != a.key);
        archives.push(a);
    }
    archives.sort_by_key(|a| LAYERS.iter().position(|l| l.key == a.key));
    std::fs::write(&index, serde_json::to_vec_pretty(&archives)?)?;
    Ok(())
}

/// Leaf tiles to make, grouped by z12 cell: the area's z15 tiles taken to `maxzoom`.
fn leaf_tiles(cache: &Path, area: &str, maxzoom: u8, limit: Option<[f64; 4]>) -> Result<Leaves> {
    let base = 15.min(maxzoom);
    let mut out = Leaves::new();
    for (x, y) in tiles_at(cache, area, base)? {
        if let Some(l) = limit {
            let b = tile_lonlat(base, x, y);
            if !(b[0] < l[2] && l[0] < b[2] && b[1] < l[3] && l[1] < b[3]) {
                continue;
            }
        }
        let k = maxzoom - base;
        for dy in 0..1u32 << k {
            for dx in 0..1u32 << k {
                let (lx, ly) = ((x << k) + dx, (y << k) + dy);
                let s = maxzoom - CELL_ZOOM;
                out.entry((lx >> s, ly >> s)).or_default().push((lx, ly));
            }
        }
    }
    if out.is_empty() {
        bail!("no tiles of {area} in the bbox");
    }
    Ok(out)
}

/// An item with its level for the leaf zoom, in order of preference.
struct Source {
    item: Item,
    meta: cog::Level,
    slab: PathBuf,
}

fn tile_layer(cache: &Path, layer: &Layer, leaves: &Leaves, args: &TilesArgs, out: &Path) -> Result<Archive> {
    let started = std::time::Instant::now();
    // Candidates in order of preference: collection order, then newest flight.
    let mut sources = Vec::new();
    let mut missing = 0;
    for (rank, collection) in layer.collections.iter().enumerate() {
        let mut items = load_items(cache, collection)?;
        items.sort_by_key(|i| std::cmp::Reverse(i.year));
        for item in items {
            let level = (0..8).find_map(|k| {
                let (meta, slab) = level_paths(cache, collection, &item.id, k);
                let m: cog::Level = serde_json::from_slice(&std::fs::read(&meta).ok()?).ok()?;
                std::fs::metadata(&slab).ok().filter(|s| s.len() == m.slab.1 - m.slab.0)?;
                Some((k, m, slab))
            });
            match level {
                Some((_, meta, slab)) => sources.push((rank, Source { item, meta, slab })),
                None => missing += 1,
            }
        }
    }
    sources.sort_by_key(|(rank, s)| (*rank, std::cmp::Reverse(s.item.year)));
    let sources: Vec<Source> = sources.into_iter().map(|(_, s)| s).collect();
    if sources.is_empty() {
        bail!("layer {}: nothing fetched (run ortho-fetch)", layer.key);
    }
    tracing::info!("layer {}: {} COG levels on disk, {missing} items not fetched", layer.key, sources.len());

    let cache_rasters = RasterCache::default();
    let archive = out.join(format!("{}.pmtiles", layer.key));
    let writer = Mutex::new(pmtiles::Writer::new(archive.with_extension("spool"))?);
    let used_years = Mutex::new(BTreeSet::new());
    let tops: Vec<((u32, u32), Option<Rgba>)> = leaves
        .par_iter()
        .map(|(&cell, tiles)| -> Result<((u32, u32), Option<Rgba>)> {
            let here = cell_sources(&sources, cell, args.maxzoom);
            if here.is_empty() {
                return Ok((cell, None));
            }
            let rasters: Vec<(Arc<cog::Raster>, u16)> = here
                .iter()
                .map(|&k| Ok((cache_rasters.get(&sources[k])?, sources[k].item.year)))
                .collect::<Result<_>>()?;
            let mut level: HashMap<(u32, u32), Rgba> = HashMap::new();
            for &(x, y) in tiles {
                if let Some((tile, years)) = render_leaf(&rasters, args.maxzoom, x, y) {
                    used_years.lock().unwrap().extend(years);
                    level.insert((x, y), tile);
                }
            }
            let mut z = args.maxzoom;
            loop {
                {
                    let mut w = writer.lock().unwrap();
                    for (&(x, y), t) in &level {
                        w.add(z, x, y, &encode(t, layer.colour, args.quality))?;
                    }
                }
                if z == CELL_ZOOM {
                    return Ok((cell, level.remove(&cell)));
                }
                level = parents(&level);
                z -= 1;
            }
        })
        .collect::<Result<_>>()?;
    // The pyramid above the cells.
    let mut level: HashMap<(u32, u32), Rgba> = tops.into_iter().filter_map(|(c, t)| Some((c, t?))).collect();
    let mut z = CELL_ZOOM;
    while z > args.minzoom {
        level = parents(&level);
        z -= 1;
        let mut w = writer.lock().unwrap();
        for (&(x, y), t) in &level {
            w.add(z, x, y, &encode(t, layer.colour, args.quality))?;
        }
    }
    let writer = writer.into_inner().unwrap();
    let tiles = writer.tiles();
    let bounds = leaves.values().flatten().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, &(x, y)| {
        let t = tile_lonlat(args.maxzoom, x, y);
        [b[0].min(t[0]), b[1].min(t[1]), b[2].max(t[2]), b[3].max(t[3])]
    });
    let years = used_years.into_inner().unwrap();
    let span = match (years.first(), years.last()) {
        (Some(a), Some(b)) if a == b => a.to_string(),
        (Some(a), Some(b)) => format!("{a}–{:02}", b % 100),
        _ => String::new(),
    };
    let bytes = writer.finish(
        &archive,
        &pmtiles::Info {
            min_zoom: args.minzoom,
            max_zoom: args.maxzoom,
            bounds,
            tile_type: pmtiles::TILE_WEBP,
            metadata: serde_json::json!({
                "name": format!("Historiska ortofoton {span}"),
                "attribution": format!("Historiska ortofoton {span} © Lantmäteriet, CC BY 4.0"),
                "years": years,
            }),
        },
    )?;
    tracing::info!("layer {} ({span}): {tiles} tiles, {:.1} MB in {:.0?}", layer.key, bytes as f64 / 1e6, started.elapsed());
    Ok(Archive {
        key: layer.key.into(),
        years: span,
        file: archive.file_name().unwrap().to_string_lossy().into(),
        bytes,
        tiles,
        minzoom: args.minzoom,
        maxzoom: args.maxzoom,
        bounds,
        colour: layer.colour,
    })
}

/// Indices of the sources touching a z12 cell (keeping the order of preference).
fn cell_sources(sources: &[Source], (x, y): (u32, u32), maxzoom: u8) -> Vec<usize> {
    let b = tile_lonlat(CELL_ZOOM, x, y);
    // RT90 box of the cell (its corners and edge midpoints; the grid is nearly aligned).
    let pts = [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3]), ((b[0] + b[2]) / 2.0, b[1]), ((b[0] + b[2]) / 2.0, b[3]), (b[0], (b[1] + b[3]) / 2.0), (b[2], (b[1] + b[3]) / 2.0)]
        .map(|(lon, lat)| RT90.to_grid(lon, lat));
    let m = 20.0;
    let r = pts.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |r, &(e, n)| [r[0].min(e - m), r[1].min(n - m), r[2].max(e + m), r[3].max(n + m)]);
    let lat = (b[1] + b[3]) / 2.0;
    (0..sources.len())
        .filter(|&k| {
            let s = &sources[k];
            let need = super::pixel_m(maxzoom, lat) * 1.02;
            s.meta.pixel <= need && s.item.rt90[0] < r[2] && r[0] < s.item.rt90[2] && s.item.rt90[1] < r[3] && r[1] < s.item.rt90[3]
        })
        .collect()
}

/// Decoded levels by slab path, with the tick of their last use; and the clock.
#[derive(Default)]
struct RasterCache {
    inner: Mutex<(HashMap<PathBuf, Cached>, u64)>,
}

type Cached = (Arc<cog::Raster>, u64);

impl RasterCache {
    fn get(&self, s: &Source) -> Result<Arc<cog::Raster>> {
        {
            let mut g = self.inner.lock().unwrap();
            g.1 += 1;
            let tick = g.1;
            if let Some(e) = g.0.get_mut(&s.slab) {
                e.1 = tick;
                return Ok(e.0.clone());
            }
        }
        let r = Arc::new(cog::decode(&s.meta, &s.slab).with_context(|| s.item.id.clone())?);
        let mut g = self.inner.lock().unwrap();
        g.1 += 1;
        let tick = g.1;
        if g.0.len() >= RASTER_CACHE
            && let Some(oldest) = g.0.iter().min_by_key(|(_, (_, t))| *t).map(|(k, _)| k.clone())
        {
            g.0.remove(&oldest);
        }
        g.0.insert(s.slab.clone(), (r.clone(), tick));
        Ok(r)
    }
}

/// RGBA, 256 × 256, alpha in 0..=255.
pub(crate) type Rgba = Vec<u8>;

/// One leaf tile and the flight years it shows; `None` if no source covers it.
fn render_leaf(rasters: &[(Arc<cog::Raster>, u16)], z: u8, x: u32, y: u32) -> Option<(Rgba, BTreeSet<u16>)> {
    let n = f64::from(1u32 << z);
    let node = |i: usize, j: usize| {
        let mx = (x as f64 + i as f64 / (NODES - 1) as f64) / n;
        let my = (y as f64 + j as f64 / (NODES - 1) as f64) / n;
        let lon = mx * 360.0 - 180.0;
        let lat = (std::f64::consts::PI * (1.0 - 2.0 * my)).sinh().atan().to_degrees();
        RT90.to_grid(lon, lat)
    };
    let grid: Vec<(f64, f64)> = (0..NODES * NODES).map(|k| node(k % NODES, k / NODES)).collect();
    let step = TILE as f64 / (NODES - 1) as f64;
    let mut px = vec![0u8; TILE * TILE * 4];
    let mut years = BTreeSet::new();
    let mut any = false;
    let mut v = [0f32; 3];
    for py in 0..TILE {
        let fy = (py as f64 + 0.5) / step;
        let (j, ty) = ((fy as usize).min(NODES - 2), fy - (fy as usize).min(NODES - 2) as f64);
        for pxi in 0..TILE {
            let fx = (pxi as f64 + 0.5) / step;
            let (i, tx) = ((fx as usize).min(NODES - 2), fx - (fx as usize).min(NODES - 2) as f64);
            let lerp = |a: (f64, f64), b: (f64, f64), t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
            let top = lerp(grid[j * NODES + i], grid[j * NODES + i + 1], tx);
            let bot = lerp(grid[(j + 1) * NODES + i], grid[(j + 1) * NODES + i + 1], tx);
            let (e, nn) = lerp(top, bot, ty);
            for (r, year) in rasters {
                if r.sample(e, nn, &mut v) {
                    let o = (py * TILE + pxi) * 4;
                    px[o] = v[0].round() as u8;
                    px[o + 1] = v[1].round() as u8;
                    px[o + 2] = v[2].round() as u8;
                    px[o + 3] = 255;
                    years.insert(*year);
                    any = true;
                    break;
                }
            }
        }
    }
    any.then_some((px, years))
}

/// The next zoom up: 2 × 2 alpha-weighted averages.
pub(crate) fn parents(level: &HashMap<(u32, u32), Rgba>) -> HashMap<(u32, u32), Rgba> {
    let keys: BTreeSet<(u32, u32)> = level.keys().map(|&(x, y)| (x / 2, y / 2)).collect();
    keys.into_par_iter()
        .map(|(px, py)| {
            let mut out = vec![0u8; TILE * TILE * 4];
            for k in 0..4u32 {
                let Some(child) = level.get(&(px * 2 + (k & 1), py * 2 + (k >> 1))) else { continue };
                let (ox, oy) = ((k & 1) as usize * TILE / 2, (k >> 1) as usize * TILE / 2);
                for y in 0..TILE / 2 {
                    for x in 0..TILE / 2 {
                        let (mut acc, mut a) = ([0u32; 3], 0u32);
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let o = ((2 * y + dy) * TILE + 2 * x + dx) * 4;
                            let w = u32::from(child[o + 3]);
                            for c in 0..3 {
                                acc[c] += u32::from(child[o + c]) * w;
                            }
                            a += w;
                        }
                        let o = ((oy + y) * TILE + ox + x) * 4;
                        if a > 0 {
                            for c in 0..3 {
                                out[o + c] = ((acc[c] + a / 2) / a) as u8;
                            }
                            out[o + 3] = ((a + 2) / 4) as u8;
                        }
                    }
                }
            }
            ((px, py), out)
        })
        .collect()
}

pub(crate) fn encode(t: &Rgba, colour: bool, quality: f32) -> Vec<u8> {
    let opaque = t.chunks_exact(4).all(|p| p[3] == 255);
    let mut px = t.clone();
    if !colour {
        // Grey: equal channels, so the encoder spends nothing on colour.
        for p in px.chunks_exact_mut(4) {
            (p[1], p[2]) = (p[0], p[0]);
        }
    }
    if opaque {
        let rgb: Vec<u8> = px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        webp::Encoder::from_rgb(&rgb, TILE as u32, TILE as u32).encode(quality).to_vec()
    } else {
        webp::Encoder::from_rgba(&px, TILE as u32, TILE as u32).encode(quality).to_vec()
    }
}
