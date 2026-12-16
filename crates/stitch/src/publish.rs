//! `stitch publish`: the data of the static viewer site (GitHub Pages, no server).
//!
//! Writes into the site root:
//! - `maps/<area>/{z}/{x}/{y}.webp`: an area's rendered tiles as lossy WebP;
//! - `maps/<area>/photo-index.json`: which original photo lies behind a point;
//! - `maps/ortho<yy>/{z}/{x}/{y}.webp`: Lantmäteriet's historical orthophotos for the same
//!   tiles (WMS, fetched one 512 px image per tile one zoom above the leaves, cached under
//!   `<cache>/ortho-publish/`, the rest of the pyramid built locally);
//! - `maps/<key>/{z}/{x}/{y}.webp`: printed historical maps (`stitch histmap-tiles`), copied
//!   as they are;
//! - `models/sr.srw`: the browser upscaler (`tools/sr`) for areas whose tiles end at z15;
//! - `maps.json` listing the layers, and `.nojekyll`;
//! - `pois.json` and `pois/`: the points of interest (see `pois`);
//! - `places/`: the place search index for the first area (see `places`).

use anyhow::{Context, Result, bail};
use engine::stitch::StitchPhoto;
use futures::{StreamExt, stream};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::{Duration, Instant},
};

const WMS: &str = "https://maps.lantmateriet.se/historiska-ortofoton/wms/v1";
const TILE: usize = 256;
/// Parallel WMS requests.
const WMS_CONCURRENCY: usize = 4;
const WMS_ATTEMPTS: u32 = 6;

#[derive(clap::Args)]
pub struct PublishArgs {
    /// Site root to write into.
    #[arg(long, default_value_os_t = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../site"))]
    out: PathBuf,
    /// Stitched areas to publish, comma separated.
    #[arg(long, value_delimiter = ',', required_unless_present_any = ["histmaps", "bykartor"])]
    areas: Vec<String>,
    /// Printed historical map layers to publish (`stitch histmap-tiles`), comma separated,
    /// e.g. `ekokarta-1935`; listed after the stitched areas, so those stay the default.
    #[arg(long, value_delimiter = ',')]
    histmaps: Vec<String>,
    /// Publish the village survey maps (`stitch bykarta-tiles`) from this work directory
    /// (e.g. `<cache>/bykartor`) as the layer `bykartor`.
    #[arg(long)]
    bykartor: Option<PathBuf>,
    /// Basemap drawn under the village maps outside their drawn areas.
    #[arg(long, default_value = "osm")]
    bykartor_underlay: String,
    /// Historical orthophoto years to publish for the same tiles (Lantmäteriet layers
    /// `OI.Histortho_<yy>`), comma separated; empty for none.
    #[arg(long, value_delimiter = ',', default_value = "60,75")]
    ortho: Vec<u16>,
    /// WebP quality of the stitched tiles.
    #[arg(long, default_value_t = 80.0)]
    quality: f32,
    /// WebP quality of the orthophoto tiles.
    #[arg(long, default_value_t = 75.0)]
    ortho_quality: f32,
    /// Highest zoom of the orthophoto tiles (the viewer overzooms beyond). Their detail
    /// makes deeper levels expensive: z15 alone would be ~75% of the tiles and bytes.
    #[arg(long, default_value_t = 14)]
    ortho_maxzoom: u8,
    /// Serve the orthophotos live from this tile URL instead of pre-rendering them (the
    /// `ortho-proxy` worker), e.g. `https://…/{year}/{z}/{x}/{y}.jpg`; `{year}` is 60 or 75.
    #[arg(long)]
    ortho_url: Option<String>,
    /// Serve the orthophotos from our own PMTiles archives (`stitch ortho-tiles`) through the
    /// worker at this base URL (e.g. `https://…workers.dev/`): one entry per layer listed in
    /// `--ortho-layers`, with its actual flight years. Replaces `--ortho-url` and `--ortho`.
    #[arg(long, conflicts_with = "ortho_url")]
    ortho_pmtiles: Option<String>,
    /// The archives' index written by `stitch ortho-tiles` (default
    /// `<cache>/ortho-pmtiles/layers.json`).
    #[arg(long)]
    ortho_layers: Option<PathBuf>,
    /// Browser upscaler weights (`tools/sr`): copied to `models/sr.srw`, and stitched areas
    /// whose tiles end at `UPSCALE_FROM_ZOOM` get an `upscale` entry. Skipped if missing.
    #[arg(long, default_value_os_t = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/sr/sr.srw"))]
    upscale_model: PathBuf,
    /// Leave the browser upscaler out.
    #[arg(long)]
    no_upscale: bool,
    /// Leave the place search index (`places/`) as it is.
    #[arg(long)]
    no_places: bool,
}

/// The browser upscaler was trained on z15 tiles (their resolution, tone and sharpening) and
/// shows two zoom levels beyond them.
const UPSCALE_FROM_ZOOM: u8 = 15;
const UPSCALE_ZOOMS: u8 = 2;
const UPSCALE_MODEL: &str = "models/sr.srw";

/// maps.json entry for an orthophoto year served live by the `ortho-proxy` worker
/// (512 px tiles, full resolution up to its zoom limit). `year` has two digits (60, 75, 95,
/// 1, 5), as in the worker's paths.
fn live_ortho_entry(url: &str, year: u16) -> serde_json::Value {
    // The "60" and "75" layers are flown over several years along our coast.
    let years = match year {
        60 => "1956–64".to_string(),
        75 => "1971–76".to_string(),
        _ => (if year >= 50 { 1900 + year } else { 2000 + year }).to_string(),
    };
    let label = format!("Flygfoto {years}");
    json!({
        "key": format!("ortho{year:02}"),
        "label": label,
        "tiles": url.replace("{year}", &format!("{year:02}")),
        "tile_size": 512,
        // All of Sweden (the worker's limit), not just the stitched maps' area.
        "bounds": [10.5, 55.0, 24.5, 69.5],
        "minzoom": 8,
        "maxzoom": 17,
        "attribution": format!("Historiska ortofoton {years} © Lantmäteriet, CC BY 4.0"),
    })
}

/// maps.json entry for one of our own orthophoto archives, served by the worker's PMTiles
/// route as 256 px WebP tiles.
fn pmtiles_ortho_entry(base: &str, a: &crate::ortho::tiles::Archive) -> serde_json::Value {
    let base = base.trim_end_matches('/');
    let label = if a.colour { format!("Flygfoto {} (färg)", a.years) } else { format!("Flygfoto {}", a.years) };
    json!({
        "key": format!("ortho{}", a.key),
        "label": label,
        "years": a.years,
        "tiles": format!("{base}/{}/{{z}}/{{x}}/{{y}}.webp", a.key),
        "tile_size": 256,
        "bounds": a.bounds,
        "minzoom": a.minzoom,
        "maxzoom": a.maxzoom,
        "attribution": format!("Historiska ortofoton {} © Lantmäteriet, CC BY 4.0", a.years),
    })
}

type Key = (u8, u32, u32);

/// Grey + alpha (0..1), not premultiplied.
type Tile = Vec<[f32; 2]>;

/// Lossy WebP of a grey + alpha tile; `None` if it's fully transparent. Opaque tiles are
/// encoded without an alpha plane.
fn encode_webp(t: &Tile, size: usize, quality: f32) -> Option<Vec<u8>> {
    if t.iter().all(|p| p[1] <= 0.5 / 255.0) {
        return None;
    }
    let opaque = t.iter().all(|p| p[1] >= 254.5 / 255.0);
    let g = |p: &[f32; 2]| p[0].round().clamp(0.0, 255.0) as u8;
    let mem = if opaque {
        let rgb: Vec<u8> = t.iter().flat_map(|p| [g(p); 3]).collect();
        webp::Encoder::from_rgb(&rgb, size as u32, size as u32).encode(quality)
    } else {
        let rgba: Vec<u8> = t.iter().flat_map(|p| [g(p), g(p), g(p), (p[1] * 255.0).round().clamp(0.0, 255.0) as u8]).collect();
        webp::Encoder::from_rgba(&rgba, size as u32, size as u32).encode(quality)
    };
    Some(mem.to_vec())
}

fn write_tile(root: &Path, (z, x, y): Key, bytes: &[u8]) -> Result<()> {
    let dir = root.join(format!("{z}/{x}"));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(format!("{y}.webp")), bytes).with_context(|| format!("writing {}", dir.display()))
}

/// Alpha-aware 2x2 box downsample of four children (index = dx + 2 * dy).
fn merge(kids: &[Option<&Tile>; 4]) -> Tile {
    let mut out = vec![[0.0f32; 2]; TILE * TILE];
    let half = TILE / 2;
    for (k, kid) in kids.iter().enumerate() {
        let Some(kid) = kid else { continue };
        let (ox, oy) = ((k & 1) * half, (k >> 1) * half);
        for y in 0..half {
            for x in 0..half {
                let (mut ga, mut a) = (0.0, 0.0);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let [g, al] = kid[(2 * y + dy) * TILE + 2 * x + dx];
                    ga += g * al;
                    a += al;
                }
                if a > 0.0 {
                    out[(oy + y) * TILE + ox + x] = [ga / a, a / 4.0];
                }
            }
        }
    }
    out
}

/// All `{z}/{x}/{y}.<ext>` files under `root`.
fn list_tiles(root: &Path, ext: &str) -> Vec<(Key, PathBuf)> {
    let mut out = Vec::new();
    for z in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let Some(zv) = z.file_name().to_str().and_then(|s| s.parse::<u8>().ok()) else { continue };
        for x in std::fs::read_dir(z.path()).into_iter().flatten().flatten() {
            let Some(xv) = x.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
            for y in std::fs::read_dir(x.path()).into_iter().flatten().flatten() {
                let name = y.file_name();
                let Some(yv) = name.to_str().and_then(|s| s.strip_suffix(ext)).and_then(|s| s.parse::<u32>().ok()) else { continue };
                out.push(((zv, xv, yv), y.path()));
            }
        }
    }
    out.sort();
    out
}

fn dir_size(root: &Path) -> (u64, usize) {
    let (mut bytes, mut files) = (0, 0);
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(e.path()),
                Ok(_) => {
                    bytes += e.metadata().map_or(0, |m| m.len());
                    files += 1;
                }
                Err(_) => {}
            }
        }
    }
    (bytes, files)
}

fn mb(b: u64) -> f64 {
    b as f64 / 1e6
}

/// Web Mercator (EPSG:3857) bounds of a tile: min x, min y, max x, max y.
fn mercator_bounds(z: u8, x: u32, y: u32) -> [f64; 4] {
    let r = 6_378_137.0 * std::f64::consts::PI;
    let n = (1u64 << z) as f64;
    let size = 2.0 * r / n;
    [x as f64 * size - r, r - (y as f64 + 1.0) * size, (x as f64 + 1.0) * size - r, r - y as f64 * size]
}

/// west, south, east, north of a tile (degrees).
fn lonlat_bounds(z: u8, x: u32, y: u32) -> [f64; 4] {
    let n = (1u64 << z) as f64;
    let lon = |x: f64| x / n * 360.0 - 180.0;
    let lat = |y: f64| (std::f64::consts::PI * (1.0 - 2.0 * y / n)).sinh().atan().to_degrees();
    [lon(x as f64), lat(y as f64 + 1.0), lon(x as f64 + 1.0), lat(y as f64)]
}

fn union(b: Option<[f64; 4]>, t: [f64; 4]) -> [f64; 4] {
    match b {
        None => t,
        Some(b) => [b[0].min(t[0]), b[1].min(t[1]), b[2].max(t[2]), b[3].max(t[3])],
    }
}

/// "1929–35" style year span.
fn year_span(lo: u16, hi: u16) -> String {
    match (lo, hi) {
        (lo, hi) if lo == hi => lo.to_string(),
        (lo, hi) if lo / 100 == hi / 100 => format!("{lo}–{:02}", hi % 100),
        (lo, hi) => format!("{lo}–{hi}"),
    }
}

/// Lowest zoom of a published stitched map (overview levels are built down to it).
const OVERVIEW_MINZOOM: u8 = 0;

struct Published {
    entry: Value,
    /// The area's tiles (all zooms); the orthophotos are published for the same set.
    tiles: Vec<Key>,
    minzoom: u8,
    maxzoom: u8,
}

fn publish_area(cache: &Path, out: &Path, area: &str, quality: f32) -> Result<Published> {
    let started = Instant::now();
    let dir = crate::area_dir(cache, area)?;
    let meta: Value = serde_json::from_slice(&std::fs::read(dir.join("tiles/meta.json")).context("render the area first")?)?;
    let minzoom = meta["minzoom"].as_u64().context("meta.json: minzoom")? as u8;
    let maxzoom = meta["maxzoom"].as_u64().context("meta.json: maxzoom")? as u8;
    let dest = out.join("maps").join(area);
    if dest.exists() {
        std::fs::remove_dir_all(&dest)?;
    }
    std::fs::create_dir_all(&dest)?;
    let tiles = list_tiles(&dir.join("tiles"), ".png");
    let (png_bytes, webp_bytes, written) = (AtomicU64::new(0), AtomicU64::new(0), AtomicUsize::new(0));
    tiles.par_iter().try_for_each(|(key, path)| -> Result<()> {
        let bytes = std::fs::read(path)?;
        png_bytes.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let img = image::load_from_memory(&bytes).with_context(|| format!("decoding {}", path.display()))?.to_luma_alpha8();
        if img.width() as usize != TILE || img.height() as usize != TILE {
            bail!("{}: not a {TILE} px tile", path.display());
        }
        let t: Tile = img.pixels().map(|p| [p.0[0] as f32, p.0[1] as f32 / 255.0]).collect();
        if let Some(webp) = encode_webp(&t, TILE, quality) {
            webp_bytes.fetch_add(webp.len() as u64, Ordering::Relaxed);
            write_tile(&dest, *key, &webp)?;
            written.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    })?;
    // Overview levels below the rendered ones, so the map stays visible when zoomed out.
    let mut level: std::collections::HashMap<(u32, u32), Tile> = tiles
        .iter()
        .filter(|(k, _)| k.0 == minzoom)
        .map(|((_, x, y), path)| -> Result<_> {
            let img = image::open(path)?.to_luma_alpha8();
            Ok(((*x, *y), img.pixels().map(|p| [p.0[0] as f32, p.0[1] as f32 / 255.0]).collect()))
        })
        .collect::<Result<_>>()?;
    for z in (OVERVIEW_MINZOOM..minzoom).rev() {
        let parents: BTreeSet<(u32, u32)> = level.keys().map(|&(x, y)| (x / 2, y / 2)).collect();
        level = parents
            .into_iter()
            .map(|(px, py)| {
                let kids = [0, 1, 2, 3].map(|k| level.get(&(2 * px + (k & 1), 2 * py + (k >> 1))));
                ((px, py), merge(&kids))
            })
            .collect();
        for (&(x, y), t) in &level {
            if let Some(webp) = encode_webp(t, TILE, quality) {
                webp_bytes.fetch_add(webp.len() as u64, Ordering::Relaxed);
                write_tile(&dest, (z, x, y), &webp)?;
            }
        }
    }

    let (png, webp) = (png_bytes.load(Ordering::Relaxed), webp_bytes.load(Ordering::Relaxed));
    tracing::info!(
        "{area}: {} of {} tiles, {:.0} MB PNG -> {:.0} MB WebP ({:.2}x) in {:.1?}",
        written.load(Ordering::Relaxed),
        tiles.len(),
        mb(png),
        mb(webp),
        webp as f64 / png.max(1) as f64,
        started.elapsed()
    );

    let index = dir.join("photo-index.json");
    let photo_index = if index.exists() {
        std::fs::copy(&index, dest.join("photo-index.json"))?;
        Some(format!("maps/{area}/photo-index.json"))
    } else {
        tracing::warn!("{area}: no photo-index.json (run `stitch index`)");
        None
    };

    let photos: Vec<StitchPhoto> = serde_json::from_slice(&std::fs::read(dir.join("photos.json"))?)?;
    let (lo, hi) = photos.iter().map(|p| p.photo.year).fold((u16::MAX, 0), |(lo, hi), y| (lo.min(y), hi.max(y)));
    let span = year_span(lo, hi);
    let mut entry = json!({
        "key": format!("s:{area}"),
        "label": format!("Flygfoto {span}"),
        "tiles": format!("maps/{area}/{{z}}/{{x}}/{{y}}.webp"),
        "bounds": meta["bounds"],
        "minzoom": OVERVIEW_MINZOOM.min(minzoom),
        "maxzoom": maxzoom,
        "attribution": format!("Flygbilder {span} © Lantmäteriet"),
    });
    if let Some(p) = photo_index {
        entry["photo_index"] = json!(p);
    }
    Ok(Published { entry, tiles: tiles.iter().map(|t| t.0).collect(), minzoom, maxzoom })
}

/// Copies the village survey maps' tiles (`<dir>/tiles`) and returns their maps.json entry:
/// a printed map, transparent outside the villages, drawn over `underlay`.
fn publish_bykartor(out: &Path, dir: &Path, underlay: &str) -> Result<Value> {
    let key = crate::bykarta::KEY;
    let meta: Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).context("bykartor: run bykarta-tiles first")?)?;
    let dest = out.join("maps").join(key);
    if dest.exists() {
        std::fs::remove_dir_all(&dest)?;
    }
    let tiles = list_tiles(&dir.join("tiles"), ".webp");
    for ((z, x, y), path) in &tiles {
        write_tile(&dest, (*z, *x, *y), &std::fs::read(path)?)?;
    }
    // The click index and the scans it opens.
    std::fs::copy(dir.join("photo-index.json"), dest.join("photo-index.json")).context("bykartor: no photo-index.json")?;
    std::fs::create_dir_all(dest.join("scans"))?;
    for e in std::fs::read_dir(dir.join("scans"))? {
        let e = e?;
        std::fs::copy(e.path(), dest.join("scans").join(e.file_name()))?;
    }
    tracing::info!("{key}: {} tiles, {:.1} MB with the scans", tiles.len(), mb(dir_size(&dest).0));
    Ok(json!({
        "key": format!("s:{key}"),
        "label": meta["label"],
        "photo_index": format!("maps/{key}/photo-index.json"),
        "tiles": format!("maps/{key}/{{z}}/{{x}}/{{y}}.webp"),
        "bounds": meta["bounds"],
        "minzoom": meta["minzoom"],
        "maxzoom": meta["maxzoom"],
        "attribution": meta["attribution"],
        "kind": "map",
        "underlay": underlay,
    }))
}

/// Copies a printed historical map's tiles (`<cache>/histmaps/<key>/tiles`) and returns its
/// maps.json entry. It is listed like a stitched map (`s:<key>`), without a photo index.
fn publish_histmap(cache: &Path, out: &Path, key: &str) -> Result<Value> {
    let series = crate::histmap::series(key)?;
    let dir = cache.join("histmaps").join(key);
    let meta: Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).with_context(|| format!("{key}: run histmap-tiles first"))?)?;
    let dest = out.join("maps").join(key);
    if dest.exists() {
        std::fs::remove_dir_all(&dest)?;
    }
    let tiles = list_tiles(&dir.join("tiles"), ".webp");
    for ((z, x, y), path) in &tiles {
        write_tile(&dest, (*z, *x, *y), &std::fs::read(path)?)?;
    }
    tracing::info!("{key}: {} tiles, {:.1} MB", tiles.len(), mb(dir_size(&dest).0));
    Ok(json!({
        "key": format!("s:{key}"),
        "label": series.label,
        "tiles": format!("maps/{key}/{{z}}/{{x}}/{{y}}.webp"),
        "bounds": meta["bounds"],
        "minzoom": meta["minzoom"],
        "maxzoom": meta["maxzoom"],
        "attribution": series.attribution,
        // Listed under "Kartor" rather than the aerial photos.
        "kind": "map",
    }))
}

/// Fetches one WMS image (cached on disk) and checks it decodes.
async fn fetch_wms(client: &reqwest::Client, auth: &(String, String), layer: &str, key: Key, size: usize, path: &Path) -> Result<()> {
    if let Ok(b) = std::fs::read(path)
        && image::load_from_memory(&b).is_ok()
    {
        return Ok(());
    }
    let [x0, y0, x1, y1] = mercator_bounds(key.0, key.1, key.2);
    let url = format!(
        "{WMS}?service=WMS&request=GetMap&version=1.3.0&layers={layer}&styles=&crs=EPSG:3857&bbox={x0:.3},{y0:.3},{x1:.3},{y1:.3}&width={size}&height={size}&format=image/png&transparent=true"
    );
    let mut wait = Duration::from_secs(1);
    let mut last = None;
    for _ in 0..WMS_ATTEMPTS {
        let result = async {
            let r = client.get(&url).basic_auth(&auth.0, Some(&auth.1)).send().await?;
            let status = r.status();
            let bytes = r.bytes().await?;
            if !status.is_success() {
                bail!("HTTP {status}: {}", String::from_utf8_lossy(&bytes[..bytes.len().min(200)]));
            }
            image::load_from_memory(&bytes).with_context(|| format!("not an image: {}", String::from_utf8_lossy(&bytes[..bytes.len().min(200)])))?;
            anyhow::Ok(bytes)
        }
        .await;
        match result {
            Ok(bytes) => {
                std::fs::create_dir_all(path.parent().unwrap())?;
                let tmp = path.with_extension("part");
                std::fs::write(&tmp, &bytes)?;
                std::fs::rename(&tmp, path)?;
                return Ok(());
            }
            Err(e) => {
                last = Some(e);
                tokio::time::sleep(wait).await;
                wait = (wait * 2).min(Duration::from_secs(30));
            }
        }
    }
    Err(last.unwrap()).with_context(|| format!("{layer} {}/{}/{}", key.0, key.1, key.2))
}

/// Grey + alpha tiles from a cached 512 px WMS image: its four 256 px quadrants (the
/// zoom below) and the 2x2-downsampled whole (its own zoom).
fn split_wms(path: &Path) -> Result<([Tile; 4], Tile)> {
    let img = image::load_from_memory(&std::fs::read(path)?)?.to_rgba8();
    if img.width() as usize != 2 * TILE || img.height() as usize != 2 * TILE {
        bail!("{}: unexpected size {}x{}", path.display(), img.width(), img.height());
    }
    let px = |x: usize, y: usize| {
        let p = img.get_pixel(x as u32, y as u32).0;
        // The orthophotos are grey; take the luminance anyway.
        [0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32, p[3] as f32 / 255.0]
    };
    let quads: [Tile; 4] = std::array::from_fn(|k| {
        let (ox, oy) = ((k & 1) * TILE, (k >> 1) * TILE);
        (0..TILE * TILE).map(|i| px(ox + i % TILE, oy + i / TILE)).collect()
    });
    let whole = merge(&[Some(&quads[0]), Some(&quads[1]), Some(&quads[2]), Some(&quads[3])]);
    Ok((quads, whole))
}

/// Orthophoto tiles for exactly the tile set `wanted` (the published areas' tiles).
async fn publish_ortho(
    cache: &Path,
    out: &Path,
    year: u16,
    wanted: &BTreeSet<Key>,
    (minzoom, area_maxzoom, maxzoom): (u8, u8, u8),
    quality: f32,
) -> Result<Option<Value>> {
    let started = Instant::now();
    let layer = format!("OI.Histortho_{year:02}");
    let name = format!("ortho{year:02}");
    let Some(auth) = crate::lm_credentials() else { bail!("orthophotos need LM_USER / LM_PASS (environment or .env)") };
    if maxzoom == 0 || minzoom > maxzoom {
        bail!("bad zoom range");
    }
    // One 512 px request per tile one zoom above the leaves (it gives its four children),
    // or at the leaves themselves when that's the top zoom anyway (downsampled 2x).
    let zr = maxzoom.min(area_maxzoom - 1).max(minzoom);
    let requests: BTreeSet<Key> = wanted
        .iter()
        .filter(|k| k.0 >= zr)
        .map(|&(z, x, y)| (zr, x >> (z - zr), y >> (z - zr)))
        .collect();
    let raw = cache.join("ortho-publish").join(&layer);
    let path_of = |k: &Key| raw.join(format!("{}/{}/{}.png", k.0, k.1, k.2));
    let todo: Vec<Key> = requests.iter().copied().filter(|k| !path_of(k).exists()).collect();
    tracing::info!("{name}: {} WMS images needed, {} to fetch", requests.len(), todo.len());
    let client = reqwest::Client::builder().user_agent("historic-maps (static site build)").timeout(Duration::from_secs(120)).build()?;
    let done = AtomicUsize::new(0);
    let total = todo.len();
    let failures: Vec<anyhow::Error> = stream::iter(todo.iter())
        .map(|k| {
            let (client, auth, layer, path, done) = (&client, &auth, &layer, path_of(k), &done);
            async move {
                let r = fetch_wms(client, auth, layer, *k, 2 * TILE, &path).await;
                let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                if d % 250 == 0 {
                    tracing::info!("{layer}: fetched {d}/{total}");
                }
                r
            }
        })
        .buffer_unordered(WMS_CONCURRENCY)
        .filter_map(|r| async move { r.err() })
        .collect()
        .await;
    for e in failures.iter().take(5) {
        tracing::warn!("{e:#}");
    }
    if !failures.is_empty() {
        tracing::warn!("{name}: {} WMS images failed; those tiles are missing", failures.len());
    }
    let fetched = started.elapsed();

    // Pyramid, one group (tile at the minimum zoom) at a time so memory stays small.
    let dest = out.join("maps").join(&name);
    if dest.exists() {
        std::fs::remove_dir_all(&dest)?;
    }
    let mut groups: BTreeMap<(u32, u32), Vec<Key>> = BTreeMap::new();
    for k in &requests {
        let s = zr - minzoom.min(zr);
        groups.entry((k.1 >> s, k.2 >> s)).or_default().push(*k);
    }
    let (bytes, written) = (AtomicU64::new(0), AtomicUsize::new(0));
    let bounds = std::sync::Mutex::new(None);
    tokio::task::block_in_place(|| {
        groups.par_iter().try_for_each(|(_, keys)| -> Result<()> {
            let mut level: BTreeMap<(u32, u32), Tile> = BTreeMap::new();
            let emit = |key: Key, t: &Tile| -> Result<()> {
                if !wanted.contains(&key) {
                    return Ok(());
                }
                if let Some(webp) = encode_webp(t, TILE, quality) {
                    bytes.fetch_add(webp.len() as u64, Ordering::Relaxed);
                    written.fetch_add(1, Ordering::Relaxed);
                    write_tile(&dest, key, &webp)?;
                    let mut b = bounds.lock().unwrap();
                    *b = Some(union(*b, lonlat_bounds(key.0, key.1, key.2)));
                }
                Ok(())
            };
            for k in keys {
                let path = path_of(k);
                if !path.exists() {
                    continue;
                }
                let (quads, whole) = split_wms(&path)?;
                if zr < maxzoom {
                    for (q, t) in quads.iter().enumerate() {
                        emit((zr + 1, 2 * k.1 + (q & 1) as u32, 2 * k.2 + (q >> 1) as u32), t)?;
                    }
                }
                if zr >= minzoom {
                    emit(*k, &whole)?;
                }
                level.insert((k.1, k.2), whole);
            }
            let mut z = zr;
            while z > minzoom {
                let parents: BTreeSet<(u32, u32)> = level.keys().map(|(x, y)| (x / 2, y / 2)).collect();
                let mut next = BTreeMap::new();
                for (px, py) in parents {
                    let kids: [Option<&Tile>; 4] = std::array::from_fn(|k| level.get(&(2 * px + (k & 1) as u32, 2 * py + (k >> 1) as u32)));
                    let t = merge(&kids);
                    emit((z - 1, px, py), &t)?;
                    next.insert((px, py), t);
                }
                level = next;
                z -= 1;
            }
            Ok(())
        })
    })?;
    let written = written.load(Ordering::Relaxed);
    tracing::info!(
        "{name}: {written} tiles, {:.0} MB WebP; fetching took {:.1?}, all {:.1?}",
        mb(bytes.load(Ordering::Relaxed)),
        fetched,
        started.elapsed()
    );
    let Some(bounds) = *bounds.lock().unwrap() else {
        tracing::warn!("{name}: no tiles");
        return Ok(None);
    };
    let decade = 1900 + year;
    let label = if year.is_multiple_of(10) { format!("Flygfoto {decade}-talet") } else { format!("Flygfoto {decade}") };
    Ok(Some(json!({
        "key": name,
        "label": label,
        "tiles": format!("maps/{name}/{{z}}/{{x}}/{{y}}.webp"),
        "bounds": bounds,
        "minzoom": minzoom,
        "maxzoom": maxzoom,
        "attribution": format!("Historiska ortofoton {decade} © Lantmäteriet, CC BY 4.0"),
    })))
}

pub async fn publish(cache: &Path, args: &PublishArgs) -> Result<()> {
    let started = Instant::now();
    std::fs::create_dir_all(args.out.join("maps"))?;
    let mut maps = Vec::new();
    let mut wanted: BTreeSet<Key> = BTreeSet::new();
    let (mut minzoom, mut maxzoom) = (u8::MAX, 0);
    let upscale = !args.no_upscale && args.upscale_model.exists();
    if upscale {
        std::fs::create_dir_all(args.out.join("models"))?;
        std::fs::copy(&args.upscale_model, args.out.join(UPSCALE_MODEL)).with_context(|| format!("copying {}", args.upscale_model.display()))?;
    } else {
        let _ = std::fs::remove_file(args.out.join(UPSCALE_MODEL));
        if !args.no_upscale {
            tracing::warn!("no upscaler model at {}; publishing without it", args.upscale_model.display());
        }
    }
    for area in &args.areas {
        let mut p = tokio::task::block_in_place(|| publish_area(cache, &args.out, area, args.quality))?;
        if upscale && p.maxzoom == UPSCALE_FROM_ZOOM {
            p.entry["upscale"] = json!({ "model": UPSCALE_MODEL, "maxzoom": UPSCALE_FROM_ZOOM + UPSCALE_ZOOMS });
        } else if upscale {
            tracing::warn!("{area}: tiles end at zoom {}, the upscaler expects {UPSCALE_FROM_ZOOM}; not offered", p.maxzoom);
        }
        maps.push(p.entry);
        wanted.extend(p.tiles);
        minzoom = minzoom.min(p.minzoom);
        maxzoom = maxzoom.max(p.maxzoom);
    }
    if let Some(dir) = &args.bykartor {
        maps.push(tokio::task::block_in_place(|| publish_bykartor(&args.out, dir, &args.bykartor_underlay))?);
    }
    for key in &args.histmaps {
        maps.push(tokio::task::block_in_place(|| publish_histmap(cache, &args.out, key))?);
    }
    if let Some(base) = &args.ortho_pmtiles {
        let path = args.ortho_layers.clone().unwrap_or_else(|| cache.join("ortho-pmtiles/layers.json"));
        let layers: Vec<crate::ortho::tiles::Archive> =
            serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("{} (run ortho-tiles first)", path.display()))?)?;
        // In layers.json order, which is chronological.
        for a in &layers {
            let _ = std::fs::remove_dir_all(args.out.join(format!("maps/ortho{}", a.key)));
            maps.push(pmtiles_ortho_entry(base, a));
        }
    }
    if let Some(url) = &args.ortho_url {
        for &year in &args.ortho {
            // Pre-rendered tiles from earlier runs would only take up space.
            let _ = std::fs::remove_dir_all(args.out.join(format!("maps/ortho{year}")));
            maps.push(live_ortho_entry(url, year));
        }
    }
    for &year in args.ortho.iter().filter(|_| args.ortho_url.is_none() && args.ortho_pmtiles.is_none() && !wanted.is_empty()) {
        if let Some(entry) = publish_ortho(cache, &args.out, year, &wanted, (minzoom, maxzoom, args.ortho_maxzoom.min(maxzoom)), args.ortho_quality).await? {
            maps.push(entry);
        }
    }
    std::fs::write(args.out.join("maps.json"), serde_json::to_vec_pretty(&json!({ "maps": maps }))?)?;
    std::fs::write(args.out.join(".nojekyll"), b"")?;
    crate::pois::publish(&crate::pois::PoisArgs::into_site(&args.out)).await?;
    if let (false, Some(area)) = (args.no_places, args.areas.first()) {
        crate::places::publish(cache, &crate::places::PlacesArgs::into_site(&args.out, area, args.bykartor.clone())).await?;
    }

    let mut total = 0;
    for entry in std::fs::read_dir(args.out.join("maps"))?.flatten() {
        let (b, n) = dir_size(&entry.path());
        total += b;
        tracing::info!("maps/{}: {n} files, {:.0} MB", entry.file_name().to_string_lossy(), mb(b));
    }
    tracing::info!("published {:.0} MB of map data to {} in {:.1?}", mb(total), args.out.display(), started.elapsed());
    Ok(())
}
