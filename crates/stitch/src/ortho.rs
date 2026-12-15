//! Lantmäteriet's historical orthophotos as our own tile archives, for when their free WMS
//! (`historiska-ortofoton/wms/v1`, used by the `ortho-proxy` worker) is retired.
//!
//! - `ortho-fetch`: finds the Cloud-Optimized GeoTIFFs (5 × 5 km, RT90 2.5 gon V) of each
//!   layer that touch a stitched area (its z12 tiles), via the public STAC catalogue, and
//!   downloads them with the Geotorget account (product "Ortofoto Nedladdning", 0 kr) into
//!   `<cache>/ortho-cog/<collection>/`. Resumable; complete files are skipped.
//! - `ortho-tiles`: mosaics each layer into web-mercator WebP tiles for the same area and
//!   packs them into one PMTiles archive per layer (`<cache>/ortho-pmtiles/<key>.pmtiles`),
//!   which the worker serves by byte ranges.
//!
//! Licence: CC BY 4.0, "© Lantmäteriet".

use anyhow::{Context, Result, bail};
use futures::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    time::Duration,
};

pub mod cog;
pub mod pmtiles;
pub mod tiles;

const STAC: &str = "https://api.lantmateriet.se/stac-bild/v1";
const USER_AGENT: &str = concat!("historic-maps/", env!("CARGO_PKG_VERSION"), " (ortho-fetch; github.com/Addemin94/historic-maps)");
/// Zoom of the cells that define an area's coverage.
const CELL_ZOOM: u8 = 12;
const ATTEMPTS: u32 = 8;

/// One published orthophoto layer: STAC collections in order of preference (where two
/// cover the same ground the first wins; within a collection the newest flight wins).
pub struct Layer {
    /// Key in URLs and maps.json (`ortho<key>`), as the WMS-era layers.
    pub key: &'static str,
    pub collections: &'static [&'static str],
    pub colour: bool,
}

pub const LAYERS: &[Layer] = &[
    // 1960s where flown, 1956 elsewhere (around Göteborg and the inner archipelago).
    Layer { key: "60", collections: &["orto-historiska-1960-1969", "orto-historiska-1940-1959"], colour: false },
    Layer { key: "75", collections: &["orto-historiska-1970-1979"], colour: false },
    Layer { key: "85", collections: &["orto-historiska-1980-1989"], colour: false },
    Layer { key: "95", collections: &["orto-historiska-1990-1999"], colour: false },
    Layer { key: "01", collections: &["orto-historiska-2000-2004"], colour: false },
    Layer { key: "05", collections: &["orto-historiska-2005-2009"], colour: true },
];

pub fn layer(key: &str) -> Result<&'static Layer> {
    LAYERS.iter().find(|l| l.key == key).with_context(|| format!("unknown orthophoto layer {key}; known: {}", keys()))
}

fn keys() -> String {
    LAYERS.iter().map(|l| l.key).collect::<Vec<_>>().join(",")
}

/// One COG as listed in `<cache>/ortho-cog/<collection>/items.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Item {
    pub id: String,
    pub href: String,
    pub size: u64,
    /// Flight year.
    pub year: u16,
    /// RT90 bounding box: min e, min n, max e, max n.
    pub rt90: [f64; 4],
    /// Lon/lat bounding box: west, south, east, north.
    pub bbox: [f64; 4],
}

#[derive(clap::Args)]
pub struct FetchArgs {
    /// Stitched area whose coverage (its z12 tiles) selects the COGs.
    #[arg(long, default_value = "vg-1935")]
    area: String,
    /// Only the part of the area inside west,south,east,north (degrees), e.g. a test area.
    #[arg(long, value_delimiter = ',')]
    bbox: Option<Vec<f64>>,
    /// Layers, comma separated.
    #[arg(long, value_delimiter = ',', default_value = "60,75,95,01,05,85")]
    layers: Vec<String>,
    /// Highest zoom the tiles will be made for: only the coarsest COG level at least this
    /// fine is fetched (z16 ≈ 1.25 m/px here: the 1 m level of 0.5 m photos; z15: 2 m).
    #[arg(long, default_value_t = 16)]
    maxzoom: u8,
    /// Parallel downloads (keep it low: Lantmäteriet's download server is shared).
    #[arg(long, default_value_t = 2)]
    concurrency: usize,
    /// Only list what would be fetched.
    #[arg(long)]
    dry_run: bool,
}

pub fn cog_dir(cache: &Path, collection: &str) -> PathBuf {
    cache.join("ortho-cog").join(collection)
}

/// A whole downloaded COG (earlier full downloads; only read to cut slabs from).
fn cog_path(cache: &Path, collection: &str, id: &str) -> PathBuf {
    cog_dir(cache, collection).join(format!("{id}.tif"))
}

/// Where one level of an item is kept: `<id>/L<k>.json` (its layout) and `L<k>.slab`.
pub fn level_paths(cache: &Path, collection: &str, id: &str, level: usize) -> (PathBuf, PathBuf) {
    let dir = cog_dir(cache, collection).join(id);
    (dir.join(format!("L{level}.json")), dir.join(format!("L{level}.slab")))
}

/// Ground size of a web-mercator pixel at `z` and latitude `lat`.
pub fn pixel_m(z: u8, lat: f64) -> f64 {
    156_543.033_928 / f64::from(1u32 << z) * lat.to_radians().cos()
}

/// The level to use for zoom `z`: the coarsest one at least as fine as its pixels.
pub fn pick_level(levels: &[cog::Level], z: u8, lat: f64) -> usize {
    let need = pixel_m(z, lat) * 1.02;
    levels.iter().enumerate().filter(|(_, l)| l.pixel <= need).map(|(k, _)| k).next_back().unwrap_or(0)
}

/// The z12 cells an area's rendered tiles cover.
pub fn coverage(cache: &Path, area: &str) -> Result<BTreeSet<(u32, u32)>> {
    tiles_at(cache, area, CELL_ZOOM)
}

/// The tiles an area's render has at zoom `z`.
pub fn tiles_at(cache: &Path, area: &str, z: u8) -> Result<BTreeSet<(u32, u32)>> {
    let dir = cache.join("stitch").join(area).join("tiles").join(z.to_string());
    let mut cells = BTreeSet::new();
    for x in std::fs::read_dir(&dir).with_context(|| format!("{} (render the area first)", dir.display()))? {
        let x = x?;
        let Some(xi) = x.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
        for y in std::fs::read_dir(x.path())? {
            if let Some(yi) = y?.file_name().to_str().and_then(|s| s.split('.').next()?.parse::<u32>().ok()) {
                cells.insert((xi, yi));
            }
        }
    }
    if cells.is_empty() {
        bail!("{} has no tiles", dir.display());
    }
    Ok(cells)
}

/// Lon/lat bounds of an XYZ tile: west, south, east, north.
pub fn tile_lonlat(z: u8, x: u32, y: u32) -> [f64; 4] {
    let n = f64::from(1u32 << z);
    let lon = |x: f64| x / n * 360.0 - 180.0;
    let lat = |y: f64| (std::f64::consts::PI * (1.0 - 2.0 * y / n)).sinh().atan().to_degrees();
    [lon(x as f64), lat(y as f64 + 1.0), lon(x as f64 + 1.0), lat(y as f64)]
}

fn intersects(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// The items of the layers' collections that touch an area, as saved by `ortho-fetch`.
pub fn load_items(cache: &Path, collection: &str) -> Result<Vec<Item>> {
    let path = cog_dir(cache, collection).join("items.json");
    serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("{} (run ortho-fetch first)", path.display()))?).map_err(Into::into)
}

pub async fn fetch(cache: &Path, args: &FetchArgs) -> Result<()> {
    let cells = coverage(cache, &args.area)?;
    let limit = match args.bbox.as_deref() {
        None => None,
        Some(&[w, s, e, n]) => Some([w, s, e, n]),
        Some(_) => bail!("--bbox takes west,south,east,north"),
    };
    let cell_boxes: Vec<[f64; 4]> =
        cells.iter().map(|&(x, y)| tile_lonlat(CELL_ZOOM, x, y)).filter(|c| limit.is_none_or(|l| intersects(c, &l))).collect();
    if cell_boxes.is_empty() {
        bail!("no cells of {} inside the bbox", args.area);
    }
    let outer = cell_boxes.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, c| [b[0].min(c[0]), b[1].min(c[1]), b[2].max(c[2]), b[3].max(c[3])]);
    tracing::info!("{} of {} z{CELL_ZOOM} cells, {:.3},{:.3} – {:.3},{:.3}; levels for z{}", cell_boxes.len(), cells.len(), outer[0], outer[1], outer[2], outer[3], args.maxzoom);
    let client = reqwest::Client::builder().user_agent(USER_AGENT).connect_timeout(Duration::from_secs(30)).build()?;
    let auth = if args.dry_run { None } else { Some(crate::lm_credentials().context("downloads need LM_USER / LM_PASS (environment or .env)")?) };

    let mut collections: Vec<&str> = Vec::new();
    for key in &args.layers {
        for c in layer(key)?.collections {
            if !collections.contains(c) {
                collections.push(c);
            }
        }
    }
    let mut total_bytes = 0u64;
    for collection in collections {
        let items: Vec<Item> = list(&client, collection, &outer).await?.into_iter().filter(|i| cell_boxes.iter().any(|c| intersects(c, &i.bbox))).collect();
        let dir = cog_dir(cache, collection);
        std::fs::create_dir_all(&dir)?;
        // The list is shared by later (larger) runs: merge rather than replace.
        let mut known = load_items(cache, collection).unwrap_or_default();
        for i in &items {
            if !known.iter().any(|k| k.id == i.id) {
                known.push(i.clone());
            }
        }
        known.sort_by(|a, b| a.id.cmp(&b.id));
        std::fs::write(dir.join("items.json"), serde_json::to_vec_pretty(&known)?)?;
        let gb = items.iter().map(|i| i.size).sum::<u64>() as f64 / 1e9;
        tracing::info!("{collection}: {} items ({gb:.1} GB as whole files)", items.len());
        let Some(auth) = &auth else { continue };
        let started = std::time::Instant::now();
        let (n, maxzoom) = (items.len(), args.maxzoom);
        let results: Vec<Result<u64>> = stream::iter(items.iter().enumerate())
            .map(|(k, item)| {
                let client = &client;
                async move {
                    let got = fetch_level(client, auth, cache, collection, item, maxzoom).await.with_context(|| format!("{collection}/{}", item.id))?;
                    if got > 0 {
                        tracing::info!("{collection}: {}/{n} {} {:.1} MB ({:.0?})", k + 1, item.id, got as f64 / 1e6, started.elapsed());
                    }
                    Ok(got)
                }
            })
            .buffer_unordered(args.concurrency.max(1))
            .collect()
            .await;
        let mut failed = Vec::new();
        for r in results {
            match r {
                Ok(b) => total_bytes += b,
                Err(e) => failed.push(format!("{e:#}")),
            }
        }
        for f in &failed {
            tracing::warn!("{f}");
        }
        if !failed.is_empty() {
            bail!("{collection}: {} items failed; run again to resume", failed.len());
        }
    }
    tracing::info!("fetched {:.2} GB this run", total_bytes as f64 / 1e9);
    Ok(())
}

/// Makes sure the level needed for `maxzoom` of one item is on disk; returns the bytes
/// downloaded. A whole file downloaded earlier is cut into its slab and removed.
async fn fetch_level(client: &reqwest::Client, auth: &(String, String), cache: &Path, collection: &str, item: &Item, maxzoom: u8) -> Result<u64> {
    let lat = (item.bbox[1] + item.bbox[3]) / 2.0;
    let whole = cog_path(cache, collection, &item.id);
    let local = std::fs::read(&whole).ok().filter(|b| b.len() as u64 == item.size);
    let mut fetched = 0u64;
    // Header: the IFDs sit at the start of a COG.
    let mut head_len = 64 * 1024;
    let header = loop {
        let bytes = match &local {
            Some(b) => b[..head_len.min(b.len())].to_vec(),
            None => {
                let b = range(client, auth, &item.href, 0, head_len as u64).await?;
                fetched += b.len() as u64;
                b
            }
        };
        match cog::parse(&bytes) {
            Ok(h) => break h,
            Err(cog::ParseError::NeedMore(n)) if n <= 16 * 1024 * 1024 && n > head_len => head_len = n.next_power_of_two(),
            Err(e) => bail!("{e}"),
        }
    };
    let k = pick_level(&header.levels, maxzoom, lat);
    let level = &header.levels[k];
    let (meta, slab) = level_paths(cache, collection, &item.id, k);
    let len = level.slab.1 - level.slab.0;
    if std::fs::metadata(&slab).map(|m| m.len()).ok() == Some(len) && meta.exists() {
        return Ok(fetched);
    }
    std::fs::create_dir_all(slab.parent().unwrap())?;
    match &local {
        Some(b) => std::fs::write(&slab, &b[level.slab.0 as usize..level.slab.1 as usize])?,
        None => fetched += download(client, auth, &item.href, level.slab, &slab).await?,
    }
    std::fs::write(&meta, serde_json::to_vec(level)?)?;
    if local.is_some() {
        std::fs::remove_file(&whole)?;
    }
    Ok(fetched)
}

/// Bytes `start..start + len` of a URL.
async fn range(client: &reqwest::Client, auth: &(String, String), url: &str, start: u64, len: u64) -> Result<Vec<u8>> {
    let mut wait = Duration::from_secs(2);
    let mut last = None;
    for _ in 0..ATTEMPTS {
        let result = async {
            let r = client
                .get(url)
                .basic_auth(&auth.0, Some(&auth.1))
                .header(reqwest::header::RANGE, format!("bytes={start}-{}", start + len - 1))
                .timeout(Duration::from_secs(120))
                .send()
                .await?;
            check(r.status())?;
            anyhow::Ok(r.bytes().await?.to_vec())
        }
        .await;
        match result {
            Ok(b) => return Ok(b),
            Err(e) => {
                last = Some(e);
                tokio::time::sleep(wait).await;
                wait = (wait * 2).min(Duration::from_secs(120));
            }
        }
    }
    Err(last.unwrap())
}

fn check(status: reqwest::StatusCode) -> Result<()> {
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        bail!("HTTP {status} (is \"Ortofoto Nedladdning\" ordered on Geotorget for this account?)");
    }
    if !status.is_success() {
        bail!("HTTP {status}");
    }
    Ok(())
}

/// Every item of a collection whose bbox touches `bbox` (paged).
async fn list(client: &reqwest::Client, collection: &str, bbox: &[f64; 4]) -> Result<Vec<Item>> {
    #[derive(Deserialize)]
    struct Page {
        features: Vec<Feature>,
        #[serde(default)]
        links: Vec<Link>,
    }
    #[derive(Deserialize)]
    struct Link {
        rel: String,
        href: String,
    }
    #[derive(Deserialize)]
    struct Feature {
        id: String,
        bbox: [f64; 4],
        properties: Props,
        assets: Assets,
    }
    #[derive(Deserialize)]
    struct Props {
        flygar: u16,
        #[serde(rename = "proj:bbox")]
        proj_bbox: [f64; 4],
    }
    #[derive(Deserialize)]
    struct Assets {
        data: Asset,
    }
    #[derive(Deserialize)]
    struct Asset {
        href: String,
        #[serde(rename = "file:size")]
        size: u64,
    }
    let mut url = format!("{STAC}/collections/{collection}/items?bbox={:.5},{:.5},{:.5},{:.5}&limit=100", bbox[0], bbox[1], bbox[2], bbox[3]);
    let mut out = Vec::new();
    loop {
        let r = client.get(&url).send().await?;
        let status = r.status();
        let body = r.bytes().await?;
        if !status.is_success() {
            bail!("{url}: HTTP {status}");
        }
        let page: Page = serde_json::from_slice(&body).with_context(|| format!("{url}: unexpected response"))?;
        out.extend(page.features.into_iter().map(|f| Item {
            id: f.id,
            href: f.assets.data.href,
            size: f.assets.data.size,
            year: f.properties.flygar,
            rt90: f.properties.proj_bbox,
            bbox: f.bbox,
        }));
        match page.links.into_iter().find(|l| l.rel == "next") {
            Some(next) if next.href != url => url = next.href,
            _ => return Ok(out),
        }
    }
}

/// Downloads bytes `slab.0..slab.1` of a URL into `path` via `path.part`, resuming a
/// partial download; returns the bytes transferred.
async fn download(client: &reqwest::Client, auth: &(String, String), url: &str, slab: (u64, u64), path: &Path) -> Result<u64> {
    let part = path.with_extension("slab.part");
    let mut wait = Duration::from_secs(2);
    let mut last = None;
    let mut moved = 0;
    for _ in 0..ATTEMPTS {
        match download_once(client, auth, url, slab, &part, &mut moved).await {
            Ok(()) => {
                std::fs::rename(&part, path)?;
                return Ok(moved);
            }
            Err(e) => {
                tracing::debug!("{url}: {e:#}; retrying in {wait:?}");
                last = Some(e);
                tokio::time::sleep(wait).await;
                wait = (wait * 2).min(Duration::from_secs(120));
            }
        }
    }
    Err(last.unwrap())
}

async fn download_once(client: &reqwest::Client, auth: &(String, String), url: &str, slab: (u64, u64), part: &Path, moved: &mut u64) -> Result<()> {
    use tokio::io::AsyncWriteExt;
    let want = slab.1 - slab.0;
    let have = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if have > want {
        std::fs::remove_file(part)?;
        bail!("partial file larger than expected");
    }
    if have == want {
        return Ok(());
    }
    let mut r = client
        .get(url)
        .basic_auth(&auth.0, Some(&auth.1))
        .header(reqwest::header::RANGE, format!("bytes={}-{}", slab.0 + have, slab.1 - 1))
        .timeout(Duration::from_secs(1800))
        .send()
        .await?;
    check(r.status())?;
    if r.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        bail!("server ignored the range request");
    }
    let mut file = tokio::fs::OpenOptions::new().create(true).append(true).open(part).await?;
    while let Some(chunk) = r.chunk().await? {
        *moved += chunk.len() as u64;
        file.write_all(&chunk).await?;
    }
    file.flush().await?;
    let got = std::fs::metadata(part)?.len();
    if got != want {
        bail!("got {got} of {want} bytes");
    }
    Ok(())
}
