//! Offline map builder: downloads every photo of an area, matches overlapping photos
//! to each other, flags defective plates (`qa`), solves all placements together (grown from one root photo, held in
//! place by satellite-matched anchors) and renders an XYZ tile layer the server serves.
//!
//! ```text
//! cargo run --release -p stitch -- all --area tjorn-1929 --bbox 11.45,57.95,11.85,58.15 --years 1900-1929
//! ```

mod bykarta;
mod fornsok;
mod histmap;
mod ortho;
mod places;
mod pois;
mod publish;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use common::{Fit, Photo, Placement, sweref};
use engine::{
    mosaic,
    register::{self, FITS_DIR, FitResult},
    stitch::{
        AUTO_REASON_PREFIX, Anchor, MASKS_DIR, PairMatch, QUALITY_FILE, Quality, SKIPPED_REASON, Similarity, Solution, StitchPhoto,
        load_keep, load_mask, load_quality, load_skip, mask_path,
    },
    store::Store,
};
use futures::{StreamExt, stream};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Parser)]
#[command(about = "Builds a stitched map layer from historic aerial photos")]
struct Cli {
    /// Cache directory shared with the server.
    #[arg(long, global = true, default_value_os_t = default_cache())]
    cache: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Download metadata and trimmed scans, and collect satellite anchors.
    Fetch(FetchArgs),
    /// Match overlapping photos pairwise.
    Match(AreaArgs),
    /// Find defective plates (blown-out blobs, fogged parts, blur, ...): writes the shared
    /// quality file and defect masks (which `match` and `render` respect); `solve` leaves out
    /// plates that are unusable as a whole unless listed in the keep file.
    Qa(AreaArgs),
    /// Solve all placements.
    Solve(SolveArgs),
    /// Find damage (scratches, blobs, ink) by comparing each solved plate with the
    /// overlapping plates of the same year; writes masks that `render` adds to `qa`'s.
    Crosscheck(CrosscheckArgs),
    /// Write the photo index (`photo-index.json`) the viewer uses to show which original
    /// photo lies behind a point. Also done at the end of `render`.
    Index(AreaArgs),
    /// Render the XYZ tile pyramid.
    Render(RenderArgs),
    /// Match a sparse sample of photos (one or two per grid square) against satellite
    /// imagery and refresh `anchors.json`. Much faster than registering every photo.
    Anchor(AnchorArgs),
    /// Count every photo in a large region (default: all of Sweden) without downloading
    /// images; writes `<cache>/census/<name>.json`.
    Census(CensusArgs),
    /// Download the previews (and per-strip camera data) of a census's photos into the
    /// shared image cache. Resumable: photos already on disk are skipped.
    Download(DownloadArgs),
    /// Write the static viewer site's map data: areas' tiles as WebP, photo indexes,
    /// historical orthophotos for the same tiles, and `maps.json`.
    Publish(publish::PublishArgs),
    /// Write the viewer's points of interest (`assets/pois/pois.json` -> `pois.json` and
    /// `pois/`), downloading their public-domain photos once. Also done by `publish`.
    Pois(pois::PoisArgs),
    /// Write the viewer's place search index (`places/`): place names and addresses from
    /// OpenStreetMap within a stitched map's coverage, plus the pins and village maps. Also
    /// done by `publish`.
    Places(places::PlacesArgs),
    /// Download Lantmäteriet's historical orthophotos (COGs) covering an area.
    OrthoFetch(ortho::FetchArgs),
    /// Turn the downloaded orthophotos into one web-mercator PMTiles archive per layer.
    OrthoTiles(ortho::tiles::TilesArgs),
    /// Download sheets of a printed historical map series (e.g. the 1930s economic map).
    HistmapFetch(histmap::FetchArgs),
    /// Place the fetched sheets: neatlines, printed graticule, then a correction field fitted
    /// to matches against the 1960s orthophotos.
    HistmapGeoref(histmap::georef::GeorefArgs),
    /// Colour WebP XYZ tiles of the placed sheets.
    HistmapTiles(histmap::render::TilesArgs),
    /// Measure how far the placed sheets are from the 1960s orthophotos and a stitched map.
    HistmapCheck(histmap::render::CheckArgs),
    /// Download village survey maps (laga skifte / storskifte acts) as colour scans.
    BykartaFetch(bykarta::FetchArgs),
    /// Place the village maps by their control points (similarity, affine, smoothed thin-plate
    /// spline) and report the residuals.
    BykartaGeoref(bykarta::fit::GeorefArgs),
    /// Colour WebP XYZ tiles of the placed village maps, transparent outside their drawn area.
    BykartaTiles(bykarta::tiles::TilesArgs),
    /// All of the above.
    All {
        #[command(flatten)]
        fetch: FetchArgs,
        #[arg(long)]
        root: Option<String>,
        #[arg(long, default_value_t = 2.0)]
        anchor_weight: f64,
        #[arg(long, default_value = "11-16")]
        zoom: String,
    },
}

#[derive(Args)]
struct CensusArgs {
    /// Name of the census; output goes to <cache>/census/<name>.json.
    #[arg(long, default_value = "sweden")]
    name: String,
    /// from-to, e.g. 1900-1935.
    #[arg(long, default_value = "1900-1935")]
    years: String,
    /// Search square size in km; squares hitting the API's result cap are split.
    #[arg(long, default_value_t = 50.0)]
    tile_km: f64,
    /// Parallel searches (keep it low: this is a shared public service).
    #[arg(long, default_value_t = 2)]
    concurrency: usize,
}

#[derive(Args)]
struct AnchorArgs {
    #[command(flatten)]
    area: AreaArgs,
    /// Grid square size in km; the photos nearest each square's centre are tried.
    #[arg(long, default_value_t = 4.0)]
    spacing_km: f64,
    /// Photos tried per square (from different strips where possible).
    #[arg(long, default_value_t = 2)]
    per_square: usize,
    /// Reference imagery: "satellite" (today) or "ortho60" (Lantmäteriet's 1960s orthophotos,
    /// needs LM_USER/LM_PASS in the environment or `.env`; far closer in time to the 1930s).
    #[arg(long, default_value = "satellite")]
    reference: String,
    /// Re-register sampled photos even if they already have a result.
    #[arg(long)]
    redo: bool,
    /// Also sample photos (in strip order) until every photo is within this many km of a
    /// photo with a plausible registration or a sampled one; 0 = grid sample only.
    #[arg(long, default_value_t = 0.0)]
    fill_km: f64,
    /// Also register every Nth photo of each strip that the solved network places and that
    /// shows enough land texture, searching near its solved placement and refining at 4 m
    /// (results in <area>/fits/); 0 = off.
    #[arg(long, default_value_t = 0)]
    dense: usize,
    /// How far from its solved placement a dense registration searches, metres.
    #[arg(long, default_value_t = 600.0)]
    dense_search_m: f64,
}

#[derive(Args)]
struct DownloadArgs {
    /// Census to download, from <cache>/census/<name>.json.
    #[arg(long, default_value = "sweden")]
    census: String,
    /// Only photos inside west,south,east,north (degrees), e.g. Västra Götaland.
    #[arg(long)]
    bbox: Option<String>,
    /// Parallel downloads (keep it low: this is a shared public service).
    #[arg(long, default_value_t = 3)]
    concurrency: usize,
}

#[derive(Args)]
struct AreaArgs {
    /// Name of the area; output goes to <cache>/stitch/<area>.
    #[arg(long)]
    area: String,
}

#[derive(Args)]
struct FetchArgs {
    #[command(flatten)]
    area: AreaArgs,
    /// west,south,east,north in degrees.
    #[arg(long)]
    bbox: String,
    /// from-to, e.g. 1900-1930.
    #[arg(long, default_value = "1900-1930")]
    years: String,
}

#[derive(Args)]
struct SolveArgs {
    #[command(flatten)]
    area: AreaArgs,
    /// Bild id of the photo to grow the map from (default: the best satellite match).
    #[arg(long)]
    root: Option<String>,
    /// Weight of anchors relative to photo-to-photo matches (per equation). Chosen by holding
    /// out 10% of vg-1935's ortho60 anchors: the held-out error falls from 32 m (0.05) to 9 m
    /// (2), with pair residuals barely changing; higher weights start costing photos.
    #[arg(long, default_value_t = 2.0)]
    anchor_weight: f64,
    /// Place every group of matched photos at its own raw estimate, not only those the
    /// anchors place (for solving before there are anchors).
    #[arg(long)]
    bootstrap: bool,
    /// Height model (DEM1 file, see `engine::relief`): solve for sea-level transforms that
    /// `render` corrects for terrain relief.
    #[arg(long)]
    relief: Option<PathBuf>,
}

#[derive(Args)]
struct CrosscheckArgs {
    #[command(flatten)]
    area: AreaArgs,
    /// Write overlays (damage in red) here: for the plates in --ids, or all masked plates.
    #[arg(long)]
    debug: Option<PathBuf>,
    /// Bild ids for --debug, comma-separated.
    #[arg(long, value_delimiter = ',')]
    ids: Vec<String>,
    /// Only check these plates (comma-separated) and keep the other masks.
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Write the masks here instead of `<area>/crosscheck`.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Scratch directory for the contrast cache (default: inside the area).
    #[arg(long)]
    scratch: Option<PathBuf>,
    /// Align on the GPU (Vulkan; needs the `gpu` feature, falls back to the CPU).
    #[arg(long)]
    gpu: bool,
}

#[derive(Args)]
struct RenderArgs {
    #[command(flatten)]
    area: AreaArgs,
    /// Zoom range, e.g. 11-16.
    #[arg(long, default_value = "11-16")]
    zoom: String,
    /// Target peak memory of the render, GB (sizes the chunks it renders in).
    #[arg(long, default_value_t = 6.0)]
    max_mem_gb: f64,
    /// Directory of upscaled scans (`<bild id>.png`, an integer multiple of the trimmed
    /// scan's size), used instead of the trimmed scans where present.
    #[arg(long)]
    upscaled: Option<PathBuf>,
    /// Only render photos whose footprint intersects west,south,east,north (degrees).
    #[arg(long)]
    photos_in: Option<String>,
    /// Render into another area (`<cache>/stitch/<name>`, e.g. a sample), which gets its own
    /// photos.json, solution.json, tiles, photometry and photo index; scans and masks still
    /// come from --area.
    #[arg(long)]
    out_area: Option<String>,
    /// Height model (DEM1 file, see `engine::relief`) to correct for terrain relief with
    /// (default: the one the solution was solved with, if any).
    #[arg(long)]
    relief: Option<PathBuf>,
}

fn default_cache() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../cache")
}

fn area_dir(cache: &Path, area: &str) -> Result<PathBuf> {
    if area.is_empty() || !area.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        bail!("area names may only contain ASCII letters, digits, '-' and '_'");
    }
    Ok(cache.join("stitch").join(area))
}

pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)
        .with_context(|| format!("parsing {}", path.display()))
}

pub(crate) fn write_json<T: serde::Serialize>(path: &Path, v: &T) -> Result<()> {
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(path, serde_json::to_vec_pretty(v)?)?;
    Ok(())
}

fn parse_range<T: std::str::FromStr>(s: &str) -> Result<(T, T)> {
    let (a, b) = s.split_once('-').context("expected <from>-<to>")?;
    Ok((a.trim().parse().ok().context("bad range start")?, b.trim().parse().ok().context("bad range end")?))
}

// ---------------------------------------------------------------------------------------------

async fn fetch(cache: &Path, args: &FetchArgs) -> Result<()> {
    let dir = area_dir(cache, &args.area.area)?;
    let b: Vec<f64> = args.bbox.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>().context("bbox: west,south,east,north")?;
    let [w, s, e, n] = b[..] else { bail!("bbox needs four numbers") };
    let years = parse_range::<u16>(&args.years)?;
    let corners = [(w, s), (w, n), (e, s), (e, n)].map(|(lon, lat)| sweref::to_grid(lon, lat));
    let rect = (
        corners.iter().map(|c| c.0).fold(f64::MAX, f64::min),
        corners.iter().map(|c| c.1).fold(f64::MAX, f64::min),
        corners.iter().map(|c| c.0).fold(f64::MIN, f64::max),
        corners.iter().map(|c| c.1).fold(f64::MIN, f64::max),
    );

    let store = Arc::new(Store::new(cache.to_path_buf()));
    let raw = store.photos_in(rect, years).await?;
    tracing::info!("{} photos in {years:?}", raw.len());

    // Trimmed images are reused, unless they were trimmed by another version of the trim.
    let images = dir.join("images");
    let marker = images.join(".trim-version");
    let version = std::fs::read_to_string(&marker).ok().and_then(|v| v.trim().parse::<u32>().ok());
    if version != Some(mosaic::TRIM_VERSION) {
        if images.exists() {
            tracing::info!("images were trimmed by trim version {version:?}, now {}: re-trimming all", mosaic::TRIM_VERSION);
            for e in std::fs::read_dir(&images)? {
                let path = e?.path();
                if path.extension().is_some_and(|x| x == "png") {
                    std::fs::remove_file(path)?;
                }
            }
        }
        std::fs::create_dir_all(&images)?;
        std::fs::write(&marker, mosaic::TRIM_VERSION.to_string())?;
    }
    let results: Vec<Result<StitchPhoto>> = stream::iter(raw.iter().cloned())
        .map(|p| {
            let (store, dir) = (store.clone(), dir.clone());
            async move {
                let rel = format!("images/{}.png", p.bild_id);
                let path = dir.join(&rel);
                let (width, height) = match image::image_dimensions(&path) {
                    Ok(d) => d,
                    Err(_) => {
                        let frame = store.frame(&p.bild_id).await?;
                        let img = frame.img.clone();
                        let dims = img.dimensions();
                        tokio::task::spawn_blocking(move || img.save(&path)).await??;
                        dims
                    }
                };
                Ok(StitchPhoto { photo: p, image: rel, width, height })
            }
        })
        .buffer_unordered(6)
        .collect()
        .await;
    let mut photos = Vec::new();
    for r in results {
        match r {
            Ok(p) => photos.push(p),
            Err(e) => tracing::warn!("skipping photo: {e:#}"),
        }
    }
    photos.sort_by(|a, b| (&a.photo.strip, a.photo.number).cmp(&(&b.photo.strip, b.photo.number)));
    write_json(&dir.join("photos.json"), &photos)?;

    let anchors = anchors(cache, &photos)?;
    write_json(&dir.join("anchors.json"), &anchors)?;
    tracing::info!("{} photos saved, {} satellite anchors", photos.len(), anchors.len());
    Ok(())
}

async fn anchor(cache: &Path, args: &AnchorArgs) -> Result<()> {
    let dir = area_dir(cache, &args.area.area)?;
    let photos = load_photos(&dir)?;
    // A solved network (e.g. from `solve --bootstrap`) gives better rotation/scale priors.
    let solution: Option<Solution> = read_json(&dir.join("solution.json")).ok();
    let quality = engine::stitch::load_quality(cache);
    let skip = load_skip(cache);

    // Pick the photos nearest each grid square's centre, preferring different strips.
    let step = args.spacing_km * 1000.0;
    let mut squares: BTreeMap<(i64, i64), Vec<(f64, usize)>> = BTreeMap::new();
    for (i, sp) in photos.iter().enumerate() {
        let p = &sp.photo;
        if skip.contains(&p.bild_id) || quality.get(&p.bild_id).is_some_and(|q| q.bad) {
            continue;
        }
        let key = ((p.e / step).floor() as i64, (p.n / step).floor() as i64);
        let (ce, cn) = ((key.0 as f64 + 0.5) * step, (key.1 as f64 + 0.5) * step);
        squares.entry(key).or_default().push(((p.e - ce).hypot(p.n - cn), i));
    }
    // Expected metres per pixel: the solved network's where it has the photo, else the
    // camera estimate calibrated on solved photos from the same year and camera footprint
    // (the raw estimate is off by up to 1.6x per flight, beyond the registration's search).
    let estimate = |sp: &StitchPhoto| sp.photo.side_m / sp.width.min(sp.height).max(1) as f64;
    let key = |sp: &StitchPhoto| (sp.photo.year, sp.photo.side_m.round() as i64);
    let (mut by_key, mut by_year): (HashMap<_, Vec<f64>>, HashMap<_, Vec<f64>>) = Default::default();
    if let Some(sol) = &solution {
        for sp in &photos {
            if let Some(t) = sol.transforms.get(&sp.photo.bild_id) {
                by_key.entry(key(sp)).or_default().push(t.scale() / estimate(sp));
                by_year.entry(sp.photo.year).or_default().push(t.scale() / estimate(sp));
            }
        }
    }
    let med = |v: &Vec<f64>| {
        let mut v = v.clone();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let prior_of = |sp: &StitchPhoto| -> (f64, f64) {
        let short = sp.width.min(sp.height) as f64;
        if let Some(t) = solution.as_ref().and_then(|s| s.transforms.get(&sp.photo.bild_id)) {
            return (t.rotation_deg(), t.scale() * short);
        }
        let ratio = by_key
            .get(&key(sp))
            .filter(|v| v.len() >= 5)
            .or_else(|| by_year.get(&sp.photo.year).filter(|v| v.len() >= 5))
            .map_or(1.0, med);
        (sp.photo.rotation_deg, estimate(sp) * ratio * short)
    };
    // An earlier registration far from the expected scale locked onto the wrong scale.
    let fit_of = |sp: &StitchPhoto| read_json::<FitResult>(&cache.join(FITS_DIR).join(format!("{}.json", sp.photo.id))).ok();
    let plausible = |sp: &StitchPhoto, f: &FitResult| (f.side / prior_of(sp).1 - 1.0).abs() <= 0.25;

    let mut sample = Vec::new();
    for mut cands in squares.into_values() {
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut strips = Vec::new();
        for (_, i) in cands {
            let strip = &photos[i].photo.strip;
            if !strips.contains(strip) {
                strips.push(strip.clone());
                sample.push(i);
            }
            if strips.len() >= args.per_square {
                break;
            }
        }
    }
    // Fill gaps: photos far from any plausible registration or sampled photo.
    if args.fill_km > 0.0 {
        let cell = args.fill_km * 1000.0;
        let pos = |sp: &StitchPhoto| match solution.as_ref().and_then(|s| s.transforms.get(&sp.photo.bild_id)) {
            Some(t) => t.apply(sp.width as f64 / 2.0, sp.height as f64 / 2.0),
            None => (sp.photo.e, sp.photo.n),
        };
        let mut covered: HashMap<(i64, i64), Vec<(f64, f64)>> = HashMap::new();
        let cover = |covered: &mut HashMap<(i64, i64), Vec<(f64, f64)>>, (e, n): (f64, f64)| {
            covered.entry(((e / cell).floor() as i64, (n / cell).floor() as i64)).or_default().push((e, n));
        };
        let near = |covered: &HashMap<(i64, i64), Vec<(f64, f64)>>, (e, n): (f64, f64)| {
            let (cx, cy) = ((e / cell).floor() as i64, (n / cell).floor() as i64);
            (cx - 1..=cx + 1).flat_map(|x| (cy - 1..=cy + 1).map(move |y| (x, y))).any(|k| {
                covered.get(&k).is_some_and(|v| v.iter().any(|&(pe, pn)| (pe - e).hypot(pn - n) <= cell))
            })
        };
        let eligible = |sp: &StitchPhoto| !(skip.contains(&sp.photo.bild_id) || quality.get(&sp.photo.bild_id).is_some_and(|q| q.bad));
        for &i in &sample {
            cover(&mut covered, pos(&photos[i]));
        }
        for sp in photos.iter().filter(|sp| eligible(sp)) {
            if fit_of(sp).is_some_and(|f| f.ncc >= 0.3 && f.ncc - f.second >= 0.05 && plausible(sp, &f)) {
                cover(&mut covered, pos(sp));
            }
        }
        let mut order: Vec<usize> = (0..photos.len()).filter(|&i| eligible(&photos[i])).collect();
        order.sort_by(|&a, &b| (&photos[a].photo.strip, photos[a].photo.number).cmp(&(&photos[b].photo.strip, photos[b].photo.number)));
        let before = sample.len();
        for i in order {
            let p = pos(&photos[i]);
            if !near(&covered, p) {
                cover(&mut covered, p);
                sample.push(i);
            }
        }
        tracing::info!("{} more photos sampled to fill gaps of {} km", sample.len() - before, args.fill_km);
    }

    let fits_dir = cache.join(FITS_DIR);
    std::fs::create_dir_all(&fits_dir)?;
    let todo: Vec<usize> = sample
        .into_iter()
        .filter(|&i| args.redo || fit_of(&photos[i]).is_none_or(|f| !plausible(&photos[i], &f)))
        .collect();
    tracing::info!("registering {} sampled photos against {} imagery", todo.len(), args.reference);

    let mut refs = engine::register::RefTiles::new(cache.join("ref"));
    match args.reference.as_str() {
        "satellite" => {}
        "ortho60" | "ortho75" => {
            let (user, pass) = lm_credentials().context("ortho reference needs LM_USER/LM_PASS (environment or .env)")?;
            refs = refs.with_wms(engine::register::WmsReference {
                url: "https://maps.lantmateriet.se/historiska-ortofoton/wms/v1".into(),
                layer: if args.reference == "ortho60" { "OI.Histortho_60" } else { "OI.Histortho_75" }.into(),
                user,
                pass,
            });
        }
        other => bail!("unknown reference {other:?}: use satellite, ortho60 or ortho75"),
    }
    let refs = Arc::new(refs);
    let cpu = Arc::new(tokio::sync::Semaphore::new(std::thread::available_parallelism().map_or(4, |n| n.get())));
    let total = todo.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let matched = std::sync::atomic::AtomicUsize::new(0);
    stream::iter(todo)
        .map(|i| {
            let (refs, cpu, dir, fits_dir, prior_of, solution) =
                (refs.clone(), cpu.clone(), dir.clone(), fits_dir.clone(), &prior_of, &solution);
            let (done, matched, sp) = (&done, &matched, &photos[i]);
            async move {
                let p = &sp.photo;
                let img = Arc::new(image::open(dir.join(&sp.image))?.to_luma8());
                // Rotation and scale from the network if solved, else the calibrated camera estimate.
                let (rotation_deg, side_m) = prior_of(sp);
                // Search widely around Lantmäteriet's exposure point. Scale and orientation:
                // narrowly around the solved network's where it has the photo (a wide scale
                // search tends to lock onto its lower end), widely otherwise.
                let solved = solution.as_ref().is_some_and(|s| s.transforms.contains_key(&p.bild_id));
                let prior = engine::register::Prior { rotation_deg, side_m, uncertain: !solved };
                let fit = engine::register::register(
                    img,
                    (p.e, p.n),
                    prior,
                    engine::register::SearchArea::Wide,
                    |e, n, w, h, r| refs.grid(e, n, w, h, r),
                    &cpu,
                )
                .await;
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                match fit {
                    Ok(f) => {
                        if f.ncc >= 0.3 && f.ncc - f.second >= 0.05 {
                            matched.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        write_json(&fits_dir.join(format!("{}.json", p.id)), &f)?;
                    }
                    Err(e) => tracing::warn!("{}: {e:#}", p.bild_id),
                }
                if n % 50 == 0 || n == total {
                    tracing::info!("{n}/{total} registered, {} confident", matched.load(std::sync::atomic::Ordering::Relaxed));
                }
                anyhow::Ok(())
            }
        })
        .buffer_unordered(16)
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>>>()?;

    let mut anchors = anchors(cache, &photos)?;
    if args.dense > 0 {
        let dense = dense_anchors(&dir, &photos, solution.as_ref(), args, &refs, &cpu, &skip, &quality).await?;
        let have: std::collections::HashSet<String> = dense.iter().map(|a| a.bild_id.clone()).collect();
        anchors.retain(|a| !have.contains(&a.bild_id));
        anchors.extend(dense);
    }
    write_json(&dir.join("anchors.json"), &anchors)?;
    tracing::info!("{} anchors written", anchors.len());
    Ok(())
}

/// Plates with at least this fraction of textured blocks are worth registering (water and
/// featureless fields correlate with anything).
const MIN_TEXTURE: f64 = 0.35;

/// Fraction of 8x8 blocks (at quarter resolution) with a brightness spread above 6 levels.
fn texture(img: &image::GrayImage) -> f64 {
    let small = image::imageops::resize(img, (img.width() / 4).max(8), (img.height() / 4).max(8), image::imageops::FilterType::Triangle);
    let (w, h) = (small.width() / 8, small.height() / 8);
    let mut textured = 0;
    for by in 0..h {
        for bx in 0..w {
            let v: Vec<f64> = (0..64).map(|k| small.get_pixel(bx * 8 + k % 8, by * 8 + k / 8).0[0] as f64).collect();
            let mean = v.iter().sum::<f64>() / 64.0;
            let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 64.0;
            textured += (var.sqrt() > 6.0) as usize;
        }
    }
    textured as f64 / (w * h).max(1) as f64
}

/// Registers every `args.dense`-th photo per strip that the solved network places, near its
/// solved placement (rotation and scale from the network too), refining at 4 m; returns
/// anchors for all accepted dense registrations of the area. Results are cached in
/// `<area>/fits/<bild id>.json` (`null` for plates with too little texture).
#[allow(clippy::too_many_arguments)]
async fn dense_anchors(
    dir: &Path,
    photos: &[StitchPhoto],
    solution: Option<&Solution>,
    args: &AnchorArgs,
    refs: &Arc<engine::register::RefTiles>,
    cpu: &Arc<tokio::sync::Semaphore>,
    skip: &std::collections::BTreeSet<String>,
    quality: &BTreeMap<String, engine::stitch::Quality>,
) -> Result<Vec<Anchor>> {
    let Some(sol) = solution else { bail!("dense anchoring needs a solution (run solve first)") };
    let fits_dir = dir.join("fits");
    std::fs::create_dir_all(&fits_dir)?;
    let path = |sp: &StitchPhoto| fits_dir.join(format!("{}.json", sp.photo.bild_id));
    let mut strips: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, sp) in photos.iter().enumerate() {
        let id = &sp.photo.bild_id;
        if sol.transforms.contains_key(id) && !skip.contains(id) && !quality.get(id).is_some_and(|q| q.bad) {
            strips.entry(&sp.photo.strip).or_default().push(i);
        }
    }
    let mut todo = Vec::new();
    for mut members in strips.into_values() {
        members.sort_by_key(|&i| (photos[i].photo.number, photos[i].photo.bild_id.clone()));
        todo.extend(members.into_iter().step_by(args.dense).filter(|&i| args.redo || !path(&photos[i]).exists()));
    }
    tracing::info!("dense: registering {} photos near their solved placement", todo.len());
    let total = todo.len();
    let (done, matched) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
    stream::iter(todo)
        .map(|i| {
            let (refs, cpu, sp, path) = (refs.clone(), cpu.clone(), &photos[i], path(&photos[i]));
            let (done, matched) = (&done, &matched);
            async move {
                let img = image::open(dir.join(&sp.image))?.to_luma8();
                let fit = if texture(&img) < MIN_TEXTURE {
                    None
                } else {
                    let t = &sol.transforms[&sp.photo.bild_id];
                    let centre = t.apply(sp.width as f64 / 2.0, sp.height as f64 / 2.0);
                    let prior = engine::register::Prior {
                        rotation_deg: t.rotation_deg(),
                        side_m: t.scale() * sp.width.min(sp.height) as f64,
                        uncertain: false,
                    };
                    let search = |e, n, w, h, r| refs.grid(e, n, w, h, r);
                    match engine::register::register_placed(Arc::new(img), centre, prior, args.dense_search_m, search, &cpu).await {
                        Ok(f) => Some(f),
                        Err(e) => {
                            tracing::warn!("{}: {e:#}", sp.photo.bild_id);
                            return anyhow::Ok(());
                        }
                    }
                };
                if fit.as_ref().is_some_and(register::is_accepted) {
                    matched.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                write_json(&path, &fit)?;
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n % 200 == 0 || n == total {
                    tracing::info!("dense: {n}/{total} registered, {} accepted", matched.load(std::sync::atomic::Ordering::Relaxed));
                }
                anyhow::Ok(())
            }
        })
        .buffer_unordered(24)
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>>>()?;

    let mut out = Vec::new();
    for sp in photos {
        let Ok(Some(f)) = read_json::<Option<FitResult>>(&path(sp)) else { continue };
        if register::is_accepted(&f) {
            let p = Photo { e: f.e, n: f.n, rotation_deg: f.rotation, side_m: f.side, aspect: Some(sp.width as f64 / sp.height as f64), ..sp.photo.clone() };
            let transform = Similarity::from_placement(&Placement::new(&p, 1.0, 0.0), sp.width, sp.height);
            out.push(Anchor { bild_id: sp.photo.bild_id.clone(), transform, ncc: f.ncc });
        }
    }
    tracing::info!("dense: {} accepted anchors", out.len());
    Ok(out)
}

/// Lantmäteriet Geotorget credentials from the environment or the repository's `.env`.
fn lm_credentials() -> Option<(String, String)> {
    let env_file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.env");
    let from_file = |key: &str| {
        std::fs::read_to_string(&env_file)
            .ok()?
            .lines()
            .find_map(|l| l.trim().strip_prefix(key)?.strip_prefix('=').map(|v| v.trim().trim_matches('"').to_string()))
    };
    let get = |key: &str| std::env::var(key).ok().filter(|v| !v.is_empty()).or_else(|| from_file(key));
    get("LM_USER").zip(get("LM_PASS"))
}

/// SWEREF 99 TM bounding box of Sweden (with margin), (min_e, min_n, max_e, max_n).
const SWEDEN: (f64, f64, f64, f64) = (260_000.0, 6_120_000.0, 930_000.0, 7_700_000.0);
/// Average preview size, for the disk estimate.
const AVG_PREVIEW_BYTES: f64 = 215_000.0;

#[derive(serde::Serialize)]
struct CensusSummary {
    years: (u16, u16),
    photos: usize,
    already_downloaded: usize,
    estimated_gb: f64,
    by_year: BTreeMap<u16, usize>,
    /// Flight series (the bild id up to the strip, e.g. "mO_30") and their photo counts.
    by_series: BTreeMap<String, usize>,
    hits: Vec<engine::upstream::Hit>,
}

async fn census(cache: &Path, args: &CensusArgs) -> Result<()> {
    if !args.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        bail!("census names may only contain ASCII letters, digits, '-' and '_'");
    }
    let years = parse_range::<u16>(&args.years)?;
    let store = Arc::new(Store::new(cache.to_path_buf()));
    let step = args.tile_km * 1000.0;
    let (e0, n0, e1, n1) = SWEDEN;
    let squares: Vec<(i64, i64)> = (0..((e1 - e0) / step).ceil() as i64)
        .flat_map(|x| (0..((n1 - n0) / step).ceil() as i64).map(move |y| (x, y)))
        .collect();
    let dir = cache.join("census").join(format!("{}-{}-{}km", years.0, years.1, args.tile_km));
    std::fs::create_dir_all(&dir)?;
    tracing::info!("searching {} squares of {} km for {years:?}", squares.len(), args.tile_km);

    let total = squares.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<Result<Vec<engine::upstream::Hit>>> = stream::iter(squares.iter().copied())
        .map(|(x, y)| {
            let (store, dir, done) = (store.clone(), dir.clone(), &done);
            async move {
                let path = dir.join(format!("{x}_{y}.json"));
                let hits = match read_json(&path) {
                    Ok(h) => h,
                    Err(_) => {
                        let rect = (e0 + x as f64 * step, n0 + y as f64 * step, e0 + (x + 1) as f64 * step, n0 + (y + 1) as f64 * step);
                        let hits = store.search_area(rect, years).await?;
                        write_json(&path, &hits)?;
                        hits
                    }
                };
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n % 25 == 0 {
                    tracing::info!("{n}/{total} squares searched");
                }
                Ok(hits)
            }
        })
        .buffer_unordered(args.concurrency.max(1))
        .collect()
        .await;

    let mut by_id: BTreeMap<String, engine::upstream::Hit> = BTreeMap::new();
    for r in results {
        for h in r? {
            by_id.insert(h.id.clone(), h);
        }
    }
    let hits: Vec<_> = by_id.into_values().collect();
    let mut by_year = BTreeMap::new();
    let mut by_series = BTreeMap::new();
    for h in &hits {
        *by_year.entry(h.year).or_insert(0) += 1;
        let series = h.bild_id.splitn(3, '_').take(2).collect::<Vec<_>>().join("_");
        *by_series.entry(series).or_insert(0) += 1;
    }
    let already_downloaded = hits.iter().filter(|h| cache.join("img").join(format!("{}.jpg", h.bild_id)).exists()).count();
    let summary = CensusSummary {
        years,
        photos: hits.len(),
        already_downloaded,
        estimated_gb: (hits.len() - already_downloaded) as f64 * AVG_PREVIEW_BYTES / 1e9,
        by_year,
        by_series,
        hits,
    };
    write_json(&cache.join("census").join(format!("{}.json", args.name)), &summary)?;
    tracing::info!(
        "{} photos in {years:?} ({} already downloaded, ~{:.1} GB to go); by year {:?}",
        summary.photos,
        summary.already_downloaded,
        summary.estimated_gb,
        summary.by_year
    );
    Ok(())
}

async fn download(cache: &Path, args: &DownloadArgs) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Census {
        hits: Vec<engine::upstream::Hit>,
    }
    let census: Census = read_json(&cache.join("census").join(format!("{}.json", args.census))).context("run `stitch census` first")?;
    let inside = match &args.bbox {
        Some(b) => {
            let v: Vec<f64> = b.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>().context("bbox: west,south,east,north")?;
            let [w, s, e, n] = v[..] else { bail!("bbox needs four numbers") };
            Some((w, s, e, n))
        }
        None => None,
    };
    let hits: Vec<_> = census
        .hits
        .into_iter()
        .filter(|h| {
            inside.is_none_or(|(w, s, e, n)| {
                let (lon, lat) = sweref::to_lonlat(h.e, h.n);
                (w..=e).contains(&lon) && (s..=n).contains(&lat)
            })
        })
        .collect();
    let store = Arc::new(Store::new(cache.to_path_buf()));
    let todo: Vec<_> = hits.iter().filter(|h| !cache.join("img").join(format!("{}.jpg", h.bild_id)).exists()).cloned().collect();
    tracing::info!("{} photos selected, {} to download", hits.len(), todo.len());

    // Camera data once per strip (cached by the store).
    let mut strips: BTreeMap<String, String> = BTreeMap::new();
    for h in &hits {
        strips.entry(common::split_bild_id(&h.bild_id).0).or_insert_with(|| h.id.clone());
    }
    let cams: Vec<Result<common::CameraInfo>> =
        stream::iter(strips.iter()).map(|(strip, uuid)| store.strip_camera(strip, uuid)).buffer_unordered(args.concurrency.max(1)).collect().await;
    tracing::info!("camera data for {} of {} strips", cams.iter().filter(|c| c.is_ok()).count(), strips.len());

    let total = todo.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let failed: Vec<String> = stream::iter(todo)
        .map(|h| {
            let (store, done) = (store.clone(), &done);
            async move {
                let r = store.jpeg(&h.bild_id).await;
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n % 100 == 0 || n == total {
                    tracing::info!("{n}/{total} downloaded");
                }
                r.err().map(|e| {
                    tracing::warn!("{}: {e:#}", h.bild_id);
                    h.bild_id
                })
            }
        })
        .buffer_unordered(args.concurrency.max(1))
        .filter_map(|f| async move { f })
        .collect()
        .await;
    if failed.is_empty() {
        tracing::info!("all {} photos downloaded", hits.len());
    } else {
        tracing::warn!("{} downloads failed (run again to retry): {:?}", failed.len(), failed);
    }
    Ok(())
}

/// Photos the server's satellite registration placed confidently.
fn anchors(cache: &Path, photos: &[StitchPhoto]) -> Result<Vec<Anchor>> {
    let mut fits: HashMap<String, FitResult> = HashMap::new();
    for sp in photos {
        if let Ok(f) = read_json(&cache.join(FITS_DIR).join(format!("{}.json", sp.photo.id))) {
            fits.insert(sp.photo.id.clone(), f);
        }
    }
    let mut strips: BTreeMap<&str, Vec<Photo>> = BTreeMap::new();
    for sp in photos {
        strips.entry(&sp.photo.strip).or_default().push(sp.photo.clone());
    }
    let dims: HashMap<&str, (u32, u32)> = photos.iter().map(|p| (p.photo.id.as_str(), (p.width, p.height))).collect();
    let mut out = Vec::new();
    for (_, mut strip) in strips {
        register::finalize(&mut strip, &fits);
        for p in strip.iter().filter(|p| p.fit == Fit::Matched) {
            let (w, h) = dims[p.id.as_str()];
            let p = Photo { aspect: Some(w as f64 / h as f64), ..p.clone() };
            let transform = Similarity::from_placement(&Placement::new(&p, 1.0, 0.0), w, h);
            out.push(Anchor { bild_id: p.bild_id.clone(), transform, ncc: fits[&p.id].ncc });
        }
    }
    Ok(out)
}

fn load_photos(dir: &Path) -> Result<Vec<StitchPhoto>> {
    read_json(&dir.join("photos.json")).context("run `stitch fetch` first")
}

fn pair_path(dir: &Path, a: &str, b: &str) -> PathBuf {
    dir.join("pairs").join(format!("{a}__{b}.json"))
}

fn match_all(cache: &Path, args: &AreaArgs) -> Result<()> {
    let dir = area_dir(cache, &args.area)?;
    let photos = load_photos(&dir)?;
    // Stable order so the cache key doesn't depend on candidate order.
    let pairs: Vec<(usize, usize)> = stitch_match::candidate_pairs(&photos)
        .into_iter()
        .map(|(i, j)| if photos[i].photo.bild_id <= photos[j].photo.bild_id { (i, j) } else { (j, i) })
        .collect();
    tracing::info!("{} candidate pairs among {} photos", pairs.len(), photos.len());
    std::fs::create_dir_all(dir.join("pairs"))?;
    let id = |i: usize| photos[i].photo.bild_id.as_str();
    let cached: Vec<Option<Option<PairMatch>>> =
        pairs.par_iter().map(|&(i, j)| read_json(&pair_path(&dir, id(i), id(j))).ok()).collect();

    // Features only for photos that still have uncached pairs.
    let todo = cached.iter().filter(|c| c.is_none()).count();
    let mut needed = vec![false; photos.len()];
    for (&(i, j), c) in pairs.iter().zip(&cached) {
        if c.is_none() {
            needed[i] = true;
            needed[j] = true;
        }
    }
    let t = std::time::Instant::now();
    let features: Vec<Option<stitch_match::Features>> = photos
        .par_iter()
        .zip(&needed)
        .map(|(p, &need)| -> Result<_> {
            if !need {
                return Ok(None);
            }
            let img = image::open(dir.join(&p.image))?.to_luma8();
            // Defects found by `qa` can't produce matches.
            // (Masks are shared by all areas; one made for a differently trimmed copy of the
            // plate doesn't fit and is ignored.)
            let mask = load_mask(cache, &p.photo.bild_id).filter(|m| {
                let fits = m.dimensions() == img.dimensions();
                if !fits {
                    tracing::warn!("{}: defect mask doesn't fit the image (other trim version?), ignored", p.photo.bild_id);
                }
                fits
            });
            Ok(Some(stitch_match::features_masked(&img, mask.as_ref()).with_context(|| format!("features of {}", p.photo.bild_id))?))
        })
        .collect::<Result<_>>()?;
    let n_features = needed.iter().filter(|&&n| n).count();
    tracing::info!("features of {n_features} photos in {:.1?}", t.elapsed());

    let t = std::time::Instant::now();
    let results: Vec<Option<PairMatch>> = pairs
        .par_iter()
        .zip(cached)
        .map(|(&(i, j), cached)| -> Result<Option<PairMatch>> {
            if let Some(m) = cached {
                return Ok(m);
            }
            let (fa, fb) = (features[i].as_ref().unwrap(), features[j].as_ref().unwrap());
            let m = stitch_match::match_features(id(i), fa, id(j), fb);
            write_json(&pair_path(&dir, id(i), id(j)), &m)?;
            Ok(m)
        })
        .collect::<Result<_>>()?;
    tracing::info!("matched {todo} uncached pairs in {:.1?}", t.elapsed());

    let mut inliers: Vec<usize> = results.iter().flatten().map(|m| m.inliers).collect();
    inliers.sort_unstable();
    let q = |f: f64| inliers.get(((inliers.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0);
    tracing::info!(
        "{} of {} candidate pairs matched; inliers min {} / median {} / max {}",
        inliers.len(),
        pairs.len(),
        q(0.0),
        q(0.5),
        q(1.0)
    );
    Ok(())
}

fn load_pairs(dir: &Path) -> Result<Vec<PairMatch>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir.join("pairs")).context("run `stitch match` first")? {
        let path = entry?.path();
        if let Some(m) = read_json::<Option<PairMatch>>(&path)? {
            out.push(m);
        }
    }
    Ok(out)
}

/// Assesses every plate of the area, merges the results into the shared quality file and
/// writes defect masks. Byte-identical scans published under several bild ids are flagged
/// too (all but the first). Cached pair matches of plates whose mask changed are deleted (in
/// every area), so `match` recomputes them without the defects.
fn qa(cache: &Path, args: &AreaArgs) -> Result<()> {
    let dir = area_dir(cache, &args.area)?;
    let photos = load_photos(&dir)?;
    let t = std::time::Instant::now();
    std::fs::create_dir_all(cache.join(MASKS_DIR))?;
    // (bild id, quality, pixel hash, mask changed)
    let assessed: Vec<(String, Quality, u64, bool)> = photos
        .par_iter()
        .map(|p| -> Result<_> {
            let id = &p.photo.bild_id;
            let img = image::open(dir.join(&p.image)).with_context(|| format!("reading {}", p.image))?.to_luma8();
            let hash = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (img.dimensions(), img.as_raw()).hash(&mut h);
                h.finish()
            };
            let a = stitch_qa::assess_masked(&img);
            let old = load_mask(cache, id);
            let changed = old.as_ref().map(|m| m.as_raw()) != a.mask.as_ref().map(|m| m.as_raw());
            if changed {
                let path = mask_path(cache, id);
                match &a.mask {
                    Some(m) => m.save(&path).with_context(|| format!("writing {}", path.display()))?,
                    None => std::fs::remove_file(&path)?,
                }
            }
            Ok((id.clone(), a.quality, hash, changed))
        })
        .collect::<Result<_>>()?;

    let changed: std::collections::HashSet<&str> = assessed.iter().filter(|a| a.3).map(|a| a.0.as_str()).collect();
    let mut deleted = 0;
    if !changed.is_empty() {
        for area in std::fs::read_dir(cache.join("stitch"))? {
            let Ok(entries) = std::fs::read_dir(area?.path().join("pairs")) else { continue };
            for e in entries {
                let path = e?.path();
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
                if stem.split("__").any(|id| changed.contains(id)) {
                    std::fs::remove_file(&path)?;
                    deleted += 1;
                }
            }
        }
    }
    let n_masked = assessed.iter().filter(|a| a.1.masked_fraction > 0.0).count();
    tracing::info!("{n_masked} plates have defect masks; {} masks changed, {deleted} cached pair matches deleted", changed.len());

    // Identical scans: all but the first (by bild id) are flagged.
    let mut by_id: Vec<(&str, u64)> = assessed.iter().map(|(id, _, hash, _)| (id.as_str(), *hash)).collect();
    by_id.sort_unstable();
    let mut first_with_hash: HashMap<u64, &str> = HashMap::new();
    let mut duplicate_of: HashMap<String, String> = HashMap::new();
    for (id, hash) in by_id {
        match first_with_hash.get(&hash) {
            Some(first) => _ = duplicate_of.insert(id.to_string(), first.to_string()),
            None => _ = first_with_hash.insert(hash, id),
        }
    }

    let path = cache.join(QUALITY_FILE);
    let mut all = load_quality(cache);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut bad = 0;
    for (id, mut q, _, _) in assessed {
        if let Some(first) = duplicate_of.get(&id) {
            q.reasons.push(format!("identical scan to {first}"));
            q.bad = true;
        }
        if q.bad {
            bad += 1;
            tracing::info!("{id}: excluded: {}", q.reasons.join("; "));
        } else if q.masked_fraction > 0.0 {
            tracing::info!("{id}: {:.1}% masked: {}", 100.0 * q.masked_fraction, q.reasons.join("; "));
        }
        for r in &q.reasons {
            // Count by kind: the text before the numbers in parentheses.
            *counts.entry(r.split(" (").next().unwrap_or(r).split(" to ").next().unwrap_or(r).to_string()).or_default() += 1;
        }
        all.insert(id, q);
    }
    write_json(&path, &all)?;
    tracing::info!("{bad} of {} plates excluded, {n_masked} masked, in {:.1?}: {counts:?}; wrote {}", photos.len(), t.elapsed(), path.display());
    Ok(())
}

fn solve(cache: &Path, args: &SolveArgs) -> Result<Solution> {
    let dir = area_dir(cache, &args.area.area)?;
    // Photos the user skipped, and those `qa` flagged (unless the user keeps them), never
    // take part in the solve.
    let skip = load_skip(cache);
    let keep = load_keep(cache);
    let quality = load_quality(cache);
    let reason = |id: &str| -> Option<String> {
        if skip.contains(id) {
            return Some(SKIPPED_REASON.to_string());
        }
        let q = quality.get(id).filter(|q| q.bad && !keep.contains(id))?;
        Some(format!("{AUTO_REASON_PREFIX}{}", q.reasons.join("; ")))
    };
    let mut excluded: Vec<(String, String)> = Vec::new();
    let mut photos = Vec::new();
    for p in load_photos(&dir)? {
        match reason(&p.photo.bild_id) {
            Some(r) => excluded.push((p.photo.bild_id.clone(), r)),
            None => photos.push(p),
        }
    }
    let out: std::collections::HashSet<&str> = excluded.iter().map(|(id, _)| id.as_str()).collect();
    let pairs: Vec<PairMatch> = load_pairs(&dir)?.into_iter().filter(|m| !out.contains(m.a.as_str()) && !out.contains(m.b.as_str())).collect();
    let anchors: Vec<Anchor> =
        read_json::<Vec<Anchor>>(&dir.join("anchors.json")).unwrap_or_default().into_iter().filter(|a| !out.contains(a.bild_id.as_str())).collect();
    let opts = stitch_solve::SolveOptions {
        root: args.root.clone().filter(|r| !out.contains(r.as_str())),
        anchor_weight: args.anchor_weight,
        bootstrap: args.bootstrap,
        ..Default::default()
    };
    let mut sol = stitch_solve::solve(&photos, &pairs, &anchors, &opts);
    if let Some(path) = &args.relief {
        sol = solve_relief(path, &photos, &pairs, &anchors, &opts, sol)?;
    }
    let n_auto = excluded.iter().filter(|(_, r)| r.starts_with(AUTO_REASON_PREFIX)).count();
    tracing::info!("left out {} skipped and {n_auto} auto-flagged photos", excluded.len() - n_auto);
    sol.excluded.extend(excluded);
    tracing::info!(
        "placed {} of {} photos from root {} (rms {:.1} m, {} pairs rejected)",
        sol.transforms.len(),
        photos.len(),
        sol.root,
        sol.rms_m,
        sol.rejected_pairs.len()
    );
    write_json(&dir.join("solution.json"), &sol)?;
    Ok(sol)
}

/// Solve rounds with relief: pair matches and anchors converted to sea-level image
/// coordinates (see `engine::relief`), ground positions from the previous round.
const RELIEF_ROUNDS: usize = 2;
/// A photo the relief solve puts further than this from the flat solve's placement (at its
/// centre or a corner, comparing its best flat fit over the terrain) keeps the flat one (see
/// `solve_relief`). vg-1935: 556 photos, mostly a weakly anchored block of 1932 strips east
/// of Göteborg, moved 50-500 m, away from their anchors (median 76 m from them, 21 m flat);
/// others along the open-sea edge turned enough to pull the map's edge in.
const RELIEF_MAX_SHIFT_M: f64 = 40.0;
/// Anchor scale gate in the relief rounds (see `solve_relief`).
const RELIEF_ANCHOR_SCALE_TOLERANCE: f64 = 0.4;

/// Re-solves for sea-level transforms, starting from the flat solution `flat`. Photos that
/// only the flat solve could place, that the relief solve relocated, or on the map's outer
/// edge keep the flat placement (listed in `Solution::flat`, rendered without relief): tighter residuals move a few photos across the robust
/// gates in both directions (vg-1935: 342 lost, 79 gained), and the flat placement is no
/// worse than the map without relief.
fn solve_relief(
    path: &Path,
    photos: &[StitchPhoto],
    pairs: &[PairMatch],
    anchors: &[Anchor],
    opts: &stitch_solve::SolveOptions,
    flat: Solution,
) -> Result<Solution> {
    use engine::relief::{Camera, Dem};
    let dem = Dem::load(path)?;
    // The scales grown through the network for the anchor check spread wider with
    // sea-level matches (vg-1935: 20% of anchors off by more than ±12%, against ±8% flat),
    // so the default 20% gate dropped ~370 good anchors; 40% still catches a registration
    // locked onto half the scale.
    let opts = &stitch_solve::SolveOptions { anchor_scale_tolerance: RELIEF_ANCHOR_SCALE_TOLERANCE, ..opts.clone() };
    let cams: HashMap<&str, (Camera, u32, u32)> = photos.iter().map(|p| (p.photo.bild_id.as_str(), (Camera::of(p), p.width, p.height))).collect();
    let anchors: Vec<Anchor> = anchors
        .iter()
        .filter_map(|a| {
            let (cam, w, h) = cams.get(a.bild_id.as_str())?;
            Some(Anchor { transform: cam.sea_level_transform(&a.transform, *w, *h, &dem), ..a.clone() })
        })
        .collect();
    let mut ground = flat.clone();
    let mut sea_level = false;
    for round in 1..=RELIEF_ROUNDS {
        let converted: Vec<PairMatch> = pairs
            .par_iter()
            .map(|m| {
                let mut m = m.clone();
                // Each side on its own: a photo the previous round couldn't place keeps its
                // pixel coordinates, its partner's still get converted.
                let side = |id: &str| Some((cams.get(id)?.0, ground.transforms.get(id)?));
                let (a, b) = (side(&m.a), side(&m.b));
                for p in &mut m.points {
                    if let Some((cam, t)) = a {
                        (p[0], p[1]) = cam.to_sea_level(t, sea_level, &dem, p[0], p[1]);
                    }
                    if let Some((cam, t)) = b {
                        (p[2], p[3]) = cam.to_sea_level(t, sea_level, &dem, p[2], p[3]);
                    }
                }
                m
            })
            .collect();
        ground = stitch_solve::solve(photos, &converted, &anchors, opts);
        sea_level = true;
        tracing::info!("relief round {round}: placed {} photos (rms {:.1} m, {} pairs rejected)", ground.transforms.len(), ground.rms_m, ground.rejected_pairs.len());
    }
    let mut sol = ground;
    let edge = outer_edge_photos(photos, &flat);
    let (mut kept, mut moved) = (0, 0);
    for (id, t) in &flat.transforms {
        let Some((cam, w, h)) = cams.get(id.as_str()) else { continue };
        // On the outer edge of the map nothing else can make up for a plate that moved, so
        // these keep the flat placement and the map's outline stays exactly as it was.
        let on_edge = edge.contains(id.as_str());
        // Compared like with like (the relief placement's best flat fit over its terrain
        // against the flat solve's), a photo should only move by the flat model's errors;
        // one that moved further at its centre or a corner was relocated, not corrected.
        let relocated = sol.transforms.get(id).is_some_and(|r| {
            let (local, _, _) = cam.local_transform(r, *w, *h, &dem);
            let (w, h) = (*w as f64, *h as f64);
            [(cam.cx, cam.cy), (0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].iter().any(|&(x, y)| {
                let (a, b) = (t.apply(x, y), local.apply(x, y));
                (a.0 - b.0).hypot(a.1 - b.1) > RELIEF_MAX_SHIFT_M
            })
        });
        let missing = !sol.transforms.contains_key(id);
        if relocated || on_edge || missing {
            sol.transforms.insert(id.clone(), *t);
            sol.flat.push(id.clone());
            sol.excluded.retain(|(x, _)| x != id);
            if missing { kept += 1 } else { moved += 1 }
        }
    }
    tracing::info!(
        "relief: kept the flat placement of {kept} photos the relief solve left out and {moved} it moved more than {RELIEF_MAX_SHIFT_M} m or that are on the map's outer edge ({} edge photos)",
        edge.len()
    );
    sol.relief = Some(std::path::absolute(path)?);
    Ok(sol)
}

/// Photos with part of their usable area (inside the renderer's 1.5% margin, sampled on a
/// grid) that no other placed photo covers: the outer edge of the map.
fn outer_edge_photos<'a>(photos: &'a [StitchPhoto], sol: &Solution) -> std::collections::HashSet<&'a str> {
    const GRID: usize = 24;
    const MARGIN: f64 = 0.015;
    const COVERED: f64 = 0.04;
    let placed: Vec<(&StitchPhoto, &Similarity)> = photos.iter().filter_map(|p| Some((p, sol.transforms.get(&p.photo.bild_id)?))).collect();
    let bbox = |p: &StitchPhoto, t: &Similarity| {
        let (w, h) = (p.width as f64, p.height as f64);
        [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].iter().map(|&(x, y)| t.apply(x, y)).fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, (e, n)| {
            [b[0].min(e), b[1].min(n), b[2].max(e), b[3].max(n)]
        })
    };
    let boxes: Vec<[f64; 4]> = placed.iter().map(|(p, t)| bbox(p, t)).collect();
    placed
        .par_iter()
        .enumerate()
        .filter(|&(k, (p, t))| {
            let b = boxes[k];
            let others: Vec<usize> =
                (0..placed.len()).filter(|&j| j != k && boxes[j][0] < b[2] && b[0] < boxes[j][2] && boxes[j][1] < b[3] && b[1] < boxes[j][3]).collect();
            (0..GRID * GRID).any(|g| {
                let f = |i: usize| MARGIN + (1.0 - 2.0 * MARGIN) * i as f64 / (GRID - 1) as f64;
                let (e, n) = t.apply(f(g % GRID) * p.width as f64, f(g / GRID) * p.height as f64);
                !others.iter().any(|&j| {
                    let (q, s) = placed[j];
                    // Only where the renderer shows it at full strength (inside its margin and
                    // fade-out ramp: 1.5% + 2.5% of the short side).
                    let (x, y) = s.invert(e, n);
                    let m = COVERED * q.width.min(q.height) as f64;
                    x >= m && y >= m && x <= q.width as f64 - m && y <= q.height as f64 - m
                })
            })
        })
        .map(|(_, (p, _))| p.photo.bild_id.as_str())
        .collect()
}

fn crosscheck(cache: &Path, args: &CrosscheckArgs) -> Result<()> {
    let dir = area_dir(cache, &args.area.area)?;
    let photos = load_photos(&dir)?;
    let sol: Solution = read_json(&dir.join("solution.json")).context("run `stitch solve` first")?;
    let debug = args.debug.as_deref().map(|d| (d, args.ids.as_slice()));
    let opts = stitch_render::crosscheck::CrosscheckOptions { debug, only: &args.only, out: args.out.clone(), scratch: args.scratch.clone(), gpu: args.gpu };
    let s = stitch_render::crosscheck::crosscheck(&dir, &photos, &sol, &opts)?;
    tracing::info!(
        "{} of {} plates have damage; masked fraction p90 {:.2}%, p99 {:.2}%, max {:.1}%",
        s.masked_plates,
        s.plates,
        100.0 * s.masked_frac[0],
        100.0 * s.masked_frac[1],
        100.0 * s.masked_frac[2]
    );
    Ok(())
}

fn render(cache: &Path, args: &RenderArgs) -> Result<()> {
    let dir = area_dir(cache, &args.area.area)?;
    let mut photos = load_photos(&dir)?;
    let mut sol: Solution = read_json(&dir.join("solution.json")).context("run `stitch solve` first")?;
    let (z0, z1) = parse_range::<u8>(&args.zoom)?;
    if let Some(bbox) = &args.photos_in {
        let b: Vec<f64> = bbox.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>().context("--photos-in: w,s,e,n")?;
        let [w, s, e, n] = b[..] else { bail!("--photos-in: w,s,e,n") };
        photos.retain(|p| {
            let Some(t) = sol.transforms.get(&p.photo.bild_id) else { return false };
            let (pw, ph) = (p.width as f64, p.height as f64);
            let ll = [(0.0, 0.0), (pw, 0.0), (0.0, ph), (pw, ph)].map(|(x, y)| {
                let (ge, gn) = t.apply(x, y);
                common::sweref::to_lonlat(ge, gn)
            });
            let (lo, hi) = ll.iter().fold(((f64::MAX, f64::MAX), (f64::MIN, f64::MIN)), |(lo, hi), p| ((lo.0.min(p.0), lo.1.min(p.1)), (hi.0.max(p.0), hi.1.max(p.1))));
            lo.0 < e && hi.0 > w && lo.1 < n && hi.1 > s
        });
        sol.transforms.retain(|id, _| photos.iter().any(|p| &p.photo.bild_id == id));
        tracing::info!("{} placed photos intersect {bbox}", sol.transforms.len());
    }
    let out = args.out_area.as_deref().map(|a| area_dir(cache, a)).transpose()?;
    if let Some(out) = &out {
        std::fs::create_dir_all(out)?;
        write_json(&out.join("photos.json"), &photos)?;
        write_json(&out.join("solution.json"), &sol)?;
    }
    let opts = stitch_render::RenderOptions { max_mem_gb: args.max_mem_gb, upscaled: args.upscaled.clone(), out: out.clone(), relief: args.relief.clone().or_else(|| sol.relief.clone()) };
    let stats = stitch_render::render(&dir, &photos, &sol, z0..=z1, &opts)?;
    tracing::info!("wrote {} tiles", stats.tiles);
    photo_index(cache, args.out_area.as_deref().unwrap_or(&args.area.area))
}

/// One placed photo in `photo-index.json`. Kept compact: it's downloaded by the viewer.
#[derive(serde::Serialize)]
struct IndexPhoto {
    /// Bild id; the original preview is Lantmäteriet's `tumnagel/v1/<id>/GREYSCALE`.
    id: String,
    year: u16,
    /// The trimmed image the transform applies to, inside the original preview:
    /// [x0, y0, width, height] and the original's [width, height].
    crop: [u32; 4],
    orig: [u32; 2],
    /// Pixel (trimmed) -> SWEREF 99 TM: e = tx + a*x + b*y, n = ty + b*x - a*y.
    t: [f64; 4],
}

/// Writes `<area>/photo-index.json`: every placed photo with its transform and where its
/// trimmed image lies in the original preview (so a viewer can show the original, cropped).
fn photo_index(cache: &Path, area: &str) -> Result<()> {
    let dir = area_dir(cache, area)?;
    let photos = load_photos(&dir)?;
    let sol: Solution = read_json(&dir.join("solution.json")).context("run `stitch solve` first")?;
    // With relief the transforms are sea-level ones; the viewer gets each photo's best flat
    // transform over its real terrain instead (with how far that is from the truth).
    let dem = sol.relief.as_deref().map(engine::relief::Dem::load).transpose()?;
    let index: Vec<(IndexPhoto, Option<(f64, f64)>)> = photos
        .par_iter()
        .filter_map(|sp| {
            let sea = sol.transforms.get(&sp.photo.bild_id)?;
            let flat = sol.flat.iter().any(|f| f == &sp.photo.bild_id);
            let (t, misfit) = match &dem {
                Some(dem) if !flat => {
                    let (t, rms, max) = engine::relief::Camera::of(sp).local_transform(sea, sp.width, sp.height, dem);
                    (t, Some((rms, max)))
                }
                _ => (*sea, None),
            };
            let t = &t;
            let orig = image::open(cache.join("img").join(format!("{}.jpg", sp.photo.bild_id))).ok()?.to_luma8();
            let [x0, x1, y0, y1] = engine::mosaic::trim_box(&orig);
            if (x1 - x0, y1 - y0) != (sp.width, sp.height) {
                tracing::warn!("{}: trim box doesn't match the trimmed image, left out of the index", sp.photo.bild_id);
                return None;
            }
            let round = |v: f64| (v * 1e6).round() / 1e6;
            Some((IndexPhoto {
                id: sp.photo.bild_id.clone(),
                year: sp.photo.year,
                crop: [x0, y0, sp.width, sp.height],
                orig: [orig.width(), orig.height()],
                t: [round(t.a), round(t.b), (t.tx * 100.0).round() / 100.0, (t.ty * 100.0).round() / 100.0],
            }, misfit))
        })
        .collect();
    let mut misfits: Vec<(f64, f64)> = index.iter().filter_map(|i| i.1).collect();
    if !misfits.is_empty() {
        let q = |v: &mut Vec<f64>, f: f64| {
            v.sort_by(f64::total_cmp);
            v[((v.len() - 1) as f64 * f) as usize]
        };
        let (mut rms, mut max): (Vec<f64>, Vec<f64>) = misfits.drain(..).unzip();
        tracing::info!(
            "photo index with relief: flat transforms off the terrain by RMS median {:.1} m (p90 {:.1}), worst point median {:.1} m (p90 {:.1}, max {:.1})",
            q(&mut rms, 0.5),
            q(&mut rms, 0.9),
            q(&mut max, 0.5),
            q(&mut max, 0.9),
            q(&mut max, 1.0)
        );
    }
    let index: Vec<IndexPhoto> = index.into_iter().map(|i| i.0).collect();
    let path = dir.join("photo-index.json");
    std::fs::write(&path, serde_json::to_vec(&index)?)?;
    tracing::info!("photo index: {} photos, {} kB", index.len(), std::fs::metadata(&path)?.len() / 1024);
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let cli = Cli::parse();
    let cache = cli.cache;
    match cli.cmd {
        Cmd::Fetch(a) => fetch(&cache, &a).await,
        Cmd::Census(a) => census(&cache, &a).await,
        Cmd::Anchor(a) => anchor(&cache, &a).await,
        Cmd::Download(a) => download(&cache, &a).await,
        Cmd::Publish(a) => publish::publish(&cache, &a).await,
        Cmd::Pois(a) => pois::publish(&a).await,
        Cmd::Places(a) => places::publish(&cache, &a).await,
        Cmd::OrthoFetch(a) => ortho::fetch(&cache, &a).await,
        Cmd::OrthoTiles(a) => tokio::task::block_in_place(|| ortho::tiles::run(&cache, &a)),
        Cmd::HistmapFetch(a) => histmap::fetch(&cache, &a).await,
        Cmd::HistmapGeoref(a) => histmap::georef::run(&cache, &a).await,
        Cmd::HistmapTiles(a) => tokio::task::block_in_place(|| histmap::render::tiles(&cache, &a)),
        Cmd::HistmapCheck(a) => histmap::render::check(&cache, &a).await,
        Cmd::BykartaFetch(a) => bykarta::fetch(&cache, &a).await,
        Cmd::BykartaGeoref(a) => tokio::task::block_in_place(|| bykarta::fit::run(&cache, &a)),
        Cmd::BykartaTiles(a) => tokio::task::block_in_place(|| bykarta::tiles::run(&cache, &a)),
        Cmd::Match(a) => tokio::task::block_in_place(|| match_all(&cache, &a)),
        Cmd::Qa(a) => tokio::task::block_in_place(|| qa(&cache, &a)),
        Cmd::Solve(a) => tokio::task::block_in_place(|| solve(&cache, &a)).map(drop),
        Cmd::Crosscheck(a) => tokio::task::block_in_place(|| crosscheck(&cache, &a)),
        Cmd::Render(a) => tokio::task::block_in_place(|| render(&cache, &a)),
        Cmd::Index(a) => tokio::task::block_in_place(|| photo_index(&cache, &a.area)),
        Cmd::All { fetch: f, root, anchor_weight, zoom } => {
            fetch(&cache, &f).await?;
            let area = AreaArgs { area: f.area.area.clone() };
            tokio::task::block_in_place(|| -> Result<()> {
                // qa first: match uses its defect masks.
                qa(&cache, &area)?;
                match_all(&cache, &area)?;
                solve(&cache, &SolveArgs { area: AreaArgs { area: area.area.clone() }, root, anchor_weight, bootstrap: false, relief: None })?;
                render(&cache, &RenderArgs { area, zoom, max_mem_gb: stitch_render::RenderOptions::default().max_mem_gb, upscaled: None, photos_in: None, out_area: None, relief: None })
            })
        }
    }
}
