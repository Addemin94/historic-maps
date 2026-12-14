
use anyhow::Result;
use axum::{
    Json, Router,
    extract::{Path, Query, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use common::{Fit, Photo, Placement, sweref};
use futures::future::join_all;
use engine::{
    mosaic::{self, Frame},
    stitch::{Similarity, Solution, StitchPhoto, place_photo},
    register::{self, FITS_DIR, FitResult, PAIRS_DIR, PairCal, Prior, RefTiles, SearchArea},
    store::{Store, TILE_M},
};
use serde::{Deserialize, Serialize};
use stitch_render::live::{Live, LivePhoto};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
};
use tokio::sync::Semaphore;
use tower_http::services::ServeDir;

/// Refuse viewports covering more tiles than this (roughly 80 x 80 km).
const MAX_TILES: usize = 64;
const MOSAIC_MIN_ZOOM: u8 = 11;
const MOSAIC_MAX_ZOOM: u8 = 17;
const DEFAULT_YEARS: (u16, u16) = (1900, 1930);
/// Live mosaic: selection penalty per step down in placement quality (stitched, matched,
/// interpolated, estimated), so better-placed photos win wherever they reach.
const LIVE_RANK_PENALTY_M: f64 = 10_000.0;

type Rotations = BTreeMap<String, f64>;

struct App {
    store: Arc<Store>,
    /// Strip rotation corrections (degrees) set in the UI.
    rotations: RwLock<Rotations>,
    refs: RefTiles,
    /// Registration results by photo id; also persisted under cache/register-v1/fits.
    fits: RwLock<HashMap<String, FitResult>>,
    /// Strips with a registration job running.
    strip_jobs: Mutex<HashSet<String>>,
    /// Limits CPU-heavy work (FFT searches) to leave the server responsive.
    cpu: Semaphore,
    /// Placements from offline stitch solutions, which beat per-photo registration.
    stitched: RwLock<StitchedPlacements>,
    /// Photos the user marked as unusable (`cache/stitch/skip.json`).
    skip: RwLock<BTreeSet<String>>,
    /// Stitched areas being re-solved and re-rendered; `true` means run again when done.
    rebuilds: Mutex<HashMap<String, bool>>,
    /// Live mosaic renderer (same pipeline as the stitched layers).
    live: Live,
    /// Historical orthophoto proxy (1960s/1970s basemaps).
    ortho: Ortho,
}

/// Bild id -> placement from every `cache/stitch/*/solution.json`; `None` means the
/// stitcher deliberately left the photo out.
type StitchedMap = HashMap<String, Option<(Similarity, u32, u32)>>;

struct StitchedPlacements {
    loaded: Option<std::time::Instant>,
    by_bild_id: StitchedMap,
}

/// Re-read stitch solutions at most this often.
const STITCHED_REFRESH: std::time::Duration = std::time::Duration::from_secs(10);

type Shared = Arc<App>;

struct AppError(anyhow::Error);

impl<E: Into<anyhow::Error>> From<E> for AppError {
    fn from(e: E) -> Self {
        Self(e.into())
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        tracing::error!("{:#}", self.0);
        (StatusCode::BAD_GATEWAY, format!("{:#}", self.0)).into_response()
    }
}

/// Stable across builds, unlike `DefaultHasher`, so it can name cache directories.
fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn valid_bild_id(s: &str) -> bool {
    !s.is_empty() && s.len() < 64 && s.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-')
}

impl App {
    fn stitched_placements(&self) -> StitchedMap {
        if let Some(t) = self.stitched.read().unwrap().loaded
            && t.elapsed() < STITCHED_REFRESH
        {
            return self.stitched.read().unwrap().by_bild_id.clone();
        }
        // Larger areas are read last so one consistent network wins where areas overlap.
        let mut areas: Vec<(usize, StitchedMap)> = Vec::new();
        for entry in std::fs::read_dir(self.store.cache_dir.join("stitch")).into_iter().flatten().flatten() {
            let dir = entry.path();
            let read = |name: &str| std::fs::read(dir.join(name)).ok();
            let (Some(sol), Some(photos)) = (read("solution.json"), read("photos.json")) else { continue };
            let (Ok(sol), Ok(photos)) = (serde_json::from_slice::<Solution>(&sol), serde_json::from_slice::<Vec<StitchPhoto>>(&photos)) else {
                continue;
            };
            let map = photos
                .iter()
                .map(|p| (p.photo.bild_id.clone(), sol.transforms.get(&p.photo.bild_id).map(|s| (*s, p.width, p.height))))
                .collect();
            areas.push((photos.len(), map));
        }
        areas.sort_by_key(|a| a.0);
        let by_bild_id: HashMap<_, _> = areas.into_iter().flat_map(|a| a.1).collect();
        *self.stitched.write().unwrap() = StitchedPlacements { loaded: Some(std::time::Instant::now()), by_bild_id: by_bild_id.clone() };
        by_bild_id
    }

    /// Applies stitch solutions, else registration results, to raw photos (exposure points + camera estimate).
    fn place(&self, raw: &[Photo]) -> Vec<Photo> {
        let stitched = self.stitched_placements();
        let fits = self.fits.read().unwrap();
        let mut strips: BTreeMap<&str, Vec<Photo>> = BTreeMap::new();
        for p in raw {
            strips.entry(&p.strip).or_default().push(p.clone());
        }
        let mut out = Vec::with_capacity(raw.len());
        for (_, mut photos) in strips {
            register::finalize(&mut photos, &fits);
            let skip = self.skip.read().unwrap();
            for p in &mut photos {
                match stitched.get(&p.bild_id) {
                    Some(Some((s, w, h))) => place_photo(p, s, *w, *h),
                    Some(None) => p.fit = Fit::Excluded,
                    None => {}
                }
                if skip.contains(&p.bild_id) {
                    p.fit = Fit::Excluded;
                }
            }
            out.extend(photos);
        }
        out.sort_by(|a, b| (a.year, &a.strip, a.number).cmp(&(b.year, &b.strip, b.number)));
        out
    }

    /// Starts background registration for strips with unregistered photos, or with
    /// interpolated ones that haven't had the narrow second pass.
    fn trigger_registration(self: &Arc<Self>, raw: &[Photo], placed: &[Photo]) {
        // NO_REGISTER=1 keeps the CPU free, e.g. while a big `stitch` run is going.
        if std::env::var_os("NO_REGISTER").is_some_and(|v| v != "0") {
            return;
        }
        let fits = self.fits.read().unwrap();
        let mut todo: BTreeMap<String, Vec<Photo>> = BTreeMap::new();
        for p in placed {
            let needs = match fits.get(&p.id) {
                _ if matches!(p.fit, Fit::Stitched | Fit::Excluded) => false,
                None => true,
                Some(f) => p.fit == Fit::Interpolated && !f.narrow,
            };
            if needs {
                todo.entry(p.strip.clone()).or_default();
            }
        }
        drop(fits);
        // The whole strip (as far as loaded) is needed for frame pairs.
        for p in raw {
            if let Some(v) = todo.get_mut(&p.strip) {
                v.push(p.clone());
            }
        }
        let mut jobs = self.strip_jobs.lock().unwrap();
        for (strip, photos) in todo {
            if !jobs.insert(strip.clone()) {
                continue;
            }
            let app = self.clone();
            tokio::spawn(async move {
                if let Err(e) = app.clone().register_strip(photos).await {
                    tracing::warn!("registering {strip}: {e:#}");
                }
                app.strip_jobs.lock().unwrap().remove(&strip);
            });
        }
    }

    async fn register_strip(self: Arc<Self>, mut photos: Vec<Photo>) -> Result<()> {
        photos.sort_by_key(|p| p.number);
        let strip = photos[0].strip.clone();
        let frames: Vec<Option<Arc<Frame>>> = join_all(photos.iter().map(|p| self.store.frame(&p.bild_id))).await.into_iter().map(Result::ok).collect();

        let mut pairs: HashMap<u32, PairCal> = HashMap::new();
        for i in 1..photos.len() {
            let (pa, pb) = (&photos[i - 1], &photos[i]);
            let (Some(na), Some(nb)) = (pa.number, pb.number) else { continue };
            let (Some(fa), Some(fb)) = (frames[i - 1].clone(), frames[i].clone()) else { continue };
            if nb != na + 1 {
                continue;
            }
            let (a, b) = (pa.clone(), pb.clone());
            let cal: Option<PairCal> = self
                .store
                .cached(format!("{PAIRS_DIR}/{}.json", pa.bild_id), async {
                    let _permit = self.cpu.acquire().await?;
                    Ok(tokio::task::spawn_blocking(move || register::calibrate_pair(&a, &fa.img, &b, &fb.img)).await?)
                })
                .await?;
            if let Some(c) = cal {
                pairs.insert(na, c);
            }
        }

        let with_img: Vec<(&Photo, &image::GrayImage)> = photos.iter().zip(&frames).filter_map(|(p, f)| Some((p, &f.as_ref()?.img))).collect();
        let priors = register::priors(&with_img, &pairs);
        let strong = pairs.values().filter(|c| c.peak >= register::STRONG_PEAK).count();
        tracing::info!("{strip}: {} photos, {} frame pairs ({strong} strong)", photos.len(), pairs.len());

        let ref_at = |e, n, w, h, r| self.refs.grid(e, n, w, h, r);
        for (p, f) in photos.iter().zip(&frames) {
            let Some(f) = f else { continue };
            if self.fits.read().unwrap().contains_key(&p.id) {
                continue;
            }
            match register::register(Arc::new(f.img.clone()), (p.e, p.n), priors[&p.id], SearchArea::Wide, ref_at, &self.cpu).await {
                Ok(fit) => self.save_fit(p, fit).await?,
                Err(e) => tracing::warn!("{}: {e:#}", p.bild_id),
            }
        }

        // Second pass: photos placed by interpolation get a narrow search around that position.
        let fits: HashMap<String, FitResult> = {
            let all = self.fits.read().unwrap();
            photos.iter().filter_map(|p| Some((p.id.clone(), *all.get(&p.id)?))).collect()
        };
        let mut placed = photos.clone();
        register::finalize(&mut placed, &fits);
        for ((p, pl), f) in photos.iter().zip(&placed).zip(&frames) {
            let (Some(f), Some(old)) = (f, fits.get(&p.id)) else { continue };
            if pl.fit != Fit::Interpolated || old.narrow {
                continue;
            }
            let prior = Prior { rotation_deg: pl.rotation_deg, side_m: pl.side_m, uncertain: false };
            match register::register(Arc::new(f.img.clone()), (pl.e, pl.n), prior, SearchArea::Narrow, ref_at, &self.cpu).await {
                // Keep the first-pass prior so interpolation in `finalize` doesn't correct twice.
                Ok(fit) => self.save_fit(p, FitResult { prior_rotation: old.prior_rotation, prior_side: old.prior_side, ..fit }).await?,
                Err(e) => tracing::warn!("{}: {e:#}", p.bild_id),
            }
        }
        Ok(())
    }

    /// Stitched areas whose photo list contains `bild_id`.
    fn areas_with(&self, bild_id: &str) -> Vec<String> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(self.store.cache_dir.join("stitch")).into_iter().flatten().flatten() {
            let Some(name) = entry.file_name().to_str().filter(|n| valid_area(n)).map(String::from) else { continue };
            let Ok(bytes) = std::fs::read(entry.path().join("photos.json")) else { continue };
            if serde_json::from_slice::<Vec<StitchPhoto>>(&bytes).is_ok_and(|ps| ps.iter().any(|p| p.photo.bild_id == bild_id)) {
                out.push(name);
            }
        }
        out
    }

    /// Re-solves and re-renders a stitched area in the background with the `stitch` tool.
    /// Requests while a rebuild runs are coalesced into one more run.
    fn rebuild_area(self: &Arc<Self>, area: String) {
        {
            let mut jobs = self.rebuilds.lock().unwrap();
            if let Some(again) = jobs.get_mut(&area) {
                *again = true;
                return;
            }
            jobs.insert(area.clone(), false);
        }
        let app = self.clone();
        tokio::spawn(async move {
            loop {
                for args in [vec!["solve", "--area", &area], vec!["render", "--area", &area]] {
                    if let Err(e) = app.run_stitch(&args).await {
                        tracing::warn!("rebuilding {area}: {e:#}");
                    }
                    // Pick up the new solution right away rather than after the refresh interval.
                    app.stitched.write().unwrap().loaded = None;
                }
                let mut jobs = app.rebuilds.lock().unwrap();
                if jobs.get(&area) == Some(&true) {
                    jobs.insert(area.clone(), false);
                    continue;
                }
                jobs.remove(&area);
                break;
            }
            tracing::info!("rebuilt stitched area {area}");
        });
    }

    async fn run_stitch(&self, args: &[&str]) -> Result<()> {
        // The stitch binary is built next to the server binary.
        let exe = std::env::current_exe()?.with_file_name("stitch");
        let status = tokio::process::Command::new(&exe).args(args).arg("--cache").arg(&self.store.cache_dir).status().await?;
        anyhow::ensure!(status.success(), "{} {args:?} failed: {status}", exe.display());
        Ok(())
    }

    async fn save_fit(&self, p: &Photo, fit: FitResult) -> Result<()> {
        tracing::debug!(
            "{}: {} ncc {:.2} second {:.2} shift {:.0},{:.0}",
            p.bild_id,
            if fit.narrow { "narrow" } else { "wide" },
            fit.ncc,
            fit.second,
            fit.e - p.e,
            fit.n - p.n
        );
        let path = self.store.cache_dir.join(format!("{FITS_DIR}/{}.json", p.id));
        tokio::fs::create_dir_all(path.parent().unwrap()).await?;
        tokio::fs::write(&path, serde_json::to_vec(&fit)?).await?;
        self.fits.write().unwrap().insert(p.id.clone(), fit);
        Ok(())
    }

    fn load_state(&self) {
        if let Ok(dir) = std::fs::read_dir(self.store.cache_dir.join(FITS_DIR)) {
            let mut fits = self.fits.write().unwrap();
            for entry in dir.flatten() {
                let path = entry.path();
                let Some(id) = path.file_stem().and_then(|s| s.to_str()) else { continue };
                if let Ok(f) = std::fs::read(&path).map_err(anyhow::Error::from).and_then(|b| Ok(serde_json::from_slice(&b)?)) {
                    fits.insert(id.to_string(), f);
                }
            }
            tracing::info!("{} registrations cached", fits.len());
        }
        *self.skip.write().unwrap() = engine::stitch::load_skip(&self.store.cache_dir);
        if let Ok(b) = std::fs::read(self.store.cache_dir.join("rotations.json")) {
            *self.rotations.write().unwrap() = serde_json::from_slice(&b).unwrap_or_default();
        }
    }
}

#[derive(Deserialize)]
struct PhotosQuery {
    west: f64,
    south: f64,
    east: f64,
    north: f64,
    from: Option<u16>,
    to: Option<u16>,
}

#[derive(Serialize)]
struct PhotosResponse {
    photos: Vec<Photo>,
    /// Photos still being downloaded, trimmed or registered in the background; ask again.
    pending: usize,
}

async fn photos(State(app): State<Shared>, Query(q): Query<PhotosQuery>) -> Result<Response, AppError> {
    let years = (q.from.unwrap_or(DEFAULT_YEARS.0), q.to.unwrap_or(DEFAULT_YEARS.1));
    // Grid bbox of the lon/lat viewport (corners are enough at this scale).
    let corners = [(q.west, q.south), (q.west, q.north), (q.east, q.south), (q.east, q.north)].map(|(lon, lat)| sweref::to_grid(lon, lat));
    let rect = (
        corners.iter().map(|c| c.0).fold(f64::MAX, f64::min),
        corners.iter().map(|c| c.1).fold(f64::MAX, f64::min),
        corners.iter().map(|c| c.0).fold(f64::MIN, f64::max),
        corners.iter().map(|c| c.1).fold(f64::MIN, f64::max),
    );
    let tiles = ((rect.2 / TILE_M).floor() - (rect.0 / TILE_M).floor() + 1.0) * ((rect.3 / TILE_M).floor() - (rect.1 / TILE_M).floor() + 1.0);
    if tiles as usize > MAX_TILES {
        return Ok((StatusCode::UNPROCESSABLE_ENTITY, "Zoom in to load photos").into_response());
    }
    let raw = app.store.photos_in(rect, years).await?;
    let photos = app.place(&raw);
    app.trigger_registration(&raw, &photos);
    let missing: Vec<String> = photos.iter().filter(|p| p.aspect.is_none()).map(|p| p.bild_id.clone()).collect();
    let unregistered = photos.iter().filter(|p| p.fit == Fit::Pending).count();
    for id in &missing {
        let app = app.clone();
        let id = id.clone();
        tokio::spawn(async move {
            if let Err(e) = app.store.frame(&id).await {
                tracing::warn!("{id}: {e:#}");
            }
        });
    }
    Ok(Json(PhotosResponse { pending: missing.len().max(unregistered), photos }).into_response())
}

#[derive(Deserialize)]
struct ImageQuery {
    #[serde(default)]
    trim: bool,
}

fn jpeg_response(bytes: Vec<u8>) -> Response {
    ([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "public, max-age=31536000, immutable")], bytes).into_response()
}

async fn image(State(app): State<Shared>, Path(bild_id): Path<String>, Query(q): Query<ImageQuery>) -> Result<Response, AppError> {
    if !valid_bild_id(&bild_id) {
        return Ok(StatusCode::BAD_REQUEST.into_response());
    }
    if !q.trim {
        return Ok(jpeg_response(app.store.jpeg(&bild_id).await?));
    }
    let path = app.store.cache_dir.join(format!("trimmed-v{}", mosaic::TRIM_VERSION)).join(format!("{bild_id}.jpg"));
    if let Ok(b) = tokio::fs::read(&path).await {
        return Ok(jpeg_response(b));
    }
    let frame = app.store.frame(&bild_id).await?;
    let bytes = tokio::task::spawn_blocking(move || {
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90).encode_image(&frame.img)?;
        anyhow::Ok(out)
    })
    .await??;
    tokio::fs::create_dir_all(path.parent().unwrap()).await?;
    tokio::fs::write(&path, &bytes).await?;
    Ok(jpeg_response(bytes))
}

async fn get_rotations(State(app): State<Shared>) -> Json<Rotations> {
    Json(app.rotations.read().unwrap().clone())
}

async fn put_rotations(State(app): State<Shared>, Json(r): Json<Rotations>) -> Result<StatusCode, AppError> {
    tokio::fs::create_dir_all(&app.store.cache_dir).await?;
    tokio::fs::write(app.store.cache_dir.join("rotations.json"), serde_json::to_vec_pretty(&r)?).await?;
    *app.rotations.write().unwrap() = r;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct MosaicQuery {
    from: Option<u16>,
    to: Option<u16>,
    scale: Option<f64>,
}

async fn mosaic_tile(
    State(app): State<Shared>,
    Path((z, x, y)): Path<(u8, u32, String)>,
    Query(q): Query<MosaicQuery>,
) -> Result<Response, AppError> {
    let Some(y) = y.strip_suffix(".png").and_then(|y| y.parse::<u32>().ok()) else {
        return Ok(StatusCode::NOT_FOUND.into_response());
    };
    let png = |bytes: Vec<u8>| ([(header::CONTENT_TYPE, "image/png"), (header::CACHE_CONTROL, "public, max-age=3600")], bytes).into_response();
    if !(MOSAIC_MIN_ZOOM..=MOSAIC_MAX_ZOOM).contains(&z) {
        return Ok(StatusCode::NOT_FOUND.into_response());
    }
    let years = (q.from.unwrap_or(DEFAULT_YEARS.0), q.to.unwrap_or(DEFAULT_YEARS.1));
    let scale = q.scale.unwrap_or(1.0).clamp(0.3, 3.0);
    let rotations = app.rotations.read().unwrap().clone();

    let bbox = mosaic::tile_grid_bbox(z, x, y);
    // Photos centred up to ~one footprint outside the tile can still reach into it.
    let margin = 4000.0 * scale;
    let raw = app.store.photos_in((bbox.0 - margin, bbox.1 - margin, bbox.2 + margin, bbox.3 + margin), years).await?;
    let photos = app.place(&raw);
    app.trigger_registration(&raw, &photos);
    let candidates: Vec<&Photo> = photos
        .iter()
        .filter(|p| p.fit != Fit::Excluded)
        .filter(|p| {
            let r = Placement::new(&Photo { aspect: Some(2.0), ..(*p).clone() }, scale, 0.0).radius();
            p.e + r > bbox.0 && p.e - r < bbox.2 && p.n + r > bbox.1 && p.n - r < bbox.3
        })
        .collect();

    // Stitched photos are drawn with their exact solution; others from their placement,
    // and only where no better-placed photo reaches.
    let stitched = app.stitched_placements();
    let exact = |p: &Photo| match stitched.get(&p.bild_id) {
        Some(Some((s, _, _))) if p.fit == Fit::Stitched => Some(*s),
        _ => None,
    };
    let frames = join_all(candidates.iter().map(|p| {
        let need = match exact(p) {
            Some(s) => app.live.needs_image(z, &p.bild_id, &s),
            None => true,
        };
        let app = app.clone();
        async move { if need { Some(app.store.frame(&p.bild_id).await) } else { None } }
    }))
    .await;
    // Don't cache tiles with holes from failed downloads or unfinished registration.
    let mut complete = candidates.iter().all(|p| p.fit != Fit::Pending);
    let live: Vec<LivePhoto> = candidates
        .iter()
        .zip(frames)
        .filter_map(|(p, f)| {
            let frame = match f {
                Some(Ok(f)) => Some(f),
                Some(Err(e)) => {
                    tracing::warn!("{}: {e:#}", p.bild_id);
                    complete = false;
                    return None;
                }
                None => None,
            };
            let (sim, rank) = match exact(p) {
                Some(s) => (s, 0.0),
                None => {
                    let f = frame.as_ref()?;
                    let p = Photo { aspect: Some(f.meta.aspect), ..(*p).clone() };
                    let rot = rotations.get(&p.strip).copied().unwrap_or(0.0);
                    let rank = match p.fit {
                        Fit::Stitched | Fit::Matched => 1.0,
                        Fit::Interpolated => 2.0,
                        Fit::Estimated | Fit::Pending | Fit::Excluded => 3.0,
                    };
                    (Similarity::from_placement(&Placement::new(&p, scale, rot), f.img.width(), f.img.height()), rank)
                }
            };
            Some(LivePhoto { bild_id: p.bild_id.clone(), sim, bias_m: rank * LIVE_RANK_PENALTY_M, frame })
        })
        .collect();

    // Everything that changes the pixels goes into the cache key.
    let key_src = app.live.tile_key(z, &live);
    let path = app.store.cache_dir.join(format!("mosaic/{:016x}/{z}/{x}/{y}.png", fnv(&key_src)));
    if let Ok(b) = tokio::fs::read(&path).await {
        return Ok(png(b));
    }

    // Prepared photos can be evicted from memory in the meantime; then their scans are loaded
    // and the tile rendered again.
    let mut live = live;
    let mut bytes = None;
    for _ in 0..3 {
        let app2 = app.clone();
        let (result, back) = tokio::task::spawn_blocking(move || {
            let r = app2.live.render(z, x, y, &live);
            (r, live)
        })
        .await?;
        live = back;
        match result {
            Ok(b) => {
                bytes = Some(b);
                break;
            }
            Err(missing) => {
                for p in live.iter_mut().filter(|p| missing.contains(&p.bild_id)) {
                    p.frame = Some(app.store.frame(&p.bild_id).await?);
                }
            }
        }
    }
    let Some(bytes) = bytes else { return Err(anyhow::anyhow!("live mosaic photos kept being evicted").into()) };
    let bytes = bytes.unwrap_or_else(|| empty_tile().to_vec());
    if complete {
        tokio::fs::create_dir_all(path.parent().unwrap()).await?;
        tokio::fs::write(&path, &bytes).await?;
    }
    Ok(png(bytes))
}

/// A rendered stitched layer, as listed by `/api/stitched`.
#[derive(Serialize)]
struct StitchedArea {
    name: String,
    /// `tiles/meta.json`: bounds, minzoom, maxzoom, photos.
    meta: serde_json::Value,
    /// Changes whenever the area is re-rendered; clients put it in tile URLs to bust caches.
    version: u64,
    /// A re-solve/re-render is running (e.g. after a photo was skipped).
    rebuilding: bool,
}

/// `<area>/photo-index.json` (written by `stitch render`/`stitch index`): the placed photos
/// the viewer looks up when a point of the map is clicked. A static file, so it works the
/// same when the site is published without this server.
async fn photo_index(State(app): State<Shared>, Path(area): Path<String>) -> Result<Response, AppError> {
    if !valid_area(&area) {
        return Ok(StatusCode::BAD_REQUEST.into_response());
    }
    match tokio::fs::read(app.store.cache_dir.join("stitch").join(&area).join("photo-index.json")).await {
        Ok(b) => Ok(([(header::CONTENT_TYPE, "application/json"), (header::CACHE_CONTROL, "public, max-age=300")], b).into_response()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(StatusCode::NOT_FOUND.into_response()),
        Err(e) => Err(e.into()),
    }
}

fn valid_area(s: &str) -> bool {
    !s.is_empty() && s.len() < 64 && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

async fn stitched(State(app): State<Shared>) -> Result<Json<Vec<StitchedArea>>, AppError> {
    let mut out = Vec::new();
    let Ok(mut dir) = tokio::fs::read_dir(app.store.cache_dir.join("stitch")).await else { return Ok(Json(out)) };
    while let Some(entry) = dir.next_entry().await? {
        let Some(name) = entry.file_name().to_str().filter(|n| valid_area(n)).map(String::from) else { continue };
        let path = entry.path().join("tiles/meta.json");
        let (Ok(bytes), Ok(info)) = (tokio::fs::read(&path).await, tokio::fs::metadata(&path).await) else { continue };
        let Ok(meta) = serde_json::from_slice(&bytes) else { continue };
        let version = info.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        let rebuilding = app.rebuilds.lock().unwrap().contains_key(&name);
        out.push(StitchedArea { name, meta, version, rebuilding });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Json(out))
}

/// A photo left out of the stitched maps, by the user or by the quality check.
#[derive(Serialize)]
struct SkipEntry {
    bild_id: String,
    /// "manual", or the quality check's reasons.
    reason: String,
}

async fn get_skip(State(app): State<Shared>) -> Json<Vec<SkipEntry>> {
    let cache = &app.store.cache_dir;
    let keep = engine::stitch::load_keep(cache);
    let skip = app.skip.read().unwrap().clone();
    let mut out: Vec<SkipEntry> = skip.iter().map(|b| SkipEntry { bild_id: b.clone(), reason: "manual".into() }).collect();
    for (bild_id, q) in engine::stitch::load_quality(cache) {
        if q.bad && !keep.contains(&bild_id) && !skip.contains(&bild_id) {
            out.push(SkipEntry { bild_id, reason: q.reasons.join("; ") });
        }
    }
    out.sort_by(|a, b| a.bild_id.cmp(&b.bild_id));
    Json(out)
}

async fn put_skip(State(app): State<Shared>, Path(bild_id): Path<String>) -> Result<StatusCode, AppError> {
    set_skip(app, bild_id, true).await
}

async fn delete_skip(State(app): State<Shared>, Path(bild_id): Path<String>) -> Result<StatusCode, AppError> {
    set_skip(app, bild_id, false).await
}

/// Marks a photo as unusable (or usable again) and rebuilds the stitched areas containing it.
/// Restoring a photo the quality check flagged puts it on the keep list, which overrides the check.
async fn set_skip(app: Shared, bild_id: String, skip: bool) -> Result<StatusCode, AppError> {
    if !valid_bild_id(&bild_id) {
        return Ok(StatusCode::BAD_REQUEST);
    }
    let cache = app.store.cache_dir.clone();
    let list = {
        let mut set = app.skip.write().unwrap();
        if skip { set.insert(bild_id.clone()) } else { set.remove(&bild_id) };
        set.clone()
    };
    let flagged = engine::stitch::load_quality(&cache).get(&bild_id).is_some_and(|q| q.bad);
    let mut keep = engine::stitch::load_keep(&cache);
    if skip {
        keep.remove(&bild_id);
    } else if flagged {
        keep.insert(bild_id.clone());
    }
    let write = |rel: &str, v: &BTreeSet<String>| -> Result<()> {
        let path = cache.join(rel);
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(&path, serde_json::to_vec_pretty(v)?)?;
        Ok(())
    };
    write(engine::stitch::SKIP_FILE, &list)?;
    write(engine::stitch::KEEP_FILE, &keep)?;
    tracing::info!("{} {bild_id}", if skip { "skipping" } else { "restoring" });
    for area in app.areas_with(&bild_id) {
        app.rebuild_area(area);
    }
    Ok(StatusCode::NO_CONTENT)
}

/// Lantmäteriet's historical orthophotos (WMS), proxied and cached so the Geotorget
/// credentials stay on this machine. Credentials: `LM_USER`/`LM_PASS` from the environment
/// or the repository's `.env` file.
struct Ortho {
    credentials: Option<(String, String)>,
    http: reqwest::Client,
    permits: Semaphore,
}

const ORTHO_WMS: &str = "https://maps.lantmateriet.se/historiska-ortofoton/wms/v1";
const ORTHO_TILE_PX: u32 = 512;

impl Ortho {
    fn new(root: &std::path::Path) -> Self {
        let from_file = |key: &str| {
            std::fs::read_to_string(root.join(".env"))
                .ok()?
                .lines()
                .find_map(|l| l.trim().strip_prefix(key)?.strip_prefix('=').map(|v| v.trim().trim_matches('"').to_string()))
        };
        let get = |key: &str| std::env::var(key).ok().filter(|v| !v.is_empty()).or_else(|| from_file(key));
        let credentials = get("LM_USER").zip(get("LM_PASS"));
        tracing::info!("historical orthophotos {}", if credentials.is_some() { "enabled" } else { "disabled (no LM_USER/LM_PASS)" });
        Self { credentials, http: reqwest::Client::new(), permits: Semaphore::new(4) }
    }

    /// WMS layer for a reference year offered in the UI.
    fn layer(year: &str) -> Option<&'static str> {
        match year {
            "60" => Some("OI.Histortho_60"),
            "75" => Some("OI.Histortho_75"),
            _ => None,
        }
    }
}

async fn ortho_info(State(app): State<Shared>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "available": app.ortho.credentials.is_some() }))
}

async fn ortho_tile(State(app): State<Shared>, Path((year, z, x, y)): Path<(String, u8, u32, String)>) -> Result<Response, AppError> {
    let (Some(layer), Some(y)) = (Ortho::layer(&year), y.strip_suffix(".jpg").and_then(|y| y.parse::<u32>().ok())) else {
        return Ok(StatusCode::NOT_FOUND.into_response());
    };
    let Some((user, pass)) = &app.ortho.credentials else { return Ok(StatusCode::NOT_FOUND.into_response()) };
    if z > 20 || x >= 1 << z || y >= 1 << z {
        return Ok(StatusCode::BAD_REQUEST.into_response());
    }
    let headers = [(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "public, max-age=604800")];
    let path = app.store.cache_dir.join(format!("ortho/{year}/{z}/{x}/{y}.jpg"));
    if let Ok(b) = tokio::fs::read(&path).await {
        return Ok((headers, b).into_response());
    }
    // Web Mercator bounds of the tile.
    let r = 6_378_137.0 * std::f64::consts::PI;
    let size = 2.0 * r / (1u64 << z) as f64;
    let (min_x, max_y) = (-r + x as f64 * size, r - y as f64 * size);
    let url = format!(
        "{ORTHO_WMS}?service=WMS&version=1.3.0&request=GetMap&layers={layer}&styles=&crs=EPSG:3857&bbox={min_x},{},{},{max_y}&width={ORTHO_TILE_PX}&height={ORTHO_TILE_PX}&format=image/jpeg",
        max_y - size,
        min_x + size
    );
    let bytes = {
        let _permit = app.ortho.permits.acquire().await?;
        let resp = app.ortho.http.get(&url).basic_auth(user, Some(pass)).send().await?.error_for_status()?;
        resp.bytes().await?.to_vec()
    };
    tokio::fs::create_dir_all(path.parent().unwrap()).await?;
    tokio::fs::write(&path, &bytes).await?;
    Ok((headers, bytes).into_response())
}

/// A fully transparent tile, served where a stitched layer has no tile (sea, gaps).
fn empty_tile() -> &'static [u8] {
    static PNG: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    PNG.get_or_init(|| {
        let mut out = Vec::new();
        image::GrayAlphaImage::new(mosaic::TILE_PX, mosaic::TILE_PX)
            .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .expect("encoding an empty tile");
        out
    })
}

async fn stitched_tile(State(app): State<Shared>, Path((area, z, x, y)): Path<(String, u8, u32, String)>) -> Result<Response, AppError> {
    let Some(y) = y.strip_suffix(".png").and_then(|y| y.parse::<u32>().ok()) else {
        return Ok(StatusCode::NOT_FOUND.into_response());
    };
    if !valid_area(&area) || z > 24 {
        return Ok(StatusCode::BAD_REQUEST.into_response());
    }
    let path = app.store.cache_dir.join(format!("stitch/{area}/tiles/{z}/{x}/{y}.png"));
    // URLs carry the area's version, so tiles can be cached for long.
    let headers = [(header::CONTENT_TYPE, "image/png"), (header::CACHE_CONTROL, "public, max-age=86400")];
    match tokio::fs::read(&path).await {
        Ok(b) => Ok((headers, b).into_response()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok((headers, empty_tile()).into_response()),
        Err(e) => Err(e.into()),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cache_dir = std::env::var_os("CACHE_DIR").map_or_else(|| root.join("cache"), PathBuf::from);
    let app = Arc::new(App {
        store: Arc::new(Store::new(cache_dir.clone())),
        rotations: Default::default(),
        refs: RefTiles::new(cache_dir.join("ref")),
        fits: Default::default(),
        strip_jobs: Default::default(),
        stitched: RwLock::new(StitchedPlacements { loaded: None, by_bild_id: HashMap::new() }),
        skip: Default::default(),
        rebuilds: Default::default(),
        live: Live::new(&cache_dir),
        ortho: Ortho::new(&root),
        cpu: Semaphore::new(std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(1))),
    });
    app.load_state();
    let dist = root.join("crates/web/dist");

    let router = Router::new()
        .route("/api/photos", get(photos))
        .route("/api/img/{bild_id}", get(image))
        .route("/api/rotations", get(get_rotations).put(put_rotations))
        .route("/api/mosaic/{z}/{x}/{y}", get(mosaic_tile))
        .route("/api/stitched", get(stitched))
        .route("/api/ortho", get(ortho_info))
        .route("/api/ortho/{year}/{z}/{x}/{y}", get(ortho_tile))
        .route("/api/skip", get(get_skip))
        .route("/api/skip/{bild_id}", axum::routing::put(put_skip).delete(delete_skip))
        .route("/api/stitched/{area}/photo-index.json", get(photo_index))
        .route("/api/stitched/{area}/{z}/{x}/{y}", get(stitched_tile))
        .fallback_service(ServeDir::new(dist))
        .with_state(app);

    let addr = std::env::var("ADDR").unwrap_or_else(|_| "127.0.0.1:3000".into());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("listening on http://{addr}");
    axum::serve(listener, router).await?;
    Ok(())
}
