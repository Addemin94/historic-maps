//! Photo metadata, preview images and trimmed frames, cached on disk.

use crate::mosaic::{self, Frame, Meta};
use crate::upstream::{Hit, Search, Upstream};
use anyhow::{Context, Result};
use common::{CameraInfo, Fit, Photo, assign_headings, split_bild_id};
use futures::future::{BoxFuture, FutureExt, join_all};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
};
use tokio::sync::OnceCell;

/// Searches are cached per fixed grid tile so panning reuses earlier results.
pub const TILE_M: f64 = 10_000.0;
/// Stop splitting below this size; whatever comes back is used even if capped.
const MIN_SPLIT_M: f64 = 600.0;
/// Decoded scans kept in memory (a trimmed preview is ~0.3 MB).
const MAX_FRAMES: usize = 500;
/// Frame-to-frame matching of the 1929 strips showed the camera-data estimate
/// (plate size x altitude / focal length) is about 1.5x too large.
const SIDE_CORRECTION: f64 = 0.65;

pub struct Store {
    pub upstream: Upstream,
    pub cache_dir: PathBuf,
    /// Per-image trim results; also persisted under cache/meta-v*.
    pub metas: RwLock<HashMap<String, Meta>>,
    /// Decoded, trimmed scans. The cell dedupes concurrent loads of the same image.
    frames: Mutex<HashMap<String, Arc<OnceCell<Arc<Frame>>>>>,
}

impl Store {
    pub fn new(cache_dir: PathBuf) -> Self {
        let store = Self { upstream: Upstream::new(), cache_dir, metas: Default::default(), frames: Default::default() };
        store.load_metas();
        store
    }

    fn load_metas(&self) {
        if let Ok(dir) = std::fs::read_dir(self.cache_dir.join(format!("meta-v{}", mosaic::TRIM_VERSION))) {
            let mut metas = self.metas.write().unwrap();
            for entry in dir.flatten() {
                let path = entry.path();
                let Some(id) = path.file_stem().and_then(|s| s.to_str()) else { continue };
                if let Ok(m) = std::fs::read(&path).map_err(anyhow::Error::from).and_then(|b| Ok(serde_json::from_slice(&b)?)) {
                    metas.insert(id.to_string(), m);
                }
            }
            tracing::info!("{} image metas cached", metas.len());
        }
    }

    pub async fn cached<T, F>(&self, rel: String, fetch: F) -> Result<T>
    where
        T: Serialize + DeserializeOwned,
        F: Future<Output = Result<T>>,
    {
        let path = self.cache_dir.join(rel);
        if let Ok(bytes) = tokio::fs::read(&path).await
            && let Ok(v) = serde_json::from_slice(&bytes)
        {
            return Ok(v);
        }
        let v = fetch.await?;
        if let Some(dir) = path.parent() {
            tokio::fs::create_dir_all(dir).await?;
        }
        tokio::fs::write(&path, serde_json::to_vec(&v)?).await?;
        Ok(v)
    }

    /// All hits in a rectangle, splitting it into quadrants while the API truncates.
    pub fn search_area(self: Arc<Self>, rect: (f64, f64, f64, f64), years: (u16, u16)) -> BoxFuture<'static, Result<Vec<Hit>>> {
        async move {
            let (x0, y0, x1, y1) = rect;
            match self.upstream.search(rect, years).await? {
                Search::Hits(h) => Ok(h),
                Search::TooMany if x1 - x0 < MIN_SPLIT_M => {
                    tracing::warn!("{rect:?} still capped at minimum size, results truncated");
                    Ok(Vec::new())
                }
                Search::TooMany => {
                    let (mx, my) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
                    let quads = [(x0, y0, mx, my), (mx, y0, x1, my), (x0, my, mx, y1), (mx, my, x1, y1)];
                    let parts = join_all(quads.map(|q| self.clone().search_area(q, years))).await;
                    let mut all = Vec::new();
                    for p in parts {
                        all.extend(p?);
                    }
                    Ok(all)
                }
            }
        }
        .boxed()
    }

    pub async fn tile(self: Arc<Self>, (tx, ty): (i64, i64), years: (u16, u16)) -> Result<Vec<Hit>> {
        let rect = (tx as f64 * TILE_M, ty as f64 * TILE_M, (tx + 1) as f64 * TILE_M, (ty + 1) as f64 * TILE_M);
        let key = format!("tiles/{}-{}/{tx}_{ty}.json", years.0, years.1);
        self.cached(key, self.clone().search_area(rect, years)).await
    }

    /// Camera data is fetched for one photo per strip and assumed to hold for the whole strip.
    pub async fn strip_camera(&self, strip: &str, sample_uuid: &str) -> Result<CameraInfo> {
        self.cached(format!("strips/{strip}.json"), self.upstream.camera(sample_uuid)).await
    }

    /// Photos in the grid tiles covering `rect`. Headings are estimated with one extra
    /// ring of tiles so strips crossing the edge get the same result from every caller.
    pub async fn photos_in(self: &Arc<Self>, rect: (f64, f64, f64, f64), years: (u16, u16)) -> Result<Vec<Photo>> {
        let t = |v: f64| (v / TILE_M).floor() as i64;
        let (tx0, ty0, tx1, ty1) = (t(rect.0), t(rect.1), t(rect.2), t(rect.3));
        let tiles: Vec<_> = (tx0 - 1..=tx1 + 1).flat_map(|x| (ty0 - 1..=ty1 + 1).map(move |y| (x, y))).collect();

        let mut hits: HashMap<String, Hit> = HashMap::new();
        for r in join_all(tiles.into_iter().map(|t| self.clone().tile(t, years))).await {
            for h in r? {
                hits.insert(h.id.clone(), h);
            }
        }

        let mut strips: BTreeMap<String, String> = BTreeMap::new();
        for h in hits.values() {
            strips.entry(split_bild_id(&h.bild_id).0).or_insert_with(|| h.id.clone());
        }
        let cams: HashMap<String, CameraInfo> = join_all(strips.iter().map(|(strip, uuid)| async move {
            let cam = self.strip_camera(strip, uuid).await;
            if let Err(e) = &cam {
                tracing::warn!("camera for {strip}: {e:#}");
            }
            (strip.clone(), cam.ok())
        }))
        .await
        .into_iter()
        .filter_map(|(s, c)| Some((s, c?)))
        .collect();

        let metas = self.metas.read().unwrap();
        let mut out: Vec<Photo> = hits
            .into_values()
            .map(|h| {
                let (strip, number) = split_bild_id(&h.bild_id);
                let camera = cams.get(&strip).cloned();
                Photo {
                    side_m: camera.as_ref().map_or(common::DEFAULT_SIDE_M, CameraInfo::ground_side_m) * SIDE_CORRECTION,
                    aspect: metas.get(&h.bild_id).map(|m| m.aspect),
                    id: h.id,
                    bild_id: h.bild_id,
                    strip,
                    number,
                    year: h.year,
                    e: h.e,
                    n: h.n,
                    heading_deg: 0.0,
                    rotation_deg: 0.0,
                    fit: Fit::Pending,
                    camera,
                }
            })
            .collect();
        drop(metas);
        assign_headings(&mut out);
        for p in &mut out {
            p.rotation_deg = p.heading_deg;
        }
        let (x0, y0, x1, y1) = (tx0 as f64 * TILE_M, ty0 as f64 * TILE_M, (tx1 + 1) as f64 * TILE_M, (ty1 + 1) as f64 * TILE_M);
        out.retain(|p| p.e >= x0 && p.e < x1 && p.n >= y0 && p.n < y1);
        out.sort_by(|a, b| (a.year, &a.strip, a.number).cmp(&(b.year, &b.strip, b.number)));
        Ok(out)
    }

    /// Raw preview JPEG, from disk or upstream.
    pub async fn jpeg(&self, bild_id: &str) -> Result<Vec<u8>> {
        let path = self.cache_dir.join("img").join(format!("{bild_id}.jpg"));
        if let Ok(b) = tokio::fs::read(&path).await {
            return Ok(b);
        }
        let b = self.upstream.preview(bild_id).await.with_context(|| format!("preview {bild_id}"))?;
        tokio::fs::create_dir_all(path.parent().unwrap()).await?;
        tokio::fs::write(&path, &b).await?;
        Ok(b)
    }

    pub async fn frame(self: &Arc<Self>, bild_id: &str) -> Result<Arc<Frame>> {
        let cell = {
            let mut frames = self.frames.lock().unwrap();
            if frames.len() > MAX_FRAMES {
                frames.retain(|_, c| !c.initialized());
            }
            frames.entry(bild_id.to_string()).or_default().clone()
        };
        let frame = cell
            .get_or_try_init(|| async {
                let jpeg = self.jpeg(bild_id).await?;
                let frame = tokio::task::spawn_blocking(move || mosaic::trim(&jpeg)).await??;
                let path = self.cache_dir.join(format!("meta-v{}", mosaic::TRIM_VERSION)).join(format!("{bild_id}.json"));
                tokio::fs::create_dir_all(path.parent().unwrap()).await?;
                tokio::fs::write(&path, serde_json::to_vec(&frame.meta)?).await?;
                self.metas.write().unwrap().insert(bild_id.to_string(), frame.meta);
                anyhow::Ok(Arc::new(frame))
            })
            .await?;
        Ok(frame.clone())
    }

}
