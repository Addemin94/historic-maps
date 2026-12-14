//! Single tiles on demand (the server's live mosaic), with the same pipeline as a batch
//! render: photos are cleaned, normalised and finished exactly like `render` does, using
//! the photometry a batch render saved (`<area>/photometry.json`), and blended with the
//! same core preference and two-band seams. Prepared photos are kept in memory.

use crate::{PHOTOMETRY_FILE, Photometry, Pixels, Source, encode, load_defects, render_leaf};
use engine::{mosaic::Frame, stitch::Similarity};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, RwLock},
    time::{Duration, Instant, SystemTime},
};

/// Bump when the pipeline changes pixels, so cached live tiles are rebuilt.
pub const VERSION: u32 = 5;
/// Memory for prepared photos (bytes), per resolution factor: full resolution (about 2 MB
/// a photo), half and quarter (for zooms where a source pixel is a fraction of an output
/// pixel). 3 GB in total; tiles being rendered may briefly hold evicted photos on top.
const CAPACITY: [(usize, usize); 3] = [(1, 1_600_000_000), (2, 800_000_000), (4, 600_000_000)];
/// Most entries per cache, whatever their size.
const MAX_ENTRIES: usize = 50_000;
/// Re-read photometry files at most this often.
const REFRESH: Duration = Duration::from_secs(30);

/// A photo to draw in a live tile.
pub struct LivePhoto {
    pub bild_id: String,
    /// Trimmed-image pixel -> SWEREF 99 TM.
    pub sim: Similarity,
    /// Added to the selection score (metres): photos with less trusted placements only
    /// show where better ones don't reach.
    pub bias_m: f64,
    /// The trimmed scan; only needed if the photo isn't prepared yet (see `Live::needs_image`).
    pub frame: Option<Arc<Frame>>,
}

#[derive(Default)]
struct Areas {
    loaded: Option<Instant>,
    /// Bild id -> photometry of the area it was rendered with, and that file's version.
    by_bild_id: HashMap<String, (Arc<Photometry>, Arc<str>)>,
    /// For photos no area has: the largest area's parameters (neutral corrections).
    fallback: Option<(Arc<Photometry>, Arc<str>)>,
}

type Cell = Arc<OnceLock<Option<Arc<Pixels>>>>;

/// Least-recently-used cache of prepared photos with a byte budget.
struct Lru {
    budget: usize,
    tick: u64,
    map: HashMap<String, (Cell, u64)>,
}

impl Lru {
    fn new(budget: usize) -> Self {
        Self { budget, tick: 0, map: HashMap::new() }
    }

    fn bytes(&self) -> usize {
        self.map.values().filter_map(|(c, _)| c.get().and_then(|p| p.as_ref())).map(|p| p.bytes()).sum()
    }

    fn cell(&mut self, key: &str) -> Cell {
        self.tick += 1;
        let tick = self.tick;
        let cell = {
            let entry = self.map.entry(key.to_string()).or_insert_with(|| (Arc::default(), tick));
            entry.1 = tick;
            entry.0.clone()
        };
        let mut bytes = self.bytes();
        while self.map.len() > 1 && (bytes > self.budget || self.map.len() > MAX_ENTRIES) {
            let Some(oldest) = self.map.iter().min_by_key(|(_, (_, t))| *t).map(|(k, _)| k.clone()) else { break };
            if let Some((c, _)) = self.map.remove(&oldest) {
                bytes -= c.get().and_then(|p| p.as_ref()).map_or(0, |p| p.bytes());
            }
        }
        cell
    }

    fn ready(&self, key: &str) -> bool {
        self.map.get(key).is_some_and(|(c, _)| c.get().is_some())
    }
}

pub struct Live {
    stitch_dir: PathBuf,
    areas: RwLock<Areas>,
    lrus: [Mutex<Lru>; 3],
}

fn mtime(path: &Path) -> Option<u64> {
    let t = std::fs::metadata(path).ok()?.modified().ok()?;
    Some(t.duration_since(SystemTime::UNIX_EPOCH).ok()?.as_secs())
}

impl Live {
    /// `cache_dir` is the shared cache (areas live in `<cache_dir>/stitch`).
    pub fn new(cache_dir: &Path) -> Self {
        Self {
            stitch_dir: cache_dir.join("stitch"),
            areas: RwLock::default(),
            lrus: CAPACITY.map(|(_, c)| Mutex::new(Lru::new(c))),
        }
    }

    fn refresh(&self) {
        if self.areas.read().unwrap().loaded.is_some_and(|t| t.elapsed() < REFRESH) {
            return;
        }
        // Larger areas are read last so they win where areas share photos (like placements).
        let mut found: Vec<(usize, Arc<Photometry>, Arc<str>)> = Vec::new();
        let files: Vec<PathBuf> = std::fs::read_dir(&self.stitch_dir).into_iter().flatten().flatten().map(|a| a.path().join(PHOTOMETRY_FILE)).collect();
        for path in files {
            let Ok(bytes) = std::fs::read(&path) else { continue };
            let Ok(p) = serde_json::from_slice::<Photometry>(&bytes) else {
                tracing::warn!("unreadable {}", path.display());
                continue;
            };
            let name = path.parent().and_then(|d| d.strip_prefix(&self.stitch_dir).ok()).map(|d| d.display().to_string()).unwrap_or_default();
            let version: Arc<str> = format!("{name}@{}", mtime(&path).unwrap_or(0)).into();
            found.push((p.photos.len(), Arc::new(p), version));
        }
        found.sort_by_key(|f| f.0);
        let mut areas = Areas { loaded: Some(Instant::now()), ..Default::default() };
        for (_, p, v) in &found {
            for id in p.photos.keys() {
                areas.by_bild_id.insert(id.clone(), (p.clone(), v.clone()));
            }
        }
        areas.fallback = found.last().map(|(_, p, v)| (Arc::new(Photometry { photos: Default::default(), ..(**p).clone() }), v.clone()));
        *self.areas.write().unwrap() = areas;
    }

    fn photometry(&self, bild_id: &str) -> (Arc<Photometry>, Arc<str>) {
        self.refresh();
        let areas = self.areas.read().unwrap();
        areas.by_bild_id.get(bild_id).or(areas.fallback.as_ref()).cloned().unwrap_or_else(|| (Arc::new(Photometry::default()), "default".into()))
    }

    /// Resolution reduction (1, 2 or 4) that still gives at least one source pixel per
    /// output pixel at this zoom.
    fn factor(z: u8, sim: &Similarity) -> usize {
        let (_, lat) = common::sweref::to_lonlat(sim.tx, sim.ty);
        let ground_px = 40_075_016.686 * lat.to_radians().cos() / (256.0 * (1u64 << z) as f64);
        let ratio = ground_px / sim.scale();
        CAPACITY.iter().map(|c| c.0).filter(|&f| ratio >= f as f64).max().unwrap_or(1)
    }

    /// Everything about a prepared photo that changes its pixels.
    fn key(&self, bild_id: &str, factor: usize) -> String {
        let (_, version) = self.photometry(bild_id);
        let mask = mtime(&self.stitch_dir.join("masks").join(format!("{bild_id}.png")));
        format!("{bild_id}|{factor}|{version}|{mask:?}")
    }

    fn lru(&self, factor: usize) -> &Mutex<Lru> {
        &self.lrus[CAPACITY.iter().position(|c| c.0 == factor).unwrap_or(0)]
    }

    /// Whether `render` needs this photo's scan at zoom `z` (it isn't prepared yet).
    pub fn needs_image(&self, z: u8, bild_id: &str, sim: &Similarity) -> bool {
        let factor = Self::factor(z, sim);
        let key = self.key(bild_id, factor);
        !self.lru(factor).lock().unwrap().ready(&key)
    }

    /// A tile cache key covering everything that affects a tile's pixels (besides z/x/y).
    pub fn tile_key(&self, z: u8, photos: &[LivePhoto]) -> String {
        let mut key = format!("live v{VERSION}");
        for p in photos {
            let s = &p.sim;
            key += &format!(
                " {} {:.6} {:.6} {:.2} {:.2} {:.0} {}",
                p.bild_id,
                s.a,
                s.b,
                s.tx,
                s.ty,
                p.bias_m,
                self.key(&p.bild_id, Self::factor(z, s))
            );
        }
        key
    }

    fn prepared(&self, z: u8, p: &LivePhoto) -> Option<(Arc<Pixels>, usize)> {
        let factor = Self::factor(z, &p.sim);
        let key = self.key(&p.bild_id, factor);
        let cell = self.lru(factor).lock().unwrap().cell(&key);
        if let Some(pix) = cell.get() {
            return pix.clone().map(|pix| (pix, factor));
        }
        let frame = p.frame.as_ref()?;
        let pix = cell.get_or_init(|| {
            let (photometry, _) = self.photometry(&p.bild_id);
            let defects = load_defects(&self.stitch_dir.join("masks"), &p.bild_id);
            photometry.prepare(&p.bild_id, &frame.img, defects.as_ref(), factor).map(Arc::new)
        });
        pix.clone().map(|pix| (pix, factor))
    }

    /// Renders one tile as a grey + alpha PNG (`None` if nothing covers it). Fails with the
    /// bild ids of photos that aren't prepared (any more) and came without their scan; call
    /// again with those scans.
    pub fn render(&self, z: u8, x: u32, y: u32, photos: &[LivePhoto]) -> Result<Option<Vec<u8>>, Vec<String>> {
        let prepared: Vec<Option<(Arc<Pixels>, usize)>> = photos.par_iter().map(|p| self.prepared(z, p)).collect();
        let missing: Vec<String> =
            prepared.iter().zip(photos).filter(|(r, p)| r.is_none() && p.frame.is_none()).map(|(_, p)| p.bild_id.clone()).collect();
        if !missing.is_empty() {
            return Err(missing);
        }
        let sources: Vec<Source> = photos
            .iter()
            .zip(prepared)
            .filter_map(|(p, r)| {
                let (pix, factor) = r?;
                let f = factor as f64;
                let sim = Similarity { a: p.sim.a * f, b: p.sim.b * f, ..p.sim };
                Some(Source::new(sim, pix, p.bias_m))
            })
            .collect();
        let refs: Vec<&Source> = sources.iter().collect();
        Ok(render_leaf(z, x, y, &refs).as_ref().and_then(encode))
    }
}
