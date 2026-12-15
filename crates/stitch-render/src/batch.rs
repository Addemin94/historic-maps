//! Memory-bounded batch rendering of an area.
//!
//! Nothing proportional to (area size x image size) is kept in memory:
//! 1. Every scan is cleaned once (fiducials, frame and defect masks) and parked on disk
//!    as 8-bit pixels; only small per-photo statistics stay in memory.
//! 2. Photometry streams over the parked scans: flat field, local-range floor, overlap
//!    statistics on 1/LOW thumbnails, the least-squares corrections and a stretch histogram.
//! 3. Tiles are rendered in spatial chunks (tiles of the smallest zoom whose photos fit the
//!    memory budget); each chunk's photos are finished, rendered down to the leaves and
//!    dropped. Zooms above the chunk zoom are then built from the tiles on disk.

use super::*;
use std::path::PathBuf;

pub struct RenderOptions {
    /// Target peak memory; sizes the chunks.
    pub max_mem_gb: f64,
    /// Upscaled scans (`<dir>/<bild id>.png`, an integer multiple of the trimmed scan's
    /// size) used in place of the trimmed scans where present (see `upscale_cleaned`).
    pub upscaled: Option<PathBuf>,
    /// Where `tiles/` and `photometry.json` go (default: the area directory, which also
    /// holds the scans and masks).
    pub out: Option<PathBuf>,
    /// Height model (`relief::Dem` file): the solution's transforms are sea-level ones and
    /// ground points are corrected for relief.
    pub relief: Option<PathBuf>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self { max_mem_gb: 6.0, upscaled: None, out: None, relief: None }
    }
}

/// Per-photo record kept for the whole render (small).
struct Entry<'a> {
    id: &'a str,
    sim: Similarity,
    w: usize,
    h: usize,
    ll: [f64; 4],
    /// Cleaned scan on disk.
    file: PathBuf,
    /// From an upscaled scan: already sharp, so not sharpened again.
    upscaled: bool,
    /// Flying height (m above sea), for the relief correction.
    altitude: f64,
}

/// Peak and current resident memory of this process (MB), from /proc.
fn memory_mb() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status.lines().find(|l| l.starts_with(name)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) / 1024
    };
    (field("VmHWM:"), field("VmRSS:"))
}

fn log_memory(stage: &str) {
    let (peak, now) = memory_mb();
    tracing::info!("{stage}: memory {now} MB (peak {peak} MB)");
}

fn save_cleaned(path: &Path, p: &Pixels) -> Result<()> {
    let mut b = Vec::with_capacity(32 + p.px.len() * 2);
    b.extend_from_slice(b"CLN1");
    b.extend_from_slice(&(p.w as u32).to_le_bytes());
    b.extend_from_slice(&(p.h as u32).to_le_bytes());
    b.push(p.frame.is_some() as u8 | (p.patch.is_some() as u8) << 1 | (p.damage.is_some() as u8) << 2);
    let (cx, cy, r) = p.patch.unwrap_or_default();
    for v in [cx, cy, r] {
        b.extend_from_slice(&(v as f32).to_le_bytes());
    }
    b.extend(p.px.iter().map(|v| v.round().clamp(0.0, 255.0) as u8));
    if let Some(f) = &p.frame {
        b.extend_from_slice(f);
    }
    if let Some(d) = &p.damage {
        b.extend_from_slice(d);
    }
    std::fs::write(path, b).with_context(|| format!("writing {}", path.display()))
}

fn load_cleaned(path: &Path) -> Result<Pixels> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
    let f32_at = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as f64;
    if b.len() < 25 || &b[..4] != b"CLN1" {
        bail!("{}: not a cleaned scan", path.display());
    }
    let (w, h, flags) = (u32_at(4), u32_at(8), b[12]);
    let n = w * h;
    let body = &b[25..];
    let (has_frame, has_damage) = (flags & 1 != 0, flags & 4 != 0);
    if body.len() < n * (1 + has_frame as usize + has_damage as usize) {
        bail!("{}: truncated", path.display());
    }
    let px = body[..n].iter().map(|&v| v as f32).collect();
    let frame = has_frame.then(|| body[n..2 * n].to_vec());
    let patch = (flags & 2 != 0).then(|| (f32_at(13), f32_at(17), f32_at(21)));
    let at = n * (1 + has_frame as usize);
    let mut pix = Pixels::with_parts(w, h, px, frame, patch);
    pix.damage = has_damage.then(|| body[at..at + n].to_vec());
    Ok(pix)
}

/// Histogram for the global stretch percentiles (0.25 grey-level bins).
const HIST_LO: f32 = -1024.0;
const HIST_BIN: f32 = 0.25;
const HIST_BINS: usize = 8192;

/// Writes `<area_dir>/tiles/<z>/<x>/<y>.png` and `<area_dir>/photometry.json`.
pub fn render(area_dir: &Path, photos: &[StitchPhoto], solution: &Solution, zooms: RangeInclusive<u8>, opts: &RenderOptions) -> Result<RenderStats> {
    let (zmin, zmax) = (*zooms.start(), *zooms.end());
    if zmin > zmax || zmax > 22 {
        bail!("bad zoom range {zmin}-{zmax}");
    }
    let budget = (opts.max_mem_gb * 1e9) as usize;
    let started = std::time::Instant::now();
    let placed: Vec<(&StitchPhoto, Similarity)> =
        photos.iter().filter_map(|p| Some((p, *solution.transforms.get(&p.photo.bild_id)?))).collect();
    let scratch = area_dir.join(".render-scratch");
    if scratch.exists() {
        std::fs::remove_dir_all(&scratch)?;
    }
    std::fs::create_dir_all(&scratch)?;
    let out = opts.out.as_deref().unwrap_or(area_dir);
    std::fs::create_dir_all(out)?;
    let dem = opts.relief.as_deref().map(relief::Dem::load).transpose()?.map(Arc::new);
    let flat: std::collections::HashSet<&str> = solution.flat.iter().map(String::as_str).collect();
    let result = render_with(area_dir, out, opts.upscaled.as_deref(), dem, &flat, &scratch, photos.len(), &placed, zmin, zmax, budget, started);
    let _ = std::fs::remove_dir_all(&scratch);
    result
}

#[allow(clippy::too_many_arguments)]
fn render_with(
    area_dir: &Path,
    out_dir: &Path,
    upscaled: Option<&Path>,
    dem: Option<Arc<relief::Dem>>,
    flat: &std::collections::HashSet<&str>,
    scratch: &Path,
    total_photos: usize,
    placed: &[(&StitchPhoto, Similarity)],
    zmin: u8,
    zmax: u8,
    budget: usize,
    started: std::time::Instant,
) -> Result<RenderStats> {
    // 1. Clean every scan once; keep only flat-field cell statistics.
    let masks = defect_masks_dir(area_dir);
    let cleaned: Vec<(Entry, Vec<f32>, bool)> = placed
        .par_iter()
        .enumerate()
        .filter_map(|(k, (p, sim))| {
            let img = match image::open(area_dir.join(&p.image)) {
                Ok(i) => i.to_luma8(),
                Err(e) => {
                    tracing::warn!("{}: {e}", p.image);
                    return None;
                }
            };
            if (img.width(), img.height()) != (p.width, p.height) {
                tracing::warn!("{}: image is {}x{}, photos.json says {}x{}", p.image, img.width(), img.height(), p.width, p.height);
            }
            let defects = load_defects(&masks, &p.photo.bild_id);
            let damage = load_damage(area_dir, &p.photo.bild_id, &img);
            let (pix, star) = Pixels::clean(&img, defects.as_ref(), 1)?;
            let pix = pix.with_damage(damage.as_deref());
            let up = upscaled.and_then(|dir| load_upscaled(dir, &p.photo.bild_id, pix.w, pix.h));
            let is_up = up.is_some();
            let (pix, sim) = match up {
                Some((up, s)) => (upscale_cleaned(&img, &pix, &up, s), Similarity { a: sim.a / s as f64, b: sim.b / s as f64, ..*sim }),
                None => (pix, *sim),
            };
            let file = scratch.join(format!("{k}.bin"));
            if let Err(e) = save_cleaned(&file, &pix) {
                tracing::warn!("{e:#}");
                return None;
            }
            let (ll, _) = footprint(&sim, pix.w, pix.h);
            // Photos a relief solution keeps flat get no relief correction (NaN altitude).
            let altitude = if flat.contains(p.photo.bild_id.as_str()) { f64::NAN } else { relief::altitude(p) };
            let entry = Entry { id: p.photo.bild_id.as_str(), sim, w: pix.w, h: pix.h, ll, file, upscaled: is_up, altitude };
            Some((entry, FlatField::photo_cells(&pix), star))
        })
        .collect();
    if cleaned.is_empty() {
        bail!("no placed photos with readable images");
    }
    let stars = cleaned.iter().filter(|c| c.2).count();
    let (entries, cells): (Vec<Entry>, Vec<Vec<f32>>) = cleaned.into_iter().map(|(e, c, _)| (e, c)).unzip();
    tracing::info!(
        "cleaned {} of {total_photos} photos in {:.1?}; removed fiducial stars from {stars}; {} upscaled",
        entries.len(),
        started.elapsed(),
        entries.iter().filter(|e| e.upscaled).count()
    );
    log_memory("cleaning");

    // 2. Photometry, streaming over the cleaned scans.
    let flat = FlatField::estimate(&cells);
    drop(cells);
    let (gx, gy) = FLAT_GRID;
    let profile: Vec<String> = [0, gy / 4, gy / 2]
        .iter()
        .map(|&y| (0..gx).step_by(3).map(|x| format!("{:.2}", flat.at((x as f64 + 0.5) / gx as f64, (y as f64 + 0.5) / gy as f64))).collect::<Vec<_>>().join(" "))
        .collect();
    tracing::info!("flat field rows (top, quarter, middle): {}", profile.join(" | "));

    // Typical tonal range of a plate (3rd to 97th percentile), as the floor for local ranges.
    let mut ranges: Vec<f32> = entries
        .par_iter()
        .filter_map(|e| {
            let mut p = load_cleaned(&e.file).ok()?;
            flat.apply(&mut p);
            let mut v: Vec<f32> = p.px.iter().step_by(3).copied().collect();
            v.sort_by(f32::total_cmp);
            Some(v[v.len() * 97 / 100] - v[v.len() * 3 / 100])
        })
        .collect();
    ranges.sort_by(f32::total_cmp);
    let min_range = (MIN_LOCAL_RANGE * ranges[ranges.len() / 2]).max(10.0);
    tracing::info!("typical plate range {:.0}, local range floor {min_range:.0}", ranges[ranges.len() / 2]);

    // Overlap statistics on thumbnails of the normalised (flat-fielded, dehazed) scans.
    let thumbs: Vec<Source> = entries
        .par_iter()
        .map(|e| {
            let thumb = match load_cleaned(&e.file) {
                Ok(mut p) => {
                    p.normalise(&flat, min_range);
                    p.thumbnail(LOW)
                }
                Err(err) => {
                    tracing::warn!("{err:#}");
                    Pixels::with_parts(e.w / LOW, e.h / LOW, vec![0.0; (e.w / LOW) * (e.h / LOW)], None, None)
                }
            };
            let f = LOW as f64;
            Source::new(Similarity { a: e.sim.a * f, b: e.sim.b * f, ..e.sim }, Arc::new(thumb), 0.0).with_relief(dem.clone().filter(|_| e.altitude.is_finite()).map(|d| (d, e.altitude)))
        })
        .collect();
    let ov = overlaps(&thumbs);
    drop(thumbs);
    let mut linked = vec![false; entries.len()];
    for o in &ov {
        (linked[o.i], linked[o.j]) = (true, true);
    }
    tracing::info!(
        "{} overlapping pairs, {} samples kept; {} photos without overlap statistics",
        ov.len(),
        ov.iter().map(|o| o.samples.len()).sum::<usize>(),
        linked.iter().filter(|l| !**l).count()
    );
    log_memory("overlap statistics");
    let corr = solve_corrections(entries.len(), &ov);
    drop(ov);
    let (gm, gs) = mean_std(corr.iter().map(|c| c.gain));
    let (om, os) = mean_std(corr.iter().map(|c| c.offset));
    tracing::info!("gains {gm:.2} ± {gs:.2}, offsets {om:.1} ± {os:.1}");

    // Global stretch range from a histogram of corrected values.
    let hist = entries
        .par_iter()
        .zip(&corr)
        .fold(
            || vec![0u64; HIST_BINS],
            |mut hist, (e, c)| {
                if let Ok(mut p) = load_cleaned(&e.file) {
                    p.normalise(&flat, min_range);
                    for i in (0..p.w * p.h).step_by(7) {
                        let (x, y) = ((i % p.w) as f64 + 0.5, (i / p.w) as f64 + 0.5);
                        if p.edge(x, y) > 0.0 && !p.damaged(x, y) {
                            let (u, v) = p.norm(x, y);
                            let val = c.apply(p.px[i] as f64, u, v) as f32;
                            hist[(((val - HIST_LO) / HIST_BIN) as isize).clamp(0, HIST_BINS as isize - 1) as usize] += 1;
                        }
                    }
                }
                hist
            },
        )
        .reduce(|| vec![0u64; HIST_BINS], |a, b| a.iter().zip(&b).map(|(x, y)| x + y).collect());
    let count: u64 = hist.iter().sum();
    let quantile = |q: f64| {
        let target = (q * count as f64) as u64;
        let mut acc = 0;
        for (k, &n) in hist.iter().enumerate() {
            acc += n;
            if acc > target {
                return HIST_LO + (k as f32 + 0.5) * HIST_BIN;
            }
        }
        HIST_LO + HIST_BINS as f32 * HIST_BIN
    };
    let stretch = if count > 100 { [quantile(0.005), quantile(0.995)] } else { Photometry::default().stretch };
    tracing::info!("global stretch {:.0}..{:.0} -> 10..240", stretch[0], stretch[1]);
    let photometry = Photometry {
        flat: flat.cells.clone(),
        min_range,
        stretch,
        photos: entries.iter().zip(&corr).map(|(e, c)| (e.id.to_string(), *c)).collect(),
    };
    std::fs::write(out_dir.join(PHOTOMETRY_FILE), serde_json::to_vec_pretty(&photometry)?)?;
    tracing::info!("photometry done after {:.1?}", started.elapsed());
    log_memory("photometry");

    // 3. Tiles, chunk by chunk.
    let bounds = entries.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, e| {
        [b[0].min(e.ll[0]), b[1].min(e.ll[1]), b[2].max(e.ll[2]), b[3].max(e.ll[3])]
    });
    // Finished pixels (full, low band, mipmaps, distance map) plus working copies.
    let photo_bytes = |e: &Entry| e.w * e.h * 9;
    let per_chunk = |z: u8| {
        let mut chunks: HashMap<(u32, u32), (Vec<usize>, usize)> = HashMap::new();
        for (k, e) in entries.iter().enumerate() {
            for x in lon_tile(e.ll[0], z)..=lon_tile(e.ll[2], z) {
                for y in lat_tile(e.ll[3], z)..=lat_tile(e.ll[1], z) {
                    let c = chunks.entry((x, y)).or_default();
                    c.0.push(k);
                    c.1 += photo_bytes(e);
                }
            }
        }
        chunks
    };
    // Room for tiles in flight and everything else.
    let chunk_budget = (budget as f64 * 0.6) as usize;
    let mut zc = zmin;
    let mut chunks = per_chunk(zc);
    while zc < zmax && chunks.values().any(|c| c.1 > chunk_budget) {
        zc += 1;
        chunks = per_chunk(zc);
    }
    let biggest = chunks.values().map(|c| c.1).max().unwrap_or(0);
    tracing::info!("rendering in {} chunks (zoom {zc} tiles), largest {} MB of photos", chunks.len(), biggest / 1_000_000);
    if biggest > chunk_budget {
        tracing::warn!("a chunk exceeds the memory budget even at zoom {zc}");
    }

    let tiles_dir = out_dir.join("tiles");
    let tmp = out_dir.join("tiles.new");
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp)?;
    }
    std::fs::create_dir_all(&tmp)?;
    let written = AtomicUsize::new(0);
    let mut keys: Vec<(u32, u32)> = chunks.keys().copied().collect();
    keys.sort_unstable();
    for (n, key) in keys.iter().enumerate() {
        let members = &chunks[key].0;
        let sources: Vec<Source> = members
            .par_iter()
            .filter_map(|&k| {
                let e = &entries[k];
                let mut p = load_cleaned(&e.file).map_err(|err| tracing::warn!("{err:#}")).ok()?;
                p.normalise(&flat, min_range);
                p.finish(&corr[k], stretch, !e.upscaled);
                Some(Source::new(e.sim, Arc::new(p), 0.0).with_relief(dem.clone().filter(|_| e.altitude.is_finite()).map(|d| (d, e.altitude))))
            })
            .collect();
        let index_zoom = INDEX_ZOOM.min(zmax).max(zc);
        let mut index: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (k, s) in sources.iter().enumerate() {
            for x in lon_tile(s.ll[0], index_zoom)..=lon_tile(s.ll[2], index_zoom) {
                for y in lat_tile(s.ll[3], index_zoom)..=lat_tile(s.ll[1], index_zoom) {
                    index.entry((x, y)).or_default().push(k);
                }
            }
        }
        let r = Renderer { sources: &sources, index, index_zoom, zmin, zmax, out: &tmp, written: AtomicUsize::new(0) };
        r.build(zc, key.0, key.1)?;
        written.fetch_add(r.written.load(Ordering::Relaxed), Ordering::Relaxed);
        if n % 20 == 0 || n + 1 == keys.len() {
            let (peak, now) = memory_mb();
            tracing::info!("chunk {}/{}: {} photos; memory {now} MB (peak {peak} MB)", n + 1, keys.len(), sources.len());
        }
    }

    // Zooms above the chunk zoom, from the tiles on disk.
    for z in (zmin..zc).rev() {
        let parents: std::collections::BTreeSet<(u32, u32)> = std::fs::read_dir(tmp.join((z + 1).to_string()))
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|d| d.file_name().to_str()?.parse::<u32>().ok().map(|x| (x, d.path())))
            .flat_map(|(x, dir)| {
                std::fs::read_dir(dir).into_iter().flatten().flatten().filter_map(move |f| {
                    let y = f.file_name().to_str()?.strip_suffix(".png")?.parse::<u32>().ok()?;
                    Some((x / 2, y / 2))
                })
            })
            .collect();
        parents.par_iter().try_for_each(|&(x, y)| -> Result<()> {
            let kids: Vec<Option<Tile>> = (0..4u32).map(|k| read_tile(&tmp, z + 1, 2 * x + (k & 1), 2 * y + (k >> 1))).collect();
            if let Some(png) = encode(&merge(&kids)) {
                let dir = tmp.join(format!("{z}/{x}"));
                std::fs::create_dir_all(&dir)?;
                std::fs::write(dir.join(format!("{y}.png")), png)?;
                written.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        })?;
    }
    let tiles = written.load(Ordering::Relaxed);

    let meta = Meta { bounds, minzoom: zmin, maxzoom: zmax, photos: entries.len() };
    std::fs::write(tmp.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
    if tiles_dir.exists() {
        std::fs::remove_dir_all(&tiles_dir).with_context(|| format!("removing {}", tiles_dir.display()))?;
    }
    std::fs::rename(&tmp, &tiles_dir)?;
    let (peak, _) = memory_mb();
    tracing::info!("{tiles} tiles for {} photos in {:.1?}; peak memory {peak} MB", entries.len(), started.elapsed());
    Ok(RenderStats { tiles, photos: entries.len() })
}

/// A written tile back as float grey + alpha.
fn read_tile(root: &Path, z: u8, x: u32, y: u32) -> Option<Tile> {
    let img = image::open(root.join(format!("{z}/{x}/{y}.png"))).ok()?.to_luma_alpha8();
    Some(img.pixels().map(|p| [p.0[0] as f32, p.0[1] as f32 / 255.0]).collect())
}

/// Damage found by `crosscheck` (`true` = damaged), at the scan's size; `None` if there is
/// none. It is kept apart from the `qa` mask: the renderer prefers other photos there but
/// still uses the damaged one where nothing else covers the spot, so damage never costs
/// coverage.
fn load_damage(area_dir: &Path, bild_id: &str, img: &image::GrayImage) -> Option<Vec<bool>> {
    let m = load_defects(&area_dir.join(crate::crosscheck::CROSSCHECK_DIR), bild_id)?;
    if m.dimensions() != img.dimensions() {
        tracing::warn!("{bild_id}: cross-check mask doesn't fit the scan, ignored");
        return None;
    }
    Some(m.iter().map(|&v| v < 128).collect())
}

/// An upscaled scan for `bild_id` and its integer factor, if there is one whose size is
/// exactly a multiple of the trimmed scan's `w` x `h`.
fn load_upscaled(dir: &Path, bild_id: &str, w: usize, h: usize) -> Option<(image::GrayImage, usize)> {
    let path = dir.join(format!("{bild_id}.png"));
    if !path.exists() {
        return None;
    }
    let img = image::open(&path).map_err(|e| tracing::warn!("{}: {e}", path.display())).ok()?.to_luma8();
    let s = img.width() as usize / w;
    if s < 2 || (img.width() as usize, img.height() as usize) != (w * s, h * s) {
        tracing::warn!("{}: {}x{} is not a multiple of the scan's {w}x{h}, ignored", path.display(), img.width(), img.height());
        return None;
    }
    Some((img, s))
}

/// The cleaned scan at the upscaled scan's resolution: upscaled pixels, except where cleaning
/// changed the scan (the inpainted fiducial star, plus a small margin), which is taken from
/// the cleaned scan, bicubically enlarged. Masks and the fiducial patch are scaled along.
fn upscale_cleaned(raw: &image::GrayImage, clean: &Pixels, up: &image::GrayImage, s: usize) -> Pixels {
    const CHANGED_MARGIN: usize = 2;
    let (w, h) = (clean.w, clean.h);
    let changed: Vec<bool> = raw.iter().zip(&clean.px).map(|(&r, &c)| (r as f32 - c).abs() > 0.5).collect();
    let mut near = changed.clone();
    for _ in 0..CHANGED_MARGIN {
        near = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                near[i] || (x > 0 && near[i - 1]) || (x + 1 < w && near[i + 1]) || (y > 0 && near[i - w]) || (y + 1 < h && near[i + w])
            })
            .collect();
    }
    let (uw, uh) = (w * s, h * s);
    let f = s as f64;
    let px = (0..uw * uh)
        .map(|j| {
            let (ux, uy) = (j % uw, j / uw);
            if near[(uy / s) * w + ux / s] {
                bicubic(&clean.px, w, h, (ux as f64 + 0.5) / f - 0.5, (uy as f64 + 0.5) / f - 0.5)
            } else {
                up.as_raw()[j] as f32
            }
        })
        .collect();
    let frame = clean.frame.as_ref().map(|d| {
        let m: Vec<bool> = (0..uw * uh).map(|j| d[(j / uw / s) * w + (j % uw) / s] == 0).collect();
        frame::distance(&m, uw, uh)
    });
    let patch = clean.patch.map(|(cx, cy, r)| (cx * f, cy * f, r * f));
    let damage = clean.damage.as_ref().map(|d| (0..uw * uh).map(|j| d[(j / uw / s) * w + (j % uw) / s] == 0).collect::<Vec<bool>>());
    Pixels::with_parts(uw, uh, px, frame, patch).with_damage(damage.as_deref())
}
