//! Every archaeological remain (RAÄ Fornsök, public domain) in the published kommuner, as
//! one compact `fornsok.json` the viewer shows as small dots when switched on.
//!
//! The kommun GeoPackages are downloaded once (in parallel) into the cache. Polygons and
//! lines become their centroids; descriptions are trimmed and RAÄ's boilerplate dropped.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    path::{Path, PathBuf},
    time::Duration,
};

/// Kommuner included, as in RAÄ's file names.
pub const KOMMUNER: [&str; 3] = ["tjörn", "öckerö", "orust"];
const DOWNLOAD: &str = "https://pub.raa.se/nedladdning/datauttag/lamningar_v1/kommun/";
/// An object's page in Fornsök is this plus its uuid.
pub const PAGE: &str = "https://app.raa.se/open/fornsok/lamning/";
/// Descriptions are cut at a sentence end before this many characters.
const MAX_TEXT: usize = 260;
/// Phrases RAÄ repeats on many objects that tell a reader nothing.
const BOILERPLATE: [&str; 6] = [
    "Beskrivningen är inte kvalitetssäkrad. Information kan saknas, vara felaktig eller inaktuell.",
    "Beskrivningen är inte kvalitetssäkrad.",
    "Information kan saknas, vara felaktig eller inaktuell.",
    "Se även Inventeringsbok.",
    "För äldre beskrivning se skannad bok.",
    "Byråmässigt inlagd.",
];

/// Groups the viewer draws in their own colour: (key, lämningstyp keywords).
const GROUPS: [(&str, &[&str]); 5] = [
    ("vrak", &["Fartygs-", "Luftfarkost"]),
    ("ristning", &["ristning", "Skålgrop", "Runsten"]),
    ("grav", &["Stensättning", "Röse", "Hög", "Grav", "grav", "Stenkammar", "Domarring", "Resta sten", "Rest sten", "Offerkast", "Begravningsplats", "Stenkrets"]),
    ("bebyggelse", &["Boplats", "Bytomt", "bebyggelse", "Husgrund", "Tomtning", "Fiskeläge", "Fornborg", "Kyrka", "Kvarn", "Hamn", "Livsmedelsindustri", "Bro", "Färdväg"]),
    ("sjomarke", &["Sjömärke", "Båk", "Kummel"]),
];

fn group(typ: &str) -> &'static str {
    GROUPS.iter().find(|(_, words)| words.iter().any(|w| typ.contains(w))).map_or("ovrigt", |g| g.0)
}

/// RAÄ's text without boilerplate, whitespace tidied, cut at a sentence end.
fn trim_text(s: &str) -> String {
    let mut t = s.to_string();
    for b in BOILERPLATE {
        t = t.replace(b, " ");
    }
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.chars().count() <= MAX_TEXT {
        return t;
    }
    let cut: String = t.chars().take(MAX_TEXT).collect();
    match cut.rfind(". ") {
        Some(i) if i > MAX_TEXT / 3 => cut[..=i].to_string(),
        _ => format!("{}…", cut[..cut.rfind(' ').unwrap_or(cut.len())].trim_end_matches([',', ';', ':'])),
    }
}

/// Reads little/big-endian numbers from WKB.
struct Wkb<'a> {
    b: &'a [u8],
    at: usize,
}

impl Wkb<'_> {
    fn u32(&mut self, le: bool) -> Result<u32> {
        let s: [u8; 4] = self.b.get(self.at..self.at + 4).context("short WKB")?.try_into()?;
        self.at += 4;
        Ok(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    }

    fn f64(&mut self, le: bool) -> Result<f64> {
        let s: [u8; 8] = self.b.get(self.at..self.at + 8).context("short WKB")?.try_into()?;
        self.at += 8;
        Ok(if le { f64::from_le_bytes(s) } else { f64::from_be_bytes(s) })
    }

    /// Polygons as rings, lines and points as one-ring lists (2D; Z and M dropped).
    fn geometry(&mut self, out: &mut Vec<(u32, Vec<Vec<(f64, f64)>>)>) -> Result<()> {
        let le = *self.b.get(self.at).context("short WKB")? == 1;
        self.at += 1;
        let t = self.u32(le)?;
        let (kind, dims) = (t % 1000, match t / 1000 { 1 | 2 => 3, 3 => 4, _ => 2 });
        let points = |w: &mut Self, n: u32| -> Result<Vec<(f64, f64)>> {
            (0..n)
                .map(|_| {
                    let (x, y) = (w.f64(le)?, w.f64(le)?);
                    for _ in 2..dims {
                        w.f64(le)?;
                    }
                    Ok((x, y))
                })
                .collect()
        };
        match kind {
            1 => {
                let p = points(self, 1)?;
                out.push((1, vec![p]));
            }
            2 => {
                let n = self.u32(le)?;
                let p = points(self, n)?;
                out.push((2, vec![p]));
            }
            3 => {
                let rings = self.u32(le)?;
                let mut rs = Vec::new();
                for _ in 0..rings {
                    let n = self.u32(le)?;
                    rs.push(points(self, n)?);
                }
                out.push((3, rs));
            }
            4..=7 => {
                for _ in 0..self.u32(le)? {
                    self.geometry(out)?;
                }
            }
            k => bail!("WKB type {k}"),
        }
        Ok(())
    }
}

/// Centroid (SWEREF 99 TM) of a GeoPackage geometry blob: area-weighted for polygons,
/// length-weighted for lines, the mean for points.
fn centroid(blob: &[u8]) -> Result<(f64, f64)> {
    if blob.get(..2) != Some(b"GP") {
        bail!("not a GeoPackage geometry");
    }
    let envelope = match (blob[3] >> 1) & 7 {
        0 => 0,
        1 => 32,
        2 | 3 => 48,
        4 => 64,
        e => bail!("envelope {e}"),
    };
    let mut parts = Vec::new();
    Wkb { b: blob, at: 8 + envelope }.geometry(&mut parts)?;
    let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
    // Highest-dimension parts decide (a polygon's centroid ignores stray points).
    let top = parts.iter().map(|p| p.0).max().context("empty geometry")?;
    for (kind, rings) in parts.iter().filter(|p| p.0 == top) {
        match kind {
            3 => {
                let r = &rings[0];
                let (mut a, mut cx, mut cy) = (0.0, 0.0, 0.0);
                for w in r.windows(2) {
                    let ((x0, y0), (x1, y1)) = (w[0], w[1]);
                    let c = x0 * y1 - x1 * y0;
                    a += c;
                    cx += (x0 + x1) * c;
                    cy += (y0 + y1) * c;
                }
                if a.abs() > 1e-6 {
                    sx += cx / 3.0;
                    sy += cy / 3.0;
                    sw += a;
                } else if let Some(&(x, y)) = r.first() {
                    (sx, sy, sw) = (sx + x, sy + y, sw + 1.0);
                }
            }
            2 => {
                for w in rings[0].windows(2) {
                    let len = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1).max(1e-9);
                    sx += (w[0].0 + w[1].0) / 2.0 * len;
                    sy += (w[0].1 + w[1].1) / 2.0 * len;
                    sw += len;
                }
            }
            _ => {
                for &(x, y) in &rings[0] {
                    (sx, sy, sw) = (sx + x, sy + y, sw + 1.0);
                }
            }
        }
    }
    if sw == 0.0 {
        bail!("degenerate geometry");
    }
    Ok((sx / sw, sy / sw))
}

/// The kommuner's GeoPackages, downloaded once into `dir` (all at the same time).
async fn geopackages(dir: &Path) -> Result<Vec<(&'static str, PathBuf)>> {
    std::fs::create_dir_all(dir)?;
    let client = reqwest::Client::builder().user_agent("historic-maps (static site build)").timeout(Duration::from_secs(300)).build()?;
    let jobs = KOMMUNER.map(|k| {
        let (client, path) = (client.clone(), dir.join(format!("lämningar_kommun_{k}.gpkg")));
        async move {
            if !path.exists() {
                let url = format!("{DOWNLOAD}lämningar_kommun_{k}.gpkg");
                let mut wait = Duration::from_secs(2);
                let bytes = loop {
                    match client.get(&url).send().await.and_then(|r| r.error_for_status()) {
                        Ok(r) => break r.bytes().await?,
                        Err(e) if wait < Duration::from_secs(60) => {
                            tracing::warn!("{url}: {e}; retrying");
                            tokio::time::sleep(wait).await;
                            wait *= 2;
                        }
                        Err(e) => return Err(e).context(url),
                    }
                };
                let tmp = path.with_extension("part");
                std::fs::write(&tmp, &bytes)?;
                std::fs::rename(&tmp, &path)?;
                tracing::info!("downloaded {url} ({} MB)", bytes.len() / 1_000_000);
            }
            anyhow::Ok((k, path))
        }
    });
    futures::future::try_join_all(jobs).await
}

struct Remain {
    uuid: String,
    nr: String,
    typ: String,
    status: String,
    text: String,
    lonlat: (f64, f64),
}

fn read(path: &Path) -> Result<Vec<Remain>> {
    let db = rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    // One geometry per remain (some have several parts: the first is enough for a dot).
    let mut at: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    for table in ["point", "polygon", "linestring"] {
        let mut q = db.prepare(&format!("select lamning_uuid, geometri from \"{table}\""))?;
        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?)))?;
        for row in rows {
            let (uuid, blob) = row?;
            if !at.contains_key(&uuid) {
                match centroid(&blob) {
                    Ok(c) => {
                        at.insert(uuid, c);
                    }
                    Err(e) => tracing::warn!("{}: {uuid}: {e:#}", path.display()),
                }
            }
        }
    }
    let mut q = db.prepare("select uuid, coalesce(raa_nummer, lamningsnummer, ''), coalesce(lamningstyp, ''), coalesce(antikvariskbedomning, ''), coalesce(beskrivning, ''), coalesce(tradition, '') from lamning")?;
    let rows = q.query_map([], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (uuid, nr, typ, status, desc, tradition) = row?;
        let Some(&(e, n)) = at.get(&uuid) else { continue };
        let mut text = trim_text(&desc);
        let tradition = trim_text(&tradition);
        if !tradition.is_empty() && text.chars().count() < MAX_TEXT / 2 {
            text = if text.is_empty() { format!("Tradition: {tradition}") } else { format!("{text} Tradition: {tradition}") };
        }
        out.push(Remain { uuid, nr, typ, status, text, lonlat: common::sweref::to_lonlat(e, n) });
    }
    Ok(out)
}

/// Writes `<out>/fornsok.json`, leaving out the remains in `skip` (uuids that already have
/// a curated pin). Returns how many remains it has.
pub async fn publish(cache: &Path, out: &Path, skip: &HashSet<String>) -> Result<usize> {
    let gpkgs = geopackages(cache).await?;
    let (mut types, mut statuses): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    let index = |list: &mut Vec<String>, v: &str| match list.iter().position(|t| t == v) {
        Some(i) => i,
        None => {
            list.push(v.to_string());
            list.len() - 1
        }
    };
    let mut items = Vec::new();
    let mut counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    let mut seen = HashSet::new();
    for (kommun, path) in gpkgs {
        let remains = tokio::task::block_in_place(|| read(&path)).with_context(|| format!("reading {}", path.display()))?;
        for r in remains {
            // A remain on a kommun border is in both files.
            if skip.contains(&r.uuid) || !seen.insert(r.uuid.clone()) {
                continue;
            }
            *counts.entry((kommun, group(&r.typ))).or_default() += 1;
            let (t, s) = (index(&mut types, &r.typ), index(&mut statuses, &r.status));
            let round = |v: f64| (v * 1e5).round() / 1e5;
            items.push(json!([round(r.lonlat.0), round(r.lonlat.1), t, s, r.uuid, r.nr, r.text]));
        }
    }
    let groups: Vec<&str> = types.iter().map(|t| group(t)).collect();
    let doc: Value = json!({
        "credit": "Riksantikvarieämbetet, Fornsök",
        "page": PAGE,
        "types": types,
        "type_groups": groups,
        "statuses": statuses,
        "fields": ["lon", "lat", "type", "status", "uuid", "raa_nummer", "text"],
        "items": items,
    });
    let bytes = serde_json::to_vec(&doc)?;
    std::fs::write(out.join("fornsok.json"), &bytes)?;
    for kommun in KOMMUNER {
        let per: Vec<String> = counts.iter().filter(|((k, _), _)| *k == kommun).map(|((_, g), n)| format!("{g} {n}")).collect();
        tracing::info!("fornsok {kommun}: {} remains ({})", counts.iter().filter(|((k, _), _)| *k == kommun).map(|(_, n)| n).sum::<usize>(), per.join(", "));
    }
    tracing::info!("fornsok.json: {} remains, {} kB ({} skipped: they have a curated pin)", doc["items"].as_array().map_or(0, Vec::len), bytes.len() / 1024, skip.len());
    Ok(doc["items"].as_array().map_or(0, Vec::len))
}
