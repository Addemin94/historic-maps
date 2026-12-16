//! `stitch places`: the viewer's place search index, limited to what a stitched map covers.
//!
//! Writes into the site root:
//! - `places/names.json`: place names (towns, villages, farms, islands, skerries, bays, capes,
//!   ...) from OpenStreetMap, plus the site's own pins and village maps;
//! - `places/addresses.json`: street addresses from OpenStreetMap, grouped by street.
//!
//! Only what lies on the area's map is kept: the coverage is read from its z13 tiles
//! (non-transparent pixels, a cell or so of margin), not just its bounding box. Each entry is
//! named after its kommun (from OpenStreetMap's borders) or, for addresses, its post town.
//!
//! The OpenStreetMap data comes from Geofabrik's extract of Sweden (downloaded once into
//! `--osm`, ~1 GB), read in a few streaming passes. Lantmäteriet's open place names and
//! addresses (STAC "ortnamn" / "belagenhetsadresser", CC BY 4.0) would be the better source,
//! but their download needs access granted on Geotorget first.

use anyhow::{Context, Result, bail};
use osmpbf::{BlobDecode, BlobReader, Element, PrimitiveBlock, RelMemberType};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
    time::Instant,
};

const GEOFABRIK: &str = "https://download.geofabrik.de/europe/sweden/sweden-latest.osm.pbf";
const USER_AGENT: &str = "historic-maps-place-index/0.1";
/// The kommuner whose borders name the places: Västra Götaland (SCB codes 14xx) and Halland.
const KOMMUN_CODES: [&str; 2] = ["14", "13"];
/// Coverage is read at this zoom, in cells of `CELL_PX` pixels (~160 m).
const MASK_Z: u32 = 13;
const CELL_PX: u32 = 16;
const CELLS: u32 = 256 / CELL_PX;
/// Addresses of one street further apart than this are different streets (same name).
const STREET_SPLIT_DEG: f64 = 0.03;
const ATTRIBUTION: &str = "© OpenStreetMap-bidragsgivare";
const LICENCE: &str = "ODbL 1.0 (https://opendatacommons.org/licenses/odbl/1-0/)";

#[derive(clap::Args)]
pub struct PlacesArgs {
    /// Stitched area whose coverage (its z13 tiles) bounds the index.
    #[arg(long, default_value = "vg-1935")]
    area: String,
    /// Site root to write into.
    #[arg(long, default_value_os_t = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../site"))]
    out: PathBuf,
    /// OpenStreetMap extract of Sweden; downloaded from Geofabrik if missing.
    #[arg(long, default_value_os_t = default_osm())]
    osm: PathBuf,
    /// Download a fresh extract even if there is one.
    #[arg(long)]
    refresh: bool,
    /// The site's pins (their titles are searchable too).
    #[arg(long, default_value_os_t = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/pois/pois.json"))]
    pois: PathBuf,
    /// Village maps work directory (its `photo-index.json` names and places the maps).
    #[arg(long)]
    bykartor: Option<PathBuf>,
}

fn default_osm() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join(".cache/hm-places/sweden-latest.osm.pbf")
}

impl PlacesArgs {
    /// Defaults, writing into `out` (for `stitch publish`).
    pub fn into_site(out: &Path, area: &str, bykartor: Option<PathBuf>) -> Self {
        Self {
            area: area.to_string(),
            out: out.to_path_buf(),
            osm: default_osm(),
            refresh: false,
            pois: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/pois/pois.json"),
            bykartor,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Coverage

/// Which ~160 m cells of the map have photos (from the z13 tiles' alpha), one cell of margin.
struct Mask {
    /// First cell (global, at `MASK_Z`) and size, in cells.
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    bits: Vec<bool>,
}

fn global_px(lon: f64, lat: f64) -> (f64, f64) {
    let size = 256.0 * f64::from(1u32 << MASK_Z);
    let y = (1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0;
    ((lon + 180.0) / 360.0 * size, y * size)
}

impl Mask {
    fn load(tiles: &Path) -> Result<Self> {
        let mut keys = Vec::new();
        for x in std::fs::read_dir(tiles).with_context(|| format!("reading {}", tiles.display()))?.flatten() {
            let Some(xv) = x.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
            for y in std::fs::read_dir(x.path())?.flatten() {
                let name = y.file_name();
                let Some(yv) = name.to_str().and_then(|s| s.strip_suffix(".png")).and_then(|s| s.parse::<u32>().ok()) else { continue };
                keys.push((xv, yv, y.path()));
            }
        }
        if keys.is_empty() {
            bail!("no z{MASK_Z} tiles in {}", tiles.display());
        }
        let (tx0, ty0) = (keys.iter().map(|k| k.0).min().unwrap(), keys.iter().map(|k| k.1).min().unwrap());
        let (tx1, ty1) = (keys.iter().map(|k| k.0).max().unwrap(), keys.iter().map(|k| k.1).max().unwrap());
        // One tile of margin all round, for the dilation.
        let (x0, y0) = ((tx0 - 1) * CELLS, (ty0 - 1) * CELLS);
        let (w, h) = ((tx1 - tx0 + 3) * CELLS, (ty1 - ty0 + 3) * CELLS);
        let cells: Vec<(u32, u32, Vec<bool>)> = keys
            .par_iter()
            .map(|(x, y, path)| -> Result<_> {
                let img = image::open(path).with_context(|| format!("decoding {}", path.display()))?.to_rgba8();
                let mut c = vec![false; (CELLS * CELLS) as usize];
                for (px, py, p) in img.enumerate_pixels() {
                    if p[3] > 8 {
                        c[((py / CELL_PX) * CELLS + px / CELL_PX) as usize] = true;
                    }
                }
                Ok((*x, *y, c))
            })
            .collect::<Result<_>>()?;
        let mut bits = vec![false; (w * h) as usize];
        for (tx, ty, c) in cells {
            for (i, on) in c.into_iter().enumerate() {
                if on {
                    let (cx, cy) = (tx * CELLS + i as u32 % CELLS - x0, ty * CELLS + i as u32 / CELLS - y0);
                    bits[(cy * w + cx) as usize] = true;
                }
            }
        }
        // Dilate by one cell so places right at the edge count.
        let mut grown = bits.clone();
        for cy in 1..h - 1 {
            for cx in 1..w - 1 {
                if bits[(cy * w + cx) as usize] {
                    for (dx, dy) in [(0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (2, 2), (0, 2), (2, 0)] {
                        grown[((cy + dy - 1) * w + cx + dx - 1) as usize] = true;
                    }
                }
            }
        }
        Ok(Self { x0, y0, w, h, bits: grown })
    }

    fn contains(&self, lon: f64, lat: f64) -> bool {
        let (px, py) = global_px(lon, lat);
        let (cx, cy) = ((px / f64::from(CELL_PX)).floor() - f64::from(self.x0), (py / f64::from(CELL_PX)).floor() - f64::from(self.y0));
        cx >= 0.0 && cy >= 0.0 && cx < f64::from(self.w) && cy < f64::from(self.h) && self.bits[(cy as u32 * self.w + cx as u32) as usize]
    }

    /// Whether any part of a west, south, east, north box is covered (a 7x7 sample).
    fn touches(&self, b: [f64; 4]) -> bool {
        (0..7).any(|i| (0..7).any(|j| self.contains(b[0] + (b[2] - b[0]) * f64::from(i) / 6.0, b[1] + (b[3] - b[1]) * f64::from(j) / 6.0)))
    }

    /// Lon/lat bounds of the covered cells (west, south, east, north), with a little margin.
    fn bounds(&self) -> [f64; 4] {
        let size = 256.0 * f64::from(1u32 << MASK_Z);
        let lon = |px: f64| px / size * 360.0 - 180.0;
        let lat = |py: f64| (std::f64::consts::PI * (1.0 - 2.0 * py / size)).sinh().atan().to_degrees();
        let c = f64::from(CELL_PX);
        let (x0, y0) = (f64::from(self.x0) * c, f64::from(self.y0) * c);
        [lon(x0), lat(y0 + f64::from(self.h) * c), lon(x0 + f64::from(self.w) * c), lat(y0)]
    }
}

// ---------------------------------------------------------------------------------------------
// What is searchable

/// Kind label (shown in the viewer, Swedish), importance and the zoom to show it at.
#[derive(Clone, Copy)]
struct Kind {
    label: &'static str,
    rank: u8,
    zoom: u8,
}

const fn kind(label: &'static str, rank: u8, zoom: u8) -> Kind {
    Kind { label, rank, zoom }
}

/// The kind of a named OpenStreetMap feature, if it is one we index.
fn place_kind(tag: &dyn Fn(&str) -> Option<String>) -> Option<Kind> {
    if let Some(p) = tag("place") {
        return Some(match p.as_str() {
            "city" => kind("ort", 9, 12),
            "town" => kind("ort", 8, 13),
            "village" => kind("ort", 6, 14),
            "suburb" => kind("stadsdel", 5, 14),
            "quarter" | "neighbourhood" => kind("område", 4, 15),
            "hamlet" => kind("by", 4, 15),
            "isolated_dwelling" | "farm" => kind("gård", 2, 16),
            "locality" => kind("plats", 2, 15),
            "island" => kind("ö", 3, 15),
            "islet" => kind("skär", 1, 16),
            _ => return None,
        });
    }
    if let Some(n) = tag("natural") {
        let k = match n.as_str() {
            "bay" => kind("vik", 3, 15),
            "cape" => kind("udde", 2, 16),
            "peninsula" => kind("halvö", 3, 15),
            "isthmus" => kind("näs", 2, 15),
            "strait" => kind("sund", 3, 15),
            "reef" | "shoal" => kind("grund", 1, 16),
            "peak" | "hill" => kind("berg", 2, 15),
            "bare_rock" => kind("klippa", 1, 16),
            "beach" => kind("strand", 2, 16),
            "valley" => kind("dal", 2, 15),
            "water" => match tag("water").as_deref() {
                Some("river") => kind("älv", 3, 14),
                Some("canal") => kind("kanal", 2, 15),
                Some("lake" | "reservoir" | "pond") | None => kind("sjö", 2, 15),
                _ => return None,
            },
            _ => return None,
        };
        return Some(k);
    }
    if tag("man_made").as_deref() == Some("lighthouse") {
        return Some(kind("fyr", 3, 16));
    }
    if tag("leisure").as_deref() == Some("marina") || tag("harbour").is_some_and(|h| h != "no") {
        return Some(kind("hamn", 3, 16));
    }
    None
}

/// A named place found in OpenStreetMap: its kind and west, south, east, north box.
struct Feature {
    name: String,
    kind: Kind,
    bbox: [f64; 4],
}

struct Address {
    street: String,
    number: String,
    city: Option<String>,
    lon: f64,
    lat: f64,
}

/// A feature or an address from an element's tags (`None` for anything else).
enum Found {
    Place(String, Kind),
    Address { street: String, number: String, city: Option<String> },
}

fn classify<'a>(tags: impl Iterator<Item = (&'a str, &'a str)>) -> Option<Found> {
    let tags: Vec<(&str, &str)> = tags.collect();
    if tags.is_empty() {
        return None;
    }
    let tag = |k: &str| tags.iter().find(|t| t.0 == k).map(|t| t.1.trim().to_string()).filter(|v| !v.is_empty());
    if let (Some(number), Some(street)) = (tag("addr:housenumber"), tag("addr:street").or_else(|| tag("addr:place"))) {
        return Some(Found::Address { street, number, city: tag("addr:city") });
    }
    let name = tag("name")?;
    place_kind(&tag).map(|k| Found::Place(name, k))
}

// ---------------------------------------------------------------------------------------------
// Reading the extract

/// Runs `f` on every data block of the extract in parallel and merges the results.
fn scan<T: Send + Default>(path: &Path, f: impl Fn(&PrimitiveBlock, &mut T) + Sync, merge: impl Fn(T, T) -> T + Sync + Send) -> Result<T> {
    BlobReader::from_path(path)
        .with_context(|| format!("opening {}", path.display()))?
        .par_bridge()
        .map(|blob| -> Result<T> {
            let mut acc = T::default();
            if let BlobDecode::OsmData(block) = blob?.decode()? {
                f(&block, &mut acc);
            }
            Ok(acc)
        })
        .try_reduce(T::default, |a, b| Ok(merge(a, b)))
}

fn append<T>(mut a: Vec<T>, mut b: Vec<T>) -> Vec<T> {
    if a.len() < b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    a.append(&mut b);
    a
}

/// A relation we need: a kommun's border or a named feature (e.g. a big island).
#[derive(Default)]
struct Rel {
    found: Option<Found>,
    kommun: Option<String>,
    ways: Vec<i64>,
    nodes: Vec<i64>,
}

/// Node positions, sorted by id: (id, lon, lat) in 1e-7 degrees.
struct Nodes(Vec<(i64, i32, i32)>);

impl Nodes {
    fn get(&self, id: i64) -> Option<(f64, f64)> {
        let i = self.0.binary_search_by_key(&id, |n| n.0).ok()?;
        Some((f64::from(self.0[i].1) * 1e-7, f64::from(self.0[i].2) * 1e-7))
    }
}

fn grow(b: &mut Option<[f64; 4]>, lon: f64, lat: f64) {
    let v = b.get_or_insert([lon, lat, lon, lat]);
    *v = [v[0].min(lon), v[1].min(lat), v[2].max(lon), v[3].max(lat)];
}

fn inside(b: [f64; 4], lon: f64, lat: f64) -> bool {
    (b[0]..=b[2]).contains(&lon) && (b[1]..=b[3]).contains(&lat)
}

struct Osm {
    features: Vec<Feature>,
    addresses: Vec<Address>,
    kommuner: Kommuner,
}

/// Reads the features, addresses and kommun borders within `area` (west, south, east, north).
fn read_osm(path: &Path, area: [f64; 4]) -> Result<Osm> {
    let t = Instant::now();
    // 1. Relations: kommun borders and named features (members only, for now).
    let rels: Vec<Rel> = scan(
        path,
        |block, acc: &mut Vec<Rel>| {
            for g in block.groups() {
                for r in g.relations() {
                    let tags: Vec<(&str, &str)> = r.tags().collect();
                    let tag = |k: &str| tags.iter().find(|t| t.0 == k).map(|t| t.1);
                    let kommun = (tag("boundary") == Some("administrative")
                        && tag("admin_level") == Some("7")
                        && tag("ref:scb").is_some_and(|c| KOMMUN_CODES.iter().any(|p| c.starts_with(p))))
                    .then(|| tag("name").map(kommun_name))
                    .flatten();
                    let found = classify(tags.iter().copied()).filter(|f| matches!(f, Found::Place(..)));
                    if kommun.is_none() && found.is_none() {
                        continue;
                    }
                    let mut rel = Rel { found, kommun, ..Default::default() };
                    for m in r.members() {
                        match m.member_type {
                            RelMemberType::Way => rel.ways.push(m.member_id),
                            RelMemberType::Node => rel.nodes.push(m.member_id),
                            RelMemberType::Relation => {}
                        }
                    }
                    acc.push(rel);
                }
            }
        },
        append,
    )?;
    tracing::info!("{} relations ({} kommuner) in {:.0?}", rels.len(), rels.iter().filter(|r| r.kommun.is_some()).count(), t.elapsed());

    // 2. The member ways' nodes.
    let member_ways: HashSet<i64> = rels.iter().flat_map(|r| r.ways.iter().copied()).collect();
    let way_nodes: HashMap<i64, Vec<i64>> = scan(
        path,
        |block, acc: &mut HashMap<i64, Vec<i64>>| {
            for g in block.groups() {
                for w in g.ways() {
                    if member_ways.contains(&w.id()) {
                        acc.insert(w.id(), w.refs().collect());
                    }
                }
            }
        },
        |mut a, b| {
            a.extend(b);
            a
        },
    )?;
    tracing::info!("{} member ways in {:.0?}", way_nodes.len(), t.elapsed());

    // 3. Nodes: those in the area, and those the members need; tagged ones are features.
    let needed: HashSet<i64> = way_nodes.values().flatten().copied().chain(rels.iter().flat_map(|r| r.nodes.iter().copied())).collect();
    let margin = [area[0] - 0.05, area[1] - 0.05, area[2] + 0.05, area[3] + 0.05];
    #[derive(Default)]
    struct NodePass {
        nodes: Vec<(i64, i32, i32)>,
        features: Vec<Feature>,
        addresses: Vec<Address>,
    }
    let mut pass: NodePass = scan(
        path,
        |block, acc: &mut NodePass| {
            let mut visit = |id: i64, lon: f64, lat: f64, found: Option<Found>| {
                let near = inside(margin, lon, lat);
                if near || needed.contains(&id) {
                    acc.nodes.push((id, (lon * 1e7).round() as i32, (lat * 1e7).round() as i32));
                }
                if !inside(area, lon, lat) {
                    return;
                }
                match found {
                    Some(Found::Place(name, kind)) => acc.features.push(Feature { name, kind, bbox: [lon, lat, lon, lat] }),
                    Some(Found::Address { street, number, city }) => acc.addresses.push(Address { street, number, city, lon, lat }),
                    None => {}
                }
            };
            for e in block.elements() {
                match e {
                    Element::DenseNode(n) => {
                        let (lon, lat) = (n.lon(), n.lat());
                        let found = if inside(area, lon, lat) { classify(n.tags()) } else { None };
                        visit(n.id(), lon, lat, found);
                    }
                    Element::Node(n) => {
                        let (lon, lat) = (n.lon(), n.lat());
                        let found = if inside(area, lon, lat) { classify(n.tags()) } else { None };
                        visit(n.id(), lon, lat, found);
                    }
                    _ => {}
                }
            }
        },
        |a, b| NodePass { nodes: append(a.nodes, b.nodes), features: append(a.features, b.features), addresses: append(a.addresses, b.addresses) },
    )?;
    pass.nodes.par_sort_unstable_by_key(|n| n.0);
    pass.nodes.dedup_by_key(|n| n.0);
    let nodes = Nodes(pass.nodes);
    tracing::info!("{} nodes kept, {} node features, {} node addresses in {:.0?}", nodes.0.len(), pass.features.len(), pass.addresses.len(), t.elapsed());

    // 4. Tagged ways in the area.
    #[derive(Default)]
    struct WayPass {
        features: Vec<Feature>,
        addresses: Vec<Address>,
    }
    let ways: WayPass = scan(
        path,
        |block, acc: &mut WayPass| {
            for g in block.groups() {
                for w in g.ways() {
                    let Some(found) = classify(w.tags()) else { continue };
                    let mut b = None;
                    for id in w.refs() {
                        if let Some((lon, lat)) = nodes.get(id) {
                            grow(&mut b, lon, lat);
                        }
                    }
                    let Some(b) = b else { continue };
                    let (lon, lat) = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
                    if !inside(area, lon, lat) && !matches!(found, Found::Place(..)) {
                        continue;
                    }
                    match found {
                        Found::Place(name, kind) => acc.features.push(Feature { name, kind, bbox: b }),
                        Found::Address { street, number, city } => acc.addresses.push(Address { street, number, city, lon, lat }),
                    }
                }
            }
        },
        |a, b| WayPass { features: append(a.features, b.features), addresses: append(a.addresses, b.addresses) },
    )?;
    tracing::info!("{} way features, {} way addresses in {:.0?}", ways.features.len(), ways.addresses.len(), t.elapsed());

    // Relations: features get their members' box, kommuner their border.
    let mut features = append(pass.features, ways.features);
    let mut kommuner = Kommuner::default();
    for rel in rels {
        let mut b = None;
        let mut segments = Vec::new();
        for w in &rel.ways {
            let Some(refs) = way_nodes.get(w) else { continue };
            let pts: Vec<(f64, f64)> = refs.iter().filter_map(|&id| nodes.get(id)).collect();
            for &(lon, lat) in &pts {
                grow(&mut b, lon, lat);
            }
            segments.extend(pts.windows(2).map(|p| [p[0].0, p[0].1, p[1].0, p[1].1]));
        }
        for &id in &rel.nodes {
            if let Some((lon, lat)) = nodes.get(id) {
                grow(&mut b, lon, lat);
            }
        }
        let Some(b) = b else { continue };
        if let Some(name) = rel.kommun {
            kommuner.add(name, b, segments);
        } else if let Some(Found::Place(name, kind)) = rel.found {
            features.push(Feature { name, kind, bbox: b });
        }
    }
    features.retain(|f| f.bbox[0] <= area[2] && f.bbox[2] >= area[0] && f.bbox[1] <= area[3] && f.bbox[3] >= area[1]);
    Ok(Osm { features, addresses: append(pass.addresses, ways.addresses), kommuner })
}

/// "Tjörns kommun" -> "Tjörn", "Öckerö kommun" -> "Öckerö", "Sotenäs kommun" -> "Sotenäs".
fn kommun_name(name: &str) -> String {
    let stem = name.trim().strip_suffix(" kommun").unwrap_or(name.trim());
    let keeps_s = ["näs", "ås", "fors", "hus", "ss"].iter().any(|e| stem.ends_with(e));
    match stem.strip_suffix('s') {
        Some(base) if !keeps_s => base.to_string(),
        _ => stem.to_string(),
    }
}

/// Kommun borders for point-in-polygon tests: each kommun's border segments by latitude
/// band (a ray to the east crosses only the segments of its band).
#[derive(Default)]
struct Kommuner {
    list: Vec<(String, [f64; 4], HashMap<i32, Vec<[f64; 4]>>)>,
}

const BAND: f64 = 0.01;

impl Kommuner {
    fn add(&mut self, name: String, bbox: [f64; 4], segments: Vec<[f64; 4]>) {
        let mut bands: HashMap<i32, Vec<[f64; 4]>> = HashMap::new();
        for s in segments {
            let (lo, hi) = (s[1].min(s[3]), s[1].max(s[3]));
            for band in (lo / BAND).floor() as i32..=(hi / BAND).floor() as i32 {
                bands.entry(band).or_default().push(s);
            }
        }
        self.list.push((name, bbox, bands));
    }

    fn at(&self, lon: f64, lat: f64) -> Option<&str> {
        let band = (lat / BAND).floor() as i32;
        self.list.iter().find_map(|(name, b, bands)| {
            if !inside(*b, lon, lat) {
                return None;
            }
            let crossings = bands.get(&band)?.iter().filter(|s| (s[1] > lat) != (s[3] > lat) && lon < s[0] + (lat - s[1]) / (s[3] - s[1]) * (s[2] - s[0])).count();
            (crossings % 2 == 1).then_some(name.as_str())
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The index

/// Zoom that shows a west, south, east, north box (about 60% of a screen), within limits.
fn zoom_for(b: [f64; 4], min: u8, max: u8) -> u8 {
    let lat = (b[1] + b[3]) / 2.0;
    let span = (b[2] - b[0]).max((b[3] - b[1]) / lat.to_radians().cos()).max(1e-6);
    ((422.0 / span).log2().floor() as i64).clamp(i64::from(min), i64::from(max)) as u8
}

/// Area of a box in km².
fn area_km2(b: [f64; 4]) -> f64 {
    let lat = (b[1] + b[3]) / 2.0;
    (b[2] - b[0]) * 111.3 * lat.to_radians().cos() * (b[3] - b[1]) * 111.3
}

/// One row of `names.json`.
struct Item {
    name: String,
    kind: &'static str,
    lon: f64,
    lat: f64,
    zoom: u8,
    rank: u8,
    parent: Option<String>,
}

/// Interns strings into a table, returning their index.
#[derive(Default)]
struct Table {
    list: Vec<String>,
    index: HashMap<String, usize>,
}

impl Table {
    fn id(&mut self, s: &str) -> usize {
        if let Some(&i) = self.index.get(s) {
            return i;
        }
        self.list.push(s.to_string());
        self.index.insert(s.to_string(), self.list.len() - 1);
        self.list.len() - 1
    }
}

fn e5(v: f64) -> i64 {
    (v * 1e5).round() as i64
}

fn pin_kind(category: &str) -> &'static str {
    match category {
        "berattelser" => "berättelse",
        "bilder" => "gammal bild",
        "landmarken" => "landmärke",
        "farjor" => "färja",
        _ => "nål",
    }
}

/// The site's pins: (title, kind, lon, lat).
fn read_pins(path: &Path) -> Result<Vec<(String, &'static str, f64, f64)>> {
    let v: Value = crate::read_json(path)?;
    let pins = v["pois"].as_array().context("pois.json: no pois")?;
    Ok(pins
        .iter()
        .filter_map(|p| Some((p["title"].as_str()?.to_string(), pin_kind(p["category"].as_str()?), p["lon"].as_f64()?, p["lat"].as_f64()?)))
        .collect())
}

/// The village maps: (name with year, box), from the work directory's photo index.
fn read_bykartor(dir: &Path) -> Result<Vec<(String, [f64; 4])>> {
    let list: Vec<Value> = crate::read_json(&dir.join("photo-index.json"))?;
    let mut out: BTreeMap<String, Option<[f64; 4]>> = BTreeMap::new();
    for p in &list {
        let Some(title) = p["title"].as_str() else { continue };
        // "Hönö (Gårda by), laga skifte 1864" -> "Hönö (Gårda by) 1864".
        let (place, act) = title.split_once(", ").unwrap_or((title, ""));
        let year: String = act.chars().filter(char::is_ascii_digit).collect();
        let name = if year.len() == 4 { format!("{place} {year}") } else { place.to_string() };
        let b = out.entry(name).or_default();
        for ring in p["footprint"].as_array().into_iter().flatten() {
            for pt in ring.as_array().into_iter().flatten() {
                if let (Some(lon), Some(lat)) = (pt[0].as_f64(), pt[1].as_f64()) {
                    grow(b, lon, lat);
                }
            }
        }
    }
    Ok(out.into_iter().filter_map(|(n, b)| Some((n, b?))).collect())
}

/// Leaves one of each name and kind within ~1.5 km (an island tagged both as a point and
/// as an outline), keeping the most important.
fn dedupe(items: &mut Vec<Item>) {
    items.sort_by(|a, b| (common::search::normalize(&a.name), a.kind).cmp(&(common::search::normalize(&b.name), b.kind)).then(b.rank.cmp(&a.rank)));
    let mut out: Vec<Item> = Vec::with_capacity(items.len());
    let mut group_start = 0;
    for item in items.drain(..) {
        let same_group = out.get(group_start).is_some_and(|g| g.kind == item.kind && common::search::normalize(&g.name) == common::search::normalize(&item.name));
        if !same_group {
            group_start = out.len();
        } else if out[group_start..].iter().any(|o| ((o.lon - item.lon) * o.lat.to_radians().cos()).hypot(o.lat - item.lat) < 0.0135) {
            continue;
        }
        out.push(item);
    }
    *items = out;
}

pub async fn download(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path.parent().unwrap())?;
    tracing::info!("downloading {GEOFABRIK} to {}", path.display());
    let client = reqwest::Client::builder().user_agent(USER_AGENT).build()?;
    let mut r = client.get(GEOFABRIK).send().await?.error_for_status()?;
    let part = path.with_extension("part");
    let mut f = tokio::io::BufWriter::new(tokio::fs::File::create(&part).await?);
    use tokio::io::AsyncWriteExt;
    let mut n = 0u64;
    while let Some(chunk) = r.chunk().await? {
        f.write_all(&chunk).await?;
        n += chunk.len() as u64;
    }
    f.flush().await?;
    std::fs::rename(&part, path)?;
    tracing::info!("downloaded {:.0} MB", n as f64 / 1e6);
    Ok(())
}

pub async fn publish(cache: &Path, args: &PlacesArgs) -> Result<()> {
    let started = Instant::now();
    if args.refresh || !args.osm.exists() {
        download(&args.osm).await?;
    }
    let tiles = crate::area_dir(cache, &args.area)?.join(format!("tiles/{MASK_Z}"));
    let (mask, osm) = tokio::task::block_in_place(|| -> Result<_> {
        let mask = Mask::load(&tiles)?;
        let area = mask.bounds();
        tracing::info!("coverage of {}: {} of {} cells, within {area:.3?}", args.area, mask.bits.iter().filter(|b| **b).count(), mask.bits.len());
        let osm = read_osm(&args.osm, area)?;
        Ok((mask, osm))
    })?;

    // Places.
    let mut items: Vec<Item> = Vec::new();
    for f in osm.features {
        if !mask.touches(f.bbox) {
            continue;
        }
        let (lon, lat) = ((f.bbox[0] + f.bbox[2]) / 2.0, (f.bbox[1] + f.bbox[3]) / 2.0);
        let point = f.bbox[0] == f.bbox[2] && f.bbox[1] == f.bbox[3];
        let mut k = f.kind;
        if k.label == "ö" {
            let km2 = area_km2(f.bbox);
            k.rank = if km2 > 40.0 { 8 } else if km2 > 4.0 { 6 } else if km2 > 0.4 { 4 } else { 2 };
        } else if k.label == "sjö" && !point && area_km2(f.bbox) > 2.0 {
            k.rank = 4;
        }
        let zoom = if point { k.zoom } else { zoom_for(f.bbox, 10, k.zoom) };
        items.push(Item { name: f.name, kind: k.label, lon, lat, zoom, rank: k.rank, parent: osm.kommuner.at(lon, lat).map(str::to_string) });
    }
    dedupe(&mut items);
    let osm_places = items.len();

    // The site's own content: pins and village maps.
    let pins = read_pins(&args.pois)?;
    for (title, kind, lon, lat) in &pins {
        items.push(Item { name: title.clone(), kind, lon: *lon, lat: *lat, zoom: 17, rank: 3, parent: osm.kommuner.at(*lon, *lat).map(str::to_string) });
    }
    let bykartor = match &args.bykartor {
        Some(dir) => read_bykartor(dir)?,
        None => Vec::new(),
    };
    for (name, b) in &bykartor {
        let (lon, lat) = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
        items.push(Item { name: name.clone(), kind: "bykarta", lon, lat, zoom: zoom_for(*b, 12, 16), rank: 3, parent: osm.kommuner.at(lon, lat).map(str::to_string) });
    }

    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for i in &items {
        *counts.entry(i.kind).or_default() += 1;
    }
    let (mut kinds, mut parents) = (Table::default(), Table::default());
    let rows: Vec<Value> = items
        .iter()
        .map(|i| {
            let parent = i.parent.as_deref().map_or(-1, |p| parents.id(p) as i64);
            json!([i.name, kinds.id(i.kind), e5(i.lon), e5(i.lat), i.zoom, i.rank, parent])
        })
        .collect();
    let names = json!({
        "v": 1,
        "about": "Ortnamn för platssökningen (stitch places): [namn, slag, lon·1e5, lat·1e5, zoom, vikt, kommun]. Namn ur OpenStreetMap, plus kartans egna nålar och bykartor.",
        "attribution": ATTRIBUTION,
        "licence": LICENCE,
        "kinds": kinds.list,
        "parents": parents.list,
        "items": rows,
    });

    // Addresses, by street (and post town), split where the same name is far apart.
    let mut streets: BTreeMap<(String, String), Vec<Vec<(String, f64, f64)>>> = BTreeMap::new();
    let mut kept = 0;
    for a in osm.addresses {
        if !mask.contains(a.lon, a.lat) {
            continue;
        }
        kept += 1;
        let groups = streets.entry((a.street, a.city.unwrap_or_default())).or_default();
        let near = groups.iter_mut().find(|g| g.iter().any(|p| (p.1 - a.lon).abs() < STREET_SPLIT_DEG * 2.0 && (p.2 - a.lat).abs() < STREET_SPLIT_DEG));
        match near {
            Some(g) => g.push((a.number, a.lon, a.lat)),
            None => groups.push(vec![(a.number, a.lon, a.lat)]),
        }
    }
    let mut street_rows = Vec::new();
    let mut aparents = Table::default();
    let mut numbers = 0;
    for ((street, city), groups) in streets {
        for mut g in groups {
            let mut seen = HashSet::new();
            g.retain(|p| seen.insert(p.0.to_lowercase()));
            let mut lons: Vec<f64> = g.iter().map(|p| p.1).collect();
            let mut lats: Vec<f64> = g.iter().map(|p| p.2).collect();
            lons.sort_by(f64::total_cmp);
            lats.sort_by(f64::total_cmp);
            let (lon, lat) = (lons[lons.len() / 2], lats[lats.len() / 2]);
            let b = [lons[0], lats[0], lons[lons.len() - 1], lats[lats.len() - 1]];
            let parent = if city.is_empty() { osm.kommuner.at(lon, lat).map(str::to_string) } else { Some(city.clone()) };
            let parent = parent.as_deref().map_or(-1, |p| aparents.id(p) as i64);
            let (lx, ly) = (e5(lon), e5(lat));
            g.sort_by_key(|p| house_order(&p.0));
            let labels: Vec<&str> = g.iter().map(|p| p.0.as_str()).collect();
            let offsets: Vec<i64> = g.iter().flat_map(|p| [e5(p.1) - lx, e5(p.2) - ly]).collect();
            numbers += g.len();
            street_rows.push(json!([street, parent, lx, ly, zoom_for(b, 14, 17), labels, offsets]));
        }
    }
    let addresses = json!({
        "v": 1,
        "about": "Adresser för platssökningen (stitch places): [gata, postort, lon·1e5, lat·1e5, zoom, [nummer], [dlon, dlat per nummer]].",
        "attribution": ATTRIBUTION,
        "licence": LICENCE,
        "parents": aparents.list,
        "streets": street_rows,
    });

    let dir = args.out.join("places");
    std::fs::create_dir_all(&dir)?;
    let names_bytes = serde_json::to_vec(&names)?;
    let addr_bytes = serde_json::to_vec(&addresses)?;
    std::fs::write(dir.join("names.json"), &names_bytes)?;
    std::fs::write(dir.join("addresses.json"), &addr_bytes)?;
    tracing::info!(
        "places: {} names ({osm_places} from OpenStreetMap, {} pins, {} village maps), {} streets with {numbers} addresses (of {kept} in the coverage); names.json {:.0} kB, addresses.json {:.0} kB, in {:.0?}",
        items.len(),
        pins.len(),
        bykartor.len(),
        street_rows.len(),
        names_bytes.len() as f64 / 1e3,
        addr_bytes.len() as f64 / 1e3,
        started.elapsed()
    );
    tracing::info!("by kind: {counts:?}");
    Ok(())
}

/// Sort key of a house number: "3" < "3A" < "12".
fn house_order(label: &str) -> (u32, String) {
    let digits: String = label.chars().take_while(char::is_ascii_digit).collect();
    (digits.parse().unwrap_or(u32::MAX), label[digits.len()..].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kommun_names() {
        assert_eq!(kommun_name("Tjörns kommun"), "Tjörn");
        assert_eq!(kommun_name("Öckerö kommun"), "Öckerö");
        assert_eq!(kommun_name("Sotenäs kommun"), "Sotenäs");
        assert_eq!(kommun_name("Göteborgs kommun"), "Göteborg");
        assert_eq!(kommun_name("Lilla Edets kommun"), "Lilla Edet");
    }

    #[test]
    fn zooms() {
        // Tjörn (~20 km across) and a 100 m skerry.
        assert_eq!(zoom_for([11.5, 57.95, 11.8, 58.12], 10, 15), 10);
        assert_eq!(zoom_for([11.6, 58.0, 11.6015, 58.0008], 10, 16), 16);
    }

    #[test]
    fn point_in_kommun() {
        let mut k = Kommuner::default();
        let sq = [[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]];
        k.add("A".into(), [0.0, 0.0, 1.0, 1.0], sq.to_vec());
        assert_eq!(k.at(0.5, 0.5), Some("A"));
        assert_eq!(k.at(1.5, 0.5), None);
    }
}
