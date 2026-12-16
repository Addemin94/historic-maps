mod aisr;
mod coords;
mod fornsok;
mod maplibre;
mod mapview;
mod pois;
mod remember;
mod sharpen;

use common::{Fit, Photo, sweref};
use leptos::{ev, prelude::*, task::spawn_local};
use mapview::{Basemap, MapView, Scene, StitchedLayer, image_url};
use std::{collections::HashMap, rc::Rc, time::Duration};
use wasm_bindgen::{JsCast, prelude::Closure};

/// Tjörn.
const START: [f64; 2] = [11.64, 58.04];
const START_ZOOM: f64 = 11.5;
/// Browser-side sharpening starts at this zoom.
const SHARPEN_MIN_ZOOM: f64 = 14.0;

/// Ground size of one pixel in the historic scans (they're ~600 px across ~1.5–2 km).
const PHOTO_M_PER_PX: f64 = 3.0;

/// Sharpening radius (CSS px): about half a scan pixel as it appears on screen, so the
/// filter works at the scale where the photos actually have detail.
fn sharpen_sigma(zoom: f64, lat: f64) -> f64 {
    // MapLibre's 512 px tiles: metres per CSS pixel at this zoom and latitude.
    let screen_m_per_px = 78_271.517 * lat.to_radians().cos() / 2f64.powf(zoom);
    (0.5 * PHOTO_M_PER_PX / screen_m_per_px).clamp(0.6, 8.0)
}

/// Below this zoom we don't ask the server (too many tiles).
const MIN_LOAD_ZOOM: f64 = 10.0;
/// Ask again this often while the server is still trimming new images.
const PENDING_RETRY: Duration = Duration::from_secs(3);

#[derive(serde::Deserialize)]
struct PhotosResponse {
    photos: Vec<Photo>,
    pending: usize,
}

/// One placed photo of a stitched map, from its `photo-index.json`.
#[derive(Clone, serde::Deserialize)]
struct IndexPhoto {
    id: String,
    year: u16,
    /// The trimmed image inside the original preview: [x0, y0, width, height].
    crop: [u32; 4],
    /// The original preview's [width, height].
    orig: [u32; 2],
    /// Trimmed pixel -> SWEREF 99 TM: e = tx + a*x + b*y, n = ty + b*x - a*y.
    t: [f64; 4],
    /// A scanned map instead of a photo (the village maps): heading, image (relative to the
    /// site), link to the original at Lantmäteriet, and where it is drawn (lon/lat rings;
    /// only clicks inside count, and `t` is then approximate).
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    link: Option<String>,
    #[serde(default)]
    footprint: Vec<Vec<[f64; 2]>>,
}

/// Whether a lon/lat point is inside any of the rings (even-odd rule per ring).
fn in_footprint(rings: &[Vec<[f64; 2]>], lon: f64, lat: f64) -> bool {
    rings.iter().any(|r| {
        let mut inside = false;
        for (i, a) in r.iter().enumerate() {
            let b = r[(i + 1) % r.len()];
            if (a[1] > lat) != (b[1] > lat) && lon < a[0] + (lat - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
                inside = !inside;
            }
        }
        inside
    })
}

/// A photo covering a clicked point.
#[derive(Clone)]
struct PhotoAt {
    photo: IndexPhoto,
    /// The point in the trimmed image, pixels.
    x: f64,
    y: f64,
}

/// Lantmäteriet's preview of a photo, fetched straight from them (no token needed).
fn lantmateriet_preview(bild_id: &str) -> String {
    format!("https://api.lantmateriet.se/distribution/produkter/tumnagel/v1/{}/GREYSCALE", js_sys::encode_uri_component(bild_id))
}

/// The photos covering a point, best first: those whose central part covers it (what the
/// map is drawn from), nearest centre first.
fn photos_at(index: &[IndexPhoto], lon: f64, lat: f64) -> Vec<PhotoAt> {
    let (e, n) = sweref::to_grid(lon, lat);
    let mut hits: Vec<(bool, f64, PhotoAt)> = index
        .iter()
        .filter_map(|p| {
            let [a, b, tx, ty] = p.t;
            let (de, dn) = (e - tx, n - ty);
            let d = a * a + b * b;
            let (x, y) = ((a * de + b * dn) / d, (b * de - a * dn) / d);
            let (w, h) = (p.crop[2] as f64, p.crop[3] as f64);
            if !p.footprint.is_empty() {
                if !in_footprint(&p.footprint, lon, lat) {
                    return None;
                }
            } else if !(0.0..w).contains(&x) || !(0.0..h).contains(&y) {
                return None;
            }
            let core = (x / w - 0.5).abs() < 0.33 && (y / h - 0.5).abs() < 0.33;
            let dist = ((x - w / 2.0).powi(2) + (y - h / 2.0).powi(2)).sqrt() * d.sqrt();
            Some((core, dist, PhotoAt { photo: p.clone(), x, y }))
        })
        .collect();
    hits.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)));
    hits.into_iter().take(12).map(|h| h.2).collect()
}

thread_local! {
    /// Photo indexes by area, loaded on first click.
    static INDEXES: std::cell::RefCell<HashMap<String, Rc<Vec<IndexPhoto>>>> = Default::default();
}

/// Opens the photo(s) behind a clicked point of a stitched map.
/// The original photos of a stitched area at a spot (an empty list if there are none).
async fn photos_for(st: State, area: String, lon: f64, lat: f64) -> Vec<PhotoAt> {
    let cached = INDEXES.with(|i| i.borrow().get(&area).cloned());
    let index = match cached {
        Some(i) => i,
        None => {
            let (version, published) =
                st.areas.with_untracked(|a| a.iter().find(|a| a.name == area).map(|a| (a.version, a.photo_index.clone()))).unwrap_or_default();
            let url = published.unwrap_or_else(|| format!("/api/stitched/{}/photo-index.json?v={version}", js_sys::encode_uri_component(&area)));
            let Ok(r) = gloo_net::http::Request::get(&url).send().await else { return Vec::new() };
            let Ok(list) = r.json::<Vec<IndexPhoto>>().await else { return Vec::new() };
            let list = Rc::new(list);
            INDEXES.with(|i| i.borrow_mut().insert(area.clone(), list.clone()));
            list
        }
    };
    photos_at(&index, lon, lat)
}

/// Offers the spot's original photos in the coordinates box (right-click), if the side
/// that was clicked shows a map that has them.
async fn offer_photos(st: State, shown: u32, x: f64, lon: f64, lat: f64) {
    let width = window().inner_width().ok().and_then(|v| v.as_f64()).unwrap_or(1.0);
    let right = st.compare.get_untracked() && x / width > st.compare_x.get_untracked();
    let source = if right { st.right.get_untracked() } else { st.left.get_untracked() };
    let Some(area) = source.strip_prefix("s:") else { return };
    let Some((has_index, is_map)) = st.areas.with_untracked(|a| {
        a.iter().find(|a| a.name == area).map(|a| (a.photo_index.is_some() || !st.published.get_untracked(), a.is_map))
    }) else {
        return;
    };
    if !has_index {
        return;
    }
    let photos = photos_for(st, area.to_string(), lon, lat).await;
    if photos.is_empty() {
        return;
    }
    let label = match (is_map, photos.len()) {
        (true, _) => "🗺 Visa originalkartan".to_string(),
        (false, 1) => "📷 Visa flygbilden härifrån".to_string(),
        (false, n) => format!("📷 Visa flygbilderna härifrån ({n} st)"),
    };
    coords::add_action(shown, &label, move || st.modal.set(Some((photos.clone(), 0))));
}

/// A pre-rendered stitched area, from `/api/stitched`.
#[derive(Clone, serde::Deserialize)]
struct StitchedArea {
    name: String,
    meta: StitchedMeta,
    /// Changes on every re-render; part of the tile URL so caches don't serve old tiles.
    version: u64,
    /// The server is re-solving/re-rendering this area.
    #[serde(default)]
    rebuilding: bool,
    /// Published site only: absolute URLs of the static tiles and photo index, and texts.
    #[serde(skip)]
    tiles: Option<String>,
    #[serde(skip)]
    photo_index: Option<String>,
    #[serde(skip)]
    label: Option<String>,
    #[serde(skip)]
    attribution: Option<String>,
    /// Published site only: tiles past the native max zoom are upscaled in the browser.
    #[serde(skip)]
    upscale: Option<Upscale>,
    /// Published site only: a printed map rather than aerial photos (listed under "Kartor").
    #[serde(skip)]
    is_map: bool,
    /// Published site only: basemap drawn under this map (it is transparent outside its
    /// drawn area, e.g. the village maps), on whichever side shows it.
    #[serde(skip)]
    underlay: Option<String>,
}

/// AI upscaling of a stitched map in the browser (see `aisr`).
#[derive(Clone, serde::Deserialize)]
struct Upscale {
    /// Model weights (`SRW1`), relative to the site root.
    model: String,
    /// Zoom shown down to; tiles between the map's own `maxzoom` and this are upscaled.
    maxzoom: u8,
}

/// The published site's `maps.json`: pre-rendered maps instead of the server's API.
#[derive(serde::Deserialize)]
struct SiteConfig {
    maps: Vec<SiteMap>,
}

#[derive(serde::Deserialize)]
struct SiteMap {
    /// "s:<area>" for a stitched map, else a basemap key (`ortho60`, `ortho75`).
    key: String,
    label: String,
    /// Relative to the site root.
    tiles: String,
    bounds: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
    #[serde(default)]
    photo_index: Option<String>,
    #[serde(default)]
    attribution: String,
    #[serde(default = "default_tile_size")]
    tile_size: u32,
    #[serde(default)]
    upscale: Option<Upscale>,
    /// Flight years of an orthophoto layer from our own archives (e.g. "1956–64"); its
    /// `label` is then shown as is.
    #[serde(default)]
    years: Option<String>,
    /// "map" for a printed map (`stitch histmap-tiles`); aerial photos otherwise.
    #[serde(default)]
    kind: Option<String>,
    /// Basemap key (e.g. "osm") to draw under this map where it is transparent.
    #[serde(default)]
    underlay: Option<String>,
}

fn default_tile_size() -> u32 {
    256
}

/// Absolute URL of a path relative to the page (the site may live in a subdirectory).
fn site_url(path: &str) -> String {
    if path.starts_with("https://") || path.starts_with("http://") {
        return path.to_string();
    }
    let loc = window().location();
    let dir = loc.pathname().unwrap_or_default();
    let dir = &dir[..dir.rfind('/').map_or(0, |i| i + 1)];
    format!("{}{dir}{path}", loc.origin().unwrap_or_default())
}

/// Loads `maps.json` if this is the published (static) site. Returns whether it is.
async fn load_site_config(st: State) -> bool {
    let Ok(r) = gloo_net::http::Request::get(&site_url("maps.json")).send().await else { return false };
    if !r.ok() {
        return false;
    }
    let Ok(cfg) = r.json::<SiteConfig>().await else { return false };
    let mut areas = Vec::new();
    for m in cfg.maps {
        let tiles = site_url(&m.tiles);
        match m.key.strip_prefix("s:") {
            Some(name) => areas.push(StitchedArea {
                name: name.to_string(),
                meta: StitchedMeta { bounds: m.bounds, minzoom: m.minzoom, maxzoom: m.maxzoom, photos: 0 },
                version: 0,
                rebuilding: false,
                tiles: Some(tiles),
                photo_index: m.photo_index.as_deref().map(site_url),
                label: Some(m.label),
                attribution: Some(m.attribution),
                upscale: m.upscale.map(|u| {
                    aisr::register();
                    // If it stops working in this browser, the maps go back to plain zoom.
                    aisr::on_unavailable(move || st.ai_ok.set(false));
                    Upscale { model: site_url(&u.model), ..u }
                }),
                is_map: m.kind.as_deref() == Some("map"),
                underlay: m.underlay,
            }),
            None => {
                let b = Basemap::from_key(&m.key);
                if b.is_ortho() {
                    mapview::set_static_ortho(
                        b,
                        mapview::StaticTiles {
                            url: tiles,
                            tile_size: m.tile_size,
                            bounds: m.bounds,
                            minzoom: m.minzoom,
                            maxzoom: m.maxzoom,
                            attribution: m.attribution,
                            label: m.years.is_some().then_some(m.label),
                        },
                    );
                    st.ortho_available.set(true);
                }
            }
        }
    }
    // By default the first aerial photo map is on the left and the first printed map (the
    // 1930s Ekonomiska kartan) on the right, unless other maps were picked on an earlier
    // visit and are still offered.
    if let Some(a) = areas.iter().find(|a| !a.is_map).or(areas.first()) {
        st.left.set(format!("s:{}", a.name));
    }
    if let Some(a) = areas.iter().find(|a| a.is_map) {
        st.right.set(format!("s:{}", a.name));
    }
    let offered = |key: &str| match key.strip_prefix("s:") {
        Some(name) => areas.iter().any(|a| a.name == name),
        None => Basemap::ALL.iter().any(|b| b.key() == key && b.available(st.ortho_available.get_untracked())),
    };
    let (left, right) = remember::maps();
    for (side, saved) in [(st.left, left), (st.right, right)] {
        if let Some(key) = saved.filter(|k| offered(k)) {
            side.set(key);
        }
    }
    st.areas.set(areas);
    st.published.set(true);
    true
}

#[derive(Clone, serde::Deserialize)]
struct StitchedMeta {
    /// west, south, east, north.
    bounds: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
    photos: usize,
}

async fn load_stitched(st: State) {
    if let Ok(r) = gloo_net::http::Request::get("/api/stitched").send().await
        && let Ok(areas) = r.json::<Vec<StitchedArea>>().await
    {
        // Open on the largest stitched map unless something was picked already.
        if st.left.get_untracked().is_empty()
            && let Some(a) = areas.iter().max_by_key(|a| a.meta.photos)
        {
            st.left.set(format!("s:{}", a.name));
        }
        let rebuilding = areas.iter().any(|a| a.rebuilding);
        st.areas.set(areas);
        // Keep polling while a rebuild runs, so the new tiles show up when it's done.
        if rebuilding {
            st.status.set("Rebuilding stitched map…".into());
            set_timeout(move || spawn_local(load_stitched(st)), REBUILD_POLL);
        } else if st.status.get_untracked().starts_with("Rebuilding") {
            st.status.set(String::new());
        }
    }
}

const REBUILD_POLL: Duration = Duration::from_secs(4);

/// A photo left out of the stitched maps, by the user ("manual") or by the quality check.
#[derive(Clone, serde::Deserialize)]
struct SkipEntry {
    bild_id: String,
    reason: String,
}

/// Basemap choices; the historical orthophotos only when the server has credentials.
fn basemap_options(st: State) -> impl IntoView {
    Basemap::ALL
        .into_iter()
        .filter(|b| b.available(st.ortho_available.get()) && !st.ortho_failed.with(|f| f.contains(b.key())))
        .map(|b| view! { <option value=b.key()>{b.label()}</option> })
        .collect_view()
}

/// Friendly name of a stitched area for the simple view.
fn area_label(name: &str) -> String {
    match name {
        "vg-1935" => "Flygfoto 1929–35".into(),
        "tjorn-1929" => "Flygfoto 1929 (Tjörn)".into(),
        "tjorn-1930" => "Flygfoto 1929–30 (Tjörn)".into(),
        "hono-ockero" => "Flygfoto 1931 (Hönö/Öckerö)".into(),
        other => format!("Flygfoto ({other})"),
    }
}

/// Credits for one map, as (text, link).
fn credit(st: State, key: &str) -> (String, &'static str) {
    if let Some(area) = key.strip_prefix("s:") {
        let text = st.areas.with(|a| a.iter().find(|a| a.name == area).and_then(|a| a.attribution.clone()));
        return (text.unwrap_or_else(|| "Flygbilder © Lantmäteriet".into()), "https://www.lantmateriet.se/");
    }
    match Basemap::from_key(key) {
        b @ (Basemap::Ortho1960 | Basemap::Ortho1975 | Basemap::Ortho1985 | Basemap::Ortho1995 | Basemap::Ortho2001 | Basemap::Ortho2005) => (
            mapview::static_attribution(b)
                .unwrap_or_else(|| format!("Historiska ortofoton {} © Lantmäteriet, CC BY 4.0", b.year().unwrap_or_default())),
            "https://creativecommons.org/licenses/by/4.0/deed.sv",
        ),
        Basemap::Satellite => ("Satellitbild © Esri, Maxar, Earthstar Geographics".into(), "https://www.esri.com/"),
        Basemap::Osm => ("© OpenStreetMap".into(), "https://www.openstreetmap.org/copyright"),
    }
}

/// One credits line for whatever both sides show (CC BY needs the orthophotos credited
/// whenever they are visible). OpenStreetMap is always credited: the place search uses it.
fn credits(st: State) -> impl IntoView {
    move || {
        let mut keys = vec![st.left.get()];
        if st.compare.get() {
            keys.push(st.right.get());
        }
        let under: Vec<String> = keys.iter().filter_map(|k| underlay(st, k).map(|b| b.key().to_string())).collect();
        keys.extend(under);
        keys.push(Basemap::Osm.key().to_string());
        let mut seen = std::collections::HashSet::new();
        let items: Vec<_> = keys.iter().map(|k| credit(st, k)).filter(|(t, _)| seen.insert(t.clone())).collect();
        view! {
            <div class="credits">
                {items.into_iter().map(|(text, href)| view! {
                    <a href=href target="_blank" rel="noopener">{text}</a>
                }).collect_view()}
            </div>
        }
    }
}

fn basemap_label(b: Basemap) -> &'static str {
    match b {
        Basemap::Osm => "Karta idag",
        Basemap::Satellite => "Flygfoto idag",
        Basemap::Ortho1960 => "Flygfoto 1956–64",
        Basemap::Ortho1975 => "Flygfoto 1971–76",
        Basemap::Ortho1985 => "Flygfoto 1985–86",
        Basemap::Ortho1995 => "Flygfoto 1995",
        Basemap::Ortho2001 => "Flygfoto 2001",
        Basemap::Ortho2005 => "Flygfoto 2005 (färg, vissa områden)",
    }
}

/// Maps to choose from, oldest first, as (key, label, printed map rather than aerial
/// photos). The simple view only offers the main stitched map; the detailed panel shows
/// every stitched area.
fn sources(st: State) -> Vec<(String, String, bool)> {
    // The published site lists all its maps (they carry no photo counts).
    let all = st.advanced.get() || st.published.get();
    let areas = st.areas.get();
    let largest = areas.iter().max_by_key(|a| a.meta.photos).map(|a| a.name.clone());
    let mut out: Vec<(String, String, bool)> = areas
        .iter()
        .filter(|a| all || Some(&a.name) == largest.as_ref())
        .map(|a| (format!("s:{}", a.name), a.label.clone().unwrap_or_else(|| area_label(&a.name)), a.is_map))
        .collect();
    let server_ortho = st.ortho_available.get();
    let failed = st.ortho_failed.get();
    for b in [
        Basemap::Ortho1960,
        Basemap::Ortho1975,
        Basemap::Ortho1985,
        Basemap::Ortho1995,
        Basemap::Ortho2001,
        Basemap::Ortho2005,
        Basemap::Satellite,
        Basemap::Osm,
    ] {
        if b.available(server_ortho) && !failed.contains(b.key()) {
            out.push((b.key().to_string(), mapview::static_label(b).unwrap_or_else(|| basemap_label(b).to_string()), b == Basemap::Osm));
        }
    }
    out
}

/// A big map picker for one side: aerial photos first, then printed maps.
fn source_picker(st: State, side: RwSignal<String>, class: &'static str) -> impl IntoView {
    let group = move |label: &'static str, maps: bool| {
        move || {
            let options: Vec<_> = sources(st).into_iter().filter(|s| s.2 == maps).collect();
            (!options.is_empty()).then(|| view! {
                <optgroup label=label>
                    {options.into_iter().map(|(k, l, _)| {
                        let key = k.clone();
                        view! { <option value=k selected=move || side.get() == key>{l}</option> }
                    }).collect_view()}
                </optgroup>
            })
        }
    };
    view! {
        // `selected` on the options (not the select's value) survives the options being re-rendered.
        <select class=class on:change=move |ev| side.set(event_target_value(&ev))>
            {group("Flygfoton", false)}
            {group("Kartor", true)}
        </select>
    }
}

async fn load_skip(st: State) {
    if let Ok(r) = gloo_net::http::Request::get("/api/skip").send().await
        && let Ok(list) = r.json::<Vec<SkipEntry>>().await
    {
        st.skipped.set(list);
    }
}

/// Marks a photo as unusable (or usable again); the server rebuilds the stitched maps.
async fn set_skip(st: State, bild_id: String, skip: bool) {
    let url = format!("/api/skip/{}", js_sys::encode_uri_component(&bild_id));
    let req = if skip { gloo_net::http::Request::put(&url) } else { gloo_net::http::Request::delete(&url) };
    match req.send().await {
        Ok(r) if r.ok() => {
            load_skip(st).await;
            if skip {
                st.photos.update(|ps| ps.iter_mut().filter(|p| p.bild_id == bild_id).for_each(|p| p.fit = Fit::Excluded));
                st.selected.set(None);
            }
            load_stitched(st).await;
        }
        Ok(r) => st.status.set(format!("Skipping failed: HTTP {}", r.status())),
        Err(e) => st.status.set(format!("Skipping failed: {e}")),
    }
}

/// Strip rotations live on the server because the mosaic tiles depend on them.
async fn load_rotations(st: State) {
    if let Ok(r) = gloo_net::http::Request::get("/api/rotations").send().await
        && let Ok(r) = r.json::<HashMap<String, f64>>().await
    {
        st.rotations.set(r);
        st.mosaic_rev.update(|v| *v += 1);
    }
}

fn save_rotations(st: State) {
    let body = st.rotations.with_untracked(|r| serde_json::to_string(r).unwrap_or_default());
    spawn_local(async move {
        let req = gloo_net::http::Request::put("/api/rotations").header("Content-Type", "application/json").body(body);
        match req.map(|r| r.send()) {
            Ok(f) => match f.await {
                // Only re-request mosaic tiles once the server has the new rotations.
                Ok(r) if r.ok() => st.mosaic_rev.update(|v| *v += 1),
                Ok(r) => st.status.set(format!("Saving rotations failed: HTTP {}", r.status())),
                Err(e) => st.status.set(format!("Saving rotations failed: {e}")),
            },
            Err(e) => st.status.set(format!("Saving rotations failed: {e}")),
        }
    });
}

#[derive(Clone, Copy)]
struct State {
    photos: RwSignal<Vec<Photo>>,
    from: RwSignal<u16>,
    to: RwSignal<u16>,
    opacity: RwSignal<f64>,
    scale: RwSignal<f64>,
    /// Scale once the slider is released; the mosaic follows this one.
    scale_committed: RwSignal<f64>,
    mosaic: RwSignal<bool>,
    /// Name of the stitched area shown instead of the live mosaic.
    stitched: RwSignal<Option<String>>,
    areas: RwSignal<Vec<StitchedArea>>,
    /// Photos left out of the stitched maps (manually or by the quality check).
    skipped: RwSignal<Vec<SkipEntry>>,
    /// Bumped when server-side rotations change, to bust the mosaic tile cache.
    mosaic_rev: RwSignal<u32>,
    rotations: RwSignal<HashMap<String, f64>>,
    selected: RwSignal<Option<String>>,
    solo: RwSignal<bool>,
    outlines: RwSignal<bool>,
    /// `None` under a stitched map: nothing shows through its gaps.
    basemap: RwSignal<Option<Basemap>>,
    terrain: RwSignal<bool>,
    /// Browser-side unsharp mask on the map canvas when zoomed in far.
    sharpen: RwSignal<bool>,
    /// Lanczos upscaling of photo tiles beyond their native resolution.
    upscale: RwSignal<bool>,
    /// The server can serve Lantmäteriet's historical orthophotos.
    ortho_available: RwSignal<bool>,
    /// Orthophoto layers whose tiles keep failing (e.g. the source was retired): not offered.
    ortho_failed: RwSignal<std::collections::HashSet<String>>,
    /// AI upscaling passed its self-test in this browser (see `aisr`).
    ai_ok: RwSignal<bool>,
    /// The user's choice for AI upscaling ("Skarpare bild"), remembered in the browser.
    ai_on: RwSignal<bool>,
    /// What each side shows: a source key ("s:<area>" for a stitched map, else a basemap key).
    left: RwSignal<String>,
    right: RwSignal<String>,
    /// The detailed (developer) panel; the simple view hides everything else.
    advanced: RwSignal<bool>,
    /// Running as the published static site (no server API).
    published: RwSignal<bool>,
    /// Place search: what was typed, the hits to choose from, and a message.
    search_text: RwSignal<String>,
    search_hits: RwSignal<Vec<Place>>,
    search_msg: RwSignal<String>,
    /// Photo viewer: the photos covering a clicked point and which one is shown.
    modal: RwSignal<Option<(Vec<PhotoAt>, usize)>>,
    /// Side-by-side comparison: `left` left of the divider, `right` right of it.
    compare: RwSignal<bool>,
    /// Divider position, 0..1 of the window width.
    compare_x: RwSignal<f64>,
    dragging: RwSignal<bool>,
    sharpen_amount: RwSignal<f64>,
    /// Map zoom and centre latitude, updated when a move ends.
    zoom: RwSignal<f64>,
    lat: RwSignal<f64>,
    /// Bumped on every map move so image layers follow the view.
    view_rev: RwSignal<u32>,
    status: RwSignal<String>,
}

impl State {
    fn new() -> Self {
        Self {
            photos: RwSignal::new(Vec::new()),
            from: RwSignal::new(1900),
            to: RwSignal::new(1930),
            opacity: RwSignal::new(1.0),
            scale: RwSignal::new(1.0),
            scale_committed: RwSignal::new(1.0),
            mosaic: RwSignal::new(false),
            stitched: RwSignal::new(None),
            areas: RwSignal::new(Vec::new()),
            skipped: RwSignal::new(Vec::new()),
            mosaic_rev: RwSignal::new(0),
            rotations: RwSignal::new(HashMap::new()),
            selected: RwSignal::new(None),
            solo: RwSignal::new(false),
            outlines: RwSignal::new(false),
            basemap: RwSignal::new(Some(Basemap::Osm)),
            terrain: RwSignal::new(false),
            sharpen: RwSignal::new(true),
            upscale: RwSignal::new(true),
            ortho_available: RwSignal::new(false),
            ortho_failed: RwSignal::new(Default::default()),
            ai_ok: RwSignal::new(false),
            ai_on: RwSignal::new(ai_choice()),
            left: RwSignal::new(String::new()),
            right: RwSignal::new(Basemap::Satellite.key().to_string()),
            advanced: RwSignal::new(false),
            published: RwSignal::new(false),
            search_text: RwSignal::new(String::new()),
            search_hits: RwSignal::new(Vec::new()),
            search_msg: RwSignal::new(String::new()),
            modal: RwSignal::new(None),
            compare: RwSignal::new(remember::compare()),
            compare_x: RwSignal::new(remember::split()),
            dragging: RwSignal::new(false),
            sharpen_amount: RwSignal::new(2.5),
            zoom: RwSignal::new(START_ZOOM),
            lat: RwSignal::new(START[1]),
            view_rev: RwSignal::new(0),
            status: RwSignal::new(String::new()),
        }
    }

    fn stitched_area(&self) -> Option<StitchedArea> {
        let name = self.stitched.get()?;
        self.areas.with(|areas| areas.iter().find(|a| a.name == name).cloned())
    }

    /// Value of the layer select: "mosaic", "none" or "s:<area>".
    fn layer(&self) -> String {
        match (self.mosaic.get(), self.stitched.get()) {
            (_, Some(name)) => format!("s:{name}"),
            (true, None) => "mosaic".into(),
            (false, None) => "none".into(),
        }
    }

    fn set_layer(&self, v: &str) {
        self.mosaic.set(v == "mosaic");
        self.stitched.set(v.strip_prefix("s:").map(String::from));
    }

    fn selected_photo(&self) -> Option<Photo> {
        let id = self.selected.get()?;
        self.photos.with(|ps| ps.iter().find(|p| p.id == id).cloned())
    }

    fn rotate_strip(&self, strip: &str, delta: f64) {
        self.rotations.update(|r| {
            let v = r.entry(strip.to_string()).or_insert(0.0);
            *v = (*v + delta).rem_euclid(360.0);
        });
        save_rotations(*self);
    }

    /// Applies the selected strip's rotation to every loaded strip from the same year.
    fn rotation_to_all(&self) {
        let Some(sel) = self.selected_photo() else { return };
        let rot = self.rotations.with_untracked(|r| r.get(&sel.strip).copied().unwrap_or(0.0));
        let strips: Vec<String> = self.photos.with_untracked(|ps| ps.iter().filter(|p| p.year == sel.year).map(|p| p.strip.clone()).collect());
        self.rotations.update(|r| {
            for s in strips {
                r.insert(s, rot);
            }
        });
        save_rotations(*self);
    }

    /// Neighbouring frame in the same strip (`dir` = -1 or 1).
    fn step(&self, dir: i64) -> Option<Photo> {
        let sel = self.selected_photo()?;
        self.photos.with_untracked(|ps| {
            ps.iter()
                .filter(|p| p.strip == sel.strip && p.id != sel.id)
                .filter_map(|p| Some((p.number? as i64 - sel.number? as i64, p)))
                .filter(|(d, _)| d.signum() == dir)
                .min_by_key(|(d, _)| d.abs())
                .map(|(_, p)| p.clone())
        })
    }
}

async fn fetch_photos(st: State, b: (f64, f64, f64, f64)) {
    let (from, to) = (st.from.get_untracked(), st.to.get_untracked());
    let url = format!("/api/photos?west={}&south={}&east={}&north={}&from={from}&to={to}", b.0, b.1, b.2, b.3);
    st.status.set("Loading photos…".into());
    let res = gloo_net::http::Request::get(&url).send().await;
    match res {
        Ok(r) if r.ok() => match r.json::<PhotosResponse>().await {
            Ok(PhotosResponse { photos: new, pending }) => {
                // The year range may have changed while we were waiting.
                if (from, to) != (st.from.get_untracked(), st.to.get_untracked()) {
                    return;
                }
                st.photos.update(|ps| {
                    let mut by_id: HashMap<String, Photo> = ps.drain(..).map(|p| (p.id.clone(), p)).collect();
                    for p in new {
                        by_id.insert(p.id.clone(), p);
                    }
                    *ps = by_id.into_values().collect();
                    ps.sort_by(|a, b| (a.year, &a.strip, a.number).cmp(&(b.year, &b.strip, b.number)));
                });
                if pending > 0 {
                    // Footprints of untrimmed images are square until the server knows their shape.
                    st.status.set(format!("Preparing {pending} images…"));
                    set_timeout(move || spawn_local(fetch_photos(st, b)), PENDING_RETRY);
                } else {
                    st.status.set(String::new());
                }
            }
            Err(e) => st.status.set(format!("Bad response: {e}")),
        },
        Ok(r) => st.status.set(r.text().await.unwrap_or_else(|_| format!("HTTP {}", r.status()))),
        Err(e) => st.status.set(format!("Request failed: {e}")),
    }
}

fn load_view(st: State, mv: &MapView) {
    // Individual photos are a tool of the detailed panel only.
    if !st.advanced.get_untracked() {
        return;
    }
    if mv.map.get_zoom() < MIN_LOAD_ZOOM {
        st.status.set("Zoom in to load photos".into());
        return;
    }
    let b = mv.bounds();
    spawn_local(fetch_photos(st, (b.west(), b.south(), b.east(), b.north())));
}

/// Nearest photo centre to a clicked point, if the click is inside its footprint (roughly).
fn pick(st: &State, lon: f64, lat: f64) -> Option<String> {
    let (e, n) = sweref::to_grid(lon, lat);
    let scale = st.scale.get_untracked();
    st.photos.with_untracked(|ps| {
        ps.iter()
            .filter(|p| p.fit != Fit::Excluded)
            .map(|p| ((p.e - e).hypot(p.n - n), p))
            .filter(|(d, p)| *d < p.side_m * scale * 0.6)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, p)| p.id.clone())
    })
}

/// Fetches a few tiles of an orthophoto layer; if every one fails with an HTTP error (the
/// source answers 401/403/404/5xx), the layer is reported as failing.
async fn probe_ortho(key: String, urls: Vec<String>) {
    let mut statuses = Vec::new();
    for url in &urls {
        match gloo_net::http::Request::get(url).send().await {
            Ok(r) if r.ok() => return,
            Ok(r) => statuses.push(r.status()),
            // A network error may be passing trouble; the tile-error count covers that.
            Err(_) => return,
        }
    }
    let list = statuses.iter().map(u16::to_string).collect::<Vec<_>>().join(", ");
    mapview::report_ortho_failing(&key, format!("its tiles answer HTTP {list}"));
}

fn setup_map(st: State, loaded: RwSignal<bool>) -> Rc<MapView> {
    // An orthophoto year whose tiles keep failing is taken out of the pickers (and a side
    // showing it goes back to its default), so the page never shows a broken map.
    mapview::on_ortho_failing(move |key, why| {
        web_sys::console::warn_1(&format!("{key}: {why}; hiding it from the map choices").into());
        st.ortho_failed.update(|f| {
            f.insert(key.to_string());
        });
        if st.left.get_untracked() == key {
            let first = st.areas.with_untracked(|a| a.first().map(|a| format!("s:{}", a.name)));
            st.left.set(first.unwrap_or_else(|| Basemap::Osm.key().to_string()));
        }
        if st.right.get_untracked() == key {
            st.right.set(Basemap::Satellite.key().to_string());
        }
    });
    let (center, zoom) = remember::start_view().unwrap_or((START, START_ZOOM));
    let mv = Rc::new(MapView::new("map", center, zoom));
    // When an orthophoto year is picked on either side, check that it still answers.
    let probed = StoredValue::new(std::collections::HashSet::<String>::new());
    let m = mv.clone();
    Effect::new(move |_| {
        for key in [st.left.get(), st.right.get()] {
            let b = Basemap::from_key(&key);
            if !b.is_ortho() || !probed.try_update_value(|p| p.insert(key.clone())).unwrap_or(false) {
                continue;
            }
            let c = m.map.get_center();
            let urls = mapview::ortho_probe_urls(b, c.lng(), c.lat(), m.map.get_zoom());
            spawn_local(probe_ortho(key, urls));
        }
    });

    let on = |event: &str, f: Box<dyn FnMut(wasm_bindgen::JsValue)>| {
        let c = Closure::wrap(f);
        mv.map.on(event, c.as_ref().unchecked_ref());
        c.forget();
    };

    let m = mv.clone();
    on("load", Box::new(move |_| {
        m.init_layers();
        st.zoom.set(m.map.get_zoom());
        st.lat.set(m.map.get_center().lat());
        loaded.set(true);
        load_view(st, &m);
    }));
    let m = mv.clone();
    let mr = mv.clone();
    on("render", Box::new(move |_| mr.redraw_sharpened()));
    let mc = mv.clone();
    on("move", Box::new(move |_| mc.sync_compare()));
    let mz = mv.clone();
    on("moveend", Box::new(move |_| {
        let c = mz.map.get_center();
        st.zoom.set(mz.map.get_zoom());
        st.lat.set(c.lat());
        remember::save_view(mz.map.get_zoom(), c.lat(), c.lng());
    }));
    on("moveend", Box::new(move |_| {
        st.view_rev.update(|v| *v += 1);
        load_view(st, &m);
    }));
    on("click", Box::new(move |ev| {
        // A tap on a point-of-interest pin or dot is for it.
        if pois::handled_click(&ev) {
            return;
        }
        let ev = ev.unchecked_into::<maplibre::MapMouseEvent>();
        let ll = ev.lng_lat();
        if st.advanced.get_untracked() {
            st.selected.set(pick(&st, ll.lng(), ll.lat()));
            return;
        }
        // The original photos are offered by right-click (`offer_photos`), not on a click.
    }));
    coords::attach(&mv.map, Rc::new(move |shown, x, lon, lat| spawn_local(offer_photos(st, shown, x, lon, lat))));
    mv
}

/// The basemap a map key ("s:<area>") is drawn over, if its maps.json entry names one.
fn underlay(st: State, key: &str) -> Option<Basemap> {
    let name = key.strip_prefix("s:")?;
    st.areas.with(|areas| areas.iter().find(|a| a.name == name)?.underlay.as_deref().map(Basemap::from_key))
}

/// `ai`: upscale past the native zoom where the map has a model (AI is supported and on).
fn stitched_layer(a: &StitchedArea, ai: bool) -> StitchedLayer {
    if let (true, Some(tiles), Some(u)) = (ai, &a.tiles, &a.upscale) {
        return StitchedLayer {
            url: aisr::tile_url(tiles, a.meta.maxzoom, &u.model),
            bounds: a.meta.bounds,
            minzoom: a.meta.minzoom,
            maxzoom: u.maxzoom.clamp(a.meta.maxzoom, a.meta.maxzoom + aisr::LEVELS),
            attribution: a.attribution.clone(),
        };
    }
    StitchedLayer {
        url: a.tiles.clone().unwrap_or_else(|| {
            format!(
                "{}/api/stitched/{}/{{z}}/{{x}}/{{y}}.png?v={}",
                window().location().origin().unwrap_or_default(),
                js_sys::encode_uri_component(&a.name),
                a.version
            )
        }),
        bounds: a.meta.bounds,
        minzoom: a.meta.minzoom,
        maxzoom: a.meta.maxzoom,
        attribution: a.attribution.clone(),
    }
}

fn step_modal(st: State, dir: i64) {
    st.modal.update(|m| {
        if let Some((photos, i)) = m {
            *i = (*i as i64 + dir).rem_euclid(photos.len() as i64) as usize;
        }
    });
}

/// The photo viewer: the Lantmäteriet photo behind a clicked point, with the point marked.
/// A place found by the search.
#[derive(Clone, serde::Deserialize)]
struct Place {
    display_name: String,
    /// south, north, west, east (as strings).
    boundingbox: [String; 4],
}

impl Place {
    /// "Hönö, Öckerö kommun" from the long display name.
    fn short_name(&self) -> String {
        self.display_name.split(", ").take(3).collect::<Vec<_>>().join(", ")
    }

    fn bounds(&self) -> Option<[f64; 4]> {
        let v: Vec<f64> = self.boundingbox.iter().filter_map(|s| s.parse().ok()).collect();
        (v.len() == 4).then(|| [v[2], v[0], v[3], v[1]])
    }
}

/// Searches Swedish place names with OpenStreetMap's Nominatim (works from any site, no key;
/// its usage policy asks for searches on demand, not on every keystroke). Västra Götaland first.
async fn search_place(st: State, go: impl Fn(&Place) + 'static) {
    let q = st.search_text.get_untracked().trim().to_string();
    if q.is_empty() {
        return;
    }
    st.search_msg.set("Söker…".into());
    st.search_hits.set(Vec::new());
    let url = format!(
        "https://nominatim.openstreetmap.org/search?format=jsonv2&countrycodes=se&accept-language=sv&limit=6&viewbox=10.9,59.3,14.9,57.1&q={}",
        js_sys::encode_uri_component(&q)
    );
    match gloo_net::http::Request::get(&url).send().await {
        Ok(r) if r.ok() => match r.json::<Vec<Place>>().await.map(|mut places| {
            // Same name twice (e.g. an island and its village) would only confuse; keep the first.
            let mut seen = std::collections::HashSet::new();
            places.retain(|p| seen.insert(p.short_name()));
            places
        }) {
            Ok(places) if places.is_empty() => st.search_msg.set(format!("Hittade inget som heter \"{q}\".")),
            Ok(places) if places.len() == 1 => {
                st.search_msg.set(String::new());
                go(&places[0]);
            }
            Ok(places) => {
                st.search_msg.set("Välj en plats:".into());
                st.search_hits.set(places);
            }
            Err(_) => st.search_msg.set("Sökningen misslyckades.".into()),
        },
        _ => st.search_msg.set("Sökningen misslyckades. Försök igen.".into()),
    }
}

const AI_KEY: &str = "ai-upscale";

/// The remembered "Skarpare bild (AI)" choice; on unless switched off before.
fn ai_choice() -> bool {
    let storage = web_sys::window().and_then(|w| w.local_storage().ok().flatten());
    storage.and_then(|s| s.get_item(AI_KEY).ok().flatten()).is_none_or(|v| v != "0")
}

fn remember_ai_choice(on: bool) {
    if let Some(s) = window().local_storage().ok().flatten() {
        let _ = s.set_item(AI_KEY, if on { "1" } else { "0" });
    }
}

/// The upscaling model of a stitched map shown on either side, if any.
fn shown_upscale_model(st: State) -> Option<String> {
    let (left, right) = (st.left.get(), st.right.get());
    let right = if st.compare.get() { right } else { String::new() };
    st.areas.with(|areas| {
        [left, right].iter().filter_map(|k| k.strip_prefix("s:")).find_map(|name| {
            areas.iter().find(|a| a.name == name).and_then(|a| a.upscale.as_ref()).map(|u| u.model.clone())
        })
    })
}

const HELP_SEEN_KEY: &str = "help-seen";

/// Whether this browser has seen the help before (missing storage counts as seen, so the
/// help never pops up on every visit where storage is blocked).
fn help_seen() -> bool {
    let storage = window().local_storage().ok().flatten();
    storage.is_none_or(|s| s.get_item(HELP_SEEN_KEY).ok().flatten().is_some())
}

fn mark_help_seen() {
    if let Some(s) = window().local_storage().ok().flatten() {
        let _ = s.set_item(HELP_SEEN_KEY, "1");
    }
}

/// Plain-language help for every basic feature.
fn help_modal(open: RwSignal<bool>) -> impl IntoView {
    let close = move || {
        mark_help_seen();
        open.set(false);
    };
    move || {
        open.get().then(|| view! {
            <div class="modal-backdrop" on:click=move |_| close()>
                <div class="modal help" on:click=|e| e.stop_propagation()>
                    <div class="modal-head">
                        <h2>"Så här fungerar kartan"</h2>
                        <button class="big-close" on:click=move |_| close()>"Stäng ✕"</button>
                    </div>
                    <div class="help-body">
                        <section>
                            <h3>"🔍 Flytta och zooma"</h3>
                            <p>"Dra i kartan med musen (eller fingret) för att flytta den. Zooma med knapparna "
                               <b>"+"</b>" och "<b>"−"</b>" uppe till höger, med musens hjul, eller genom att nypa med två fingrar."</p>
                        </section>
                        <section>
                            <h3>"📍 Sök en plats"</h3>
                            <p>"Skriv ett ortnamn i sökrutan, till exempel "<i>"Hönö"</i>", och tryck på "<b>"Sök"</b>
                               " (eller Enter). Kartan flyttar sig dit. Finns flera platser med samma namn får du välja i en lista."</p>
                            <p>"Vill du veta koordinaterna för en plats? Högerklicka där (eller håll fingret stilla på kartan en stund). "
                               "Tryck på "<b>"Kopiera"</b>" för att kopiera dem."</p>
                        </section>
                        <section>
                            <h3>"⟷ Jämför två kartor"</h3>
                            <p>"Skärmen visar två kartor sida vid sida. Dra i den "<b>"vita linjen"</b>
                               " (eller den runda knappen på den) åt vänster eller höger för att se mer av den ena eller den andra kartan."</p>
                            <p>"Vill du bara se en karta, tryck på den gula knappen "<b>"Visa en karta"</b>
                               ". Tryck på "<b>"Jämför två kartor"</b>" för att få tillbaka båda."</p>
                        </section>
                        <section>
                            <h3>"🗺 Välj vilka kartor som visas"</h3>
                            <p>"Rutorna "<b>"Vänster"</b>" och "<b>"Höger"</b>" högst upp bestämmer vad varje sida visar:"</p>
                            <ul>
                                <li><b>"Flygfoto 1929–35"</b>" – kusten som den såg ut för nästan hundra år sedan, sammansatt av drygt 11 000 flygbilder."</li>
                                <li><b>"Flygfoto 1956–64"</b>", "<b>"1971–76"</b>", "<b>"1995"</b>", "<b>"2001"</b>" och "<b>"2005"</b>
                                    " – Lantmäteriets flygfoton från de åren, för hela Sverige. Alla år finns inte överallt; "
                                    "färgbilderna från 2005 finns till exempel bara för vissa områden (här: Tjörn och söderut)."</li>
                                <li><b>"Flygfoto idag"</b>" – dagens satellitbild."</li>
                                <li><b>"Karta idag"</b>" – en vanlig karta med vägar och ortnamn."</li>
                            </ul>
                        </section>
                        <section>
                            <h3>"📷 Se originalbilden"</h3>
                            <p>"Högerklicka på "<b>"Flygfoto 1929–35"</b>" (eller håll fingret stilla på kartan en stund) och tryck på "
                               <b>"Visa flygbilden härifrån"</b>". Då öppnas Lantmäteriets originalbild från den platsen, "
                               "och en "<b>"röd ring"</b>" visar var du klickade."</p>
                            <p>"Ofta finns flera bilder av samma plats. Bläddra mellan dem med "<b>"Föregående bild"</b>" och "
                               <b>"Nästa bild"</b>". Stäng med "<b>"Stäng"</b>" eller genom att klicka utanför bilden."</p>
                        </section>
                        <section>
                            <h3>"📌 Nålar med berättelser och gamla bilder"</h3>
                            <p>"De runda nålarna på kartan är platser med en historia: skeppsvrak, sägner, gamla fotografier, kyrkor, fyrar, "
                               "broar och färjor. Tryck på en nål för att läsa mer och se bilden. En ring med en siffra betyder att flera nålar ligger nära varandra – tryck på den så zoomar kartan in."</p>
                            <p>"Med knappen "<b>"⚙ Inställningar"</b>" längst ner till vänster väljer du vilka sorters nålar som visas, eller stänger av dem helt. "
                               "Där kan du också slå på "<b>"Fornlämningar (alla)"</b>": små färgade prickar för alla kända fornlämningar från Riksantikvarieämbetet. De syns när du zoomar in, och du kan trycka på dem."</p>
                        </section>
                        <section>
                            <h3>"✨ Skarpare bild (AI)"</h3>
                            <p>"När rutan "<b>"Skarpare bild (AI)"</b>" är ikryssad gör datorn bilderna från 1929–35 skarpare när du zoomar in riktigt nära; "
                               "ta bort krysset för att se bilderna precis som de är (rutan visas bara om din webbläsare klarar det)."</p>
                        </section>
                        <section>
                            <h3>"ℹ Om bilderna"</h3>
                            <p>"Flygbilderna från 1929–35 kommer från Lantmäteriet och togs med handhållna kameror och glasplåtar. "
                               "De har pusslats ihop till en karta och stämmer med verkligheten på ungefär 10–20 meter när. "
                               "Vissa bilder saknas eller var för skadade för att användas; där blir det luckor."</p>
                            <p class="muted">"Flygbilder 1929–35 och historiska ortofoton © Lantmäteriet. Satellitbild © Esri. Karta © OpenStreetMap."</p>
                        </section>
                    </div>
                    <button class="big-close help-done" on:click=move |_| close()>"Jag förstår, stäng"</button>
                </div>
            </div>
        })
    }
}

fn photo_modal(st: State) -> impl IntoView {
    move || {
        st.modal.get().map(|(photos, i)| {
            let PhotoAt { photo: p, x, y } = photos[i].clone();
            let n = photos.len();
            let scan = p.image.as_deref().map(site_url);
            let original = scan.clone().unwrap_or_else(|| lantmateriet_preview(&p.id));
            let heading = p.title.clone().unwrap_or_else(|| format!("Flygfoto från {}", p.year));
            let alt = p.title.clone().unwrap_or_else(|| format!("Flygfoto {}", p.id));
            let link = p.link.clone();
            // Show the original cropped to the trimmed area the map uses, so the marker fits.
            let [cx, cy, cw, ch] = p.crop.map(|v| v as f64);
            let ow = p.orig[0] as f64;
            let (mx, my) = (x / cw * 100.0, y / ch * 100.0);
            let frame_style = format!("aspect-ratio: {cw} / {ch}; width: min(100%, calc((100vh - 260px) * {cw} / {ch}))");
            let img_style = format!("width: {:.3}%; left: {:.3}%; top: {:.3}%", ow / cw * 100.0, -cx / cw * 100.0, -cy / ch * 100.0);
            view! {
                <div class="modal-backdrop" on:click=move |_| st.modal.set(None)>
                    <div class="modal" on:click=|e| e.stop_propagation()>
                        <div class="modal-head">
                            <h2>{heading}</h2>
                            <button class="big-close" on:click=move |_| st.modal.set(None)>"Stäng ✕"</button>
                        </div>
                        <div class="modal-photo" style=frame_style>
                            <img src=original.clone() style=img_style alt=alt />
                            <span class="marker" style:left=format!("{mx:.2}%") style:top=format!("{my:.2}%") title="Här klickade du"></span>
                        </div>
                        <div class="modal-foot">
                            {(n > 1).then(|| view! {
                                <button class="big-nav" on:click=move |_| step_modal(st, -1)>"◀ Föregående bild"</button>
                                <span class="count">{format!("Bild {} av {}", i + 1, n)}</span>
                                <button class="big-nav" on:click=move |_| step_modal(st, 1)>"Nästa bild ▶"</button>
                            })}
                        </div>
                        {match scan {
                            None => view! {
                                <p class="modal-meta">
                                    "Den röda ringen visar var du klickade. Bild "{p.id.clone()}" © Lantmäteriet. "
                                    <a href=original target="_blank">"Visa hela originalbilden"</a>
                                </p>
                            }.into_any(),
                            Some(scan) => view! {
                                <p class="modal-meta">
                                    "Den röda ringen visar ungefär var du klickade. Lantmäteriet, Historiska kartor. "
                                    <a href=scan target="_blank">"Visa kartan i full storlek"</a>
                                    {link.map(|l| view! { " · " <a href=l target="_blank" rel="noopener">"Visa hos Lantmäteriet"</a> })}
                                </p>
                            }.into_any(),
                        }}
                    </div>
                </div>
            }
        })
    }
}

#[component]
fn App() -> impl IntoView {
    let st = State::new();
    let map: StoredValue<Option<Rc<MapView>>, LocalStorage> = StoredValue::new_local(None);
    let loaded = RwSignal::new(false);
    // The published site has a maps.json; otherwise talk to the local server.
    let config_ready = RwSignal::new(false);
    // The help opens by itself on the first visit.
    let help_open = RwSignal::new(!help_seen());
    // Pins with stories and old photos (published site only).
    let pois = pois::Pois::new();
    pois.load(site_url(""));
    spawn_local(async move {
        if !load_site_config(st).await {
            spawn_local(load_rotations(st));
            spawn_local(load_stitched(st));
            spawn_local(load_skip(st));
            if let Ok(r) = gloo_net::http::Request::get("/api/ortho").send().await
                && let Ok(v) = r.json::<serde_json::Value>().await
            {
                st.ortho_available.set(v["available"].as_bool().unwrap_or(false));
            }
        }
        config_ready.set(true);
    });

    // Remember the maps and the divider for the next visit (once the published site's own
    // choices are in, so the defaults never overwrite them).
    Effect::new(move |_| {
        let (left, right, compare, split) = (st.left.get(), st.right.get(), st.compare.get(), st.compare_x.get());
        if st.published.get() && !st.dragging.get() {
            remember::save_maps(&left, &right);
            remember::save_compare(compare, split);
        }
    });

    // The map is created once the basemap sources are known (static tiles or the server's proxy).
    Effect::new(move |_| {
        if config_ready.get() && map.with_value(Option::is_none) {
            map.set_value(Some(setup_map(st, loaded)));
            map.with_value(|m| m.as_ref().map(|m| pois.attach(&m.map)));
            // Phones: when the keyboard or browser bars come and go the visible area changes;
            // undo any page scroll and fit the maps again so no gray area is left behind.
            let refit = Closure::<dyn Fn()>::new(move || {
                window().scroll_to_with_x_and_y(0.0, 0.0);
                map.with_value(|m| m.as_ref().map(|m| m.resize()));
            });
            if let Some(v) = window().visual_viewport() {
                let _ = v.add_event_listener_with_callback("resize", refit.as_ref().unchecked_ref());
            }
            let _ = window().add_event_listener_with_callback("resize", refit.as_ref().unchecked_ref());
            refit.forget();
        }
    });

    Effect::new(move |_| {
        let _ = st.view_rev.get();
        if !loaded.get() {
            return;
        }
        let rotations = st.rotations.get();
        let selected = st.selected.get();
        st.photos.with(|photos| {
            let scene = Scene {
                photos,
                scale: st.scale.get(),
                rotations: &rotations,
                selected: selected.as_deref(),
                opacity: st.opacity.get(),
                solo: st.solo.get(),
                mosaic: st.mosaic.get() || st.stitched.with(Option::is_some),
                outlines: st.outlines.get(),
            };
            map.with_value(|m| m.as_ref().map(|m| m.render(&scene)));
        });
    });

    Effect::new(move |_| {
        let url = st.mosaic.get().then(|| {
            format!(
                "{}/api/mosaic/{{z}}/{{x}}/{{y}}.png?from={}&to={}&scale={:.3}&v={}",
                window().location().origin().unwrap_or_default(),
                st.from.get(),
                st.to.get(),
                st.scale_committed.get(),
                st.mosaic_rev.get()
            )
        });
        if loaded.get() {
            map.with_value(|m| m.as_ref().map(|m| m.set_mosaic(url.as_deref(), st.opacity.get_untracked())));
        }
    });

    Effect::new(move |_| {
        let ai = st.ai_ok.get() && st.ai_on.get();
        let layer = st.stitched_area().as_ref().map(|a| stitched_layer(a, ai));
        if loaded.get() {
            map.with_value(|m| m.as_ref().map(|m| m.set_stitched(layer.as_ref(), st.opacity.get_untracked())));
        }
    });

    // The left side is the main map: a stitched map on its own, or a basemap.
    Effect::new(move |_| {
        let left = st.left.get();
        if left.is_empty() {
            return;
        }
        match left.strip_prefix("s:") {
            Some(_) => {
                st.set_layer(&left);
                st.basemap.set(underlay(st, &left));
            }
            None => {
                st.set_layer("none");
                st.basemap.set(Some(Basemap::from_key(&left)));
            }
        }
    });

    // The right side is the comparison map.
    Effect::new(move |_| {
        let (on, right, x) = (st.compare.get(), st.right.get(), st.compare_x.get());
        let ai = st.ai_ok.get() && st.ai_on.get();
        let (base, stitched) = match right.strip_prefix("s:") {
            Some(name) => (underlay(st, &right), st.areas.with(|areas| areas.iter().find(|a| a.name == name).map(|a| stitched_layer(a, ai)))),
            None => (Some(Basemap::from_key(&right)), None),
        };
        if loaded.get() {
            map.with_value(|m| m.as_ref().map(|m| m.set_compare(on, base, stitched.as_ref(), x)));
        }
    });
    // AI upscaling is checked once, in the background after the map has loaded, when a map
    // with a model is first shown; the "Skarpare bild" box appears only if it passes.
    let ai_checked = StoredValue::new(false);
    Effect::new(move |_| {
        let Some(model) = shown_upscale_model(st) else { return };
        if !loaded.get() || ai_checked.get_value() {
            return;
        }
        ai_checked.set_value(true);
        spawn_local(async move {
            aisr::idle().await;
            st.ai_ok.set(aisr::check(&model).await);
        });
    });

    // Opening the detailed panel loads the individual photos.
    Effect::new(move |_| {
        if st.advanced.get() && loaded.get_untracked() {
            map.with_value(|m| m.as_ref().map(|m| load_view(st, m)));
        }
    });
    let _drag = window_event_listener(ev::pointermove, move |e| {
        if st.dragging.get_untracked() {
            let w = window().inner_width().ok().and_then(|v| v.as_f64()).unwrap_or(1.0);
            st.compare_x.set((e.client_x() as f64 / w).clamp(0.0, 1.0));
        }
    });
    let dragged = RwSignal::new(false);
    let _drop = window_event_listener(ev::pointerup, move |_| {
        if st.dragging.get_untracked() {
            dragged.set(true);
        }
        st.dragging.set(false);
    });

    Effect::new(move |_| {
        let on = st.upscale.get();
        if loaded.get() {
            map.with_value(|m| m.as_ref().map(|m| m.set_upscale(on)));
        }
    });

    // Sharpening pass: on when zoomed in far, radius following the scan resolution on screen.
    Effect::new(move |_| {
        let on = st.sharpen.get() && st.zoom.get() >= SHARPEN_MIN_ZOOM;
        let (radius, amount) = (sharpen_sigma(st.zoom.get(), st.lat.get()), st.sharpen_amount.get());
        if loaded.get() {
            map.with_value(|m| m.as_ref().map(|m| m.set_sharpen(on, radius, amount)));
        }
    });

    Effect::new(move |_| {
        let b = st.basemap.get();
        if loaded.get() {
            map.with_value(|m| m.as_ref().map(|m| m.set_basemap(b)));
        }
    });
    Effect::new(move |_| {
        let t = st.terrain.get();
        if loaded.get() {
            map.with_value(|m| m.as_ref().map(|m| m.set_terrain(t)));
        }
    });

    let go = move |p: Option<Photo>| {
        if let Some(p) = p {
            map.with_value(|m| m.as_ref().map(|m| m.fly_to(&p)));
            st.selected.set(Some(p.id));
        }
    };
    let reload = move || {
        st.photos.set(Vec::new());
        st.selected.set(None);
        map.with_value(|m| m.as_ref().map(|m| load_view(st, m)));
    };

    let _keys = window_event_listener(ev::keydown, move |e| {
        let in_input = e
            .target()
            .and_then(|t| t.dyn_into::<web_sys::HtmlElement>().ok())
            .is_some_and(|el| el.tag_name() == "INPUT" || el.tag_name() == "SELECT");
        if in_input || e.ctrl_key() || e.meta_key() || e.alt_key() {
            return;
        }
        let rotate = |deg| {
            if let Some(p) = st.selected_photo() {
                st.rotate_strip(&p.strip, deg);
            }
        };
        match e.key().as_str() {
            "]" | "." => go(st.step(1)),
            "[" | "," => go(st.step(-1)),
            "r" => rotate(90.0),
            "R" => rotate(-90.0),
            "s" => st.solo.update(|v| *v = !*v),
            "o" => st.outlines.update(|v| *v = !*v),
            "Escape" => {
                st.modal.set(None);
                st.selected.set(None);
            }
            "ArrowRight" if st.modal.with_untracked(Option::is_some) => step_modal(st, 1),
            "ArrowLeft" if st.modal.with_untracked(Option::is_some) => step_modal(st, -1),
            _ => {}
        }
    });

    let summary = move || {
        st.photos.with(|ps| {
            let mut years: Vec<(u16, usize)> = Vec::new();
            for p in ps {
                match years.last_mut() {
                    Some((y, n)) if *y == p.year => *n += 1,
                    _ => years.push((p.year, 1)),
                }
            }
            let strips = ps.iter().map(|p| &p.strip).collect::<std::collections::HashSet<_>>().len();
            let per_year = years.iter().map(|(y, n)| format!("{y}: {n}")).collect::<Vec<_>>().join(" · ");
            let excluded = ps.iter().filter(|p| p.fit == Fit::Excluded).count();
            let left_out = if excluded > 0 { format!(" {excluded} left out by the stitcher (placement uncertain).") } else { String::new() };
            format!("{} photos in {strips} strips. {per_year}.{left_out}", ps.len())
        })
    };

    let num = |ev: &ev::Event| event_target_value(ev).parse::<f64>().ok();

    view! {
        <div id="map"></div>
        {move || st.compare.get().then(|| view! {
            <div class="compare-divider" style:left=move || format!("{:.3}%", st.compare_x.get() * 100.0)
                on:pointerdown=move |e| { e.prevent_default(); st.dragging.set(true); }>
                <span class="compare-handle" title="Dra för att jämföra">"⟷"</span>
            </div>
        })}

        // The simple view: one big map picker per side and one button.
        // Place search, top centre.
        {
            let go = move |p: &Place| {
                if let Some(b) = p.bounds() {
                    map.with_value(|m| m.as_ref().map(|m| m.fit_bounds(b)));
                }
                st.search_hits.set(Vec::new());
                st.search_msg.set(String::new());
            };
            view! {
                <form class="search" on:submit=move |e| {
                    e.prevent_default();
                    // Closes the phone's keyboard so the map gets the whole screen back.
                    if let Some(el) = document().active_element().and_then(|el| el.dyn_into::<web_sys::HtmlElement>().ok()) {
                        let _ = el.blur();
                    }
                    spawn_local(search_place(st, go));
                }>
                    <input type="search" class="search-input" placeholder="Sök plats, t.ex. Hönö"
                        aria-label="Sök plats"
                        prop:value=move || st.search_text.get()
                        on:input=move |e| st.search_text.set(event_target_value(&e)) />
                    <button type="submit" class="search-button">"Sök"</button>
                    {move || (!st.search_msg.get().is_empty() || !st.search_hits.get().is_empty()).then(|| view! {
                        <div class="search-results">
                            <p class="search-msg">{move || st.search_msg.get()}</p>
                            {move || st.search_hits.get().into_iter().map(|p| {
                                let name = p.short_name();
                                view! { <button type="button" class="search-hit" on:click=move |_| go(&p)>{name}</button> }
                            }).collect_view()}
                        </div>
                    })}
                </form>
            }
        }

        <div class="pick pick-left">
            {move || st.compare.get().then(|| view! { <span class="pick-label">"Vänster"</span> })}
            {source_picker(st, st.left, "big-select")}
            {move || (st.ai_ok.get() && shown_upscale_model(st).is_some()).then(|| view! {
                <label class="ai-toggle">
                    <input type="checkbox" prop:checked=move || st.ai_on.get()
                        on:change=move |ev| {
                            let on = event_target_checked(&ev);
                            remember_ai_choice(on);
                            st.ai_on.set(on);
                        } />
                    "Skarpare bild (AI)"
                </label>
            })}
        </div>
        {move || st.compare.get().then(|| view! {
            <div class="pick pick-right">
                <span class="pick-label">"Höger"</span>
                {source_picker(st, st.right, "big-select")}
            </div>
        })}
        <button class="big-button compare-toggle" on:click=move |_| st.compare.update(|c| *c = !*c)>
            {move || if st.compare.get() { "Visa en karta" } else { "Jämför två kartor" }}
        </button>
        // Shown until the divider has been dragged once.
        {move || (st.compare.get() && !dragged.get()).then(|| view! {
            <p class="hint">"Dra i den vita linjen för att jämföra"</p>
        })}
        {photo_modal(st)}
        {credits(st)}
        <button class="help-button" on:click=move |_| help_open.set(true)>"? Hjälp"</button>
        {help_modal(help_open)}
        {pois.view()}
        // The detailed panel needs the local server.
        <Show when=move || !st.published.get()>
            <button class="gear" title="Fler inställningar" on:click=move |_| st.advanced.update(|a| *a = !*a)>"⚙"</button>
        </Show>

        <Show when=move || st.advanced.get()>
        <aside class="panel">
            <h1>"Historiska flygbilder"</h1>
            <div class="row">
                <label>"Years"</label>
                <input type="number" min="1900" max="2030" prop:value=move || st.from.get()
                    on:change=move |ev| { if let Some(v) = num(&ev) { st.from.set(v as u16); reload(); } } />
                <span>"–"</span>
                <input type="number" min="1900" max="2030" prop:value=move || st.to.get()
                    on:change=move |ev| { if let Some(v) = num(&ev) { st.to.set(v as u16); reload(); } } />
            </div>
            <p class="muted">{summary}</p>
            <p class="status">{move || st.status.get()}</p>

            <div class="row">
                <label>"Opacity"</label>
                <input type="range" min="0" max="1" step="0.05" prop:value=move || st.opacity.get()
                    on:input=move |ev| { if let Some(v) = num(&ev) { st.opacity.set(v) } } />
            </div>
            <div class="row">
                <label>"Footprint"</label>
                <input type="range" min="0.5" max="1.6" step="0.01" prop:value=move || st.scale.get()
                    on:input=move |ev| { if let Some(v) = num(&ev) { st.scale.set(v) } }
                    on:change=move |ev| { if let Some(v) = num(&ev) { st.scale_committed.set(v) } } />
                <span class="val">{move || format!("{:.0}%", st.scale.get() * 100.0)}</span>
            </div>
            <div class="row">
                <label>"Layer"</label>
                <select prop:value=move || st.layer() on:change=move |ev| st.set_layer(&event_target_value(&ev))>
                    <option value="mosaic">"Live mosaic"</option>
                    {move || st.areas.get().into_iter().map(|a| {
                        let title = format!("{} photos, zoom {}–{}", a.meta.photos, a.meta.minzoom, a.meta.maxzoom);
                        view! { <option value=format!("s:{}", a.name) title=title>{format!("Stitched: {}", a.name)}</option> }
                    }).collect_view()}
                    <option value="none">"None"</option>
                </select>
                {move || st.stitched_area().map(|a| view! {
                    <button title="Zoom to the stitched area"
                        on:click=move |_| { map.with_value(|m| m.as_ref().map(|m| m.fit_bounds(a.meta.bounds))); }>"Zoom to"</button>
                })}
            </div>
            <div class="row toggles">
                <label><input type="checkbox" prop:checked=move || st.outlines.get()
                    on:change=move |ev| st.outlines.set(event_target_checked(&ev)) />" Outlines"</label>
                <label><input type="checkbox" prop:checked=move || st.solo.get()
                    on:change=move |ev| st.solo.set(event_target_checked(&ev)) />" Solo"</label>
                <label><input type="checkbox" prop:checked=move || st.terrain.get()
                    on:change=move |ev| st.terrain.set(event_target_checked(&ev)) />" 3D"</label>

                <label title="Sharpen the map when zoomed in far (zoom 14+)"><input type="checkbox" prop:checked=move || st.sharpen.get()
                    on:change=move |ev| st.sharpen.set(event_target_checked(&ev)) />" Sharpen"</label>
                <label title="Lanczos upscaling of the photo layers when zoomed in past their resolution"><input type="checkbox" prop:checked=move || st.upscale.get()
                    on:change=move |ev| st.upscale.set(event_target_checked(&ev)) />" Lanczos"</label>
            </div>
            <div class="row">
                <label>"Basemap"</label>
                <select prop:value=move || st.basemap.get().map_or("", Basemap::key)
                    on:change=move |ev| st.basemap.set(Some(Basemap::from_key(&event_target_value(&ev))))>
                    {move || basemap_options(st)}
                </select>
            </div>
            <div class="row">
                <label>"Sharpness"</label>
                <input type="range" min="0" max="5" step="0.1" prop:value=move || st.sharpen_amount.get()
                    prop:disabled=move || !st.sharpen.get()
                    on:input=move |ev| { if let Some(v) = num(&ev) { st.sharpen_amount.set(v) } } />
            </div>

            {move || st.selected_photo().map(|p| {
                let strip = p.strip.clone();
                let s1 = strip.clone();
                let s2 = strip.clone();
                let s3 = strip.clone();
                let s4 = strip.clone();
                let rot = move || st.rotations.with(|r| r.get(&strip).copied().unwrap_or(0.0));
                let cam = p.camera.clone().unwrap_or_default();
                let url = image_url(&p.bild_id, false);
                let href = url.clone();
                view! {
                    <section class="selected">
                        <h2>{p.bild_id.clone()}" ("{p.year}")"</h2>
                        <a href=href target="_blank"><img src=url /></a>
                        <dl>
                            <dt>"Camera"</dt><dd>{cam.camera.clone().unwrap_or_default()}" "{cam.camera_type.clone().unwrap_or_default()}</dd>
                            <dt>"Film"</dt><dd>{cam.film.clone().unwrap_or_default()}</dd>
                            <dt>"Altitude"</dt><dd>{cam.altitude_m.map(|a| format!("{a:.0} m")).unwrap_or_default()}</dd>
                            <dt>"Focal length"</dt><dd>{cam.focal_mm.map(|f| format!("{f} mm")).unwrap_or_default()}</dd>
                            <dt>"Ground side"</dt><dd>{format!("≈ {:.0} m", p.side_m)}</dd>
                            <dt>"Rotation"</dt><dd>{format!("{:.0}° (flight {:.0}°)", p.rotation_deg, p.heading_deg)}</dd>
                            <dt>"Placement"</dt><dd>{match p.fit {
                                Fit::Stitched => "stitched to overlapping photos",
                                Fit::Excluded => "left out (placement uncertain)",
                                Fit::Matched => "matched to satellite imagery",
                                Fit::Interpolated => "interpolated from strip neighbours",
                                Fit::Estimated => "estimate (no match found)",
                                Fit::Pending => "estimate (registration running…)",
                            }}</dd>
                        </dl>
                        <div class="row">
                            <button on:click=move |_| go(st.step(-1)) title="Previous frame [">"◀ prev"</button>
                            <button on:click=move |_| go(st.step(1)) title="Next frame ]">"next ▶"</button>
                        </div>
                        <div class="row">
                            <label>"Strip rotation"</label>
                            <button on:click=move |_| st.rotate_strip(&s1, -90.0) title="R">"⟲ 90"</button>
                            <button on:click=move |_| st.rotate_strip(&s2, -1.0)>"−1°"</button>
                            <span class="val">{move || format!("{:.0}°", rot())}</span>
                            <button on:click=move |_| st.rotate_strip(&s3, 1.0)>"+1°"</button>
                            <button on:click=move |_| st.rotate_strip(&s4, 90.0) title="r">"⟳ 90"</button>
                        </div>
                        <button on:click=move |_| st.rotation_to_all()>"Use this rotation for all strips from "{p.year}</button>
                        {
                            let id = p.bild_id.clone();
                            view! {
                                <button class="danger" title="Leave this photo out of the stitched maps"
                                    on:click=move |_| spawn_local(set_skip(st, id.clone(), true))>"Skip this photo (bad image)"</button>
                            }
                        }
                    </section>
                }
            })}

            {move || {
                let skipped = st.skipped.get();
                (!skipped.is_empty()).then(|| view! {
                    <section class="skipped">
                        <h2>{format!("Skipped photos ({})", skipped.len())}</h2>
                        {skipped.into_iter().map(|e| {
                            let restore = e.bild_id.clone();
                            let reason = if e.reason == "manual" { "skipped by you".to_string() } else { format!("auto: {}", e.reason) };
                            let title = reason.clone();
                            view! {
                                <div class="row" title=title>
                                    <span>{e.bild_id}<br /><small class="muted">{reason}</small></span>
                                    <button title="Use this photo again"
                                        on:click=move |_| {
                                            spawn_local(set_skip(st, restore.clone(), false));
                                            reload();
                                        }>"Restore"</button>
                                </div>
                            }
                        }).collect_view()}
                    </section>
                })
            }}

            <p class="help">
                "Photos are matched against satellite imagery (coastlines, rock) in the background; outlines are green when matched, yellow when interpolated, red when only estimated. "
                "Layer: the live mosaic (zoom 11+) is built on the fly from the placements above; stitched layers are pre-rendered "
                "with the offline stitcher. Choose None to see individual photos. Click a footprint to select it. "<kbd>"["</kbd>" "<kbd>"]"</kbd>" step along the strip, "
                <kbd>"r"</kbd>" rotate the strip, "<kbd>"s"</kbd>" solo, "<kbd>"o"</kbd>" outlines. "
                "Right-drag to tilt. Photo placement is estimated from the exposure point, altitude and "
                "focal length, so expect errors of a few hundred metres."
            </p>
        </aside>
        </Show>
    }
}

fn main() {
    console_error_panic_hook::set_once();
    mount_to_body(App);
}
