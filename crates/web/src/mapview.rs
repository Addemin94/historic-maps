//! Owns the MapLibre map: base layers, footprint outlines and the photo image layers.

use crate::maplibre::{LngLatBounds, Map, NavigationControl, ScaleControl, js};
use common::{Fit, Photo, Placement, sweref};
use serde_json::{Value, json};
use crate::sharpen::{Grid, Sharpener};
use wasm_bindgen::{JsCast, JsValue, prelude::Closure};
use std::cell::Cell;
use std::rc::Rc;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
};

/// Photos are drawn as images only above this zoom (and only the nearest ones),
/// otherwise only outlines are shown.
const MIN_IMAGE_ZOOM: f64 = 10.5;
const MAX_IMAGES: usize = 60;

const OUTLINES: &str = "fp-line";
const MOSAIC: &str = "mosaic";
const STITCHED: &str = "stitched";

/// A pre-rendered stitched area (served from `/api/stitched/<area>/...`).
#[derive(Clone, Debug, PartialEq)]
pub struct StitchedLayer {
    /// Absolute tile URL template.
    pub url: String,
    /// west, south, east, north.
    pub bounds: [f64; 4],
    pub minzoom: u8,
    pub maxzoom: u8,
    pub attribution: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Basemap {
    Osm,
    Satellite,
    /// Lantmäteriet's historical orthophotos, reference year 1960 (flown ~1955–65).
    Ortho1960,
    /// Reference year 1975.
    Ortho1975,
    /// 1985–86 (our own archives only; the WMS never had it).
    Ortho1985,
    /// Lantmäteriet's 1995 and 2001 orthophotos (black and white) and 2005 (colour, only the
    /// southern part of the coast); published site only.
    Ortho1995,
    Ortho2001,
    Ortho2005,
}

impl Basemap {
    pub const ALL: [Basemap; 8] = [
        Basemap::Osm,
        Basemap::Satellite,
        Basemap::Ortho1960,
        Basemap::Ortho1975,
        Basemap::Ortho1985,
        Basemap::Ortho1995,
        Basemap::Ortho2001,
        Basemap::Ortho2005,
    ];

    /// Style layer id, also the value used in the UI.
    pub fn key(self) -> &'static str {
        match self {
            Basemap::Osm => "osm",
            Basemap::Satellite => "sat",
            Basemap::Ortho1960 => "ortho60",
            Basemap::Ortho1975 => "ortho75",
            Basemap::Ortho1985 => "ortho85",
            Basemap::Ortho1995 => "ortho95",
            Basemap::Ortho2001 => "ortho01",
            Basemap::Ortho2005 => "ortho05",
        }
    }

    /// The orthophoto's year(s) along our coast, e.g. "1995".
    pub fn year(self) -> Option<&'static str> {
        match self {
            Basemap::Ortho1960 => Some("1956–64"),
            Basemap::Ortho1975 => Some("1971–76"),
            Basemap::Ortho1985 => Some("1985"),
            Basemap::Ortho1995 => Some("1995"),
            Basemap::Ortho2001 => Some("2001"),
            Basemap::Ortho2005 => Some("2005"),
            Basemap::Osm | Basemap::Satellite => None,
        }
    }

    pub fn from_key(key: &str) -> Self {
        Self::ALL.into_iter().find(|b| b.key() == key).unwrap_or(Basemap::Osm)
    }

    pub fn label(self) -> &'static str {
        match self {
            Basemap::Osm => "OpenStreetMap",
            Basemap::Satellite => "Satellite (today)",
            Basemap::Ortho1960 => "Ortofoto 1956–64",
            Basemap::Ortho1975 => "Ortofoto 1971–76",
            Basemap::Ortho1985 => "Ortofoto 1985",
            Basemap::Ortho1995 => "Ortofoto 1995",
            Basemap::Ortho2001 => "Ortofoto 2001",
            Basemap::Ortho2005 => "Ortofoto 2005",
        }
    }

    /// A Lantmäteriet orthophoto (needs credentials: the server's or the published worker).
    pub fn is_ortho(self) -> bool {
        self.year().is_some()
    }

    /// Whether this map can be shown: on the published site if `maps.json` lists it, locally
    /// if the server has credentials (its proxy only offers 1960 and 1975).
    pub fn available(self, server_ortho: bool) -> bool {
        if !self.is_ortho() {
            return true;
        }
        if STATIC_ORTHO.with(|s| !s.borrow().is_empty()) {
            return STATIC_ORTHO.with(|s| s.borrow().contains_key(self.key()));
        }
        server_ortho && matches!(self, Basemap::Ortho1960 | Basemap::Ortho1975)
    }
}

/// Everything that decides how photos are drawn.
pub struct Scene<'a> {
    pub photos: &'a [Photo],
    pub scale: f64,
    pub rotations: &'a HashMap<String, f64>,
    pub selected: Option<&'a str>,
    pub opacity: f64,
    pub solo: bool,
    pub outlines: bool,
    /// With the mosaic (live or stitched) on, only the selected photo is drawn on its own.
    pub mosaic: bool,
}

impl Scene<'_> {
    pub fn corners(&self, p: &Photo) -> [[f64; 2]; 4] {
        // `rotation_deg` is already the final image rotation; only manual strip corrections add to it.
        let rot = self.rotations.get(&p.strip).copied().unwrap_or(0.0);
        Placement::new(p, self.scale, rot).corners_lonlat()
    }
}

pub struct MapView {
    pub map: Map,
    /// Photo ids that currently have an image layer, bottom to top.
    shown: RefCell<Vec<String>>,
    sharpener: Option<Sharpener>,
    /// Sharpening (enabled, radius in CSS px, amount), applied after every frame.
    sharpen: Cell<(bool, f64, f64)>,
    /// Lanczos upscaling of magnified photo tiles (user setting).
    upscale: Cell<bool>,
    /// Max zoom of the photo raster layers shown (mosaic, stitched), i.e. where magnification starts.
    mosaic_maxzoom: Cell<Option<u8>>,
    stitched_maxzoom: Cell<Option<u8>>,
    /// The stitched layer shown, so setting the same one again doesn't reload its tiles.
    stitched: RefCell<Option<StitchedLayer>>,
    /// Photo layers currently drawn nearest-neighbour (for the Lanczos pass).
    nearest: Cell<bool>,
    overlay_visible: Cell<bool>,
    compare_box: Option<web_sys::HtmlElement>,
    /// Basemap-only map shown right of the comparison divider.
    compare: RefCell<Option<(String, Map)>>,
}

/// A handle of its own on the same map (the extern type has no `Clone`).
fn own(map: &Map) -> Map {
    map.unchecked_ref::<JsValue>().clone().unchecked_into()
}

fn layer_id(photo_id: &str) -> String {
    format!("img-{photo_id}")
}

/// `trim` gives the scan without paper margin and plate frame, which is what footprints describe.
pub fn image_url(bild_id: &str, trim: bool) -> String {
    let origin = web_sys::window().and_then(|w| w.location().origin().ok()).unwrap_or_default();
    // The version busts browser caches (images are served as immutable) when trimming changes.
    let query = if trim { format!("?trim=true&v={}", common::TRIM_VERSION) } else { String::new() };
    format!("{origin}/api/img/{}{query}", js_sys::encode_uri_component(bild_id))
}

/// Base layers shared by the main map and the comparison map.
/// A pre-rendered tile set from the published site's `maps.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticTiles {
    /// Absolute tile URL template.
    pub url: String,
    pub tile_size: u32,
    pub bounds: [f64; 4],
    pub minzoom: u8,
    pub maxzoom: u8,
    pub attribution: String,
    /// The label `maps.json` gives, used when it states the exact flight years (our own
    /// archives); otherwise the built-in one.
    pub label: Option<String>,
}

thread_local! {
    /// On the published site the historical orthophotos are static tiles (no server proxy).
    static STATIC_ORTHO: RefCell<HashMap<&'static str, StaticTiles>> = Default::default();
    /// Told when an orthophoto layer's tiles keep failing: its key and why.
    static ORTHO_FAILING: RefCell<Option<FailingHook>> = Default::default();
    /// Consecutive tile errors per orthophoto layer, and the layers already reported.
    static ORTHO_ERRORS: RefCell<(HashMap<String, u32>, HashSet<String>)> = Default::default();
    /// Told about every new comparison map (to add the same overlays, see `pois`).
    static COMPARE_HOOK: RefCell<Option<Rc<dyn Fn(&Map)>>> = Default::default();
}

/// Calls `f` with each comparison map when it is created.
pub fn on_compare_map(f: impl Fn(&Map) + 'static) {
    COMPARE_HOOK.with(|c| *c.borrow_mut() = Some(Rc::new(f)));
}

type FailingHook = Rc<dyn Fn(&str, String)>;

/// Consecutive tile errors with an HTTP status (401/403/404/5xx: the source is gone or
/// broken) before an orthophoto layer counts as failing...
const FAILING_HTTP: u32 = 3;
/// ...and without one (network trouble, which may pass).
const FAILING_OTHER: u32 = 8;

/// Calls `f(key, why)` once per orthophoto layer whose tiles keep failing.
pub fn on_ortho_failing(f: impl Fn(&str, String) + 'static) {
    ORTHO_FAILING.with(|c| *c.borrow_mut() = Some(Rc::new(f)));
}

/// Counts an orthophoto layer's tile errors on `map` and resets the count when a tile loads.
fn watch_ortho(map: &Map) {
    let get = |v: &JsValue, k: &str| js_sys::Reflect::get(v, &k.into()).ok().filter(|v| !v.is_undefined() && !v.is_null());
    let source = move |e: &JsValue| get(e, "sourceId").and_then(|v| v.as_string()).filter(|s| s.starts_with("ortho"));
    let on_error = Closure::<dyn FnMut(JsValue)>::new(move |e: JsValue| {
        let Some(key) = source(&e) else { return };
        let status = get(&e, "error").and_then(|err| get(&err, "status")).and_then(|s| s.as_f64()).map(|s| s as u32);
        let failing = ORTHO_ERRORS.with(|c| {
            let (counts, reported) = &mut *c.borrow_mut();
            let n = counts.entry(key.clone()).or_default();
            *n += 1;
            let limit = if status.is_some_and(|s| s >= 400) { FAILING_HTTP } else { FAILING_OTHER };
            (*n >= limit && reported.insert(key.clone())).then_some(*n)
        });
        if let Some(n) = failing {
            let why = match status {
                Some(s) => format!("{n} tiles in a row failed with HTTP {s}"),
                None => format!("{n} tiles in a row failed to load"),
            };
            if let Some(f) = ORTHO_FAILING.with(|c| c.borrow().clone()) {
                f(&key, why);
            }
        }
    });
    let on_data = Closure::<dyn FnMut(JsValue)>::new(move |e: JsValue| {
        if let Some(key) = source(&e)
            && get(&e, "tile").is_some()
        {
            ORTHO_ERRORS.with(|c| c.borrow_mut().0.remove(&key));
        }
    });
    map.on("error", on_error.as_ref().unchecked_ref());
    map.on("sourcedata", on_data.as_ref().unchecked_ref());
    // The maps live as long as the page (comparison maps are few and short-lived).
    on_error.forget();
    on_data.forget();
}

/// Uses pre-rendered tiles for a historical basemap (`ortho60`/`ortho75`). Call before creating maps.
pub fn set_static_ortho(basemap: Basemap, tiles: StaticTiles) {
    STATIC_ORTHO.with(|s| s.borrow_mut().insert(basemap.key(), tiles));
}

/// `None`: no basemap at all, e.g. under the 1929–35 map (only it is shown, like the orthophotos).
fn base_style(basemap: Option<Basemap>) -> Value {
    let vis = |b: Basemap| if Some(b) == basemap { "visible" } else { "none" };
    let origin = web_sys::window().and_then(|w| w.location().origin().ok()).unwrap_or_default();
    let ortho = |b: Basemap| match STATIC_ORTHO.with(|s| s.borrow().get(b.key()).cloned()) {
        Some(t) => json!({
            "type": "raster", "tiles": [t.url], "tileSize": t.tile_size,
            "bounds": t.bounds, "minzoom": t.minzoom, "maxzoom": t.maxzoom, "attribution": t.attribution
        }),
        None => json!({
            "type": "raster",
            "tiles": [format!("{origin}/api/ortho/{}/{{z}}/{{x}}/{{y}}.jpg", &b.key()[5..])],
            "tileSize": 512, "maxzoom": 19,
            "attribution": "Historiska ortofoton © Lantmäteriet"
        }),
    };
    let mut style = json!({
            "version": 8,
            "sources": {
                "osm": {
                    "type": "raster",
                    "tiles": ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
                    "tileSize": 256, "maxzoom": 19,
                    "attribution": "© OpenStreetMap contributors"
                },
                "sat": {
                    "type": "raster",
                    "tiles": ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
                    // Esri has imagery to z18 here; z19 is a "Map data not yet available"
                    // placeholder, so stretch z18 instead.
                    "tileSize": 256, "maxzoom": 18,
                    "attribution": "Imagery © Esri"
                },
                "dem": {
                    "type": "raster-dem",
                    "tiles": ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
                    "encoding": "terrarium", "tileSize": 256, "maxzoom": 14
                }
            },
            "layers": [
                { "id": "osm", "type": "raster", "source": "osm", "layout": { "visibility": vis(Basemap::Osm) } },
                { "id": "sat", "type": "raster", "source": "sat", "layout": { "visibility": vis(Basemap::Satellite) } }
            ]
    });
    for b in Basemap::ALL.into_iter().filter(|b| b.is_ortho()) {
        style["sources"][b.key()] = ortho(b);
        if let Some(layers) = style["layers"].as_array_mut() {
            layers.push(json!({ "id": b.key(), "type": "raster", "source": b.key(), "layout": { "visibility": vis(b) } }));
        }
    }
    style
}

/// Reports an orthophoto layer as failing (once), e.g. after a failed probe.
pub fn report_ortho_failing(key: &str, why: String) {
    if ORTHO_ERRORS.with(|c| c.borrow_mut().1.insert(key.to_string()))
        && let Some(f) = ORTHO_FAILING.with(|c| c.borrow().clone())
    {
        f(key, why);
    }
}

/// URLs of three tiles of an orthophoto layer around `lon`, `lat` at about `zoom` (inside the
/// layer's zoom range), for checking the layer still answers: MapLibre treats a 404 tile as
/// simply missing and reports nothing.
pub fn ortho_probe_urls(b: Basemap, lon: f64, lat: f64, zoom: f64) -> Vec<String> {
    let origin = web_sys::window().and_then(|w| w.location().origin().ok()).unwrap_or_default();
    let (template, minzoom, maxzoom, tile_size) = match STATIC_ORTHO.with(|s| s.borrow().get(b.key()).cloned()) {
        Some(t) => (t.url, t.minzoom, t.maxzoom, t.tile_size),
        None => (format!("{origin}/api/ortho/{}/{{z}}/{{x}}/{{y}}.jpg", &b.key()[5..]), 8, 19, 512),
    };
    // MapLibre asks a 512 px source for one zoom level less than the view.
    let view = zoom.round() - if tile_size == 512 { 1.0 } else { 0.0 };
    let z = (view.max(f64::from(minzoom)).min(f64::from(maxzoom))) as u32;
    let n = f64::from(1u32 << z);
    let x = ((lon + 180.0) / 360.0 * n) as u32;
    let y = ((1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * n) as u32;
    [(x, y), (x + 1, y), (x, y + 1)]
        .map(|(x, y)| template.replace("{z}", &z.to_string()).replace("{x}", &x.to_string()).replace("{y}", &y.to_string()))
        .into()
}

/// The published orthophoto's label from `maps.json`, when it states the exact years.
pub fn static_label(b: Basemap) -> Option<String> {
    STATIC_ORTHO.with(|s| s.borrow().get(b.key()).and_then(|t| t.label.clone()))
}

/// The published orthophoto's credit line from `maps.json`.
pub fn static_attribution(b: Basemap) -> Option<String> {
    STATIC_ORTHO.with(|s| s.borrow().get(b.key()).map(|t| t.attribution.clone()))
}

/// Adds `layer` (the 1929–35 map or another stitched map) to a style, on top.
fn add_stitched(style: &mut Value, s: &StitchedLayer, opacity: f64) {
    style["sources"][STITCHED] = json!({
        "type": "raster", "tiles": [s.url], "tileSize": 256,
        "bounds": s.bounds, "minzoom": s.minzoom, "maxzoom": s.maxzoom,
        "attribution": s.attribution.clone().unwrap_or_default()
    });
    if let Some(layers) = style["layers"].as_array_mut() {
        layers.push(json!({ "id": STITCHED, "type": "raster", "source": STITCHED,
            "paint": { "raster-opacity": opacity, "raster-fade-duration": 0, "raster-resampling": "linear" } }));
    }
}

impl MapView {
    /// Starts with what the left side shows (`basemap` and `stitched`), so the first frame
    /// already draws the final layers.
    pub fn new(container: &str, center: [f64; 2], zoom: f64, basemap: Option<Basemap>, stitched: Option<&StitchedLayer>) -> Self {
        let mut style = base_style(basemap);
        if let Some(s) = stitched {
            add_stitched(&mut style, s, 1.0);
        }
        let map = Map::new(&js(&json!({
            "container": container,
            "style": style,
            "center": center,
            "zoom": zoom,
            "maxPitch": 80,
            // Keeps zoom/lat/lon in the URL (#z/lat/lon) so a view can be shared or reloaded.
            "hash": true,
            // The sharpening pass copies the canvas in the 'render' event, while the frame is
            // still in the drawing buffer, so it needn't be kept (which costs a copy per frame).
            "preserveDrawingBuffer": false,
            // Credits are drawn by the page, for both sides of the comparison.
            "attributionControl": false,
            // Right-click shows the spot's coordinates (`coords`) instead of turning the map.
            "dragRotate": false
        })));
        watch_ortho(&map);
        map.add_control(&NavigationControl::new(&js(&json!({ "visualizePitch": true }))), "top-right");
        map.add_control(&ScaleControl::new(&js(&json!({}))), "bottom-right");
        let sharpener = Sharpener::new(&map.get_canvas())
            .inspect_err(|e| web_sys::console::warn_2(&"sharpening unavailable:".into(), e))
            .ok();
        // Container for the side-by-side comparison map: above the photos, below the controls.
        let compare_box = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.create_element("div").ok())
            .and_then(|el| el.dyn_into::<web_sys::HtmlElement>().ok());
        if let (Some(el), Some(canvas_box)) = (&compare_box, map.get_canvas().parent_element()) {
            el.set_class_name("compare-map");
            let _ = canvas_box.after_with_node_1(el);
        }
        Self {
            map,
            shown: RefCell::new(Vec::new()),
            sharpener,
            sharpen: Cell::new((false, 1.0, 0.0)),
            upscale: Cell::new(false),
            mosaic_maxzoom: Cell::new(None),
            stitched_maxzoom: Cell::new(stitched.map(|l| l.maxzoom)),
            stitched: RefCell::new(stitched.cloned()),
            nearest: Cell::new(false),
            overlay_visible: Cell::new(false),
            compare_box,
            compare: RefCell::new(None),
        }
    }

    /// Shows today's imagery (`base`) right of `split` (0..1 of the width), the historic map left of it.
    /// `base` (plus the `stitched` layer, if any) is shown right of the divider.
    pub fn set_compare(&self, on: bool, base: Option<Basemap>, stitched: Option<&StitchedLayer>, split: f64) {
        let Some(el) = &self.compare_box else { return };
        let style = el.style();
        let _ = style.set_property("display", if on { "block" } else { "none" });
        let _ = style.set_property("clip-path", &format!("inset(0 0 0 {:.3}%)", split * 100.0));
        if !on {
            return;
        }
        // The comparison map is rebuilt whenever what it shows changes.
        let key = format!("{}|{}", base.map_or("none", Basemap::key), stitched.map_or("", |s| s.url.as_str()));
        let mut compare = self.compare.borrow_mut();
        if compare.as_ref().is_some_and(|(k, _)| *k != key) {
            if let Some((_, m)) = compare.take() {
                m.remove();
            }
        }
        match compare.as_ref() {
            Some((_, m)) => m.resize(),
            None => {
                let mut style = base_style(base);
                if let Some(s) = stitched {
                    add_stitched(&mut style, s, 1.0);
                }
                let opts = js(&json!({ "style": style, "interactive": false, "attributionControl": false, "fadeDuration": 0 }));
                let _ = js_sys::Reflect::set(&opts, &"container".into(), el);
                let m = Map::new(&opts);
                watch_ortho(&m);
                if let Some(f) = COMPARE_HOOK.with(|c| c.borrow().clone()) {
                    f(&m);
                }
                *compare = Some((key, m));
            }
        }
        drop(compare);
        self.sync_compare();
    }

    /// Keeps the comparison map's camera on the main map's. Call on every move.
    pub fn sync_compare(&self) {
        if let Some((_, m)) = self.compare.borrow().as_ref() {
            let c = self.map.get_center();
            m.jump_to(&js(&json!({
                "center": [c.lng(), c.lat()],
                "zoom": self.map.get_zoom(),
                "bearing": self.map.get_bearing(),
                "pitch": self.map.get_pitch()
            })));
        }
    }

    /// Calls `f` once both maps (or the one, without the comparison) have drawn everything
    /// they show for the first time.
    pub fn when_drawn(&self, f: impl FnOnce() + 'static) {
        let maps: Vec<Map> = std::iter::once(own(&self.map)).chain(self.compare.borrow().as_ref().map(|(_, m)| own(m))).collect();
        let left = Rc::new(Cell::new(maps.len()));
        let f = Rc::new(RefCell::new(Some(f)));
        for m in &maps {
            let (left, f) = (left.clone(), f.clone());
            let c = Closure::<dyn FnMut(JsValue)>::once(move |_: JsValue| {
                left.set(left.get() - 1);
                if left.get() == 0
                    && let Some(f) = f.borrow_mut().take()
                {
                    f();
                }
            });
            m.once("idle", c.as_ref().unchecked_ref());
            c.forget();
        }
    }

    /// Calls `f(done, asked)` whenever a tile of either map is asked for, has loaded, failed
    /// or was dropped: the tiles of the first view, for the loading bar.
    pub fn on_tiles(&self, f: impl Fn(u32, u32) + 'static) {
        let maps: Vec<Map> = std::iter::once(own(&self.map)).chain(self.compare.borrow().as_ref().map(|(_, m)| own(m))).collect();
        let counts = Rc::new(Cell::new((0u32, 0u32)));
        let f = Rc::new(f);
        for m in &maps {
            for (event, asked) in [("dataloading", true), ("sourcedata", false), ("dataabort", false), ("error", false)] {
                let (counts, f) = (counts.clone(), f.clone());
                let c = Closure::<dyn FnMut(JsValue)>::new(move |e: JsValue| {
                    if js_sys::Reflect::get(&e, &"tile".into()).is_ok_and(|t| t.is_object()) {
                        let (done, n) = counts.get();
                        let next = if asked { (done, n + 1) } else { (done + 1, n) };
                        counts.set(next);
                        f(next.0, next.1);
                    }
                });
                m.on(event, c.as_ref().unchecked_ref());
                c.forget();
            }
        }
    }

    /// Fits both maps to their containers again (e.g. after a phone's keyboard closed).
    pub fn resize(&self) {
        self.map.resize();
        if let Some((_, m)) = self.compare.borrow().as_ref() {
            m.resize();
        }
    }

    pub fn set_upscale(&self, on: bool) {
        self.upscale.set(on);
        self.map.trigger_repaint();
    }

    /// The photo tiles' pixel grid on the canvas, when they're magnified enough for the
    /// Lanczos pass to help and the map is north-up and flat (so the grid is axis-aligned).
    fn photo_grid(&self) -> Option<Grid> {
        let maxzoom = self.stitched_maxzoom.get().or(self.mosaic_maxzoom.get())? as f64;
        if !self.upscale.get() || self.map.get_bearing().abs() > 0.01 || self.map.get_pitch() > 0.01 {
            return None;
        }
        let z = self.map.get_zoom();
        // MapLibre covers 256 px raster tiles with tiles of zoom round(z + 1).
        let tile_z = (z + 1.0).round().min(maxzoom);
        let cell = 2f64.powf(z + 1.0 - tile_z);
        if cell < 1.25 {
            return None;
        }
        let world = 512.0 * 2f64.powf(z);
        let c = self.map.get_center();
        let cx = (c.lng() + 180.0) / 360.0 * world;
        let cy = (1.0 - c.lat().to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * world;
        let canvas = self.map.get_canvas();
        let (left, top) = (cx - canvas.client_width() as f64 / 2.0, cy - canvas.client_height() as f64 / 2.0);
        Some(Grid { cell, offset: (-left.rem_euclid(cell), -top.rem_euclid(cell)) })
    }

    fn resampling(&self) -> &'static str {
        if self.nearest.get() { "nearest" } else { "linear" }
    }

    pub fn set_sharpen(&self, on: bool, radius: f64, amount: f64) {
        self.sharpen.set((on, radius, amount));
        self.map.trigger_repaint();
    }

    /// Call after every map frame: runs the post-processing passes that are active.
    pub fn redraw_sharpened(&self) {
        let Some(s) = &self.sharpener else { return };
        let (sharpen, radius, amount) = self.sharpen.get();
        let grid = self.photo_grid();
        // The Lanczos pass needs the source pixels as blocks; switching triggers a new frame.
        if grid.is_some() != self.nearest.get() {
            self.nearest.set(grid.is_some());
            for id in [MOSAIC, STITCHED] {
                if self.map.get_source(id).is_some() {
                    self.map.set_paint_property(id, "raster-resampling", &self.resampling().into());
                }
            }
            return;
        }
        let visible = sharpen || grid.is_some();
        if visible != self.overlay_visible.get() {
            self.overlay_visible.set(visible);
            s.set_visible(visible);
        }
        if visible {
            s.draw(&self.map.get_canvas(), grid, radius, if sharpen { amount } else { 0.0 });
        }
    }

    /// Call once the style has loaded.
    pub fn init_layers(&self) {
        self.map.add_source("footprints", &js(&json!({ "type": "geojson", "data": { "type": "FeatureCollection", "features": [] } })));
        self.map.add_layer(
            &js(&json!({
                "id": OUTLINES, "type": "line", "source": "footprints",
                "paint": {
                    "line-color": ["case", ["get", "sel"], "#ffffff",
                        ["match", ["get", "fit"], "stitched", "#4cd964", "matched", "#4cd964", "interpolated", "#ffd23f", "#ff5a36"]],
                    "line-width": ["case", ["get", "sel"], 3, 1],
                    "line-opacity": ["case", ["get", "sel"], 1, 0.6]
                }
            })),
            None,
        );
    }

    pub fn set_basemap(&self, b: Option<Basemap>) {
        for l in Basemap::ALL {
            self.map.set_layout_property(l.key(), "visibility", &(if Some(l) == b { "visible" } else { "none" }).into());
        }
    }

    pub fn set_terrain(&self, on: bool) {
        if on {
            self.map.set_terrain(&js(&json!({ "source": "dem", "exaggeration": 1.5 })));
            if self.map.get_zoom() > 9.0 {
                self.map.ease_to(&js(&json!({ "pitch": 60 })));
            }
        } else {
            self.map.set_terrain(&wasm_bindgen::JsValue::NULL);
        }
    }

    pub fn fly_to(&self, p: &Photo) {
        let (lon, lat) = sweref::to_lonlat(p.e, p.n);
        self.map.ease_to(&js(&json!({ "center": [lon, lat], "zoom": self.map.get_zoom().max(13.0) })));
    }

    pub fn bounds(&self) -> LngLatBounds {
        self.map.get_bounds()
    }

    pub fn render(&self, s: &Scene) {
        let features: Vec<Value> = s
            .photos
            .iter()
            .filter(|p| p.fit != Fit::Excluded)
            .map(|p| {
                let c = s.corners(p);
                json!({
                    "type": "Feature",
                    "properties": { "id": p.id, "sel": Some(p.id.as_str()) == s.selected, "fit": p.fit },
                    "geometry": { "type": "Polygon", "coordinates": [[c[0], c[1], c[2], c[3], c[0]]] }
                })
            })
            .collect();
        if let Some(src) = self.map.get_source("footprints") {
            src.set_data(&js(&json!({ "type": "FeatureCollection", "features": features })));
        }
        let vis = if s.outlines || s.selected.is_some() { "visible" } else { "none" };
        self.map.set_layout_property(OUTLINES, "visibility", &vis.into());
        if !s.outlines {
            // Keep the selected outline as a locator even with outlines off.
            self.map.set_paint_property(OUTLINES, "line-opacity", &js(&json!(["case", ["get", "sel"], 1, 0])));
        } else {
            self.map.set_paint_property(OUTLINES, "line-opacity", &js(&json!(["case", ["get", "sel"], 1, 0.6])));
        }
        for id in [MOSAIC, STITCHED] {
            if self.map.get_source(id).is_some() {
                self.map.set_paint_property(id, "raster-opacity", &s.opacity.into());
            }
        }
        self.sync_images(s);
    }

    /// Replaces the mosaic layer (a new URL means new parameters), keeping it under
    /// the individual photos and outlines.
    pub fn set_mosaic(&self, url: Option<&str>, opacity: f64) {
        if self.map.get_source(MOSAIC).is_some() {
            self.map.remove_layer(MOSAIC);
            self.map.remove_source(MOSAIC);
        }
        self.mosaic_maxzoom.set(url.map(|_| 17));
        let Some(url) = url else { return };
        self.map.add_source(
            MOSAIC,
            &js(&json!({ "type": "raster", "tiles": [url], "tileSize": 256, "minzoom": 11, "maxzoom": 17 })),
        );
        let below = self.shown.borrow().first().map(|id| layer_id(id)).unwrap_or_else(|| OUTLINES.to_string());
        self.map.add_layer(
            &js(&json!({ "id": MOSAIC, "type": "raster", "source": MOSAIC,
                "paint": { "raster-opacity": opacity, "raster-fade-duration": 0, "raster-resampling": self.resampling() } })),
            Some(&below),
        );
    }

    /// Replaces the stitched layer, keeping it under the individual photos and outlines.
    pub fn set_stitched(&self, layer: Option<&StitchedLayer>, opacity: f64) {
        if self.stitched.borrow().as_ref() == layer {
            if layer.is_some() {
                self.map.set_paint_property(STITCHED, "raster-opacity", &opacity.into());
            }
            return;
        }
        *self.stitched.borrow_mut() = layer.cloned();
        if self.map.get_source(STITCHED).is_some() {
            self.map.remove_layer(STITCHED);
            self.map.remove_source(STITCHED);
        }
        self.stitched_maxzoom.set(layer.map(|l| l.maxzoom));
        let Some(l) = layer else { return };
        self.map.add_source(
            STITCHED,
            &js(&json!({
                "type": "raster", "tiles": [l.url], "tileSize": 256,
                "bounds": l.bounds, "minzoom": l.minzoom, "maxzoom": l.maxzoom,
                "attribution": l.attribution.clone().unwrap_or_default()
            })),
        );
        let below = self.shown.borrow().first().map(|id| layer_id(id)).unwrap_or_else(|| OUTLINES.to_string());
        self.map.add_layer(
            &js(&json!({ "id": STITCHED, "type": "raster", "source": STITCHED,
                "paint": { "raster-opacity": opacity, "raster-fade-duration": 0, "raster-resampling": self.resampling() } })),
            Some(&below),
        );
    }

    /// Shows a west, south, east, north box.
    pub fn fit_bounds(&self, b: [f64; 4]) {
        // Never closer than the photos' own resolution when jumping to a small place.
        self.map.fit_bounds(&js(&[[b[0], b[1]], [b[2], b[3]]]), &js(&json!({ "padding": 40, "maxZoom": 15 })));
    }

    /// Picks which photos get image layers: the ones nearest the view centre, nearest on top,
    /// with the selected photo always on top.
    fn wanted<'a>(&self, s: &Scene<'a>) -> Vec<&'a Photo> {
        let selected = s.selected.and_then(|id| s.photos.iter().find(|p| p.id == id));
        if s.solo || s.mosaic || self.map.get_zoom() < MIN_IMAGE_ZOOM {
            return selected.into_iter().collect();
        }
        let b = self.map.get_bounds();
        let (sw, ne) = (sweref::to_grid(b.west(), b.south()), sweref::to_grid(b.east(), b.north()));
        let c = self.map.get_center();
        let (ce, cn) = sweref::to_grid(c.lng(), c.lat());
        let mut near: Vec<(f64, &Photo)> = s
            .photos
            .iter()
            .filter(|p| p.fit != Fit::Excluded)
            .filter(|p| {
                let m = p.side_m * s.scale / 2.0;
                p.e + m > sw.0 && p.e - m < ne.0 && p.n + m > sw.1 && p.n - m < ne.1
            })
            .filter(|p| Some(p.id.as_str()) != s.selected)
            .map(|p| ((p.e - ce).hypot(p.n - cn), p))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.truncate(MAX_IMAGES - selected.is_some() as usize);
        let mut out: Vec<&Photo> = near.into_iter().rev().map(|(_, p)| p).collect();
        out.extend(selected);
        out
    }

    fn sync_images(&self, s: &Scene) {
        let wanted = self.wanted(s);
        let mut shown = self.shown.borrow_mut();
        let keep: Vec<&str> = wanted.iter().map(|p| p.id.as_str()).collect();
        for id in shown.iter().filter(|id| !keep.contains(&id.as_str())) {
            let l = layer_id(id);
            self.map.remove_layer(&l);
            self.map.remove_source(&l);
        }
        shown.retain(|id| keep.contains(&id.as_str()));

        for p in &wanted {
            let l = layer_id(&p.id);
            let coords = js(&s.corners(p));
            match self.map.get_source(&l) {
                Some(src) => src.set_coordinates(&coords),
                None => {
                    self.map.add_source(&l, &js(&json!({ "type": "image", "url": image_url(&p.bild_id, true), "coordinates": s.corners(p) })));
                    self.map.add_layer(
                        &js(&json!({ "id": l, "type": "raster", "source": l, "paint": { "raster-fade-duration": 0 } })),
                        Some(OUTLINES),
                    );
                }
            }
            self.map.set_paint_property(&l, "raster-opacity", &s.opacity.into());
        }

        let order: Vec<String> = wanted.iter().map(|p| p.id.clone()).collect();
        if *shown != order {
            for id in &order {
                self.map.move_layer(&layer_id(id), Some(OUTLINES));
            }
            *shown = order;
        }
    }
}
