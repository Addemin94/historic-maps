//! Points of interest: pins with stories, old photos, landmarks and ferries/bridges, read
//! from the site's `pois.json` (written by `stitch pois`). Pins are HTML markers on top of
//! both sides of the comparison, grouped into numbered circles when they would crowd.
//! The cog button opens the settings, where each category can be switched off.

use crate::maplibre::{Map, Marker, js};
use leptos::{ev, prelude::*, task::spawn_local};
use serde_json::json;
use std::{cell::RefCell, collections::HashSet};
use wasm_bindgen::{JsCast, prelude::Closure};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Category {
    Stories,
    Photos,
    Landmarks,
    Ferries,
}

impl Category {
    pub const ALL: [Category; 4] = [Category::Stories, Category::Photos, Category::Landmarks, Category::Ferries];

    /// As in `pois.json` and the remembered settings.
    fn key(self) -> &'static str {
        match self {
            Category::Stories => "berattelser",
            Category::Photos => "bilder",
            Category::Landmarks => "landmarken",
            Category::Ferries => "farjor",
        }
    }

    fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.key() == key)
    }

    fn label(self) -> &'static str {
        match self {
            Category::Stories => "Berättelser",
            Category::Photos => "Gamla bilder",
            Category::Landmarks => "Landmärken",
            Category::Ferries => "Färjor och broar",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Category::Stories => "Historia, sägner och skeppsvrak",
            Category::Photos => "Fotografier från förr, där de togs",
            Category::Landmarks => "Kyrkor, fyrar, sjömärken och fornlämningar",
            Category::Ferries => "När broarna byggdes och färjorna gick",
        }
    }

    fn color(self) -> &'static str {
        match self {
            Category::Stories => "#c96a12",
            Category::Photos => "#2a6fc9",
            Category::Landmarks => "#b8322a",
            Category::Ferries => "#13806a",
        }
    }

    /// White line icon, 24 px view box.
    fn icon(self) -> &'static str {
        match self {
            // An open book.
            Category::Stories => {
                r##"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2.5 5.5c3.2-1.2 6.4-1 9.5 1 3.1-2 6.3-2.2 9.5-1v13.5c-3.2-1.2-6.4-1-9.5 1-3.1-2-6.3-2.2-9.5-1z" fill="none" stroke="#fff" stroke-width="2.2" stroke-linejoin="round"/><path d="M12 6.5v13.5" stroke="#fff" stroke-width="2.2"/></svg>"##
            }
            // A camera.
            Category::Photos => {
                r##"<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2.5" y="7" width="19" height="13" rx="2.5" fill="none" stroke="#fff" stroke-width="2.2"/><path d="M8 7l1.8-3h4.4L16 7" fill="none" stroke="#fff" stroke-width="2.2" stroke-linejoin="round"/><circle cx="12" cy="13.5" r="3.6" fill="none" stroke="#fff" stroke-width="2.2"/></svg>"##
            }
            // A lighthouse.
            Category::Landmarks => {
                r##"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8.6 21l1.6-11.5h3.6L15.4 21z" fill="#fff"/><path d="M9.6 5.5h4.8v2.6H9.6z" fill="#fff"/><path d="M12 2.5v2M4.5 5l3 1.2M19.5 5l-3 1.2M5 21h14" stroke="#fff" stroke-width="2" stroke-linecap="round"/></svg>"##
            }
            // A bridge over water.
            Category::Ferries => {
                r##"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 15.5h20" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><path d="M3.5 15.5c2.5-6.5 14.5-6.5 17 0" fill="none" stroke="#fff" stroke-width="2.2"/><path d="M8 11v4.5M12 9.6v5.9M16 11v4.5" stroke="#fff" stroke-width="2"/><path d="M2.5 19.5c1.6.9 3.2.9 4.8 0s3.2-.9 4.7 0 3.2.9 4.8 0 3.2-.9 4.7 0" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/></svg>"##
            }
        }
    }
}

#[derive(Clone, serde::Deserialize)]
pub struct Link {
    pub name: String,
    pub url: String,
}

#[derive(Clone, serde::Deserialize)]
pub struct PoiPhoto {
    /// Relative to the site root.
    src: String,
    width: u32,
    height: u32,
    /// Who took it and where it is kept, e.g. "Foto: Dan Samuelsson, Bohusläns museum".
    credit: String,
    /// The photo's own page (museum or Wikimedia Commons).
    url: String,
    /// The licence's name and its page, e.g. "CC BY-SA 4.0".
    licence: String,
    licence_url: String,
    /// For share-alike licences: the same licence covers our resized copy.
    #[serde(default)]
    note: String,
}

/// What a card shows: a curated pin or one of the Fornsök dots.
#[derive(Clone)]
pub struct Card {
    /// Label, colour and icon of the coloured chip above the title.
    pub chip: (String, String, String),
    pub title: String,
    /// A small label next to the chip, e.g. "Sägen".
    pub badge: Option<String>,
    pub photo: Option<PoiPhoto>,
    /// A photo we may not copy: only a link to it.
    pub photo_link: Option<Link>,
    /// Short labelled facts, e.g. ("När", "1920").
    pub facts: Vec<(String, String)>,
    /// Paragraphs separated by a blank line.
    pub text: String,
    pub sources: Vec<Link>,
}

/// Icon of the Fornsök dots' chip: a standing stone.
pub const REMAINS_ICON: &str = r##"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 21V8.5C9 5 10.3 3 12 3s3 2 3 5.5V21" fill="#fff"/><path d="M5 21h14" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/></svg>"##;

#[derive(Clone, serde::Deserialize)]
pub struct Poi {
    category: String,
    title: String,
    lon: f64,
    lat: f64,
    /// When, if known.
    #[serde(default)]
    year: String,
    /// "sägen" for legends.
    #[serde(default)]
    kind: String,
    /// Paragraphs separated by a blank line.
    text: String,
    sources: Vec<Link>,
    #[serde(default)]
    photo: Option<PoiPhoto>,
    #[serde(default)]
    photo_link: Option<Link>,
}

impl Poi {
    fn category(&self) -> Option<Category> {
        Category::from_key(&self.category)
    }

    fn card(&self) -> Card {
        let cat = self.category().unwrap_or(Category::Stories);
        Card {
            chip: (cat.label().into(), cat.color().into(), cat.icon().into()),
            title: self.title.clone(),
            badge: (self.kind == "sägen").then(|| "Sägen".into()),
            photo: self.photo.clone(),
            photo_link: self.photo_link.clone(),
            facts: if self.year.is_empty() { Vec::new() } else { vec![("När".into(), self.year.clone())] },
            text: self.text.clone(),
            sources: self.sources.clone(),
        }
    }
}

#[derive(serde::Deserialize)]
struct PoisFile {
    pois: Vec<Poi>,
    /// How many Fornsök dots `fornsok.json` has (0: none published).
    #[serde(default)]
    fornsok_count: usize,
}

const REMAINS_KEY: &str = "poi-fornsok";

/// The Fornsök dots are off unless switched on before.
fn remembered_remains() -> bool {
    let storage = web_sys::window().and_then(|w| w.local_storage().ok().flatten());
    storage.and_then(|s| s.get_item(REMAINS_KEY).ok().flatten()).is_some_and(|v| v == "1")
}

fn remember_remains(on: bool) {
    if let Some(s) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) {
        let _ = s.set_item(REMAINS_KEY, if on { "1" } else { "0" });
    }
}

const HIDDEN_KEY: &str = "poi-hidden";

/// Categories switched off before (missing or blocked storage: all on).
fn remembered_hidden() -> HashSet<Category> {
    let storage = web_sys::window().and_then(|w| w.local_storage().ok().flatten());
    let saved = storage.and_then(|s| s.get_item(HIDDEN_KEY).ok().flatten()).unwrap_or_default();
    saved.split(',').filter_map(Category::from_key).collect()
}

fn remember_hidden(hidden: &HashSet<Category>) {
    let keys: Vec<&str> = Category::ALL.into_iter().filter(|c| hidden.contains(c)).map(Category::key).collect();
    if let Some(s) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) {
        let _ = s.set_item(HIDDEN_KEY, &keys.join(","));
    }
}

/// Pins closer than this on screen (CSS px) are shown as one numbered circle...
const CLUSTER_PX: f64 = 58.0;
/// ...except from this zoom on, where every pin is shown.
const NO_CLUSTER_ZOOM: f64 = 16.0;
/// Tapping a numbered circle zooms in this much (up to `NO_CLUSTER_ZOOM`).
const CLUSTER_ZOOM_STEP: f64 = 2.0;

/// A pin or numbered circle; only those near the view are on the map (see `cull`).
struct Placed {
    marker: Marker,
    el: web_sys::Element,
    /// What it is, for screen readers (MapLibre labels every marker "Map marker" when added).
    label: String,
    lon: f64,
    lat: f64,
    on_map: bool,
    /// The click handler (dropped with the marker).
    _click: Closure<dyn FnMut(web_sys::Event)>,
}

/// Markers are kept on the map this far beyond each edge of the view (fraction of its size),
/// so a pin is there before it comes into sight; MapLibre moves every marker on the map on
/// every frame, so keeping the others off saves most of that work.
const CULL_MARGIN: f64 = 0.5;

thread_local! {
    /// All markers, in drawing order.
    static MARKERS: RefCell<Vec<Placed>> = Default::default();
    /// When a pin was last tapped (ms), so the map's own click handler can ignore it.
    static TAPPED_AT: std::cell::Cell<f64> = const { std::cell::Cell::new(f64::NEG_INFINITY) };
    /// The open card, for `handled_click` (set by `Pois::new`).
    static OPEN: std::cell::Cell<Option<RwSignal<Option<Card>>>> = const { std::cell::Cell::new(None) };
}

/// Whether a map click (`ev`, MapLibre's event) is for a pin or a Fornsök dot rather than
/// the map; a dot's card is opened.
pub fn handled_click(ev: &wasm_bindgen::JsValue) -> bool {
    if js_sys::Date::now() - TAPPED_AT.with(|t| t.get()) < 500.0 {
        return true;
    }
    match (crate::fornsok::card_at(ev), OPEN.with(|o| o.get())) {
        (Some(card), Some(open)) => {
            open.set(Some(card));
            true
        }
        _ => false,
    }
}

/// A handle of its own on the same map (the extern type has no `Clone`).
fn own(map: &Map) -> Map {
    map.unchecked_ref::<wasm_bindgen::JsValue>().clone().unchecked_into()
}

/// Puts the markers near the view on the map and takes the others off, keeping their order.
fn cull(map: &Map) {
    let b = map.get_bounds();
    let (w, s, e, n) = (b.west(), b.south(), b.east(), b.north());
    let (dx, dy) = ((e - w) * CULL_MARGIN, (n - s) * CULL_MARGIN);
    MARKERS.with(|ms| {
        let mut ms = ms.borrow_mut();
        for i in 0..ms.len() {
            let p = &ms[i];
            let near = p.lon > w - dx && p.lon < e + dx && p.lat > s - dy && p.lat < n + dy;
            if near == p.on_map {
                continue;
            }
            if near {
                p.marker.add_to(map);
                let _ = p.el.set_attribute("aria-label", &p.label);
                // Before the next marker on the map, as if they had all been added in order.
                if let Some(next) = ms[i + 1..].iter().find(|q| q.on_map)
                    && let Some(parent) = next.el.parent_node()
                {
                    let _ = parent.insert_before(&p.el, Some(&next.el));
                }
            } else {
                p.marker.remove();
            }
            ms[i].on_map = near;
        }
    });
}

/// Web Mercator position in CSS px at `zoom` (512 px tiles, as MapLibre).
fn world_px(lon: f64, lat: f64, zoom: f64) -> (f64, f64) {
    let size = 512.0 * 2f64.powf(zoom);
    let y = (1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0;
    ((lon + 180.0) / 360.0 * size, y * size)
}

/// Groups pins that would overlap at `zoom`: each group's members (indexes into `pois`).
fn clusters(pois: &[&Poi], zoom: f64) -> Vec<Vec<usize>> {
    let mut groups: Vec<(f64, f64, Vec<usize>)> = Vec::new();
    for (i, p) in pois.iter().enumerate() {
        let (x, y) = world_px(p.lon, p.lat, zoom);
        let near = (zoom < NO_CLUSTER_ZOOM).then(|| groups.iter_mut().find(|g| (g.0 - x).hypot(g.1 - y) < CLUSTER_PX)).flatten();
        match near {
            Some(g) => g.2.push(i),
            None => groups.push((x, y, vec![i])),
        }
    }
    groups.into_iter().map(|g| g.2).collect()
}

#[derive(Clone, Copy)]
pub struct Pois {
    list: RwSignal<Vec<Poi>>,
    hidden: RwSignal<HashSet<Category>>,
    /// The card that is open.
    open: RwSignal<Option<Card>>,
    /// The Fornsök dots are shown, and how many there are.
    remains: RwSignal<bool>,
    remains_count: RwSignal<usize>,
    settings_open: RwSignal<bool>,
    /// The site root (absolute URL ending in '/'), for the photos.
    base: RwSignal<String>,
    /// Map zoom in half levels, updated when a zoom ends (clusters follow it).
    zoom_step: RwSignal<i32>,
}

impl Pois {
    pub fn new() -> Self {
        let open = RwSignal::new(None);
        OPEN.with(|o| o.set(Some(open)));
        Self {
            list: RwSignal::new(Vec::new()),
            hidden: RwSignal::new(remembered_hidden()),
            open,
            remains: RwSignal::new(remembered_remains()),
            remains_count: RwSignal::new(0),
            settings_open: RwSignal::new(false),
            base: RwSignal::new(String::new()),
            zoom_step: RwSignal::new(0),
        }
    }

    /// Loads `<base>pois.json`; without one (e.g. the local server) there are no pins.
    pub fn load(self, base: String) {
        self.base.set(base.clone());
        spawn_local(async move {
            let Ok(r) = gloo_net::http::Request::get(&format!("{base}pois.json")).send().await else { return };
            if !r.ok() {
                return;
            }
            match r.json::<PoisFile>().await {
                Ok(f) => {
                    self.remains_count.set(f.fornsok_count);
                    self.list.set(f.pois.into_iter().filter(|p| p.category().is_some()).collect());
                }
                Err(e) => web_sys::console::warn_1(&format!("pois.json: {e}").into()),
            }
        });
    }

    /// Opens the card of the pin titled `title` (chosen in the place search); false if there
    /// is no such pin.
    pub fn open_titled(self, title: &str) -> bool {
        let card = self.list.with_untracked(|l| l.iter().find(|p| p.title == title).map(Poi::card));
        card.map(|c| self.open.set(Some(c))).is_some()
    }

    /// Keeps the pins on `map` up to date with the list, the settings and the zoom.
    pub fn attach(self, map: &Map) {
        crate::fornsok::attach_main(map);
        crate::mapview::on_compare_map(crate::fornsok::attach_compare);
        Effect::new(move |_| {
            let on = self.remains.get() && self.remains_count.get() > 0;
            crate::fornsok::set_visible(&self.base.get(), on);
        });
        let step = move |m: &Map| (m.get_zoom() * 2.0).round() as i32;
        self.zoom_step.set(step(map));
        let m = own(map);
        let on_zoom = Closure::<dyn FnMut(wasm_bindgen::JsValue)>::new(move |_| self.zoom_step.set(step(&m)));
        map.on("zoomend", on_zoom.as_ref().unchecked_ref());
        on_zoom.forget();
        let m = own(map);
        let on_move = Closure::<dyn FnMut(wasm_bindgen::JsValue)>::new(move |_| cull(&m));
        map.on("move", on_move.as_ref().unchecked_ref());
        on_move.forget();
        let map = own(map);
        Effect::new(move |_| {
            let zoom = self.zoom_step.get() as f64 / 2.0;
            let hidden = self.hidden.get();
            self.list.with(|list| {
                let shown: Vec<&Poi> = list.iter().filter(|p| p.category().is_some_and(|c| !hidden.contains(&c))).collect();
                self.show(&map, &shown, zoom);
            });
        });
    }

    /// Replaces the markers on the map.
    fn show(self, map: &Map, pois: &[&Poi], zoom: f64) {
        MARKERS.with(|ms| {
            for p in ms.borrow_mut().drain(..) {
                p.marker.remove();
            }
        });
        let Some(doc) = web_sys::window().and_then(|w| w.document()) else { return };
        let mut markers = Vec::new();
        for group in clusters(pois, zoom) {
            let Ok(el) = doc.create_element("button") else { continue };
            let _ = el.set_attribute("type", "button");
            let members: Vec<&Poi> = group.iter().map(|&i| pois[i]).collect();
            let (lon, lat) = (
                members.iter().map(|p| p.lon).sum::<f64>() / members.len() as f64,
                members.iter().map(|p| p.lat).sum::<f64>() / members.len() as f64,
            );
            let handler: Box<dyn FnMut(web_sys::Event)> = if let [p] = members.as_slice() {
                let cat = p.category().unwrap_or(Category::Stories);
                el.set_class_name("poi-pin");
                let _ = el.set_attribute("style", &format!("--poi-color: {}", cat.color()));
                let _ = el.set_attribute("title", &p.title);
                let _ = el.set_attribute("aria-label", &format!("{}: {}", cat.label(), p.title));
                el.set_inner_html(cat.icon());
                let card = p.card();
                Box::new(move |_| self.open.set(Some(card.clone())))
            } else {
                // One colour if they are all the same kind.
                let cats: HashSet<Option<Category>> = members.iter().map(|p| p.category()).collect();
                let color = match cats.into_iter().collect::<Vec<_>>().as_slice() {
                    [Some(c)] => c.color(),
                    _ => "#333a44",
                };
                el.set_class_name("poi-cluster");
                let _ = el.set_attribute("style", &format!("--poi-color: {color}"));
                let n = members.len();
                let _ = el.set_attribute("title", &format!("{n} platser här – tryck för att se dem"));
                let _ = el.set_attribute("aria-label", &format!("{n} platser, zooma in"));
                el.set_text_content(Some(&n.to_string()));
                let m = own(map);
                Box::new(move |_| {
                    let to = (m.get_zoom() + CLUSTER_ZOOM_STEP).min(NO_CLUSTER_ZOOM);
                    m.ease_to(&js(&json!({ "center": [lon, lat], "zoom": to })));
                })
            };
            let mut handler = handler;
            let click = Closure::<dyn FnMut(web_sys::Event)>::new(move |e: web_sys::Event| {
                // Not a click on the map underneath (that opens the aerial photo there).
                e.stop_propagation();
                TAPPED_AT.with(|t| t.set(js_sys::Date::now()));
                handler(e);
            });
            let _ = el.add_event_listener_with_callback("click", click.as_ref().unchecked_ref());
            let label = el.get_attribute("aria-label").unwrap_or_default();
            let opts = js(&json!({ "anchor": "center" }));
            let _ = js_sys::Reflect::set(&opts, &"element".into(), &el);
            let marker = Marker::new(&opts);
            marker.set_lng_lat(&js(&[lon, lat]));
            markers.push(Placed { marker, el, label, lon, lat, on_map: false, _click: click });
        }
        MARKERS.with(|ms| *ms.borrow_mut() = markers);
        cull(map);
    }

    fn toggle(self, c: Category, on: bool) {
        self.hidden.update(|h| {
            if on {
                h.remove(&c);
            } else {
                h.insert(c);
            }
            remember_hidden(h);
        });
    }

    /// The cog button, the settings and a pin's card.
    pub fn view(self) -> impl IntoView {
        let _esc = window_event_listener(ev::keydown, move |e| {
            if e.key() == "Escape" {
                self.open.set(None);
                self.settings_open.set(false);
            }
        });
        view! {
            <button class="cog-button" aria-label="Inställningar" title="Inställningar: välj vad som visas på kartan"
                on:click=move |_| self.settings_open.set(true)>
                <span class="cog-icon" aria-hidden="true">"⚙"</span>
                <span class="cog-text">"Inställningar"</span>
            </button>
            {move || self.settings_open.get().then(|| self.settings())}
            {move || self.open.get().map(|p| self.card(p))}
        }
    }

    fn settings(self) -> impl IntoView {
        let close = move || self.settings_open.set(false);
        let count = move |c: Category| self.list.with(|l| l.iter().filter(|p| p.category() == Some(c)).count());
        view! {
            <div class="modal-backdrop" on:click=move |_| close()>
                <div class="modal poi-settings" on:click=|e| e.stop_propagation()>
                    <div class="modal-head">
                        <h2>"Inställningar"</h2>
                        <button class="big-close" on:click=move |_| close()>"Stäng ✕"</button>
                    </div>
                    <p class="poi-settings-intro">"Visa på kartan:"</p>
                    {Category::ALL.into_iter().map(|c| view! {
                        <label class="poi-toggle">
                            <input type="checkbox" prop:checked=move || !self.hidden.with(|h| h.contains(&c))
                                on:change=move |ev| self.toggle(c, event_target_checked(&ev)) />
                            <span class="poi-toggle-icon" style=format!("--poi-color: {}", c.color()) inner_html=c.icon()></span>
                            <span class="poi-toggle-text">
                                <b>{c.label()}</b>
                                <small>{move || format!("{} ({} st)", c.hint(), count(c))}</small>
                            </span>
                        </label>
                    }).collect_view()}
                    {move || (self.remains_count.get() > 0).then(|| view! {
                        <label class="poi-toggle">
                            <input type="checkbox" prop:checked=move || self.remains.get()
                                on:change=move |ev| {
                                    let on = event_target_checked(&ev);
                                    remember_remains(on);
                                    self.remains.set(on);
                                } />
                            <span class="poi-toggle-icon" style="--poi-color: #5b5f66" inner_html=REMAINS_ICON></span>
                            <span class="poi-toggle-text">
                                <b>"Fornlämningar (alla)"</b>
                                <small>{move || format!("Alla kända fornlämningar från Riksantikvarieämbetet, som små prickar när du zoomar in ({} st)", self.remains_count.get())}</small>
                                <span class="poi-legend">
                                    {crate::fornsok::GROUPS.into_iter().map(|(_, c, name)| view! {
                                        <span><i style=format!("background: {c}")></i>{name}</span>
                                    }).collect_view()}
                                </span>
                            </span>
                        </label>
                    })}
                    <p class="poi-settings-note">"Tryck på en nål på kartan för att läsa mer. En ring med en siffra betyder att flera nålar ligger nära varandra – tryck på den så zoomar kartan in."</p>
                    <button class="big-close poi-settings-done" on:click=move |_| close()>"Klar"</button>
                </div>
            </div>
        }
    }

    fn card(self, p: Card) -> impl IntoView {
        let close = move || self.open.set(None);
        let base = self.base.get_untracked();
        let photo = p.photo.clone().map(|ph| {
            let src = format!("{base}{}", ph.src);
            view! {
                <figure class="poi-photo">
                    <img src=src alt=p.title.clone() width=ph.width height=ph.height />
                    // A private photo (no credit, licence or source) gets no caption.
                    {(!ph.credit.is_empty() || !ph.licence.is_empty() || !ph.url.is_empty()).then(|| view! {
                        <figcaption>
                            {ph.credit.clone()}" · "
                            <a href=ph.licence_url.clone() target="_blank" rel="noopener">{ph.licence.clone()}</a>
                            {(!ph.note.is_empty()).then(|| format!(" ({})", ph.note))}
                            {(!ph.url.is_empty()).then(|| view! {
                                " · "<a href=ph.url.clone() target="_blank" rel="noopener">"Bildens källa"</a>
                            })}
                        </figcaption>
                    })}
                </figure>
            }
        });
        let photo_link = p.photo_link.clone().map(|l| view! {
            <p class="poi-photo-link"><a href=l.url target="_blank" rel="noopener">{l.name}</a></p>
        });
        let facts = p.facts.iter().map(|(k, v)| view! { <p class="poi-year"><b>{format!("{k}: ")}</b>{v.clone()}</p> }).collect_view();
        let paragraphs = p.text.split("\n\n").map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).map(|t| view! { <p>{t}</p> }).collect_view();
        let sources = p
            .sources
            .iter()
            .enumerate()
            .map(|(i, s)| {
                view! {
                    {(i > 0).then_some(", ")}
                    <a href=s.url.clone() target="_blank" rel="noopener">{s.name.clone()}</a>
                }
            })
            .collect_view();
        view! {
            <div class="modal-backdrop" on:click=move |_| close()>
                <div class="modal poi-card" on:click=|e| e.stop_propagation() role="dialog" aria-label=p.title.clone()>
                    <div class="modal-head">
                        <div>
                            <span class="poi-chip" style=format!("--poi-color: {}", p.chip.1)>
                                <span class="poi-chip-icon" inner_html=p.chip.2.clone()></span>{p.chip.0.clone()}
                            </span>
                            {p.badge.clone().map(|b| view! { <span class="poi-badge">{b}</span> })}
                            <h2>{p.title.clone()}</h2>
                        </div>
                        <button class="big-close" on:click=move |_| close()>"Stäng ✕"</button>
                    </div>
                    <div class="poi-body">
                        {photo}
                        {photo_link}
                        {facts}
                        {paragraphs}
                        <p class="poi-source"><b>"Källa: "</b>{sources}</p>
                    </div>
                </div>
            </div>
        }
    }
}
