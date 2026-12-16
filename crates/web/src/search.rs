//! The place search box: suggestions while typing from our own index (`places/`, built by
//! `stitch places` and loaded the first time the box is used), coordinates in many forms,
//! and the last few choices. Nothing typed leaves the browser.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use common::search::{Entry, HouseNumber, Matcher, parse_coords};
use leptos::{ev, prelude::*, task::spawn_local};
use serde::{Deserialize, Serialize};
use wasm_bindgen::{JsCast, prelude::*};

use crate::{maplibre::Map, mapview::MapView, pois::Pois};

/// Suggestions shown at most.
const LIMIT: usize = 8;
/// Characters typed before names are suggested.
const MIN_CHARS: usize = 2;
const RECENT_KEY: &str = "search-recent";
const RECENT_MAX: usize = 8;
pub const NOT_FOUND: &str = "Hittade inget med det namnet här på kartan. Prova ett annat stavsätt, eller skriv koordinater.";

/// Kinds that are the site's own pins (choosing one opens its card).
const PIN_KINDS: [&str; 4] = ["berättelse", "gammal bild", "landmärke", "färja"];
const COORDS_KIND: &str = "koordinater";
const STREET_KIND: &str = "gata";
const ADDRESS_KIND: &str = "adress";

/// Something to go to: a suggestion, or a remembered choice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub name: String,
    /// Swedish kind label ("ö", "adress", ...).
    pub kind: String,
    /// Kommun or post town; empty if none.
    #[serde(default)]
    pub parent: String,
    pub lon: f64,
    pub lat: f64,
    pub zoom: f64,
}

impl Choice {
    /// "ö, Tjörn" (the parent left out where it only repeats the name).
    fn meta(&self) -> String {
        match (self.kind.as_str(), self.parent.as_str()) {
            (COORDS_KIND, _) => String::new(),
            (k, "") => k.to_string(),
            (k, p) if p == self.name => k.to_string(),
            (k, p) => format!("{k}, {p}"),
        }
    }

    /// Marked with the yellow pin and the coordinates box when reached.
    fn marked(&self) -> bool {
        matches!(self.kind.as_str(), COORDS_KIND | ADDRESS_KIND)
    }
}

// ---------------------------------------------------------------------------------------------
// The index

#[derive(Deserialize)]
struct NamesFile {
    kinds: Vec<String>,
    parents: Vec<String>,
    /// name, kind, lon·1e5, lat·1e5, zoom, rank, parent (-1 for none).
    items: Vec<(String, u8, i64, i64, f32, u8, i64)>,
}

#[derive(Deserialize)]
struct AddressFile {
    parents: Vec<String>,
    /// street, parent, lon·1e5, lat·1e5, zoom, numbers, offsets (dlon, dlat per number, 1e-5).
    streets: Vec<(String, i64, i64, i64, f32, Vec<String>, Vec<i64>)>,
}

struct Index {
    matcher: Matcher,
    kinds: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum Load {
    Idle,
    Loading,
    Ready,
    Failed,
}

thread_local! {
    static INDEX: RefCell<Option<Rc<Index>>> = const { RefCell::new(None) };
    static LOAD: Cell<Load> = const { Cell::new(Load::Idle) };
}

fn parent_id(p: i64, offset: usize) -> u16 {
    if p < 0 { u16::MAX } else { (p as usize + offset).min(u16::MAX as usize - 1) as u16 }
}

fn ms() -> f64 {
    web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now())
}

async fn fetch<T: serde::de::DeserializeOwned>(url: &str) -> Option<T> {
    let r = gloo_net::http::Request::get(url).send().await.ok()?;
    if !r.ok() {
        return None;
    }
    match r.json::<T>().await {
        Ok(v) => Some(v),
        Err(e) => {
            web_sys::console::warn_1(&format!("{url}: {e}").into());
            None
        }
    }
}

/// Loads the names, then the addresses (each makes the suggestions more complete); `ready`
/// is bumped whenever the index changes.
async fn load(base: String, ready: RwSignal<u32>) {
    if LOAD.get() != Load::Idle {
        return;
    }
    LOAD.set(Load::Loading);
    let t = ms();
    let Some(names) = fetch::<NamesFile>(&format!("{base}places/names.json")).await else {
        LOAD.set(Load::Failed);
        ready.update(|r| *r += 1);
        return;
    };
    let mut kinds = names.kinds;
    let mut parents = names.parents;
    let mut entries: Vec<Entry> = names
        .items
        .into_iter()
        .map(|(name, kind, lon, lat, zoom, rank, parent)| Entry {
            name,
            kind,
            parent: parent_id(parent, 0),
            lon: lon as f64 * 1e-5,
            lat: lat as f64 * 1e-5,
            zoom,
            rank,
            numbers: Vec::new(),
        })
        .collect();
    let set = |entries: Vec<Entry>, parents: Vec<String>, kinds: Vec<String>| {
        INDEX.set(Some(Rc::new(Index { matcher: Matcher::new(entries, parents), kinds })));
        ready.update(|r| *r += 1);
    };
    set(entries.clone(), parents.clone(), kinds.clone());
    let n = entries.len();
    web_sys::console::log_1(&format!("search: {n} names ready in {:.0} ms", ms() - t).into());

    if let Some(addr) = fetch::<AddressFile>(&format!("{base}places/addresses.json")).await {
        let offset = parents.len();
        parents.extend(addr.parents);
        let street = kinds.len() as u8;
        kinds.push(STREET_KIND.into());
        for (name, parent, lon, lat, zoom, labels, offsets) in addr.streets {
            let numbers = labels
                .into_iter()
                .enumerate()
                .map(|(i, label)| HouseNumber {
                    label,
                    lon: (lon + offsets.get(2 * i).copied().unwrap_or(0)) as f64 * 1e-5,
                    lat: (lat + offsets.get(2 * i + 1).copied().unwrap_or(0)) as f64 * 1e-5,
                })
                .collect();
            entries.push(Entry { name, kind: street, parent: parent_id(parent, offset), lon: lon as f64 * 1e-5, lat: lat as f64 * 1e-5, zoom, rank: 1, numbers });
        }
        let streets = entries.len() - n;
        set(entries, parents, kinds);
        web_sys::console::log_1(&format!("search: {streets} streets ready in {:.0} ms", ms() - t).into());
    }
    LOAD.set(Load::Ready);
}

/// The suggestions for `query` near the map centre.
fn suggest(query: &str, near: Option<(f64, f64)>) -> Vec<Choice> {
    let Some(index) = INDEX.with_borrow(Clone::clone) else { return Vec::new() };
    let m = &index.matcher;
    m.search(query, near, LIMIT)
        .into_iter()
        .map(|h| {
            let e = &m.entries[h.entry as usize];
            let parent = m.parent(e).unwrap_or_default().to_string();
            let kind = index.kinds.get(e.kind as usize).cloned().unwrap_or_default();
            match h.number.map(|k| &e.numbers[k as usize]) {
                Some(n) => Choice { name: format!("{} {}", e.name, n.label), kind: ADDRESS_KIND.into(), parent, lon: n.lon, lat: n.lat, zoom: 17.5 },
                None => Choice { name: e.name.clone(), kind, parent, lon: e.lon, lat: e.lat, zoom: e.zoom.into() },
            }
        })
        .collect()
}

fn coords_choice(text: &str) -> Option<Choice> {
    let c = parse_coords(text)?;
    Some(Choice { name: format!("Gå till koordinater {:.5}, {:.5}", c.lat, c.lon), kind: COORDS_KIND.into(), parent: String::new(), lon: c.lon, lat: c.lat, zoom: 16.0 })
}

// ---------------------------------------------------------------------------------------------
// Recent choices

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok().flatten()
}

fn recent() -> Vec<Choice> {
    storage().and_then(|s| s.get_item(RECENT_KEY).ok().flatten()).and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default()
}

fn remember(c: &Choice) {
    let mut list = recent();
    list.retain(|r| !(r.name == c.name && r.kind == c.kind));
    list.insert(0, c.clone());
    list.truncate(RECENT_MAX);
    if let (Some(s), Ok(v)) = (storage(), serde_json::to_string(&list)) {
        let _ = s.set_item(RECENT_KEY, &v);
    }
}

// ---------------------------------------------------------------------------------------------
// Going there

/// A handle of its own on the same map (the extern type has no `Clone`).
fn own(map: &Map) -> Map {
    map.unchecked_ref::<JsValue>().clone().unchecked_into()
}

fn call(map: &Map, method: &str, args: &[JsValue]) -> Option<JsValue> {
    let f = js_sys::Reflect::get(map, &method.into()).ok()?.dyn_into::<js_sys::Function>().ok()?;
    f.apply(map, &args.iter().collect::<js_sys::Array>()).ok()
}

/// Runs `f` once the map has stopped moving (right away if it isn't moving).
fn after_move(map: &Map, f: impl FnOnce() + 'static) {
    let moving = call(map, "isMoving", &[]).and_then(|v| v.as_bool()).unwrap_or(false);
    if !moving {
        f();
        return;
    }
    let f = Closure::once_into_js(f);
    call(map, "once", &["moveend".into(), f]);
}

fn go(map: &Map, pois: Pois, c: &Choice) {
    let opts = crate::maplibre::js(&serde_json::json!({ "center": [c.lon, c.lat], "zoom": c.zoom, "essential": true, "speed": 1.6, "maxDuration": 3000 }));
    call(map, "flyTo", &[opts]);
    let (m, c) = (own(map), c.clone());
    after_move(map, move || {
        if PIN_KINDS.contains(&c.kind.as_str()) {
            pois.open_titled(&c.name);
        } else if c.marked() {
            crate::coords::show_at(&m, c.lon, c.lat);
        }
    });
}

// ---------------------------------------------------------------------------------------------
// The box

/// The search box with its suggestions. `base` is the site root (absolute, ending in '/').
pub fn view(map: StoredValue<Option<Rc<MapView>>, LocalStorage>, pois: Pois, base: String) -> impl IntoView {
    let text = RwSignal::new(String::new());
    let list = RwSignal::new(Vec::<Choice>::new());
    // Above the list: "Senaste sökningar", "Laddar…" or that nothing was found.
    let note = RwSignal::new(String::new());
    let active = RwSignal::new(None::<usize>);
    let open = RwSignal::new(false);
    let ready = RwSignal::new(0u32);
    // Enter was pressed before the index was loaded: go to the best match once it is.
    let pending = RwSignal::new(false);
    let input = NodeRef::<leptos::html::Input>::new();

    let center = move || map.with_value(|m| m.as_ref().map(|m| m.map.get_center()).map(|c| (c.lng(), c.lat())));
    let base = StoredValue::new(base);
    let start_load = move || spawn_local(load(base.get_value(), ready));

    // Recomputes the list for what is typed.
    let refresh = move || {
        let q = text.get_untracked();
        let q = q.trim();
        active.set(None);
        if q.is_empty() {
            let r = recent();
            note.set(if r.is_empty() { String::new() } else { "Senaste sökningar".into() });
            list.set(r);
            return;
        }
        if let Some(c) = coords_choice(q) {
            note.set(String::new());
            list.set(vec![c]);
            return;
        }
        if q.chars().count() < MIN_CHARS {
            note.set(String::new());
            list.set(Vec::new());
            return;
        }
        match LOAD.get() {
            Load::Idle | Load::Loading if INDEX.with_borrow(Option::is_none) => {
                note.set("Laddar ortnamn…".into());
                list.set(Vec::new());
                return;
            }
            Load::Failed => {
                note.set("Sökningen fungerar inte just nu. Du kan skriva koordinater.".into());
                list.set(Vec::new());
                return;
            }
            _ => {}
        }
        let t = ms();
        let hits = suggest(q, center());
        note.set(if hits.is_empty() && q.chars().count() >= 3 { NOT_FOUND.into() } else { String::new() });
        list.set(hits);
        // For measuring the time per keystroke (see the browser tests).
        if let Some(w) = web_sys::window() {
            let _ = js_sys::Reflect::set(&w, &"__searchMs".into(), &(ms() - t).into());
        }
    };

    let choose = move |c: Choice| {
        open.set(false);
        pending.set(false);
        note.set(String::new());
        if c.kind != COORDS_KIND {
            text.set(c.name.clone());
        }
        remember(&c);
        // Closes the phone's keyboard so the map gets the whole screen back.
        if let Some(el) = input.get_untracked() {
            let _ = el.blur();
        }
        map.with_value(|m| m.as_ref().map(|m| go(&m.map, pois, &c)));
    };

    // Enter or "Sök": the highlighted suggestion, else the best one.
    let submit = move || {
        let q = text.get_untracked();
        let q = q.trim().to_string();
        if q.is_empty() {
            return;
        }
        if let Some(c) = active.get_untracked().and_then(|i| list.with_untracked(|l| l.get(i).cloned())) {
            choose(c);
            return;
        }
        if let Some(c) = coords_choice(&q) {
            choose(c);
            return;
        }
        if INDEX.with_borrow(Option::is_none) && matches!(LOAD.get(), Load::Idle | Load::Loading) {
            pending.set(true);
            note.set("Söker…".into());
            open.set(true);
            start_load();
            return;
        }
        match suggest(&q, center()).into_iter().next() {
            Some(c) => choose(c),
            None => {
                note.set(if LOAD.get() == Load::Failed { "Sökningen fungerar inte just nu. Du kan skriva koordinater.".into() } else { NOT_FOUND.into() });
                list.set(Vec::new());
                open.set(true);
            }
        }
    };

    // The index arrived: update the list (or finish an Enter pressed while loading).
    Effect::new(move |_| {
        if ready.get() == 0 {
            return;
        }
        if pending.get_untracked() && INDEX.with_borrow(Option::is_some) {
            pending.set(false);
            submit();
        } else if open.get_untracked() {
            refresh();
        }
    });

    // A tap or click outside the box closes the list.
    let _outside = window_event_listener(ev::pointerdown, move |e| {
        let inside = e.target().and_then(|t| t.dyn_into::<web_sys::Element>().ok()).and_then(|el| el.closest(".search").ok().flatten()).is_some();
        if !inside {
            open.set(false);
        }
    });

    let on_key = move |e: ev::KeyboardEvent| {
        let n = list.with_untracked(Vec::len);
        match e.key().as_str() {
            "ArrowDown" if n > 0 => {
                e.prevent_default();
                open.set(true);
                active.update(|a| *a = Some(a.map_or(0, |i| (i + 1) % n)));
            }
            "ArrowUp" if n > 0 => {
                e.prevent_default();
                open.set(true);
                active.update(|a| *a = Some(a.map_or(n - 1, |i| (i + n - 1) % n)));
            }
            "Escape" => {
                e.stop_propagation();
                if open.get_untracked() {
                    open.set(false);
                } else {
                    text.set(String::new());
                }
            }
            _ => {}
        }
    };

    view! {
        <form class="search" role="search" on:submit=move |e| {
            e.prevent_default();
            submit();
        }>
            <input type="search" class="search-input" node_ref=input
                placeholder="Sök plats, adress eller koordinater" aria-label="Sök plats, adress eller koordinater"
                autocomplete="off" spellcheck="false" enterkeyhint="search"
                role="combobox" aria-autocomplete="list" aria-controls="search-list"
                aria-expanded=move || if open.get() && !list.with(Vec::is_empty) { "true" } else { "false" }
                aria-activedescendant=move || active.get().map(|i| format!("search-option-{i}")).unwrap_or_default()
                prop:value=move || text.get()
                on:focus=move |_| {
                    start_load();
                    refresh();
                    open.set(true);
                }
                on:input=move |e| {
                    text.set(event_target_value(&e));
                    refresh();
                    open.set(true);
                }
                on:keydown=on_key />
            <button type="submit" class="search-button">"Sök"</button>
            {move || (open.get() && (!note.get().is_empty() || !list.with(Vec::is_empty))).then(|| view! {
                <div class="search-results">
                    <p class="search-msg">{move || note.get()}</p>
                    <ul class="search-list" id="search-list" role="listbox" aria-label="Förslag">
                        {move || list.get().into_iter().enumerate().map(|(i, c)| {
                            let meta = c.meta();
                            let coords = c.kind == COORDS_KIND;
                            let name = c.name.clone();
                            view! {
                                <li role="option" id=format!("search-option-{i}")
                                    class="search-hit" class:active=move || active.get() == Some(i) class:search-coords=coords
                                    aria-selected=move || if active.get() == Some(i) { "true" } else { "false" }
                                    // Keeps the focus in the box (no blur and keyboard flicker on a click).
                                    on:mousedown=|e| e.prevent_default()
                                    on:click=move |_| choose(c.clone())>
                                    <span class="search-name">{name}</span>
                                    {(!meta.is_empty()).then(|| view! { <span class="search-kind">{meta}</span> })}
                                </li>
                            }
                        }).collect_view()}
                    </ul>
                </div>
            })}
        </form>
    }
}
