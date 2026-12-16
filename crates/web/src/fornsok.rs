//! Every known archaeological remain (RAÄ Fornsök) as small dots: a GeoJSON circle layer on
//! the main map and on the comparison map, below the curated pins (which are HTML markers).
//! `fornsok.json` (written by `stitch pois`) is only fetched when the layer is switched on.

use crate::maplibre::{Map, js};
use crate::pois::{Card, Link};
use serde_json::{Value, json};
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::{JsCast, JsValue, prelude::Closure};

const SOURCE: &str = "fornsok";
const LAYER: &str = "fornsok-dots";
/// Dots appear from this zoom (5–6 thousand of them are too many to read further out).
const MIN_ZOOM: f64 = 10.0;
/// How far from a tap (CSS px) a dot still counts as tapped.
const TAP_PX: f64 = 14.0;

/// Type groups, their colours and names (the legend in the settings).
pub const GROUPS: [(&str, &str, &str); 6] = [
    ("vrak", "#2b7bd6", "Vrak"),
    ("ristning", "#d3462f", "Hällristningar"),
    ("grav", "#8e5bc7", "Gravar och rösen"),
    ("bebyggelse", "#c88a1a", "Boplatser och hus"),
    ("sjomarke", "#18a08a", "Sjömärken"),
    ("ovrigt", "#7d8590", "Övrigt"),
];

#[derive(serde::Deserialize)]
struct File {
    credit: String,
    page: String,
    types: Vec<String>,
    type_groups: Vec<String>,
    statuses: Vec<String>,
    /// [lon, lat, type, status, uuid, raa_nummer, text]
    items: Vec<(f64, f64, usize, usize, String, String, String)>,
}

thread_local! {
    static DATA: RefCell<Option<Rc<File>>> = Default::default();
    /// The maps showing the dots: the main map first, then the current comparison map.
    static MAPS: RefCell<Vec<Map>> = Default::default();
    static VISIBLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn own(map: &Map) -> Map {
    map.unchecked_ref::<JsValue>().clone().unchecked_into()
}

/// The main map (call once, when it is created).
pub fn attach_main(map: &Map) {
    MAPS.with(|m| m.borrow_mut().insert(0, own(map)));
    when_loaded(map, |m| apply(m));
}

/// A new comparison map replaces the previous one.
pub fn attach_compare(map: &Map) {
    MAPS.with(|m| {
        let mut m = m.borrow_mut();
        m.truncate(1);
        m.push(own(map));
    });
    when_loaded(map, |m| apply(m));
}

/// Runs `f` once the map's style has loaded.
fn when_loaded(map: &Map, f: fn(&Map)) {
    if map.is_style_loaded() {
        f(map);
        return;
    }
    let m = own(map);
    let c = Closure::<dyn FnMut(JsValue)>::once(move |_: JsValue| f(&m));
    map.on("load", c.as_ref().unchecked_ref());
    c.forget();
}

fn geojson(f: &File) -> Value {
    let features: Vec<Value> = f
        .items
        .iter()
        .enumerate()
        .map(|(i, it)| {
            let g = f.type_groups.get(it.2).map_or("ovrigt", String::as_str);
            json!({ "type": "Feature", "properties": { "i": i, "g": g }, "geometry": { "type": "Point", "coordinates": [it.0, it.1] } })
        })
        .collect();
    json!({ "type": "FeatureCollection", "features": features })
}

/// Adds the layer to `map` if the data is here, and shows or hides it.
fn apply(map: &Map) {
    if !map.is_style_loaded() {
        return;
    }
    let Some(data) = DATA.with(|d| d.borrow().clone()) else { return };
    let visible = VISIBLE.with(|v| v.get());
    if map.get_layer(LAYER).is_none() {
        if !visible {
            return;
        }
        map.add_source(SOURCE, &js(&json!({ "type": "geojson", "data": geojson(&data) })));
        let mut color = vec![json!("match"), json!(["get", "g"])];
        for (key, c, _) in GROUPS {
            color.push(json!(key));
            color.push(json!(c));
        }
        color.push(json!("#7d8590"));
        map.add_layer(
            &js(&json!({
                "id": LAYER, "type": "circle", "source": SOURCE, "minzoom": MIN_ZOOM,
                "paint": {
                    "circle-color": color,
                    "circle-radius": ["interpolate", ["linear"], ["zoom"], 10, 2.5, 13, 4.5, 16, 7],
                    "circle-stroke-color": "#ffffff",
                    "circle-stroke-width": ["interpolate", ["linear"], ["zoom"], 10, 0.5, 14, 1.5],
                    "circle-opacity": 0.85,
                    "circle-stroke-opacity": 0.85
                }
            })),
            None,
        );
    }
    map.set_layout_property(LAYER, "visibility", &(if visible { "visible" } else { "none" }).into());
}

/// Shows or hides the dots, loading `<base>fornsok.json` the first time.
pub fn set_visible(base: &str, on: bool) {
    VISIBLE.with(|v| v.set(on));
    if on && DATA.with(|d| d.borrow().is_none()) {
        let url = format!("{base}fornsok.json");
        wasm_bindgen_futures::spawn_local(async move {
            let Ok(r) = gloo_net::http::Request::get(&url).send().await else { return };
            match r.json::<File>().await {
                Ok(f) => {
                    DATA.with(|d| *d.borrow_mut() = Some(Rc::new(f)));
                    MAPS.with(|m| m.borrow().iter().for_each(apply));
                }
                Err(e) => web_sys::console::warn_1(&format!("fornsok.json: {e}").into()),
            }
        });
        return;
    }
    MAPS.with(|m| m.borrow().iter().for_each(apply));
}

/// A plainer name for some of RAÄ's types (the card's title).
fn title(typ: &str) -> String {
    match typ {
        "Fartygs-/båtlämning" => "Skeppsvrak".into(),
        "Bytomt/gårdstomt" => "Gammal gårdstomt".into(),
        "Lägenhetsbebyggelse" => "Torp eller backstuga".into(),
        "Husgrund, historisk tid" => "Husgrund".into(),
        "Grav markerad av sten/block" => "Grav markerad med sten".into(),
        "Naturföremål/-bildning med bruk, tradition eller namn" => "Plats med namn eller sägen".into(),
        "Grav - uppgift om typ saknas" => "Grav".into(),
        "Ristning, medeltid/historisk tid" => "Ristning".into(),
        t => t.to_string(),
    }
}

/// The card of the dot under a map click, if any.
pub fn card_at(ev: &JsValue) -> Option<Card> {
    if !VISIBLE.with(|v| v.get()) {
        return None;
    }
    let get = |v: &JsValue, k: &str| js_sys::Reflect::get(v, &k.into()).ok();
    let point = get(ev, "point")?;
    let (x, y) = (get(&point, "x")?.as_f64()?, get(&point, "y")?.as_f64()?);
    let map = MAPS.with(|m| m.borrow().first().map(own))?;
    if map.get_layer(LAYER).is_none() || map.get_zoom() < MIN_ZOOM {
        return None;
    }
    let hits = map.query_rendered_features(&js(&[[x - TAP_PX, y - TAP_PX], [x + TAP_PX, y + TAP_PX]]), &js(&json!({ "layers": [LAYER] })));
    // The dot nearest the tap.
    let mut best: Option<(f64, usize)> = None;
    let data = DATA.with(|d| d.borrow().clone())?;
    for f in hits.iter() {
        let Some(i) = get(&f, "properties").and_then(|p| get(&p, "i")).and_then(|v| v.as_f64()) else { continue };
        let it = data.items.get(i as usize)?;
        let p = js_sys::Reflect::get(&map, &"project".into()).ok()?.unchecked_into::<js_sys::Function>();
        let px = p.call1(&map, &js(&[it.0, it.1])).ok()?;
        let d = (get(&px, "x")?.as_f64()? - x).hypot(get(&px, "y")?.as_f64()? - y);
        if best.is_none_or(|b| d < b.0) {
            best = Some((d, i as usize));
        }
    }
    let (_, i) = best?;
    let (_, _, t, s, uuid, nr, text) = &data.items[i];
    let typ = data.types.get(*t).cloned().unwrap_or_default();
    let status = data.statuses.get(*s).cloned().unwrap_or_default();
    let mut facts = vec![("Typ".to_string(), typ.clone())];
    if !status.is_empty() {
        facts.push(("Bedömning".into(), status));
    }
    if !nr.is_empty() {
        facts.push(("Nummer".into(), nr.clone()));
    }
    Some(Card {
        chip: ("Fornlämning".into(), "#5b5f66".into(), crate::pois::REMAINS_ICON.into()),
        title: title(&typ),
        badge: None,
        photo: None,
        photo_link: None,
        facts,
        text: text.clone(),
        sources: vec![Link { name: format!("{} – Läs mer i Fornsök", data.credit), url: format!("{}{uuid}", data.page) }],
    })
}
