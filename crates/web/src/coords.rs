//! Right-click (or press and hold on a touch screen) shows the spot's coordinates, in degrees
//! and in SWEREF 99 TM, each with a button that copies it.

use std::cell::{Cell, RefCell};

use wasm_bindgen::{JsCast, prelude::*};
use web_sys::window;

use crate::maplibre::Map;

/// How long a finger must rest on the map before it counts as a press and hold.
const HOLD_MS: i32 = 600;
/// Distance from the screen's edges, CSS px.
const GUTTER: f64 = 16.0;
/// Gap between the pin and the box, CSS px (a line joins them).
const GAP: f64 = 40.0;

thread_local! {
    /// The open box with its pin and line (only one at a time). They live on the page, not
    /// in the map, so they sit above the compare divider; moving the map closes them.
    static OPEN: RefCell<Vec<web_sys::Element>> = const { RefCell::new(Vec::new()) };
    /// The pending press and hold, if a finger is down.
    static HOLD: Cell<Option<i32>> = const { Cell::new(None) };
    /// Screen position of the open box's spot.
    static SPOT: Cell<Option<(f64, f64)>> = const { Cell::new(None) };
    /// Counts the boxes opened, so a late `add_action` doesn't land in a newer box.
    static SHOWN: Cell<u32> = const { Cell::new(0) };
    /// What `attach` was given, for `show_at`.
    static ON_SHOW: RefCell<Option<OnShow>> = const { RefCell::new(None) };
}

/// Called with each new box (its number for `add_action`, the screen x and the lon/lat), so
/// the page can offer more there, such as the original photos of that spot.
pub type OnShow = std::rc::Rc<dyn Fn(u32, f64, f64, f64)>;

/// Where a map event happened: screen position (the map fills the window) and lon/lat.
struct At {
    x: f64,
    y: f64,
    lon: f64,
    lat: f64,
}

fn at(ev: &JsValue) -> At {
    let ev = ev.unchecked_ref::<crate::maplibre::MapMouseEvent>();
    let (ll, point) = (ev.lng_lat(), ev.point());
    let y = js_sys::Reflect::get(&point, &"y".into()).ok().and_then(|v| v.as_f64()).unwrap_or(0.0);
    At { x: point.x(), y, lon: ll.lng(), lat: ll.lat() }
}

/// Hooks the coordinates box up to the map.
pub fn attach(map: &Map, on_show: OnShow) {
    ON_SHOW.set(Some(on_show.clone()));
    let on = |event: &str, f: Box<dyn FnMut(JsValue) + 'static>| {
        let c = Closure::wrap(f);
        map.on(event, c.as_ref().unchecked_ref());
        c.forget();
    };
    let o = on_show.clone();
    on("contextmenu", Box::new(move |ev| show(at(&ev), &o)));

    // Touch: MapLibre has no press-and-hold event (and iOS sends no contextmenu).
    on("touchstart", Box::new(move |ev| {
        cancel_hold();
        let touches = js_sys::Reflect::get(&ev, &"originalEvent".into())
            .and_then(|e| js_sys::Reflect::get(&e, &"touches".into()))
            .and_then(|t| js_sys::Reflect::get(&t, &"length".into()))
            .ok()
            .and_then(|n| n.as_f64());
        if touches != Some(1.0) {
            return;
        }
        let (spot, o) = (at(&ev), on_show.clone());
        let fire = Closure::once_into_js(move || {
            HOLD.set(None);
            show(spot, &o);
        });
        let id = window().unwrap().set_timeout_with_callback_and_timeout_and_arguments_0(fire.unchecked_ref(), HOLD_MS);
        HOLD.set(id.ok());
    }));
    for event in ["touchmove", "touchend", "touchcancel"] {
        on(event, Box::new(|_| cancel_hold()));
    }
    for event in ["movestart", "click"] {
        on(event, Box::new(|_| {
            cancel_hold();
            close();
        }));
    }
    let c = Closure::<dyn FnMut(web_sys::KeyboardEvent)>::new(|ev: web_sys::KeyboardEvent| {
        if ev.key() == "Escape" {
            close();
        }
    });
    let _ = window().unwrap().add_event_listener_with_callback("keydown", c.as_ref().unchecked_ref());
    c.forget();
}

/// Shows the box for a lon/lat on the map (e.g. found by the place search), as if it had
/// been right-clicked there. Call it once the map has stopped moving: moving closes it.
pub fn show_at(map: &Map, lon: f64, lat: f64) {
    let Some(on_show) = ON_SHOW.with_borrow(Clone::clone) else { return };
    let Ok(project) = js_sys::Reflect::get(map, &"project".into()).and_then(|f| f.dyn_into::<js_sys::Function>()) else { return };
    let Ok(point) = project.call1(map, &js_sys::Array::of2(&lon.into(), &lat.into())) else { return };
    let get = |k: &str| js_sys::Reflect::get(&point, &k.into()).ok().and_then(|v| v.as_f64()).unwrap_or(0.0);
    show(At { x: get("x"), y: get("y"), lon, lat }, &on_show);
}

fn cancel_hold() {
    if let Some(id) = HOLD.take() {
        window().unwrap().clear_timeout_with_handle(id);
    }
}

fn close() {
    for el in OPEN.take() {
        el.remove();
    }
}

fn show(at: At, on_show: &OnShow) {
    close();
    SHOWN.set(SHOWN.get() + 1);
    let (e, n) = common::sweref::to_grid(at.lon, at.lat);
    let degrees = format!("{:.5}, {:.5}", at.lat, at.lon);
    let grid = format!("N {n:.0}, E {e:.0}");

    let win = window().unwrap();
    let doc = win.document().unwrap();
    let el = doc.create_element("div").unwrap();
    el.set_class_name("coords");
    // Only our own numbers go into the markup.
    el.set_inner_html(&format!(
        r#"<button type="button" class="coords-close" aria-label="Stäng">✕</button>
        <div class="coords-title">Koordinater här</div>
        <div class="coords-row"><span class="coords-label">Grader (WGS 84)</span>
            <input class="coords-value" readonly value="{degrees}"><button type="button" data-copy="{degrees}">Kopiera</button></div>
        <div class="coords-row"><span class="coords-label">SWEREF 99 TM</span>
            <input class="coords-value" readonly value="{grid}"><button type="button" data-copy="{grid}">Kopiera</button></div>"#
    ));
    for i in 1..=2 {
        let Ok(Some(button)) = el.query_selector(&format!(".coords-row:nth-of-type({}) button", i + 1)) else { continue };
        let b = button.clone();
        let c = Closure::<dyn FnMut()>::new(move || copy(&b));
        let _ = button.add_event_listener_with_callback("click", c.as_ref().unchecked_ref());
        c.forget();
    }
    if let Ok(Some(button)) = el.query_selector(".coords-close") {
        let c = Closure::<dyn FnMut()>::new(close);
        let _ = button.add_event_listener_with_callback("click", c.as_ref().unchecked_ref());
        c.forget();
    }
    // The line to the box first, then the pin on top of it.
    let (line, pin) = (doc.create_element("div").unwrap(), doc.create_element("div").unwrap());
    line.set_class_name("coords-line");
    pin.set_class_name("coords-pin");
    let body = doc.body().unwrap();
    for e in [&el, &line, &pin] {
        let _ = body.append_child(e);
    }
    OPEN.set(vec![el, line, pin]);
    SPOT.set(Some((at.x, at.y)));
    layout();
    on_show(SHOWN.get(), at.x, at.lon, at.lat);
}

/// Puts the box below the spot (above it if there's no room), centred on it and kept on
/// screen so it never covers the pin, and draws the line from the pin to the box.
fn layout() {
    let Some((x, y)) = SPOT.get() else { return };
    let parts = OPEN.with_borrow(|open| open.clone());
    let [el, line, pin] = parts.as_slice() else { return };
    let win = window().unwrap();
    let html = el.unchecked_ref::<web_sys::HtmlElement>();
    let size = |v: Result<JsValue, JsValue>| v.ok().and_then(|v| v.as_f64()).unwrap_or(0.0);
    let (vw, vh) = (size(win.inner_width()), size(win.inner_height()));
    let (w, h) = (html.offset_width() as f64, html.offset_height() as f64);
    let left = (x - w / 2.0).min(vw - w - GUTTER).max(GUTTER);
    let below = y + GAP + h + GUTTER <= vh || y - GAP - h < GUTTER;
    let top = if below { y + GAP } else { y - GAP - h }.min(vh - h - GUTTER).max(GUTTER);
    place(html, left, top);

    let (ex, ey) = (x.clamp(left, left + w), y.clamp(top, top + h));
    let line = line.unchecked_ref::<web_sys::HtmlElement>();
    place(line, x, y);
    let _ = line.style().set_property("width", &format!("{}px", (ex - x).hypot(ey - y)));
    let _ = line.style().set_property("transform", &format!("rotate({}rad)", (ey - y).atan2(ex - x)));
    place(pin.unchecked_ref(), x, y);
}

/// Adds a big button to box number `shown` (if it is still open) that closes the box and
/// runs `f`.
pub fn add_action(shown: u32, label: &str, f: impl Fn() + 'static) {
    if SHOWN.get() != shown {
        return;
    }
    let Some(el) = OPEN.with_borrow(|open| open.first().cloned()) else { return };
    let doc = window().unwrap().document().unwrap();
    let button = doc.create_element("button").unwrap();
    let _ = button.set_attribute("type", "button");
    button.set_class_name("coords-action");
    button.set_text_content(Some(label));
    let c = Closure::<dyn FnMut()>::new(move || {
        close();
        f();
    });
    let _ = button.add_event_listener_with_callback("click", c.as_ref().unchecked_ref());
    c.forget();
    // Right under the title, so it's the first thing seen.
    let title = el.query_selector(".coords-title").ok().flatten();
    let _ = el.insert_before(&button, title.and_then(|t| t.next_sibling()).as_ref());
    layout();
}

fn place(el: &web_sys::HtmlElement, left: f64, top: f64) {
    let _ = el.style().set_property("left", &format!("{left}px"));
    let _ = el.style().set_property("top", &format!("{top}px"));
}

/// Copies the button's text to the clipboard, or selects the field next to it where the
/// clipboard isn't available (it needs https or localhost), so it can be copied by hand.
fn copy(button: &web_sys::Element) {
    let text = button.get_attribute("data-copy").unwrap_or_default();
    let clipboard = js_sys::Reflect::get(&window().unwrap(), &"navigator".into()).and_then(|n| js_sys::Reflect::get(&n, &"clipboard".into())).ok().filter(|c| !c.is_undefined());
    let write = clipboard.as_ref().and_then(|c| {
        let f = js_sys::Reflect::get(c, &"writeText".into()).ok()?.dyn_into::<js_sys::Function>().ok()?;
        f.call1(c, &text.into()).ok()?.dyn_into::<js_sys::Promise>().ok()
    });
    let b = button.clone();
    let done = move |ok: bool| {
        if ok {
            b.set_text_content(Some("Kopierat ✓"));
        } else if let Some(input) = b.previous_element_sibling()
            && let Ok(select) = js_sys::Reflect::get(&input, &"select".into())
            && let Ok(select) = select.dyn_into::<js_sys::Function>()
        {
            let _ = select.call0(&input);
            b.set_text_content(Some("Tryck Ctrl+C"));
        }
    };
    match write {
        Some(p) => wasm_bindgen_futures::spawn_local(async move {
            done(wasm_bindgen_futures::JsFuture::from(p).await.is_ok());
        }),
        None => done(false),
    }
}
