//! What the viewer remembers between visits, in this browser only: the maps on each side,
//! one map or two, the divider and the place last looked at. (The AI choice and the pins'
//! settings remember themselves.) Storage may be blocked or empty; everything then falls
//! back to the defaults.

use web_sys::window;

const LEFT_KEY: &str = "map-left";
const RIGHT_KEY: &str = "map-right";
const COMPARE_KEY: &str = "map-compare";
const SPLIT_KEY: &str = "map-split";
const VIEW_KEY: &str = "map-view";

fn get(key: &str) -> Option<String> {
    window()?.local_storage().ok()??.get_item(key).ok()?
}

fn set(key: &str, value: &str) {
    if let Some(s) = window().and_then(|w| w.local_storage().ok().flatten()) {
        let _ = s.set_item(key, value);
    }
}

/// The remembered maps (left, right), each if any.
pub fn maps() -> (Option<String>, Option<String>) {
    (get(LEFT_KEY), get(RIGHT_KEY))
}

pub fn save_maps(left: &str, right: &str) {
    if !left.is_empty() {
        set(LEFT_KEY, left);
    }
    if !right.is_empty() {
        set(RIGHT_KEY, right);
    }
}

/// Two maps side by side (the default) or one.
pub fn compare() -> bool {
    get(COMPARE_KEY).is_none_or(|v| v != "0")
}

/// Divider position, 0..1 of the window width.
pub fn split() -> f64 {
    get(SPLIT_KEY).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).map_or(0.5, |v| v.clamp(0.05, 0.95))
}

pub fn save_compare(compare: bool, split: f64) {
    set(COMPARE_KEY, if compare { "1" } else { "0" });
    set(SPLIT_KEY, &format!("{split:.3}"));
}

/// Where to open: the place last looked at as ([lon, lat], zoom), unless the address names
/// one (`#zoom/lat/lon`, which MapLibre reads itself).
pub fn start_view() -> Option<([f64; 2], f64)> {
    if window()?.location().hash().ok().is_some_and(|h| h.len() > 1) {
        return None;
    }
    let v = get(VIEW_KEY)?;
    let mut it = v.split('/').map(|p| p.parse::<f64>().ok().filter(|x| x.is_finite()));
    let (zoom, lat, lon) = (it.next()??, it.next()??, it.next()??);
    ((-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) && (0.0..=22.0).contains(&zoom)).then_some(([lon, lat], zoom))
}

pub fn save_view(zoom: f64, lat: f64, lon: f64) {
    set(VIEW_KEY, &format!("{zoom:.2}/{lat:.5}/{lon:.5}"));
}
