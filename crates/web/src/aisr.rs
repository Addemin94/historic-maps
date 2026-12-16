//! AI upscaling in the browser: the site only hosts the 1929–35 tiles up to their native zoom
//! (15), and zoom 16 and 17 are made here by running a small super-resolution network (SPAN,
//! fine-tuned on our own material) on the native tiles.
//!
//! A stitched map with an upscaling model gets an `aisr://` tile URL (see `tile_url`), which
//! MapLibre hands to the protocol registered by `register`:
//! - tiles up to the native zoom are fetched as usual;
//! - deeper tiles are cut from the 4x upscaled parent tile. The parent is upscaled once (with a
//!   `MARGIN` px border from its 8 neighbours, so tile edges don't show), and all its children
//!   (2x2 at the next zoom, 4x4 at the one after) are cut from the result straight away and
//!   cached. Jobs run one at a time, and a job whose tiles MapLibre no longer wants is skipped.
//!   While the engine is still starting, a deeper tile waits for it at most `ENGINE_WAIT_MS`
//!   and is otherwise cut from its parent without the model (as MapLibre would magnify it).
//!
//! The network runs as WebGL2 fragment shaders (the widest device support; nothing extra to
//! download but the ~0.8 MB of weights, and only once the map is zoomed past the native zoom).
//! Feature maps are RGBA16F texture arrays (4 channels per layer); each draw computes 16 output
//! channels into four layers (8 into two where uniform blocks are only 16 KB), with its
//! weights in a uniform buffer range. GPU work is issued about a frame's worth at a time,
//! waiting on a fence in between, so the map keeps drawing.
//!
//! Before first use the engine checks itself: the model file carries a test input (generated,
//! not stored) and the expected output at sample points, computed with PyTorch by `export.py`.
//! The test runs the whole delivery path (upscale, cut the children, upload them to a WebGL
//! texture as MapLibre does, read back), so browser quirks show up there; Firefox, for one,
//! uploads an ImageBitmap cropped from another ImageBitmap uncropped. If WebGL2 with float
//! render targets is missing, the model doesn't load or the check fails, the reason is logged
//! and `on_unavailable` is called, so the maps go back to ordinary magnification. One model
//! per page: the first one loaded is used for every upscaled map.

use js_sys::{Array, Object, Promise, Reflect};
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::{JsCast, JsValue, prelude::*};
use wasm_bindgen_futures::{JsFuture, future_to_promise};
use web_sys::{
    HtmlCanvasElement, ImageBitmap, WebGl2RenderingContext as Gl, WebGlBuffer, WebGlFramebuffer,
    WebGlProgram, WebGlTexture, WebGlUniformLocation,
};

pub const PROTOCOL: &str = "aisr";
/// Tile size of the native tiles, px.
const TILE: i32 = 256;
/// Context taken from each neighbour tile, px. Tiles upscaled with 16 px match an upscale of
/// the whole area to within 0.01 grey levels at their edges (12 px: 0.23, 8 px: 1.5).
const MARGIN: i32 = 16;
/// Upscaled parent tiles kept (their children: 8 MB each).
const CACHE: usize = 8;
/// Zooms below the native one that the 4x upscale provides (2x, 4x).
pub const LEVELS: u8 = 2;

/// URL template for a stitched map whose tiles past `native_maxzoom` are upscaled with the
/// model at `model_url`; `tiles` is the ordinary (absolute) template.
pub fn tile_url(tiles: &str, native_maxzoom: u8, model_url: &str) -> String {
    let enc = |s: &str| String::from(js_sys::encode_uri_component(s));
    format!("{PROTOCOL}://{{z}}/{{x}}/{{y}}?n={native_maxzoom}&t={}&m={}", enc(tiles), enc(model_url))
}

/// Whether this browser has what the engine needs (WebGL2 with float render targets); cheap,
/// downloads nothing, and only asked once.
pub fn capable() -> bool {
    thread_local!(static CAPABLE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });
    if let Some(c) = CAPABLE.with(|c| c.get()) {
        return c;
    }
    let c = probe_capable();
    CAPABLE.with(|cell| cell.set(Some(c)));
    c
}

fn probe_capable() -> bool {
    let canvas = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.create_element("canvas").ok())
        .and_then(|c| c.dyn_into::<HtmlCanvasElement>().ok());
    let gl = canvas.and_then(|c| c.get_context("webgl2").ok().flatten()).and_then(|g| g.dyn_into::<Gl>().ok());
    gl.is_some_and(|gl| gl.get_extension("EXT_color_buffer_float").ok().flatten().is_some())
}

/// Loads the model and runs the self-test (once; later calls return the same answer).
pub async fn check(model: &str) -> bool {
    if !capable() {
        web_sys::console::info_1(&"AI upscaling unavailable: no WebGL2 with float render targets".into());
        return false;
    }
    engine(model).await.is_some()
}

/// Waits a moment, so a background check doesn't compete with the map's first tiles.
pub async fn idle() {
    sleep(1500).await;
}

thread_local!(static ON_UNAVAILABLE: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) });

/// Called (once) if upscaling turns out not to work in this browser.
pub fn on_unavailable(f: impl Fn() + 'static) {
    ON_UNAVAILABLE.with(|c| *c.borrow_mut() = Some(Box::new(f)));
}

/// Registers the tile protocol with MapLibre (once).
pub fn register() {
    thread_local!(static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    if DONE.with(|d| d.replace(true)) {
        return;
    }
    let handler = Closure::<dyn Fn(JsValue, JsValue) -> Promise>::new(|params: JsValue, abort: JsValue| {
        future_to_promise(async move {
            let url = Reflect::get(&params, &"url".into())?.as_string().unwrap_or_default();
            let signal = Reflect::get(&abort, &"signal".into()).unwrap_or(JsValue::UNDEFINED);
            let data = load_tile(&url, signal).await?;
            let out = Object::new();
            Reflect::set(&out, &"data".into(), &data)?;
            Ok(out.into())
        })
    });
    crate::maplibre::add_protocol(PROTOCOL, handler.as_ref().unchecked_ref());
    handler.forget();
}

struct Request {
    z: u32,
    x: u32,
    y: u32,
    native: u32,
    template: String,
    model: String,
}

fn parse(url: &str) -> Option<Request> {
    let rest = url.strip_prefix(&format!("{PROTOCOL}://"))?;
    let (path, query) = rest.split_once('?')?;
    let mut zxy = path.split('/').map(|s| s.parse::<u32>().ok());
    let (z, x, y) = (zxy.next()??, zxy.next()??, zxy.next()??);
    let mut req = Request { z, x, y, native: 0, template: String::new(), model: String::new() };
    for kv in query.split('&') {
        let (k, v) = kv.split_once('=')?;
        let v = String::from(js_sys::decode_uri_component(v).ok()?);
        match k {
            "n" => req.native = v.parse().ok()?,
            "t" => req.template = v,
            "m" => req.model = v,
            _ => {}
        }
    }
    Some(req)
}

fn native_url(template: &str, z: u32, x: u32, y: u32) -> String {
    template.replace("{z}", &z.to_string()).replace("{x}", &x.to_string()).replace("{y}", &y.to_string())
}

fn window() -> web_sys::Window {
    web_sys::window().expect("window")
}

async fn load_tile(url: &str, signal: JsValue) -> Result<JsValue, JsValue> {
    let req = parse(url).ok_or_else(|| JsValue::from_str("bad aisr url"))?;
    if req.z <= req.native {
        let resp: web_sys::Response = JsFuture::from(window().fetch_with_str(&native_url(&req.template, req.z, req.x, req.y))).await?.dyn_into()?;
        if !resp.ok() {
            return Err(JsValue::from_str(&format!("tile {}: HTTP {}", url, resp.status())));
        }
        return JsFuture::from(resp.array_buffer()?).await;
    }
    let k = req.z - req.native;
    if k > LEVELS as u32 {
        return Err(JsValue::from_str("zoom beyond the upscaled levels"));
    }
    let (px, py) = (req.x >> k, req.y >> k);
    let levels = if STATE.with(|s| s.borrow().engine.is_some()) {
        parent(&req, px, py, signal).await?
    } else {
        // The engine is still starting (the maps use the model before its self-test has
        // passed, see `main`): wait a moment for it, then show this tile magnified as usual;
        // the upscale goes on and later requests get it.
        let job = {
            let req = Request { template: req.template.clone(), model: req.model.clone(), ..req };
            future_to_promise(async move { parent(&req, px, py, signal).await.map(JsValue::from) })
        };
        let wait = Promise::new(&mut |resolve, _| {
            let _ = window().set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ENGINE_WAIT_MS);
        });
        match JsFuture::from(Promise::race(&Array::of2(&job, &wait))).await {
            Ok(v) if v.is_instance_of::<Array>() => v.dyn_into()?,
            Err(e) if !STATE.with(|s| s.borrow().failed) => return Err(e),
            _ => return plain_child(&req, k, px, py).await,
        }
    };
    let level: Array = levels.get(k - 1).dyn_into()?;
    Ok(level.get(((req.y - (py << k)) << k) + (req.x - (px << k))))
}

/// How long a deeper tile waits for the engine to start before it is shown without the model.
const ENGINE_WAIT_MS: i32 = 1500;

/// A tile below the native zoom cut from its native parent without the model: the parent's
/// pixels, which MapLibre then magnifies as it would the parent itself.
async fn plain_child(req: &Request, k: u32, px: u32, py: u32) -> Result<JsValue, JsValue> {
    let parent: ImageBitmap = fetch_bitmap(native_url(&req.template, req.native, px, py)).await?.dyn_into().map_err(|_| JsValue::from_str("no tile"))?;
    let s = TILE >> k;
    let (i, j) = ((req.x - (px << k)) as i32, (req.y - (py << k)) as i32);
    let doc = window().document().ok_or("no document")?;
    let canvas: HtmlCanvasElement = doc.create_element("canvas")?.dyn_into()?;
    canvas.set_width(s as u32);
    canvas.set_height(s as u32);
    let ctx: web_sys::CanvasRenderingContext2d = canvas.get_context("2d")?.ok_or("no 2d context")?.dyn_into()?;
    let (s, x, y) = (s as f64, (i * s) as f64, (j * s) as f64);
    ctx.draw_image_with_image_bitmap_and_sw_and_sh_and_dx_and_dy_and_dw_and_dh(&parent, x, y, s, s, 0.0, 0.0, s, s)?;
    JsFuture::from(window().create_image_bitmap_with_html_canvas_element(&canvas)?).await
}

/// One upscaling job: resolves to the parent tile's children (see `Engine::children`).
struct Job {
    /// Tile template and parent tile.
    key: (String, u32, u32),
    done: Promise,
    /// Abort signals of the tile requests waiting for it.
    waiting: Rc<RefCell<Vec<JsValue>>>,
}

#[derive(Default)]
struct State {
    jobs: Vec<Job>,
    /// The last job queued; the next one starts after it.
    tail: Option<Promise>,
    engine: Option<Rc<Engine>>,
    /// The engine being set up (the self-test and the first tiles may both ask for it).
    loading: Option<Promise>,
    /// The model failed to load, WebGL2 isn't usable or the self-test failed.
    failed: bool,
}

thread_local!(static STATE: RefCell<State> = RefCell::new(State::default()));

async fn parent(req: &Request, px: u32, py: u32, signal: JsValue) -> Result<Array, JsValue> {
    let key = (req.template.clone(), px, py);
    let done = STATE.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(i) = s.jobs.iter().position(|j| j.key == key) {
            let job = s.jobs.remove(i);
            job.waiting.borrow_mut().push(signal.clone());
            let done = job.done.clone();
            s.jobs.push(job); // most recently used last
            return done;
        }
        let waiting = Rc::new(RefCell::new(vec![signal.clone()]));
        let prev = s.tail.clone();
        let (template, model, native) = (req.template.clone(), req.model.clone(), req.native);
        let w = waiting.clone();
        let job_key = key.clone();
        let done = future_to_promise(async move {
            let key = job_key;
            if let Some(p) = prev {
                let _ = JsFuture::from(p).await;
            }
            let aborted = |s: &JsValue| Reflect::get(s, &"aborted".into()).ok().and_then(|a| a.as_bool()).unwrap_or(false);
            if w.borrow().iter().all(aborted) {
                STATE.with(|s| s.borrow_mut().jobs.retain(|j| j.key != key));
                return Err(JsValue::from_str("aborted"));
            }
            let r = upscale_parent(&template, &model, native, px, py).await;
            if r.is_err() {
                STATE.with(|s| s.borrow_mut().jobs.retain(|j| j.key != key));
            }
            r
        });
        // The chain continues whether or not this job fails.
        let finished = done.clone();
        s.tail = Some(future_to_promise(async move {
            let _ = JsFuture::from(finished).await;
            Ok(JsValue::NULL)
        }));
        s.jobs.push(Job { key, done: done.clone(), waiting });
        while s.jobs.len() > CACHE {
            s.jobs.remove(0);
        }
        done
    });
    JsFuture::from(done).await?.dyn_into()
}

/// Fetches a native tile as an ImageBitmap; null if there is none (outside the map).
async fn fetch_bitmap(url: String) -> Result<JsValue, JsValue> {
    let resp: web_sys::Response = JsFuture::from(window().fetch_with_str(&url)).await?.dyn_into()?;
    if !resp.ok() {
        return Ok(JsValue::NULL);
    }
    let blob: web_sys::Blob = JsFuture::from(resp.blob()?).await?.dyn_into()?;
    let opts = web_sys::ImageBitmapOptions::new();
    opts.set_premultiply_alpha(web_sys::PremultiplyAlpha::None);
    opts.set_color_space_conversion(web_sys::ColorSpaceConversion::None);
    JsFuture::from(window().create_image_bitmap_with_blob_and_image_bitmap_options(&blob, &opts)?).await
}

/// Resolves to the parent's upscaled children (see `Engine::children`).
async fn upscale_parent(template: &str, model: &str, z: u32, px: u32, py: u32) -> Result<JsValue, JsValue> {
    let n = 1u32 << z;
    let tiles = Array::new();
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            let (x, y) = (px as i64 + dx as i64, py as i64 + dy as i64);
            let url = (x >= 0 && y >= 0 && x < n as i64 && y < n as i64).then(|| native_url(template, z, x as u32, y as u32));
            let tile = match url {
                // A tile that fails to load counts as missing.
                Some(u) => future_to_promise(async move { Ok(fetch_bitmap(u).await.unwrap_or(JsValue::NULL)) }),
                None => Promise::resolve(&JsValue::NULL),
            };
            tiles.push(&tile);
        }
    }
    let tiles: Array = JsFuture::from(Promise::all(&tiles)).await?.dyn_into()?;
    if !tiles.get(4).is_instance_of::<ImageBitmap>() {
        return Err(JsValue::from_str("no tile"));
    }
    let e = engine(model).await.ok_or_else(|| JsValue::from_str("AI upscaling unavailable"))?;
    e.upscale(&tiles).await?;
    Ok(e.children().await?.into())
}

/// Loads the model and sets up WebGL2 the first time; `None` if that failed (then never again).
async fn engine(model: &str) -> Option<Rc<Engine>> {
    if let Some(e) = STATE.with(|s| s.borrow().engine.clone()) {
        return Some(e);
    }
    if STATE.with(|s| s.borrow().failed) {
        return None;
    }
    // Set up once: later callers wait for the first one.
    if let Some(p) = STATE.with(|s| s.borrow().loading.clone()) {
        let _ = JsFuture::from(p).await;
        return STATE.with(|s| s.borrow().engine.clone());
    }
    let (done, resolve) = {
        let mut resolve = None;
        let p = Promise::new(&mut |r, _| resolve = Some(r));
        (p, resolve.expect("called synchronously"))
    };
    STATE.with(|s| s.borrow_mut().loading = Some(done));
    let finish = move || {
        STATE.with(|s| s.borrow_mut().loading = None);
        let _ = resolve.call0(&JsValue::NULL);
    };
    let r = async {
        let (e, test) = Engine::load(model, Options::default()).await?;
        e.self_test(&test).await?;
        Ok::<_, JsValue>(e)
    };
    match r.await {
        Ok(e) => {
            let e = Rc::new(e);
            STATE.with(|s| s.borrow_mut().engine = Some(e.clone()));
            finish();
            Some(e)
        }
        Err(err) => {
            web_sys::console::warn_2(&"AI upscaling unavailable, showing the maps without it:".into(), &err);
            STATE.with(|s| s.borrow_mut().failed = true);
            finish();
            ON_UNAVAILABLE.with(|c| c.borrow().as_ref().map(|f| f()));
            None
        }
    }
}

/// Engine settings (defaults for the map; the benchmark varies them).
#[derive(Clone, Copy)]
struct Options {
    /// Output channels per draw (8 or 16); 0 picks the largest that fits.
    outs: usize,
    float32: bool,
    batch: usize,
    fixed_batch: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { outs: 0, float32: false, batch: 2, fixed_batch: false }
    }
}

/// A conv's weights: `w` is [out][in][tap] (tap = ky * 3 + kx), `b` per output.
struct Conv {
    outs: usize,
    ins: usize,
    taps: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Weights in the browser format written by `export.py` (`SRW1`): SPAN with grey input and
/// output, reparameterised convs only, f16.
struct Weights {
    feat: usize,
    scale: usize,
    /// Convs in network order.
    convs: Vec<Conv>,
    /// Self-test: (x, y, expected value) in the upscaled tile, for the `test_input` pattern.
    test: Vec<(u32, u32, u8)>,
}

impl Weights {
    fn parse(b: &[u8]) -> Result<Self, String> {
        if b.len() < 20 || &b[..4] != b"SRW1" {
            return Err("not an SRW1 model".into());
        }
        let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        let (version, feat, scale, blocks) = (u(4), u(8), u(12), u(16));
        if version != 3 || blocks != 6 || !feat.is_multiple_of(8) {
            return Err(format!("unsupported model (version {version}, {feat} channels, {blocks} blocks)"));
        }
        let mut shapes = vec![(feat, 1, 9)];
        shapes.extend(std::iter::repeat_n((feat, feat, 9), 3 * blocks + 1));
        shapes.push((feat, 4 * feat, 1));
        shapes.push((scale * scale, feat, 9));
        let mut at = 20;
        let mut take = |n: usize| -> Result<Vec<f32>, String> {
            let end = at + 2 * n;
            let v = b.get(at..end).ok_or("truncated model")?.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect();
            at = end;
            Ok(v)
        };
        let mut convs = Vec::new();
        for (o, i, t) in shapes {
            let w = take(o * i * t)?;
            convs.push(Conv { outs: o, ins: i, taps: t, w, b: take(o)? });
        }
        // Self-test: expected output at sample points for the `test_input` pattern.
        let rest = &b[at..];
        if rest.len() < 8 || &rest[..4] != b"TEST" {
            return Err("model has no self-test block".into());
        }
        let count = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
        let points = rest.get(8..8 + 5 * count).ok_or("truncated self-test block")?;
        let test = points
            .chunks_exact(5)
            .map(|c| (u16::from_le_bytes([c[0], c[1]]) as u32, u16::from_le_bytes([c[2], c[3]]) as u32, c[4]))
            .collect();
        Ok(Self { feat, scale, convs, test })
    }
}

/// The self-test input at (x, y), 0..255: a non-symmetric mix of a triangle wave across, a
/// faster one along the diagonal and hashed noise (integer maths, so `export.py` makes exactly
/// the same image).
fn test_input(x: u32, y: u32) -> u8 {
    let tri = |v: u32| {
        let m = v % 64;
        (if m > 32 { 64 - m } else { m }) * 4
    };
    let h = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263)).wrapping_mul(2_246_822_519) >> 28;
    (tri(x) + tri(2 * y + x) / 2 + h * 4).min(255) as u8
}

fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = match e {
        0 if m == 0 => s << 31,
        0 => {
            // Subnormal: normalise.
            let shift = m.leading_zeros() - 21;
            (s << 31) | ((113 - shift) << 23) | ((m << shift) & 0x3ff) << 13
        }
        31 => (s << 31) | 0x7f80_0000 | (m << 13),
        _ => (s << 31) | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// What a conv draw does with its output channels.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Linear,
    Silu,
    /// SPAB's attention: (out + residual) * (sigmoid(out) - 0.5).
    Spab,
}

struct Program {
    prog: WebGlProgram,
    inputs: Vec<Option<WebGlUniformLocation>>,
    res: Option<WebGlUniformLocation>,
    res_layer: Option<WebGlUniformLocation>,
}

/// One draw: `outs` output channels of a conv.
struct Draw {
    prog: usize,
    inputs: Vec<usize>,
    out: usize,
    out_layer: i32,
    /// Residual texture (Spab).
    res: Option<usize>,
    /// Byte range of its weights in the uniform buffer.
    ubo: (i32, i32),
}

struct Engine {
    gl: Gl,
    canvas: HtmlCanvasElement,
    programs: Vec<Program>,
    grey: Program,
    out: Program,
    /// Feature arrays (texture, layers).
    textures: Vec<(WebGlTexture, i32)>,
    /// The parent tile and its neighbours (3x3 tiles).
    input: WebGlTexture,
    /// Self-test comparison program.
    check: WebGlProgram,
    fb: WebGlFramebuffer,
    ubo: WebGlBuffer,
    /// Draws grouped into convs (the unit between fences).
    convs: Vec<Vec<Draw>>,
    /// Texture holding the input as one grey channel, and the upsampler's output.
    grey_tex: usize,
    up_tex: usize,
    n: i32,
    /// Convs issued between fences (adapted to the GPU's speed unless `fixed_batch`).
    batch: std::cell::Cell<usize>,
    fixed_batch: bool,
    /// Output channels per draw.
    outs: usize,
}

const VERTEX: &str = "#version 300 es
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
";

fn conv_shader(inputs: usize, layers: usize, taps: usize, mode: Mode, outs: usize) -> String {
    let groups = outs / 4;
    let len = taps * inputs * layers * outs + groups;
    let mut s = format!(
        "#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;
layout(std140) uniform W {{ vec4 w[{len}]; }};
uniform sampler2DArray u_res;
uniform int u_res_layer;
"
    );
    for g in 0..groups {
        s += &format!("layout(location = {g}) out vec4 o{g};\n");
    }
    for a in 0..inputs {
        s += &format!("uniform sampler2DArray u_in{a};\n");
    }
    s += "void main() {\n    ivec2 p = ivec2(gl_FragCoord.xy);\n    ivec2 size = textureSize(u_in0, 0).xy;\n";
    for g in 0..groups {
        s += &format!("    vec4 a{g} = w[{}];\n", len - groups + g);
    }
    s += &format!(
        "    for (int t = 0; t < {taps}; t++) {{
        ivec2 q = {};
        if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) continue;
",
        if taps == 1 { "p" } else { "p + ivec2(t % 3 - 1, t / 3 - 1)" }
    );
    for a in 0..inputs {
        s += &format!(
            "        for (int l = 0; l < {layers}; l++) {{
            vec4 v = texelFetch(u_in{a}, ivec3(q, l), 0);
            int k = ((t * {inputs} + {a}) * {layers} + l) * {outs};
"
        );
        for g in 0..groups {
            let k = 4 * g;
            s += &format!(
                "            a{g} += vec4(dot(w[k + {}], v), dot(w[k + {}], v), dot(w[k + {}], v), dot(w[k + {}], v));\n",
                k,
                k + 1,
                k + 2,
                k + 3
            );
        }
        s += "        }\n";
    }
    s += "    }\n";
    for g in 0..groups {
        s += &match mode {
            Mode::Linear => format!("    o{g} = a{g};\n"),
            Mode::Silu => format!("    o{g} = a{g} / (1.0 + exp(-a{g}));\n"),
            Mode::Spab => format!(
                "    o{g} = (a{g} + texelFetch(u_res, ivec3(p, u_res_layer + {g}), 0)) * (1.0 / (1.0 + exp(-a{g})) - 0.5);\n"
            ),
        };
    }
    s + "}\n"
}

/// Grey network input from the 3x3 tiles in the input texture (`TILE + 2 * MARGIN` px around
/// the centre one); where a neighbour is missing (bit unset in `u_have`), its edge-facing
/// pixels repeat the centre tile's edge.
fn grey_shader() -> String {
    format!(
        "#version 300 es
precision highp float;
precision highp int;
uniform sampler2D u_src;
uniform int u_have;
layout(location = 0) out vec4 o0;
void main() {{
    ivec2 g = ivec2(gl_FragCoord.xy) + {off};
    ivec2 t = g / {TILE};
    if ((u_have & (1 << (t.y * 3 + t.x))) == 0) {{
        g = clamp(g, ivec2({TILE}), ivec2(2 * {TILE} - 1));
    }}
    vec4 c = texelFetch(u_src, g, 0);
    o0 = vec4((c.r + c.g + c.b) / 3.0, 0.0, 0.0, 0.0);
}}
",
        off = TILE - MARGIN
    )
}

/// GPU-side comparison for the self-test: one point per sample; fragments that match the
/// expected value are discarded, so an occlusion query tells whether any sample is off
/// (without reading pixels back, which privacy extensions such as CanvasBlocker fake).
const CHECK_VS: &str = "#version 300 es
in vec3 a_pt;
flat out vec3 v_pt;
void main() {
    v_pt = a_pt;
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    gl_PointSize = 1.0;
}
";
const CHECK_FS: &str = "#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform float u_tol;
flat in vec3 v_pt;
out vec4 o;
void main() {
    float v = texelFetch(u_tex, ivec2(v_pt.xy), 0).r * 255.0;
    if (abs(v - v_pt.z) <= u_tol) discard;
    o = vec4(1.0);
}
";

/// Pixel shuffle of the upsampler's output onto the (flipped) canvas, with the parent's alpha.
fn out_shader(scale: usize, margin: i32, n: i32) -> String {
    let out = (n - 2 * margin) * scale as i32;
    let input = 3 * TILE;
    format!(
        "#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;
uniform sampler2DArray u_in0;
uniform sampler2D u_src;
out vec4 o;
void main() {{
    int x = int(gl_FragCoord.x);
    int y = {out} - 1 - int(gl_FragCoord.y);
    int sx = x + {s} * {margin};
    int sy = y + {s} * {margin};
    int k = (sy % {s}) * {s} + sx % {s};
    vec4 v = texelFetch(u_in0, ivec3(sx / {s}, sy / {s}, k / 4), 0);
    float g = clamp(v[k % 4], 0.0, 1.0);
    vec2 uv = ((vec2(float(x), float(y)) + 0.5) / {s}.0 + {TILE}.0) / {input}.0;
    o = vec4(g, g, g, texture(u_src, uv).a);
}}
",
        s = scale
    )
}

impl Engine {
    /// Loads the model and sets up WebGL; also returns the model's self-test points.
    async fn load(model: &str, opts: Options) -> Result<(Self, Vec<(u32, u32, u8)>), JsValue> {
        let resp: web_sys::Response = JsFuture::from(window().fetch_with_str(model)).await?.dyn_into()?;
        if !resp.ok() {
            return Err(JsValue::from_str(&format!("model: HTTP {}", resp.status())));
        }
        let buf = js_sys::Uint8Array::new(&JsFuture::from(resp.array_buffer()?).await?).to_vec();
        let w = Weights::parse(&buf).map_err(|e| JsValue::from_str(&e))?;
        Ok((Self::new(&w, opts).await?, w.test))
    }

    async fn new(w: &Weights, opts: Options) -> Result<Self, JsValue> {
        let n = TILE + 2 * MARGIN;
        let out_px = TILE * w.scale as i32;
        let canvas: HtmlCanvasElement = window().document().unwrap().create_element("canvas")?.dyn_into()?;
        canvas.set_width(out_px as u32);
        canvas.set_height(out_px as u32);
        let attrs = crate::maplibre::js(&serde_json::json!({
            "alpha": true, "premultipliedAlpha": false, "preserveDrawingBuffer": true,
            "antialias": false, "depth": false, "stencil": false, "powerPreference": "high-performance"
        }));
        let gl: Gl = canvas.get_context_with_context_options("webgl2", &attrs)?.ok_or("no WebGL2")?.dyn_into()?;
        if gl.get_extension("EXT_color_buffer_float")?.is_none() {
            return Err("no float render targets".into());
        }
        let max_ubo = gl.get_parameter(Gl::MAX_UNIFORM_BLOCK_SIZE)?.as_f64().unwrap_or(16384.0) as usize;
        let align = gl.get_parameter(Gl::UNIFORM_BUFFER_OFFSET_ALIGNMENT)?.as_f64().unwrap_or(256.0) as usize;
        let feat = w.feat;
        let layers = feat / 4;
        // Output channels per draw: 16 (each input read half as often) where a draw's weights
        // fit in a uniform block, else 8 (16 KB, the minimum WebGL2 guarantees).
        let fits = |outs: usize| (9 * layers * outs + outs / 4) * 16 <= max_ubo;
        let outs = if opts.outs == 0 { if fits(16) { 16 } else { 8 } } else { opts.outs };
        if !fits(outs) || !feat.is_multiple_of(outs) {
            return Err("uniform blocks too small".into());
        }
        let groups = outs / 4;
        let format = if opts.float32 { Gl::RGBA32F } else { Gl::RGBA16F };

        // Programs: 0 first conv (1 layer in), 1–3 convs (linear, silu, spab), 4 concat 1x1,
        // then grey input, output and the self-test check. Compiled together, in the
        // background where possible.
        let sources = [
            (conv_shader(1, 1, 9, Mode::Linear, outs), 1),
            (conv_shader(1, layers, 9, Mode::Linear, outs), 1),
            (conv_shader(1, layers, 9, Mode::Silu, outs), 1),
            (conv_shader(1, layers, 9, Mode::Spab, outs), 1),
            (conv_shader(4, layers, 1, Mode::Linear, outs), 4),
            (grey_shader(), 0),
            (out_shader(w.scale, MARGIN, n), 1),
        ];
        let mut shaders: Vec<(&str, &str)> = sources.iter().map(|(s, _)| (VERTEX, s.as_str())).collect();
        shaders.push((CHECK_VS, CHECK_FS));
        let mut linked = link_all(&gl, &shaders).await?;
        let check = linked.pop().unwrap();
        let program = |prog: WebGlProgram, inputs: usize| -> Program {
            let block = gl.get_uniform_block_index(&prog, "W");
            if block != Gl::INVALID_INDEX {
                gl.uniform_block_binding(&prog, block, 0);
            }
            Program {
                inputs: (0..inputs).map(|a| gl.get_uniform_location(&prog, &format!("u_in{a}"))).collect(),
                res: gl.get_uniform_location(&prog, "u_res"),
                res_layer: gl.get_uniform_location(&prog, "u_res_layer"),
                prog,
            }
        };
        let mut programs: Vec<Program> = linked.into_iter().zip(&sources).map(|(p, (_, inputs))| program(p, *inputs)).collect();
        let out = programs.pop().unwrap();
        let grey = programs.pop().unwrap();

        // Textures: 0 grey input, 1 f0, 2 b1, 3 b5_2, 4/5 ping-pong, 6/7 scratch, 8 upsampler.
        let up_layers = (w.scale * w.scale).div_ceil(outs) * groups;
        let layer_counts = [1, layers, layers, layers, layers, layers, layers, layers, up_layers];
        let mut textures = Vec::new();
        for &l in &layer_counts {
            let t = gl.create_texture().ok_or("texture")?;
            gl.bind_texture(Gl::TEXTURE_2D_ARRAY, Some(&t));
            gl.tex_storage_3d(Gl::TEXTURE_2D_ARRAY, 1, format, n, n, l as i32);
            for p in [Gl::TEXTURE_MIN_FILTER, Gl::TEXTURE_MAG_FILTER] {
                gl.tex_parameteri(Gl::TEXTURE_2D_ARRAY, p, Gl::NEAREST as i32);
            }
            textures.push((t, l as i32));
        }
        // The parent tile and its 8 neighbours, 3x3 tiles.
        let input = gl.create_texture().ok_or("texture")?;
        gl.bind_texture(Gl::TEXTURE_2D, Some(&input));
        gl.tex_storage_2d(Gl::TEXTURE_2D, 1, Gl::RGBA8, 3 * TILE, 3 * TILE);
        for (p, v) in [
            (Gl::TEXTURE_MIN_FILTER, Gl::LINEAR),
            (Gl::TEXTURE_MAG_FILTER, Gl::LINEAR),
            (Gl::TEXTURE_WRAP_S, Gl::CLAMP_TO_EDGE),
            (Gl::TEXTURE_WRAP_T, Gl::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameteri(Gl::TEXTURE_2D, p, v as i32);
        }

        // Weights: one uniform block per draw (`outs` output channels), at aligned offsets.
        let mut ubo_data: Vec<f32> = Vec::new();
        let mut block = |cin_layers: usize, taps: usize, weights: &dyn Fn(usize, usize, usize) -> f32, bias: &[f32], o0: usize| -> (i32, i32) {
            while !(ubo_data.len() * 4).is_multiple_of(align) {
                ubo_data.push(0.0);
            }
            let start = ubo_data.len() * 4;
            for t in 0..taps {
                for l in 0..cin_layers {
                    for j in 0..outs {
                        for c in 0..4 {
                            ubo_data.push(weights(o0 + j, 4 * l + c, t));
                        }
                    }
                }
            }
            for j in 0..outs {
                ubo_data.push(bias.get(o0 + j).copied().unwrap_or(0.0));
            }
            (start as i32, (ubo_data.len() * 4 - start) as i32)
        };
        let mut convs = Vec::new();
        let mut conv = |idx: usize, prog: usize, inputs: Vec<usize>, out: usize, res: Option<usize>| {
            let c = &w.convs[idx];
            let at = |o: usize, i: usize, t: usize| if o < c.outs && i < c.ins { c.w[(o * c.ins + i) * c.taps + t] } else { 0.0 };
            let draws = (0..c.outs.div_ceil(outs))
                .map(|d| Draw {
                    prog,
                    inputs: inputs.clone(),
                    out,
                    out_layer: (groups * d) as i32,
                    res,
                    ubo: block(c.ins.div_ceil(4), c.taps, &at, &c.b, outs * d),
                })
                .collect();
            convs.push(draws);
        };
        // Network order (see export.py).
        conv(0, 0, vec![0], 1, None);
        let mut cur = 1;
        for b in 0..6 {
            let c1 = if b == 5 { 3 } else { 6 };
            conv(1 + 3 * b, 2, vec![cur], c1, None);
            conv(2 + 3 * b, 2, vec![c1], 7, None);
            let next = match b {
                0 => 2,
                _ if cur == 4 => 5,
                _ => 4,
            };
            conv(3 + 3 * b, 3, vec![7], next, Some(cur));
            cur = next;
        }
        conv(19, 1, vec![cur], 6, None);
        conv(20, 4, vec![1, 6, 2, 3], 7, None);
        conv(21, 1, vec![7], 8, None);

        let ubo = gl.create_buffer().ok_or("buffer")?;
        gl.bind_buffer(Gl::UNIFORM_BUFFER, Some(&ubo));
        let bytes: Vec<u8> = ubo_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        gl.buffer_data_with_u8_array(Gl::UNIFORM_BUFFER, &bytes, Gl::STATIC_DRAW);
        let fb = gl.create_framebuffer().ok_or("framebuffer")?;
        Ok(Self {
            gl,
            canvas,
            programs,
            grey,
            out,
            textures,
            input,
            check,
            fb,
            ubo,
            convs,
            grey_tex: 0,
            up_tex: 8,
            n,
            batch: std::cell::Cell::new(opts.batch.max(1)),
            fixed_batch: opts.fixed_batch,
            outs,
        })
    }

    fn bind_inputs(&self, prog: &Program, inputs: &[usize]) {
        for (unit, (&t, loc)) in inputs.iter().zip(&prog.inputs).enumerate() {
            self.gl.active_texture(Gl::TEXTURE0 + unit as u32);
            self.gl.bind_texture(Gl::TEXTURE_2D_ARRAY, Some(&self.textures[t].0));
            self.gl.uniform1i(loc.as_ref(), unit as i32);
        }
    }

    fn target(&self, tex: usize, layer: i32, count: usize) {
        let gl = &self.gl;
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&self.fb));
        let attachments = Array::new();
        for i in 0..count {
            gl.framebuffer_texture_layer(Gl::FRAMEBUFFER, Gl::COLOR_ATTACHMENT0 + i as u32, Some(&self.textures[tex].0), 0, layer + i as i32);
            attachments.push(&(Gl::COLOR_ATTACHMENT0 + i as u32).into());
        }
        for i in count..4 {
            gl.framebuffer_texture_layer(Gl::FRAMEBUFFER, Gl::COLOR_ATTACHMENT0 + i as u32, None, 0, 0);
        }
        gl.draw_buffers(&attachments);
        gl.viewport(0, 0, self.n, self.n);
    }

    fn run_conv(&self, draws: &[Draw]) {
        let gl = &self.gl;
        for d in draws {
            let p = &self.programs[d.prog];
            gl.use_program(Some(&p.prog));
            self.bind_inputs(p, &d.inputs);
            if let Some(r) = d.res {
                let unit = d.inputs.len() as u32;
                gl.active_texture(Gl::TEXTURE0 + unit);
                gl.bind_texture(Gl::TEXTURE_2D_ARRAY, Some(&self.textures[r].0));
                gl.uniform1i(p.res.as_ref(), unit as i32);
                gl.uniform1i(p.res_layer.as_ref(), d.out_layer);
            }
            gl.bind_buffer_range_with_i32_and_i32(Gl::UNIFORM_BUFFER, 0, Some(&self.ubo), d.ubo.0, d.ubo.1);
            self.target(d.out, d.out_layer, self.outs / 4);
            gl.draw_arrays(Gl::TRIANGLES, 0, 3);
        }
    }

    /// Upscales the centre one of 3x3 tiles (ImageBitmaps in rows, null where there is none)
    /// onto the canvas, `scale` times larger, using `MARGIN` px of its neighbours. The tiles
    /// go straight into a texture (no 2D canvas in between, whose readout privacy tools may
    /// alter).
    async fn upscale(&self, tiles: &Array) -> Result<(), JsValue> {
        let gl = &self.gl;
        gl.bind_texture(Gl::TEXTURE_2D, Some(&self.input));
        gl.pixel_storei(Gl::UNPACK_FLIP_Y_WEBGL, 0);
        gl.pixel_storei(Gl::UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
        let mut have = 0;
        for i in 0..9u32 {
            if let Ok(img) = tiles.get(i).dyn_into::<ImageBitmap>() {
                if img.width() as i32 != TILE || img.height() as i32 != TILE {
                    continue;
                }
                let (x, y) = ((i % 3) as i32 * TILE, (i / 3) as i32 * TILE);
                gl.tex_sub_image_2d_with_u32_and_u32_and_image_bitmap(Gl::TEXTURE_2D, 0, x, y, Gl::RGBA, Gl::UNSIGNED_BYTE, &img)?;
                have |= 1 << i;
            }
        }
        if have & (1 << 4) == 0 {
            return Err("no tile".into());
        }
        // Grey input.
        gl.use_program(Some(&self.grey.prog));
        gl.active_texture(Gl::TEXTURE0);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&self.input));
        gl.uniform1i(gl.get_uniform_location(&self.grey.prog, "u_src").as_ref(), 0);
        gl.uniform1i(gl.get_uniform_location(&self.grey.prog, "u_have").as_ref(), have);
        self.target(self.grey_tex, 0, 1);
        gl.draw_arrays(Gl::TRIANGLES, 0, 3);
        // The network, a few convs at a time: Chrome reports a fence as passed only about once
        // per frame, so a batch should hold about a frame of GPU work; then the map's own
        // frames get the GPU in between.
        let perf = window().performance();
        let now = || perf.as_ref().map_or(0.0, |p| p.now());
        let mut i = 0;
        while i < self.convs.len() {
            let n = self.batch.get().min(self.convs.len() - i);
            let t0 = now();
            for c in &self.convs[i..i + n] {
                self.run_conv(c);
            }
            i += n;
            wait_gpu(gl).await;
            if self.fixed_batch {
                continue;
            }
            let b = self.batch.get();
            let ms = now() - t0;
            self.batch.set(if ms < 25.0 { (b * 2).min(self.convs.len()) } else if ms > 60.0 { (b / 2).max(1) } else { b });
        }
        // Pixel shuffle onto the canvas.
        gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
        gl.viewport(0, 0, self.canvas.width() as i32, self.canvas.height() as i32);
        gl.use_program(Some(&self.out.prog));
        self.bind_inputs(&self.out, &[self.up_tex]);
        gl.active_texture(Gl::TEXTURE1);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&self.input));
        gl.uniform1i(gl.get_uniform_location(&self.out.prog, "u_src").as_ref(), 1);
        gl.draw_arrays(Gl::TRIANGLES, 0, 3);
        Ok(())
    }

    /// The upscaled tile on the canvas cut into its children at each level: `[level 1, level 2]`,
    /// each an Array of ImageBitmaps in rows (2x2, 4x4). Cut straight from the canvas (whose
    /// content is captured when each call is made): Firefox uploads an ImageBitmap cropped
    /// from another ImageBitmap to WebGL uncropped.
    async fn children(&self) -> Result<Array, JsValue> {
        let size = self.canvas.width() as i32;
        let mut pending = Vec::new();
        for k in 1..=LEVELS as i32 {
            let (n, s) = (1 << k, size >> k);
            let level = Array::new();
            for j in 0..n {
                for i in 0..n {
                    let child = window().create_image_bitmap_with_html_canvas_element_and_a_sx_and_a_sy_and_a_sw_and_a_sh(&self.canvas, i * s, j * s, s, s)?;
                    level.push(&child);
                }
            }
            pending.push(level);
        }
        let out = Array::new();
        for level in pending {
            out.push(&JsFuture::from(Promise::all(&level)).await?);
        }
        Ok(out)
    }

    /// Runs the model on the generated test tiles and checks the children it delivers
    /// (uploaded to a texture, as MapLibre does) against PyTorch's output at the sample
    /// points. The comparison runs on the GPU and is read through occlusion queries: reading
    /// pixels back is faked by privacy extensions (CanvasBlocker) and fingerprinting
    /// protection, so it can't be trusted.
    async fn self_test(&self, points: &[(u32, u32, u8)]) -> Result<(), JsValue> {
        if points.is_empty() {
            return Err("model has no self-test points".into());
        }
        // The 3x3 test tiles: tile (i, j) holds `test_input` at (TILE * i + x, TILE * j + y).
        let tiles = Array::new();
        let opts = web_sys::ImageBitmapOptions::new();
        opts.set_premultiply_alpha(web_sys::PremultiplyAlpha::None);
        for j in 0..3u32 {
            for i in 0..3u32 {
                let t = TILE as u32;
                let mut rgba = Vec::with_capacity((t * t * 4) as usize);
                for y in 0..t {
                    for x in 0..t {
                        let v = test_input(t * i + x, t * j + y);
                        rgba.extend_from_slice(&[v, v, v, 255]);
                    }
                }
                let data = web_sys::ImageData::new_with_u8_clamped_array_and_sh(wasm_bindgen::Clamped(&rgba), t, t)?;
                tiles.push(&JsFuture::from(window().create_image_bitmap_with_image_data_and_image_bitmap_options(&data, &opts)?).await?);
            }
        }
        self.upscale(&tiles).await?;
        let levels = self.children().await?;

        // Every child uploaded like MapLibre does, its sample points compared on the GPU.
        let gl = &self.gl;
        let tex = gl.create_texture().ok_or("texture")?;
        let target = gl.create_texture().ok_or("texture")?;
        gl.bind_texture(Gl::TEXTURE_2D, Some(&target));
        gl.tex_storage_2d(Gl::TEXTURE_2D, 1, Gl::RGBA8, 1, 1);
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&self.fb));
        gl.framebuffer_texture_2d(Gl::FRAMEBUFFER, Gl::COLOR_ATTACHMENT0, Gl::TEXTURE_2D, Some(&target), 0);
        for i in 1..4 {
            gl.framebuffer_texture_layer(Gl::FRAMEBUFFER, Gl::COLOR_ATTACHMENT0 + i, None, 0, 0);
        }
        gl.draw_buffers(&Array::of1(&Gl::COLOR_ATTACHMENT0.into()));
        gl.viewport(0, 0, 1, 1);
        gl.use_program(Some(&self.check));
        let vao = gl.create_vertex_array().ok_or("vertex array")?;
        gl.bind_vertex_array(Some(&vao));
        let buf = gl.create_buffer().ok_or("buffer")?;
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&buf));
        let loc = gl.get_attrib_location(&self.check, "a_pt").max(0) as u32;
        gl.enable_vertex_attrib_array(loc);
        gl.vertex_attrib_pointer_with_i32(loc, 3, Gl::FLOAT, false, 0, 0);
        gl.active_texture(Gl::TEXTURE0);
        gl.uniform1i(gl.get_uniform_location(&self.check, "u_tex").as_ref(), 0);
        let tol = gl.get_uniform_location(&self.check, "u_tol");
        let size = self.canvas.width();
        // Pass 0: a negative tolerance keeps every point, so the query must report samples
        // (proves the check itself works); pass 1: half-float activations, a grey level or two.
        let mut any = [false; 2];
        for (pass, t) in [-1.0f32, 6.0].into_iter().enumerate() {
            gl.uniform1f(tol.as_ref(), t);
            let query = gl.create_query().ok_or("query")?;
            gl.begin_query(Gl::ANY_SAMPLES_PASSED, &query);
            for k in 1..=LEVELS as u32 {
                let level: Array = levels.get(k - 1).dyn_into()?;
                let s = size >> k;
                for (i, child) in level.iter().enumerate() {
                    let (cx, cy) = (i as u32 % (1 << k) * s, i as u32 / (1 << k) * s);
                    let pts: Vec<f32> = points
                        .iter()
                        .filter(|p| p.0 >= cx && p.0 < cx + s && p.1 >= cy && p.1 < cy + s)
                        .flat_map(|&(x, y, v)| [(x - cx) as f32, (y - cy) as f32, v as f32])
                        .collect();
                    if pts.is_empty() {
                        continue;
                    }
                    let child: ImageBitmap = child.dyn_into()?;
                    gl.bind_texture(Gl::TEXTURE_2D, Some(&tex));
                    gl.tex_image_2d_with_u32_and_u32_and_image_bitmap(Gl::TEXTURE_2D, 0, Gl::RGBA as i32, Gl::RGBA, Gl::UNSIGNED_BYTE, &child)?;
                    gl.tex_parameteri(Gl::TEXTURE_2D, Gl::TEXTURE_MIN_FILTER, Gl::NEAREST as i32);
                    gl.tex_parameteri(Gl::TEXTURE_2D, Gl::TEXTURE_MAG_FILTER, Gl::NEAREST as i32);
                    let bytes: Vec<u8> = pts.iter().flat_map(|v| v.to_le_bytes()).collect();
                    gl.buffer_data_with_u8_array(Gl::ARRAY_BUFFER, &bytes, Gl::DYNAMIC_DRAW);
                    gl.draw_arrays(Gl::POINTS, 0, (pts.len() / 3) as i32);
                }
            }
            gl.end_query(Gl::ANY_SAMPLES_PASSED);
            gl.flush();
            let mut tries = 0;
            while !gl.get_query_parameter(&query, Gl::QUERY_RESULT_AVAILABLE).as_bool().unwrap_or(false) {
                tries += 1;
                if tries > 500 {
                    return Err("self-test: query result never became available".into());
                }
                sleep(16).await;
            }
            let r = gl.get_query_parameter(&query, Gl::QUERY_RESULT);
            any[pass] = r.as_bool().unwrap_or_else(|| r.as_f64().unwrap_or(0.0) != 0.0);
            gl.delete_query(Some(&query));
        }
        gl.disable_vertex_attrib_array(loc);
        gl.bind_vertex_array(None);
        gl.delete_vertex_array(Some(&vao));
        gl.delete_buffer(Some(&buf));
        gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
        gl.delete_texture(Some(&tex));
        gl.delete_texture(Some(&target));
        match any {
            [false, _] => Err("self-test: the GPU check doesn't work here (occlusion query saw nothing)".into()),
            [true, true] => Err("self-test failed: the upscaled tiles differ from the model's reference output".into()),
            [true, false] => Ok(()),
        }
    }
}

/// Waits until the GPU has finished the work issued so far, polling a fence every few ms.
async fn wait_gpu(gl: &Gl) {
    let Some(sync) = gl.fence_sync(Gl::SYNC_GPU_COMMANDS_COMPLETE, 0) else { return };
    gl.flush();
    for _ in 0..2500 {
        let r = gl.client_wait_sync_with_u32(&sync, 0, 0);
        if r == Gl::ALREADY_SIGNALED || r == Gl::CONDITION_SATISFIED || r == Gl::WAIT_FAILED {
            break;
        }
        sleep(4).await;
    }
    gl.delete_sync(Some(&sync));
}

async fn sleep(ms: i32) {
    let p = Promise::new(&mut |resolve, _| {
        let _ = window().set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms);
    });
    let _ = JsFuture::from(p).await;
}

/// Compiles and links one program per (vertex, fragment) shader pair. With `KHR_parallel_shader_compile`
/// the driver does it in the background while this waits without blocking the page (first
/// use otherwise freezes the map for about a second).
async fn link_all(gl: &Gl, shaders: &[(&str, &str)]) -> Result<Vec<WebGlProgram>, JsValue> {
    const COMPLETION_STATUS_KHR: u32 = 0x91B1;
    let parallel = gl.get_extension("KHR_parallel_shader_compile")?.is_some();
    let mut progs = Vec::new();
    for &(vs, fs) in shaders {
        let p = gl.create_program().ok_or("program")?;
        for (kind, src) in [(Gl::VERTEX_SHADER, vs), (Gl::FRAGMENT_SHADER, fs)] {
            let s = gl.create_shader(kind).ok_or("shader")?;
            gl.shader_source(&s, src);
            gl.compile_shader(&s);
            gl.attach_shader(&p, &s);
        }
        gl.link_program(&p);
        progs.push(p);
    }
    if parallel {
        while !progs.iter().all(|p| gl.get_program_parameter(p, COMPLETION_STATUS_KHR).as_bool().unwrap_or(true)) {
            sleep(16).await;
        }
    }
    for p in &progs {
        if !gl.get_program_parameter(p, Gl::LINK_STATUS).as_bool().unwrap_or(false) {
            let shaders = gl.get_attached_shaders(p).unwrap_or_default();
            let logs: Vec<String> = shaders.iter().filter_map(|s| gl.get_shader_info_log(&s.clone().into())).collect();
            return Err(format!("{} {}", gl.get_program_info_log(p).unwrap_or_default(), logs.join(" ")).into());
        }
    }
    Ok(progs)
}

/// Developer benchmark (from the console or a test page): upscales the tile at `tile_url`
/// (alone, without neighbours) `runs` times; resolves to `{ ms: [...], out: Float32Array }`
/// with the grey output of the last run, for comparing against the PyTorch reference.
#[wasm_bindgen]
pub fn aisr_bench(model_url: String, tile_url: String, runs: u32, outs: u32, float32: bool, batch: u32) -> Promise {
    future_to_promise(async move {
        let opts = Options { outs: outs as usize, float32, batch: batch.max(1) as usize, fixed_batch: batch > 0 };
        let (e, test) = Engine::load(&model_url, if batch == 0 { Options { outs: outs as usize, float32, ..Options::default() } } else { opts }).await?;
        let tile: ImageBitmap = fetch_bitmap(tile_url).await?.dyn_into()?;
        let tiles = Array::new();
        for i in 0..9 {
            tiles.push(&if i == 4 { tile.clone().into() } else { JsValue::NULL });
        }
        let perf = window().performance().ok_or("performance")?;
        let times = Array::new();
        for _ in 0..runs {
            let t0 = perf.now();
            e.upscale(&tiles).await?;
            // Make sure the GPU is done before stopping the clock.
            let mut px = [0u8; 4];
            e.gl.read_pixels_with_opt_u8_array(0, 0, 1, 1, Gl::RGBA, Gl::UNSIGNED_BYTE, Some(&mut px))?;
            times.push(&(perf.now() - t0).into());
        }
        let size = (e.canvas.width() * e.canvas.height()) as usize;
        let mut rgba = vec![0u8; size * 4];
        e.gl.read_pixels_with_opt_u8_array(0, 0, e.canvas.width() as i32, e.canvas.height() as i32, Gl::RGBA, Gl::UNSIGNED_BYTE, Some(&mut rgba))?;
        // Flip to top-down rows.
        let w = e.canvas.width() as usize;
        let h = e.canvas.height() as usize;
        let out: Vec<f32> = (0..size).map(|i| rgba[((h - 1 - i / w) * w + i % w) * 4] as f32 / 255.0).collect();
        let r = Object::new();
        Reflect::set(&r, &"ms".into(), &times)?;
        Reflect::set(&r, &"out".into(), &js_sys::Float32Array::from(out.as_slice()))?;
        Reflect::set(&r, &"batch".into(), &(e.batch.get() as u32).into())?;
        Reflect::set(&r, &"outs".into(), &(e.outs as u32).into())?;
        let test = match e.self_test(&test).await {
            Ok(()) => JsValue::from_str("ok"),
            Err(err) => err,
        };
        Reflect::set(&r, &"selftest".into(), &test)?;
        Ok(r.into())
    })
}
