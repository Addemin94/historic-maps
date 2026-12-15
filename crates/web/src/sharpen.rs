//! Post-processing of the map: WebGL passes that copy MapLibre's canvas each frame and draw
//! an improved version on an overlay canvas.
//!
//! 1. Lanczos upscaling (optional): when the photo tiles are magnified past their native
//!    resolution, MapLibre draws them nearest-neighbour, so the canvas holds each source pixel
//!    as a solid block. This pass rebuilds the image from the block centres with a Lanczos-3
//!    kernel instead of MapLibre's bilinear interpolation.
//! 2. Sharpening: an unsharp mask measured at the scale of the historic scan pixels (which
//!    appear many screen pixels wide when zoomed in), with a soft noise threshold so film
//!    grain and JPEG blocks aren't amplified, and a soft limit (tanh) on how far a pixel may
//!    move, scaled by the local contrast, so edges don't get halos.

use wasm_bindgen::{JsCast, JsValue};
use web_sys::{HtmlCanvasElement, WebGlFramebuffer, WebGlProgram, WebGlRenderingContext as Gl, WebGlTexture, WebGlUniformLocation};

const VERTEX: &str = r#"
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"#;

const SHARPEN: &str = r#"
precision mediump float;
uniform sampler2D u_img;
uniform vec2 u_texel;
uniform float u_radius;
uniform float u_amount;
varying vec2 v_uv;

vec3 at(vec2 off) { return texture2D(u_img, v_uv + off * u_texel).rgb; }

void main() {
    vec4 c = texture2D(u_img, v_uv);
    float r = u_radius;
    // Two rings of 8 taps (at r and 2r) approximate a Gaussian blur with sigma ~r.
    vec3 blur = c.rgb * 4.0;
    vec3 mn = c.rgb;
    vec3 mx = c.rgb;
    for (int ring = 1; ring <= 2; ring++) {
        float d = r * float(ring);
        float w = ring == 1 ? 2.0 : 1.0;
        vec3 n = at(vec2(0.0, d));
        vec3 s = at(vec2(0.0, -d));
        vec3 e = at(vec2(d, 0.0));
        vec3 west = at(vec2(-d, 0.0));
        vec3 ne = at(vec2(d, d) * 0.7071);
        vec3 nw = at(vec2(-d, d) * 0.7071);
        vec3 se = at(vec2(d, -d) * 0.7071);
        vec3 sw = at(vec2(-d, -d) * 0.7071);
        blur += (n + s + e + west + ne + nw + se + sw) * w;
        if (ring == 1) {
            mn = min(mn, min(min(n, s), min(e, west)));
            mx = max(mx, max(max(n, s), max(e, west)));
        }
    }
    blur /= 4.0 + 16.0 + 8.0;

    vec3 detail = c.rgb - blur;
    // Soft threshold: leave grain-sized contrast alone.
    float mag = abs(dot(detail, vec3(0.299, 0.587, 0.114)));
    detail *= smoothstep(0.003, 0.015, mag);
    // Soft overshoot limit: strong sharpening for ordinary detail, while extreme boosts
    // (the halos and ringing a plain unsharp mask makes at hard edges) are compressed.
    vec3 boost = u_amount * detail;
    vec3 limit = 0.04 + (mx - mn) * 0.5;
    vec3 o = c.rgb + limit * (2.0 / (1.0 + exp(-2.0 * boost / limit)) - 1.0);
    gl_FragColor = vec4(o, c.a);
}
"#;

const LANCZOS: &str = r#"
precision highp float;
uniform sampler2D u_img;
uniform vec2 u_size;   // canvas size, device px
uniform float u_cell;  // source pixel size, device px
uniform vec2 u_off;    // where the source pixel grid starts, device px from the top-left
varying vec2 v_uv;

float lanczos3(float x) {
    x = abs(x);
    if (x < 1e-4) return 1.0;
    if (x >= 3.0) return 0.0;
    float px = 3.14159265 * x;
    return 3.0 * sin(px) * sin(px / 3.0) / (px * px);
}

void main() {
    // Output pixel in source-pixel coordinates (top-left origin).
    vec2 p = vec2(v_uv.x * u_size.x, (1.0 - v_uv.y) * u_size.y);
    vec2 g = (p - u_off) / u_cell;
    vec2 base = floor(g - 0.5);
    vec4 acc = vec4(0.0);
    float wsum = 0.0;
    vec4 lo = vec4(1.0);
    vec4 hi = vec4(0.0);
    // The output pixel as drawn, and how close it is to the nearest source pixels.
    vec4 orig = texture2D(u_img, v_uv);
    vec2 own = floor(g) + 0.5;
    float nearest = 1e9;
    for (int j = -2; j <= 3; j++) {
        for (int i = -2; i <= 3; i++) {
            vec2 centre = base + vec2(float(i), float(j)) + 0.5;
            float w = lanczos3(g.x - centre.x) * lanczos3(g.y - centre.y);
            vec2 sp = u_off + centre * u_cell;
            vec4 v = texture2D(u_img, vec2(sp.x / u_size.x, 1.0 - sp.y / u_size.y));
            acc += w * v;
            wsum += w;
            // Range of the 2x2 nearest source pixels, for ringing control.
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                lo = min(lo, v);
                hi = max(hi, v);
            }
            if (abs(centre.x - own.x) < 1.5 && abs(centre.y - own.y) < 1.5) {
                nearest = min(nearest, distance(orig.rgb, v.rgb));
            }
        }
    }
    vec4 o = acc / wsum;
    // Lanczos rings a little at hard edges; allow a small overshoot only.
    vec4 slack = (hi - lo) * 0.1;
    o = clamp(o, lo - slack, hi + slack);
    // Pixels matching none of the surrounding source pixels are drawn on top (outlines,
    // markers) and kept as they are. Comparing with the neighbours too, not just the own
    // block, keeps the block edges (where MapLibre's tile placement is off by a fraction of
    // a pixel) from showing through as lines.
    gl_FragColor = nearest > 0.12 ? orig : o;
}
"#;

/// Where the photo tiles' pixel grid lies on the canvas, for the Lanczos pass.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    /// Size of one source pixel, CSS px.
    pub cell: f64,
    /// Grid origin relative to the canvas's top-left, CSS px.
    pub offset: (f64, f64),
}

struct Pass {
    program: WebGlProgram,
    uniforms: Vec<WebGlUniformLocation>,
}

pub struct Sharpener {
    pub canvas: HtmlCanvasElement,
    gl: Gl,
    /// The copied map canvas.
    source: WebGlTexture,
    /// Output of the Lanczos pass, input of the sharpening pass.
    upscaled: WebGlTexture,
    framebuffer: WebGlFramebuffer,
    sharpen: Pass,
    lanczos: Pass,
}

fn compile(gl: &Gl, kind: u32, src: &str) -> Result<web_sys::WebGlShader, JsValue> {
    let shader = gl.create_shader(kind).ok_or("no shader")?;
    gl.shader_source(&shader, src);
    gl.compile_shader(&shader);
    if gl.get_shader_parameter(&shader, Gl::COMPILE_STATUS).as_bool() != Some(true) {
        return Err(gl.get_shader_info_log(&shader).unwrap_or_default().into());
    }
    Ok(shader)
}

fn pass(gl: &Gl, fragment: &str, uniforms: &[&str]) -> Result<Pass, JsValue> {
    let program = gl.create_program().ok_or("no program")?;
    gl.attach_shader(&program, &compile(gl, Gl::VERTEX_SHADER, VERTEX)?);
    gl.attach_shader(&program, &compile(gl, Gl::FRAGMENT_SHADER, fragment)?);
    // Both passes share the quad buffer at attribute 0.
    gl.bind_attrib_location(&program, 0, "a_pos");
    gl.link_program(&program);
    if gl.get_program_parameter(&program, Gl::LINK_STATUS).as_bool() != Some(true) {
        return Err(gl.get_program_info_log(&program).unwrap_or_default().into());
    }
    let uniforms = uniforms
        .iter()
        .map(|n| gl.get_uniform_location(&program, n).ok_or_else(|| JsValue::from_str(n)))
        .collect::<Result<_, _>>()?;
    Ok(Pass { program, uniforms })
}

fn texture(gl: &Gl) -> Result<WebGlTexture, JsValue> {
    let t = gl.create_texture().ok_or("no texture")?;
    gl.bind_texture(Gl::TEXTURE_2D, Some(&t));
    for (k, v) in [
        (Gl::TEXTURE_MIN_FILTER, Gl::LINEAR),
        (Gl::TEXTURE_MAG_FILTER, Gl::LINEAR),
        (Gl::TEXTURE_WRAP_S, Gl::CLAMP_TO_EDGE),
        (Gl::TEXTURE_WRAP_T, Gl::CLAMP_TO_EDGE),
    ] {
        gl.tex_parameteri(Gl::TEXTURE_2D, k, v as i32);
    }
    Ok(t)
}

impl Sharpener {
    /// Creates the overlay canvas right after `map_canvas` (below the map controls).
    pub fn new(map_canvas: &HtmlCanvasElement) -> Result<Self, JsValue> {
        let doc = web_sys::window().and_then(|w| w.document()).ok_or("no document")?;
        let canvas: HtmlCanvasElement = doc.create_element("canvas")?.dyn_into()?;
        canvas.set_class_name("sharpen-overlay");
        map_canvas.after_with_node_1(&canvas)?;
        let gl: Gl = canvas.get_context("webgl")?.ok_or("no webgl")?.dyn_into()?;

        let sharpen = pass(&gl, SHARPEN, &["u_texel", "u_radius", "u_amount"])?;
        let lanczos = pass(&gl, LANCZOS, &["u_size", "u_cell", "u_off"])?;
        let quad = gl.create_buffer().ok_or("no buffer")?;
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&quad));
        let verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        // SAFETY: the view is used immediately and `verts` outlives it.
        unsafe { gl.buffer_data_with_array_buffer_view(Gl::ARRAY_BUFFER, &js_sys::Float32Array::view(&verts), Gl::STATIC_DRAW) };
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 2, Gl::FLOAT, false, 0, 0);

        let source = texture(&gl)?;
        let upscaled = texture(&gl)?;
        let framebuffer = gl.create_framebuffer().ok_or("no framebuffer")?;
        gl.pixel_storei(Gl::UNPACK_FLIP_Y_WEBGL, 1);
        Ok(Self { canvas, gl, source, upscaled, framebuffer, sharpen, lanczos })
    }

    pub fn set_visible(&self, on: bool) {
        let _ = self.canvas.style().set_property("display", if on { "block" } else { "none" });
    }

    /// Draws `src` post-processed: Lanczos-upscaled on `grid` if given, then sharpened
    /// (`radius` in CSS px; `amount` 0 leaves it unsharpened).
    pub fn draw(&self, src: &HtmlCanvasElement, grid: Option<Grid>, radius: f64, amount: f64) {
        let (w, h) = (src.width(), src.height());
        let gl = &self.gl;
        if self.canvas.width() != w || self.canvas.height() != h {
            self.canvas.set_width(w);
            self.canvas.set_height(h);
            gl.bind_texture(Gl::TEXTURE_2D, Some(&self.upscaled));
            let _ = gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
                Gl::TEXTURE_2D,
                0,
                Gl::RGBA as i32,
                w as i32,
                h as i32,
                0,
                Gl::RGBA,
                Gl::UNSIGNED_BYTE,
                None,
            );
            gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&self.framebuffer));
            gl.framebuffer_texture_2d(Gl::FRAMEBUFFER, Gl::COLOR_ATTACHMENT0, Gl::TEXTURE_2D, Some(&self.upscaled), 0);
            gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
        }
        gl.viewport(0, 0, w as i32, h as i32);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&self.source));
        if gl.tex_image_2d_with_u32_and_u32_and_canvas(Gl::TEXTURE_2D, 0, Gl::RGBA as i32, Gl::RGBA, Gl::UNSIGNED_BYTE, src).is_err() {
            return;
        }
        // The canvas is sized in device pixels; everything else comes in CSS pixels.
        let dpr = web_sys::window().map_or(1.0, |w| w.device_pixel_ratio());

        if let Some(g) = grid {
            gl.use_program(Some(&self.lanczos.program));
            let u = &self.lanczos.uniforms;
            gl.uniform2f(Some(&u[0]), w as f32, h as f32);
            gl.uniform1f(Some(&u[1]), (g.cell * dpr) as f32);
            gl.uniform2f(Some(&u[2]), (g.offset.0 * dpr) as f32, (g.offset.1 * dpr) as f32);
            gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&self.framebuffer));
            gl.draw_arrays(Gl::TRIANGLE_STRIP, 0, 4);
            gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
            gl.bind_texture(Gl::TEXTURE_2D, Some(&self.upscaled));
        }

        gl.use_program(Some(&self.sharpen.program));
        let u = &self.sharpen.uniforms;
        gl.uniform2f(Some(&u[0]), 1.0 / w as f32, 1.0 / h as f32);
        gl.uniform1f(Some(&u[1]), (radius * dpr) as f32);
        gl.uniform1f(Some(&u[2]), amount as f32);
        gl.draw_arrays(Gl::TRIANGLE_STRIP, 0, 4);
    }
}
