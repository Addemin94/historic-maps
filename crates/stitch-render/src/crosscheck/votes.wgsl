// The neighbours' votes of `crosscheck` (see `votes` in crosscheck.rs, which this mirrors):
// `aligned` moves each warped neighbour by its blocks' shifts, `votes` compares the plate
// with every aligned neighbour at each pixel.

struct Params {
    w: u32,
    h: u32,
    // Tolerance radius, neighbours, largest shift, padded width and size, blocks per row
    // and in all, pixels, samples per line direction.
    t: u32,
    n: u32,
    s: u32,
    pw: u32,
    plen: u32,
    bw: u32,
    nb: u32,
    npix: u32,
    line_len: u32,
    _pad: u32,
    fine_t0: f32,
    fine_t1: f32,
    coarse_t0: f32,
    coarse_t1: f32,
    line_t0: f32,
    line_t1: f32,
    witness: f32,
    margin: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Per neighbour and block, the (dx, dy) shift.
@group(0) @binding(1) var<storage, read> shifts: array<i32>;
// Warped fine, coarse and tex values, padded by s: [plane][neighbour][plen].
@group(0) @binding(2) var<storage, read> padded: array<f32>;
// Aligned values: [plane][neighbour][npix].
@group(0) @binding(3) var<storage, read_write> aligned: array<f32>;
@group(0) @binding(4) var<storage, read> pfine: array<f32>;
@group(0) @binding(5) var<storage, read> pcoarse: array<f32>;
@group(0) @binding(6) var<storage, read> ptex: array<f32>;
@group(0) @binding(7) var<storage, read> pvalid: array<u32>;
@group(0) @binding(8) var<storage, read> pline: array<f32>;
@group(0) @binding(9) var<storage, read> pdir: array<u32>;
// Line sample offsets: [direction][sample] (dx, dy).
@group(0) @binding(10) var<storage, read> dirs: array<i32>;
// seen | strong << 8 | weak << 16.
@group(0) @binding(11) var<storage, read_write> out: array<u32>;

const F32_MAX: f32 = 3.40282347e38;

fn is_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

@compute @workgroup_size(64)
fn shift(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.npix {
        return;
    }
    let o = id.y;
    let x = i % params.w;
    let y = i / params.w;
    let b = o * params.nb + (y / 32u) * params.bw + x / 32u;
    let s = i32(params.s);
    let src = u32(i32(y) + shifts[2u * b + 1u] + s) * params.pw + u32(i32(x) + shifts[2u * b] + s);
    for (var k = 0u; k < 3u; k++) {
        aligned[(k * params.n + o) * params.npix + i] = padded[(k * params.n + o) * params.plen + src];
    }
}

// Aligned fine value of neighbour `o` at (x, y), NaN outside the plate.
fn fine_at(o: u32, x: i32, y: i32) -> f32 {
    if x < 0 || y < 0 || x >= i32(params.w) || y >= i32(params.h) {
        return bitcast<f32>(0x7fc00000u);
    }
    return aligned[o * params.npix + u32(y) * params.w + u32(x)];
}

// Mean of neighbour `o`'s fine values along direction `k` through (x, y) (`Lines::at`);
// NaN if too few samples are there.
fn line_at(o: u32, x: i32, y: i32, k: u32) -> f32 {
    var sum = 0.0;
    var n = 0u;
    for (var j = 0u; j < params.line_len; j++) {
        let d = 2u * (k * params.line_len + j);
        let v = fine_at(o, x + dirs[d], y + dirs[d + 1u]);
        if !is_nan(v) {
            sum += v;
            n += 1u;
        }
    }
    if n * 10u >= params.line_len * 7u {
        return sum / f32(n);
    }
    return bitcast<f32>(0x7fc00000u);
}

@compute @workgroup_size(64)
fn votes(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.npix {
        return;
    }
    if pvalid[i] == 0u {
        out[i] = 0u;
        return;
    }
    let x = i32(i % params.w);
    let y = i32(i / params.w);
    let t = i32(params.t);
    let pf = pfine[i];
    let pc = pcoarse[i];
    let pl = pline[i];
    let k = pdir[i];
    var seen = 0u;
    var strong = 0u;
    var weak = 0u;
    for (var o = 0u; o < params.n; o++) {
        let a0 = aligned[o * params.npix + i];
        let a1 = aligned[(params.n + o) * params.npix + i];
        let a2 = aligned[(2u * params.n + o) * params.npix + i];
        if is_nan(a0) || a2 < params.witness * ptex[i] {
            continue;
        }
        seen += 1u;
        // Ranges over the tolerance window (clipped to the plate, NaN ignored).
        var flo = F32_MAX;
        var fhi = -F32_MAX;
        var clo = F32_MAX;
        var chi = -F32_MAX;
        for (var dy = max(y - t, 0); dy <= min(y + t, i32(params.h) - 1); dy++) {
            for (var dx = max(x - t, 0); dx <= min(x + t, i32(params.w) - 1); dx++) {
                let j = u32(dy) * params.w + u32(dx);
                let f = aligned[o * params.npix + j];
                if !is_nan(f) {
                    flo = min(flo, f);
                    fhi = max(fhi, f);
                }
                let c = aligned[(params.n + o) * params.npix + j];
                if !is_nan(c) {
                    clo = min(clo, c);
                    chi = max(chi, c);
                }
            }
        }
        let df = max(pf - fhi, flo - pf);
        let dc = max(pc - chi, clo - pc);
        let ef = abs(pf) - abs(a0);
        let ec = abs(pc) - abs(a1);
        var dl = -F32_MAX;
        var el = -F32_MAX;
        if abs(pl) > params.line_t1 {
            var lo = F32_MAX;
            var hi = -F32_MAX;
            for (var dy = -t; dy <= t; dy++) {
                for (var dx = -t; dx <= t; dx++) {
                    let l = line_at(o, x + dx, y + dy, k);
                    if !is_nan(l) {
                        lo = min(lo, l);
                        hi = max(hi, l);
                    }
                }
            }
            let c = line_at(o, x, y, k);
            if !is_nan(c) {
                dl = max(pl - hi, lo - pl);
                el = abs(pl) - abs(c);
            }
        }
        if (df > params.fine_t0 && ef > params.margin) || (dc > params.coarse_t0 && ec > params.margin) || (dl > params.line_t0 && el > params.margin) {
            strong += 1u;
        }
        if (df > params.fine_t1 && ef > 0.0) || (dc > params.coarse_t1 && ec > 0.0) || (dl > params.line_t1 && el > 0.0) {
            weak += 1u;
        }
    }
    out[i] = seen | (strong << 8u) | (weak << 16u);
}
