// Alignment search of `crosscheck` (see `gpu.rs`): one invocation per (shift, block,
// neighbour) sums |fine - neighbour|, capped at 4, over the block's points in order, skipping
// points where the shifted neighbour has no value (NaN).

struct Params {
    // Plate width, shifts per side (2s + 1), padded width and size of one padded neighbour.
    w: u32,
    side: u32,
    pw: u32,
    plen: u32,
    blocks: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> fine: array<f32>;
// Block points (pixel indices) and per block (start, count) into them.
@group(0) @binding(2) var<storage, read> pts: array<u32>;
@group(0) @binding(3) var<storage, read> ranges: array<u32>;
// Each neighbour's warped fine values with a NaN border of s, back to back.
@group(0) @binding(4) var<storage, read> padded: array<f32>;
@group(0) @binding(5) var<storage, read_write> sums: array<f32>;
@group(0) @binding(6) var<storage, read_write> counts: array<u32>;

// By bit pattern: comparisons with NaN aren't reliable in shaders.
fn is_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let shifts = params.side * params.side;
    let k = id.x;
    if k >= shifts {
        return;
    }
    let b = id.y;
    let o = id.z;
    let dy = k / params.side;
    let dx = k % params.side;
    let start = ranges[2u * b];
    let count = ranges[2u * b + 1u];
    let base = o * params.plen;
    var sum = 0.0;
    var n = 0u;
    for (var j = 0u; j < count; j++) {
        let i = pts[start + j];
        let x = i % params.w;
        let y = i / params.w;
        let q = padded[base + (y + dy) * params.pw + x + dx];
        if !is_nan(q) {
            sum += min(abs(fine[i] - q), 4.0);
            n += 1u;
        }
    }
    let cell = (o * params.blocks + b) * shifts + k;
    sums[cell] = sum;
    counts[cell] = n;
}
