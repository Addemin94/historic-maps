"""Exports a SPAN x4 model (spandrel-loadable, optionally with fine-tuned weights) to the
browser format `SRW1` used by crates/web/src/aisr.rs: the reparameterised (eval) convs only,
folded for grey input/output.

Usage: export.py <arch file> [<state dict .pth>] <out.bin> [--ref <z15 tile png> <ref.npz>]

Folding:
- input: the 3 identical colour channels, normalised as (v - mean_c) * img_range, become one
  channel v in 0..1: w' = img_range * sum_c w[:, c], b' = b - img_range * sum_c,taps w * mean_c;
- output: the 3 colour channels of each pixel-shuffle position are averaged (as the pipeline
  takes the grey mean), so the upsampler has 16 outputs (one per sub-pixel position).

Layout (little-endian): b"SRW1", u32 version=3, feat, scale, blocks, then f16 arrays
[out][in][ky][kx] + bias for conv_1 (in=1), blocks x (c1, c2, c3), conv_2, conv_cat (1x1,
in=4*feat), upsampler (out=scale^2); then the browser's self-test: b"TEST", u32 count, and
count x (u16 x, u16 y, u8 value): the expected upscaled centre tile at sample points when
the browser is given 3x3 tiles of the generated `test_input` (same formula as in aisr.rs;
tile (i, j) holds test_input(256 i + x, 256 j + y)): the network sees the centre tile with
16 px around it (zero padding beyond), output without the margin, clamped to 0..255.
"""
import struct, sys
import numpy as np, torch
from spandrel import ModelLoader


def load(arch, weights):
    m = ModelLoader().load_from_file(arch).model
    if weights:
        m.load_state_dict(torch.load(weights, map_location="cpu"))
    m.eval()
    for mod in m.modules():
        if hasattr(mod, "update_params"):
            mod.update_params()
    return m


TILE, MARGIN = 256, 16  # as in crates/web/src/aisr.rs


def test_input(n, off=0):
    """aisr.rs `test_input` over [off, off + n)^2: integer maths, so both make exactly the
    same image."""
    M = 0xFFFFFFFF
    y, x = (np.mgrid[0:n, 0:n] + off).astype(np.uint64)
    tri = lambda v: np.where(v % 64 > 32, 64 - v % 64, v % 64) * 4
    h = ((((x * 374761393) & M) ^ ((y * 668265263) & M)) * 2246822519 & M) >> 28
    return np.minimum(tri(x) + tri(2 * y + x) // 2 + h * 4, 255).astype(np.uint8)


def self_test(arrays, feat, scale, points_per_cell=4, seed=7):
    """Sample points of the browser's upscale of `test_input`: 4 in each child of the 4x4 grid."""
    n = TILE + 2 * MARGIN
    out = reference(arrays, feat, scale, test_input(n, TILE - MARGIN).astype(np.float32) / 255.0)
    k = MARGIN * scale
    out = np.round(np.clip(out[k:k + TILE * scale, k:k + TILE * scale], 0, 1) * 255).astype(np.uint8)
    rng = np.random.RandomState(seed)
    cell = TILE * scale // 4
    pts = []
    for cy in range(4):
        for cx in range(4):
            for _ in range(points_per_cell):
                x, y = cx * cell + rng.randint(cell), cy * cell + rng.randint(cell)
                pts.append((x, y, int(out[y, x])))
    return pts


def export(m, out):
    feat = m.conv_1.eval_conv.out_channels
    scale = int(round((m.upsampler[0].out_channels // 3) ** 0.5))
    blocks = [getattr(m, f"block_{i}") for i in range(1, 7)]
    mean = m.mean.view(3).double()
    rng = float(m.img_range) if m.is_norm else 1.0
    mean = mean if m.is_norm else torch.zeros(3, dtype=torch.float64)
    arrays = []

    w = m.conv_1.eval_conv.weight.double()  # [feat, 3, 3, 3]
    b = m.conv_1.eval_conv.bias.double()
    arrays += [(w.sum(1, keepdim=True) * rng), b - rng * (w * mean.view(1, 3, 1, 1)).sum((1, 2, 3))]
    for blk in blocks:
        for c in (blk.c1_r, blk.c2_r, blk.c3_r):
            arrays += [c.eval_conv.weight.double(), c.eval_conv.bias.double()]
    arrays += [m.conv_2.eval_conv.weight.double(), m.conv_2.eval_conv.bias.double()]
    arrays += [m.conv_cat.weight.double(), m.conv_cat.bias.double()]
    up = m.upsampler[0]
    uw = up.weight.double().view(3, scale * scale, feat, 3, 3).mean(0)
    ub = up.bias.double().view(3, scale * scale).mean(0)
    arrays += [uw, ub]

    arrays = [a.detach() for a in arrays]
    pts = self_test(arrays, feat, scale)
    with open(out, "wb") as f:
        f.write(b"SRW1" + struct.pack("<4I", 3, feat, scale, len(blocks)))
        for a in arrays:
            f.write(a.float().numpy().astype("<f2").tobytes())
        f.write(b"TEST" + struct.pack("<I", len(pts)))
        for x, y, v in pts:
            f.write(struct.pack("<HHB", x, y, v))
    return arrays, feat, scale


def reference(arrays, feat, scale, x):
    """The folded network in torch (float32), for checking the folding and the browser."""
    import torch.nn.functional as F
    it = iter(arrays)
    def conv(t, k=3):
        w, b = next(it).float().half().float(), next(it).float().half().float()
        return F.conv2d(t, w, b, padding=k // 2)
    x = torch.from_numpy(x).float()[None, None]
    f0 = conv(x)
    cur, b1, b5_2 = f0, None, None
    for i in range(6):
        o1 = conv(cur)
        o2 = conv(F.silu(o1))
        o3 = conv(F.silu(o2))
        cur = (o3 + cur) * (torch.sigmoid(o3) - 0.5)
        if i == 0:
            b1 = cur
        if i == 5:
            b5_2 = F.silu(o1)  # SPAB applies SiLU in place, so its "out1" is activated
    c2 = conv(cur)
    cat = conv(torch.cat([f0, c2, b1, b5_2], 1), k=1)
    up = conv(cat)
    return F.pixel_shuffle(up, scale)[0, 0].numpy()


if __name__ == "__main__":
    args = sys.argv[1:]
    ref = None
    if "--ref" in args:
        i = args.index("--ref")
        ref = args[i + 1:i + 3]
        args = args[:i]
    arch, out = args[0], args[-1]
    weights = args[1] if len(args) == 3 else None
    m = load(arch, weights)
    arrays, feat, scale = export(m, out)
    print(f"wrote {out}: feat {feat}, scale {scale}, {sum(a.numel() for a in arrays)} params")
    if ref:
        from PIL import Image
        img = np.asarray(Image.open(ref[0]).convert("RGB"), dtype=np.float32).mean(2) / 255.0
        with torch.no_grad():
            full = m(torch.from_numpy(np.stack([img] * 3))[None]).mean(1)[0].numpy()
            folded = reference(arrays, feat, scale, img)
        print("folded vs spandrel: max abs diff", float(np.abs(full - folded).max()))
        np.savez(ref[1], input=img, output=folded)
