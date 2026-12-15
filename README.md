# Historiska flygbilder

A map of Västra Götaland's coast from Lantmäteriet's aerial photos of 1929–1935, stitched
from ~11,000 individual photos into one seamless map, with a side-by-side comparison
against the 1960s, 1975, 1995, 2001, 2005 and today.

**Site:** https://addemin94.github.io/historic-maps/

- Drag the white line to compare two maps; pick what each side shows at the top.
- Click the 1929–35 map to see the original Lantmäteriet photo behind that spot.
- "Skarpare bild (AI)": past zoom 15 the browser upscales the 1929–35 map with a small model
  (shown only where the browser passes its self-test).

Everything is Rust: the viewer is Leptos compiled to WebAssembly (MapLibre GL for the map),
the stitching pipeline and the local server are native.

## Data and credits

- **Flygbilder 1929–1935:** © Lantmäteriet. The site shows the stitched map and loads the
  original preview photos directly from Lantmäteriet's public preview service.
- **Historiska ortofoton 1960, 1975, 1995, 2001 and 2005:** © Lantmäteriet, CC BY 4.0, served at full
  resolution by a small Cloudflare Worker (`ortho-proxy/`) that fetches them from
  Lantmäteriet's historical orthophoto service with a Geotorget account kept as Worker secrets.
- **Today:** satellite imagery © Esri; map © OpenStreetMap contributors.
- **Upscaler model:** fine-tuned from Philip Hofmann's 4xNomosUni_span_multijpg (CC BY 4.0)
  on the historical orthophotos above.

## How the map is made

`stitch` (offline, `cargo run --release -p stitch -- <step> --area <area>`):

1. **fetch / download / census**: photo metadata and ~700 px previews from Lantmäteriet,
   cached under `cache/` (each photo is only downloaded once).
2. **qa**: finds defective plates (blown-out blobs, veils, light leaks, blur, duplicate
   scans), writes defect masks; unusable plates are left out.
3. **match**: SIFT features (OpenCV) and RANSAC between overlapping photos, any rotation.
4. **anchor**: registers photos against the 1960s orthophotos to tie the photo network to
   the ground (`--reference ortho60 --dense 2`).
5. **solve**: places all photos together (photo-to-photo matches + anchors), leaving out
   anything it can't confirm.
6. **crosscheck**: finds damage a single plate can't reveal (scratches, black and white
   blobs, dust) by comparing each plate with the overlapping plates of the same year: what
   only one plate shows is marked, unless no other plate covers the spot. `--gpu` aligns on
   the GPU (Vulkan; build with `--features gpu`), about 3× faster with identical masks.
7. **render**: XYZ tiles with seams near photo centres, fiducial-mark removal, exposure
   matching; memory-bounded (`--max-mem-gb`). Damage found by `crosscheck` is avoided
   wherever another photo covers the spot (never at the cost of a gap). Also writes the
   photo index the viewer uses.
8. **publish**: WebP tiles, photo index, the browser upscaler and `maps.json` into a static
   site (the historical orthophotos can also be pre-rendered instead of served by the worker).

The browser upscaler (`assets/sr/sr.srw`, exporter and details in `tools/sr/`) is a SPAN ×4
model fine-tuned on Lantmäteriet's 1960/1975 orthophotos degraded to look like our z15
tiles. It runs in WebGL2; a self-test with a reference image decides whether it's offered.

Measured against the 1960s orthophotos, the 1929–35 map lines up to about 10 m (median over
7.7 km windows), 20 m at worst.

## Building

Needs the `wasm32-unknown-unknown` target, `wasm-bindgen-cli` 0.2.130 (matching
`crates/web/Cargo.toml`), and OpenCV 5 + libclang for the matcher.

```sh
cargo xtask run --release      # local server with the full tool set (http://127.0.0.1:3000)
cargo xtask publish            # static site into site/
cargo xtask deploy             # push site/ to the gh-pages branch
```

The orthophoto worker: `cd ortho-proxy && npx wrangler deploy`, credentials once with
`npx wrangler secret put LM_USER` / `LM_PASS`. It only answers the published site (and
local test servers) and only for tiles inside Sweden.

The local server reads Lantmäteriet Geotorget credentials (`LM_USER`, `LM_PASS`) from the
environment or a `.env` file in the repository root (ignored by git). It also reuses the
anonymous token GeoLex hands its visitors for photo searches, which is unofficial; the
published site uses neither.
