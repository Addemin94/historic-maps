# Historiska flygbilder

A map of Västra Götaland's coast from Lantmäteriet's aerial photos of 1929–1935, stitched
from ~11,000 individual photos into one seamless map, with a side-by-side comparison
against the 1960s, 1975, 1995, 2001, 2005 and today.

**Site:** https://addemin94.github.io/historic-maps/

- Drag the white line to compare two maps; pick what each side shows at the top.
- Click the 1929–35 map to see the original Lantmäteriet photo behind that spot.

Everything is Rust: the viewer is Leptos compiled to WebAssembly (MapLibre GL for the map),
the stitching pipeline and the local server are native.

## Data and credits

- **Flygbilder 1929–1935:** © Lantmäteriet. The site shows the stitched map and loads the
  original preview photos directly from Lantmäteriet's public preview service.
- **Historiska ortofoton 1960, 1975, 1995, 2001 and 2005:** © Lantmäteriet, CC BY 4.0, served at full
  resolution by a small Cloudflare Worker (`ortho-proxy/`) that fetches them from
  Lantmäteriet's historical orthophoto service with a Geotorget account kept as Worker secrets.
- **Today:** satellite imagery © Esri; map © OpenStreetMap contributors.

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
6. **render**: XYZ tiles with seams near photo centres, fiducial-mark removal, exposure
   matching; memory-bounded (`--max-mem-gb`). Also writes the photo index the viewer uses.
7. **publish**: WebP tiles, photo index and `maps.json` into a static site (the historical
   orthophotos can also be pre-rendered instead of served by the worker).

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
local test servers) and only for tiles inside the mapped area.

The local server reads Lantmäteriet Geotorget credentials (`LM_USER`, `LM_PASS`) from the
environment or a `.env` file in the repository root (ignored by git). It also reuses the
anonymous token GeoLex hands its visitors for photo searches, which is unofficial; the
published site uses neither.
