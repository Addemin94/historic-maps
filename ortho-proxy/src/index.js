// Lantmäteriet's historical orthophotos (CC BY 4.0) as XYZ tiles for the published site.
//
// Two sources:
// - GET /{key}/{z}/{x}/{y}.webp: our own pre-rendered tiles (`stitch ortho-tiles`), read by
//   byte ranges from one PMTiles archive per layer at PMTILES_BASE + "{key}.pmtiles" (GitHub
//   release assets). Covers the 1929–35 map's area.
// - GET /{60|75|95|01|05}/{z}/{x}/{y}.jpg: a 512 px JPEG from Lantmäteriet's historical
//   orthophoto WMS, fetched with the Geotorget account in the LM_USER / LM_PASS secrets. That
//   WMS is being retired (into a paid service) in 2027; this route goes with it.
// Both are kept in Cloudflare's cache.

const WMS = "https://maps.lantmateriet.se/historiska-ortofoton/wms/v1";
const LAYERS = {
  "60": "OI.Histortho_60",
  "75": "OI.Histortho_75",
  "95": "Ortho_1995",
  "01": "Ortho_2001",
  "05": "OI.Histortho_color_2005",
};
const PMTILES_LAYERS = ["60", "75", "85", "95", "01", "05"];
const TILE_PX = 512;
// Only the published viewer (and local test servers) may use this.
const ORIGINS = [/^https:\/\/addemin94\.github\.io$/, /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/];
// Sweden (west, south, east, north): the orthophotos aren't limited to the 1929–35 map.
const BOUNDS = [10.5, 55.0, 24.5, 69.5];
const MIN_ZOOM = 8;
const MAX_ZOOM = 17;
const MAX_AGE = 30 * 24 * 3600;
// A transparent 1 × 1 PNG for tiles an archive doesn't have (gaps in a year's coverage),
// so the viewer doesn't count them as failures.
const EMPTY_PNG = Uint8Array.from(atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="), (c) => c.charCodeAt(0));

function allowedOrigin(request) {
  const origin = request.headers.get("Origin");
  if (origin) return ORIGINS.some((re) => re.test(origin)) ? origin : null;
  // Same-site image requests carry no Origin; fall back to the Referer.
  const referer = request.headers.get("Referer");
  if (!referer) return null;
  const o = new URL(referer).origin;
  return ORIGINS.some((re) => re.test(o)) ? o : null;
}

const lon = (x, z) => (x / 2 ** z) * 360 - 180;
const lat = (y, z) => (Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / 2 ** z))) * 180) / Math.PI;

function inBounds(z, x, y) {
  const [w, s, e, n] = BOUNDS;
  return lon(x + 1, z) > w && lon(x, z) < e && lat(y, z) > s && lat(y + 1, z) < n;
}

export default {
  async fetch(request, env, ctx) {
    const origin = allowedOrigin(request);
    const cors = origin ? { "Access-Control-Allow-Origin": origin, Vary: "Origin" } : {};
    if (request.method === "OPTIONS") return new Response(null, { status: origin ? 204 : 403, headers: cors });
    if (!origin) return new Response("forbidden", { status: 403 });

    const m = new URL(request.url).pathname.match(/^\/(\d\d)\/(\d+)\/(\d+)\/(\d+)\.(jpg|webp)$/);
    if (!m) return new Response("not found", { status: 404, headers: cors });
    const [key, z, x, y, ext] = [m[1], +m[2], +m[3], +m[4], m[5]];
    const pmtiles = ext === "webp";
    if (pmtiles ? !PMTILES_LAYERS.includes(key) || !env.PMTILES_BASE : !LAYERS[key]) return new Response("not found", { status: 404, headers: cors });
    if (z < MIN_ZOOM || z > MAX_ZOOM || !inBounds(z, x, y)) return new Response("outside the map", { status: 404, headers: cors });

    // Cached without CORS headers so one copy serves every allowed origin.
    const cache = caches.default;
    const cacheKey = new Request(`https://ortho.cache/${pmtiles ? `pm${env.PMTILES_VERSION || ""}/` : ""}${key}/${z}/${x}/${y}.${ext}`);
    let resp = await cache.match(cacheKey);
    if (!resp) {
      try {
        resp = pmtiles ? await fromArchive(env, ctx, key, z, x, y) : await fromWms(env, key, z, x, y);
      } catch (e) {
        // Not cached. A layer Lantmäteriet no longer serves (401/403/404/410, e.g. after the
        // WMS is retired) is a clean 404; the viewer then stops offering that year.
        const gone = [401, 403, 404, 410].includes(e.status);
        return new Response(gone ? "no longer available" : `upstream error: ${e.message}`, { status: gone ? 404 : 502, headers: cors });
      }
      ctx.waitUntil(cache.put(cacheKey, resp.clone()));
    }
    const out = new Response(resp.body, resp);
    for (const [k, v] of Object.entries(cors)) out.headers.set(k, v);
    return out;
  },
};

async function fromWms(env, key, z, x, y) {
  const r = 6378137 * Math.PI;
  const size = (2 * r) / 2 ** z;
  const minX = -r + x * size, maxY = r - y * size;
  const url = `${WMS}?service=WMS&version=1.3.0&request=GetMap&layers=${LAYERS[key]}&styles=&crs=EPSG:3857` +
    `&bbox=${minX},${maxY - size},${minX + size},${maxY}&width=${TILE_PX}&height=${TILE_PX}&format=image/jpeg`;
  const upstream = await fetch(url, { headers: { Authorization: "Basic " + btoa(`${env.LM_USER}:${env.LM_PASS}`) } });
  if (!upstream.ok || !(upstream.headers.get("Content-Type") || "").startsWith("image/")) {
    throw Object.assign(new Error(`WMS ${upstream.status}`), { status: upstream.ok ? 502 : upstream.status });
  }
  return new Response(await upstream.arrayBuffer(), { headers: { "Content-Type": "image/jpeg", "Cache-Control": `public, max-age=${MAX_AGE}` } });
}

// ---- PMTiles v3 (https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md) ----

async function fromArchive(env, ctx, key, z, x, y) {
  const url = `${env.PMTILES_BASE}${key}.pmtiles`;
  const head = await header(env, ctx, url);
  const tile = z >= head.minZoom && z <= head.maxZoom ? await findTile(env, ctx, url, head, tileId(z, x, y)) : null;
  const headers = { "Cache-Control": `public, max-age=${MAX_AGE}` };
  if (!tile) return new Response(EMPTY_PNG, { headers: { ...headers, "Content-Type": "image/png" } });
  const bytes = await range(url, head.tileDataOffset + tile.offset, tile.length);
  return new Response(bytes, { headers: { ...headers, "Content-Type": "image/webp" } });
}

// Header and root directory, from the archive's first 16 KiB (kept per isolate and in the cache).
const heads = new Map();

async function header(env, ctx, url) {
  if (heads.has(url)) return heads.get(url);
  const b = new DataView(await cachedRange(env, ctx, url, 0, 16384));
  const u64 = (o) => Number(b.getBigUint64(o, true));
  if (String.fromCharCode(...new Uint8Array(b.buffer, 0, 7)) !== "PMTiles" || b.getUint8(7) !== 3) throw new Error("not a PMTiles v3 archive");
  const h = {
    rootOffset: u64(8), rootLength: u64(16),
    leafOffset: u64(40), tileDataOffset: u64(56),
    compression: b.getUint8(97), minZoom: b.getUint8(100), maxZoom: b.getUint8(101),
  };
  h.root = await directory(b.buffer.slice(h.rootOffset, h.rootOffset + h.rootLength), h.compression);
  heads.set(url, h);
  return h;
}

async function findTile(env, ctx, url, head, id) {
  let entries = head.root;
  for (let depth = 0; depth < 4; depth++) {
    const e = search(entries, id);
    if (!e) return null;
    if (e.runLength > 0) return e;
    entries = await directory(await cachedRange(env, ctx, url, head.leafOffset + e.offset, e.length), head.compression);
  }
  return null;
}

function search(entries, id) {
  let lo = 0, hi = entries.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (entries[mid].tileId < id) lo = mid + 1;
    else if (entries[mid].tileId > id) hi = mid - 1;
    else return entries[mid];
  }
  if (hi >= 0) {
    const e = entries[hi];
    if (e.runLength === 0 || id - e.tileId < e.runLength) return e;
  }
  return null;
}

async function directory(buf, compression) {
  let bytes = new Uint8Array(buf);
  if (compression === 2) bytes = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  else if (compression !== 1) throw new Error(`directory compression ${compression}`);
  let p = 0;
  const varint = () => {
    let v = 0, shift = 1;
    for (;;) {
      const b = bytes[p++];
      v += (b & 0x7f) * shift;
      if (b < 0x80) return v;
      shift *= 128;
    }
  };
  const n = varint();
  const entries = Array.from({ length: n }, () => ({ tileId: 0, runLength: 0, length: 0, offset: 0 }));
  let id = 0;
  for (const e of entries) e.tileId = id += varint();
  for (const e of entries) e.runLength = varint();
  for (const e of entries) e.length = varint();
  entries.forEach((e, i) => {
    const v = varint();
    e.offset = v === 0 && i > 0 ? entries[i - 1].offset + entries[i - 1].length : v - 1;
  });
  return entries;
}

// Tile id: tiles of all lower zooms, then the position along the Hilbert curve.
function tileId(z, x, y) {
  let id = (4 ** z - 1) / 3;
  for (let s = 2 ** z / 2; s >= 1; s /= 2) {
    const rx = x & s ? 1 : 0, ry = y & s ? 1 : 0;
    id += s * s * ((3 * rx) ^ ry);
    x &= s - 1;
    y &= s - 1;
    if (ry === 0) {
      if (rx === 1) [x, y] = [s - 1 - x, s - 1 - y];
      [x, y] = [y, x];
    }
  }
  return id;
}

async function range(url, start, length) {
  // fetch follows the release asset's redirect and keeps the Range header.
  const r = await fetch(url, { headers: { Range: `bytes=${start}-${start + length - 1}` } });
  if (r.status !== 206 && r.status !== 200) throw Object.assign(new Error(`archive ${r.status}`), { status: r.status });
  const buf = await r.arrayBuffer();
  if (r.status === 200) return buf.slice(start, start + length);
  if (buf.byteLength !== length) throw new Error("short read");
  return buf;
}

// Directory reads are shared by many tiles: keep them in the cache too.
async function cachedRange(env, ctx, url, start, length) {
  const key = new Request(`https://ortho.cache/pm${env.PMTILES_VERSION || ""}/dir/${encodeURIComponent(url)}/${start}-${length}`);
  const hit = await caches.default.match(key);
  if (hit) return hit.arrayBuffer();
  const buf = await range(url, start, length);
  ctx.waitUntil(caches.default.put(key, new Response(buf, { headers: { "Cache-Control": `public, max-age=${MAX_AGE}` } })));
  return buf;
}
