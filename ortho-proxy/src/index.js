// GET /{60|75|95|01|05}/{z}/{x}/{y}.jpg -> a 512 px JPEG of that Web Mercator tile from Lantmäteriet's
// historical orthophoto WMS (CC BY 4.0), fetched with the Geotorget account in the
// LM_USER / LM_PASS secrets and kept in Cloudflare's cache.

const WMS = "https://maps.lantmateriet.se/historiska-ortofoton/wms/v1";
const LAYERS = {
  "60": "OI.Histortho_60",
  "75": "OI.Histortho_75",
  "95": "Ortho_1995",
  "01": "Ortho_2001",
  "05": "OI.Histortho_color_2005",
};
const TILE_PX = 512;
// Only the published viewer (and local test servers) may use this.
const ORIGINS = [/^https:\/\/addemin94\.github\.io$/, /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/];
// Sweden (west, south, east, north): the orthophotos aren't limited to the 1929–35 map.
const BOUNDS = [10.5, 55.0, 24.5, 69.5];
const MIN_ZOOM = 8;
const MAX_ZOOM = 17;
const MAX_AGE = 30 * 24 * 3600;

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

    const m = new URL(request.url).pathname.match(/^\/(60|75|95|01|05)\/(\d+)\/(\d+)\/(\d+)\.jpg$/);
    if (!m) return new Response("not found", { status: 404, headers: cors });
    const [year, z, x, y] = [m[1], +m[2], +m[3], +m[4]];
    if (z < MIN_ZOOM || z > MAX_ZOOM || !inBounds(z, x, y)) return new Response("outside the map", { status: 404, headers: cors });

    // Cached without CORS headers so one copy serves every allowed origin.
    const cache = caches.default;
    const key = new Request(`https://ortho.cache/${year}/${z}/${x}/${y}.jpg`);
    let resp = await cache.match(key);
    if (!resp) {
      const r = 6378137 * Math.PI;
      const size = (2 * r) / 2 ** z;
      const minX = -r + x * size, maxY = r - y * size;
      const url = `${WMS}?service=WMS&version=1.3.0&request=GetMap&layers=${LAYERS[year]}&styles=&crs=EPSG:3857` +
        `&bbox=${minX},${maxY - size},${minX + size},${maxY}&width=${TILE_PX}&height=${TILE_PX}&format=image/jpeg`;
      const upstream = await fetch(url, { headers: { Authorization: "Basic " + btoa(`${env.LM_USER}:${env.LM_PASS}`) } });
      if (!upstream.ok || !(upstream.headers.get("Content-Type") || "").startsWith("image/")) {
        return new Response("upstream error", { status: 502, headers: cors });
      }
      resp = new Response(await upstream.arrayBuffer(), {
        headers: { "Content-Type": "image/jpeg", "Cache-Control": `public, max-age=${MAX_AGE}` },
      });
      ctx.waitUntil(cache.put(key, resp.clone()));
    }
    const out = new Response(resp.body, resp);
    for (const [k, v] of Object.entries(cors)) out.headers.set(k, v);
    return out;
  },
};
