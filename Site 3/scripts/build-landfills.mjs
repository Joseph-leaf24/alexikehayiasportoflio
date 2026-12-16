/**
 * Builds the landfills file: every OpenStreetMap area tagged landuse=landfill (ODbL), which the
 * base map's tiles leave out. Asked of the Overpass API in a few bands of the world, one after
 * another, each answer kept in .cache/landfills (git-ignored) so a rerun asks only for what is
 * missing. Outlines are simplified to about 3 m and those under a third of a hectare dropped.
 *
 * Output: public/data/extras/landfills.bin, zlib-packed: u32 outlines, then per outline u32 points
 * and f32 lon/lat pairs (src/map/landfills.ts reads it).
 *
 * Run with `npm run build:landfills`.
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CACHE = path.join(ROOT, ".cache", "landfills");
const OUT = path.join(ROOT, "public", "data", "extras");
fs.mkdirSync(CACHE, { recursive: true });
fs.mkdirSync(OUT, { recursive: true });

const OVERPASS = "https://overpass-api.de/api/interpreter";
const LATS = [-60, -20, 10, 30, 45, 55, 80];
const LONS = [-180, -60, 30, 180];
/** Simplification tolerance and smallest area kept (metres, square metres). */
const TOLERANCE = 3;
const MIN_AREA = 3000;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function band(s, w, n, e) {
  const file = path.join(CACHE, `${s}_${w}_${n}_${e}.json`);
  if (fs.existsSync(file)) return { ...JSON.parse(fs.readFileSync(file, "utf8")), cached: true };
  const query =
    `[out:json][timeout:600];relation["landuse"="landfill"](${s},${w},${n},${e})->.r;` +
    `(way["landuse"="landfill"](${s},${w},${n},${e});way(r.r:"outer"););out geom;`;
  for (let attempt = 0; attempt < 4; attempt++) {
    const res = await fetch(OVERPASS, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded", "User-Agent": "pixel-world-build" },
      body: "data=" + encodeURIComponent(query),
    });
    if (res.ok) {
      const text = await res.text();
      fs.writeFileSync(file, text);
      return JSON.parse(text);
    }
    console.log(`  ${res.status}, waiting before asking again`);
    await sleep(30000 * (attempt + 1));
  }
  throw new Error(`Overpass would not answer for ${s},${w},${n},${e}`);
}

/** Douglas–Peucker on lon/lat points, in metres about the outline's latitude. */
function simplify(pts, lat) {
  const kx = 111320 * Math.cos((lat * Math.PI) / 180);
  const ky = 110540;
  const keep = new Uint8Array(pts.length);
  keep[0] = keep[pts.length - 1] = 1;
  // A closed ring starts and ends on the same point: split it at the point farthest from there
  let mid = 1;
  let farD = -1;
  for (let i = 1; i < pts.length - 1; i++) {
    const d = Math.hypot((pts[i][0] - pts[0][0]) * kx, (pts[i][1] - pts[0][1]) * ky);
    if (d > farD) {
      farD = d;
      mid = i;
    }
  }
  keep[mid] = 1;
  const stack = [
    [0, mid],
    [mid, pts.length - 1],
  ];
  while (stack.length) {
    const [a, b] = stack.pop();
    const ax = pts[a][0] * kx;
    const ay = pts[a][1] * ky;
    const dx = pts[b][0] * kx - ax;
    const dy = pts[b][1] * ky - ay;
    const len = Math.hypot(dx, dy) || 1;
    let best = -1;
    let far = 0;
    for (let i = a + 1; i < b; i++) {
      const d = Math.abs((pts[i][0] * kx - ax) * dy - (pts[i][1] * ky - ay) * dx) / len;
      if (d > far) {
        far = d;
        best = i;
      }
    }
    if (far > TOLERANCE) {
      keep[best] = 1;
      stack.push([a, best], [best, b]);
    }
  }
  return pts.filter((_, i) => keep[i]);
}

function areaM2(pts, lat) {
  const kx = 111320 * Math.cos((lat * Math.PI) / 180);
  const ky = 110540;
  let a = 0;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++)
    a += (pts[j][0] * kx + pts[i][0] * kx) * (pts[j][1] * ky - pts[i][1] * ky);
  return Math.abs(a / 2);
}

const rings = [];
const seen = new Set();
for (let a = 0; a + 1 < LATS.length; a++)
  for (let b = 0; b + 1 < LONS.length; b++) {
    const [s, n, w, e] = [LATS[a], LATS[a + 1], LONS[b], LONS[b + 1]];
    console.log(`Landfills ${s}..${n}°, ${w}..${e}°`);
    const json = await band(s, w, n, e);
    for (const el of json.elements ?? []) {
      if (el.type !== "way" || !el.geometry || seen.has(el.id)) continue;
      seen.add(el.id);
      const g = el.geometry;
      if (g.length < 4 || g[0].lat !== g[g.length - 1].lat || g[0].lon !== g[g.length - 1].lon) continue;
      const pts = g.map((p) => [p.lon, p.lat]);
      const lat = pts[0][1];
      if (areaM2(pts, lat) < MIN_AREA) continue;
      const out = simplify(pts, lat);
      if (out.length >= 4) rings.push(out);
    }
    if (!json.cached) await sleep(5000);
  }

let bytes = 4;
for (const r of rings) bytes += 4 + r.length * 8;
const buf = Buffer.alloc(bytes);
buf.writeUInt32LE(rings.length, 0);
let at = 4;
for (const r of rings) {
  buf.writeUInt32LE(r.length, at);
  at += 4;
  for (const [lon, lat] of r) {
    buf.writeFloatLE(lon, at);
    buf.writeFloatLE(lat, at + 4);
    at += 8;
  }
}
const packed = zlib.deflateSync(buf, { level: 9 });
fs.writeFileSync(path.join(OUT, "landfills.bin"), packed);
console.log(`${rings.length} landfills, ${(packed.length / 1e6).toFixed(1)} MB`);
