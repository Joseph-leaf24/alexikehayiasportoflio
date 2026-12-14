/**
 * Builds the compact map data the site loads, from open data:
 *   - Natural Earth 1:10m vectors (public domain): countries, lakes, rivers, region lines, urban areas, glaciers
 *   - Natural Earth 1:50m hypsometric raster (public domain): land tint and relief
 *   - GeoNames cities500 (CC BY 4.0): every settlement of 500+ people in the world
 *
 * The map is the whole world in Web Mercator, from 85°S to 85°N, every continent in the same
 * detail.
 *
 * Downloads are cached in .cache/ (git-ignored). Output goes to public/data/:
 *   meta.json            countries, bounds, level-of-detail table, place-tile index, search-shard list
 *   <layer>-<lod>.bin    projected, simplified geometry per level of detail (see src/map/geometry.ts)
 *   terrain.bin          zlib-packed grid of terrain classes (see src/map/terrain.ts)
 *   places/*.json        settlements, split into a base file and quadtree tiles by the zoom they appear at
 *   search/*.json        every settlement, sharded by the first two letters of its name
 *
 * Run with `npm run build:data`.
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import { unzipSync, strFromU8 } from "fflate";
import sharp from "sharp";
import { EXTRA_RAILS } from "./extra-rails.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CACHE = path.join(ROOT, ".cache");
const OUT = path.join(ROOT, "public", "data");

const NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/";
const SOURCES = {
  countries: NE + "ne_10m_admin_0_countries.geojson",
  lakes: NE + "ne_10m_lakes.geojson",
  lakesEurope: NE + "ne_10m_lakes_europe.geojson",
  rivers: NE + "ne_10m_rivers_lake_centerlines.geojson",
  riversEurope: NE + "ne_10m_rivers_europe.geojson",
  regions: NE + "ne_10m_admin_1_states_provinces_lines.geojson",
  urban: NE + "ne_10m_urban_areas.geojson",
  glaciers: NE + "ne_10m_glaciated_areas.geojson",
  relief: "https://naciscdn.org/naturalearth/50m/raster/HYP_50M_SR.zip",
  places: "https://download.geonames.org/export/dump/cities500.zip",
  roads: NE + "ne_10m_roads.geojson",
  rails: NE + "ne_10m_railroads.geojson",
  bathy200: NE + "ne_10m_bathymetry_K_200.geojson",
  bathy1000: NE + "ne_10m_bathymetry_J_1000.geojson",
  bathy2000: NE + "ne_10m_bathymetry_I_2000.geojson",
  bathy3000: NE + "ne_10m_bathymetry_H_3000.geojson",
  bathy4000: NE + "ne_10m_bathymetry_G_4000.geojson",
  marine: NE + "ne_10m_geography_marine_polys.geojson",
  geoRegions: NE + "ne_10m_geography_regions_polys.geojson",
  regionPoints: NE + "ne_10m_admin_1_label_points.geojson",
  airports: NE + "ne_10m_airports.geojson",
  ports: NE + "ne_10m_ports.geojson",
};

/** Geometry is clipped to this box (degrees); the view may pan over a slightly smaller one. */
const CLIP = { west: -180, east: 180, south: -85, north: 85 };
const VIEW = { west: -180, east: 180, south: -85, north: 85 };
/** What the map opens on: the whole globe, from the Southern Ocean to the Arctic. */
const HOME = { west: -170, east: 180, south: -58, north: 78 };

/** Art pixels per tile edge; the client draws one tile per 2^z of the world at zoom z. */
const ART = 128;
/** Levels of detail: geometry simplified for zoom `z` and used from `minZoom` up. */
const LODS = [
  { minZoom: 0, z: 4 },
  { minZoom: 5, z: 6 },
  { minZoom: 7, z: 8 },
  { minZoom: 9, z: 10.5 },
];
const MIN_PLACE_ZOOM = 3;
const MAX_PLACE_ZOOM = 14;
/** Places closer than this many CSS pixels (at 384 px per tile) wait for a deeper zoom. */
const PLACE_SPACING = 54;
const TILE_PX = 384;

const EU = new Set(
  "AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE".split(
    " "
  )
);
/** Every country is on the map. */
const included = () => true;
/** Label points for countries whose own sits awkwardly (Natural Earth's Russia is fine at world scale). */
const LABEL_AT = {};
/** GeoNames codes of places that Natural Earth counts in a bigger country (or files oddly). */
const EXTRA_ISO2 = [
  "AX",
  "SJ",
  "FO",
  "GG",
  "JE",
  "IM",
  "GI",
  "XK",
  "GF",
  "GP",
  "MQ",
  "RE",
  "YT",
  "BQ",
  "CW",
  "SX",
  "UM",
  "HK",
  "MO",
  "TW",
  "PS",
  "EH",
  "BV",
  "HM",
  "TF",
  "IO",
  "CC",
  "CX",
  "NF",
  "TK",
  "WF",
  "PN",
];
/** Natural Earth splits these off; on this map they belong to the member state. */
const MERGE = { ALD: "FIN", CYN: "CYP", CNM: "CYP" };
/** Nothing is dropped any more. */
const DROP = new Set();
/** GeoNames feature codes that are not settlements of their own (districts, ruins, historical). */
const SKIP_CODES = new Set(["PPLX", "PPLH", "PPLQ", "PPLW", "PPLCH", "PPLCD"]);

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

async function cached(url) {
  fs.mkdirSync(CACHE, { recursive: true });
  const file = path.join(CACHE, path.basename(new URL(url).pathname));
  if (!fs.existsSync(file)) {
    console.log("download", url);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    fs.writeFileSync(file, Buffer.from(await res.arrayBuffer()));
  }
  return file;
}

async function geojson(key) {
  return JSON.parse(fs.readFileSync(await cached(SOURCES[key]), "utf8")).features;
}

const mercX = (lon) => (lon + 180) / 360;
const mercY = (lat) => (1 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) / 2;
const round7 = (v) => Math.round(v * 1e7) / 1e7;

/** Sutherland–Hodgman: clip a closed ring of [lon, lat] to a box (the CLIP box by default). */
function clipRing(ring, box = CLIP) {
  const edges = [(p) => p[0] >= box.west, (p) => p[0] <= box.east, (p) => p[1] >= box.south, (p) => p[1] <= box.north];
  const cut = [
    (a, b) => lerpAt(a, b, 0, box.west),
    (a, b) => lerpAt(a, b, 0, box.east),
    (a, b) => lerpAt(a, b, 1, box.south),
    (a, b) => lerpAt(a, b, 1, box.north),
  ];
  let pts = ring;
  for (let e = 0; e < 4 && pts.length; e++) {
    const inside = edges[e];
    const out = [];
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      if (inside(a)) {
        out.push(a);
        if (!inside(b)) out.push(cut[e](a, b));
      } else if (inside(b)) out.push(cut[e](a, b));
    }
    pts = out;
  }
  return pts;
}

function lerpAt(a, b, axis, v) {
  const t = (v - a[axis]) / (b[axis] - a[axis]);
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

const inClip = (p) => p[0] >= CLIP.west && p[0] <= CLIP.east && p[1] >= CLIP.south && p[1] <= CLIP.north;

/** Split a line into the runs that touch the CLIP box (keeping one point beyond each end). */
function clipLine(line) {
  const runs = [];
  let run = [];
  for (let i = 0; i < line.length; i++) {
    const keep = inClip(line[i]) || (i > 0 && inClip(line[i - 1])) || (i + 1 < line.length && inClip(line[i + 1]));
    if (keep) run.push(line[i]);
    else if (run.length) {
      runs.push(run);
      run = [];
    }
  }
  if (run.length) runs.push(run);
  return runs.filter((r) => r.length > 1);
}

/** Douglas–Peucker on a flat [x0, y0, x1, y1, ...] array; keeps both ends. */
function simplify(flat, tol) {
  const n = flat.length / 2;
  if (n <= 2) return flat.slice();
  const keep = new Uint8Array(n);
  keep[0] = keep[n - 1] = 1;
  const stack = [0, n - 1];
  const tol2 = tol * tol;
  while (stack.length) {
    const last = stack.pop();
    const first = stack.pop();
    const ax = flat[first * 2];
    const ay = flat[first * 2 + 1];
    const dx = flat[last * 2] - ax;
    const dy = flat[last * 2 + 1] - ay;
    const len2 = dx * dx + dy * dy;
    let best = -1;
    let bestD = tol2;
    for (let i = first + 1; i < last; i++) {
      let px = flat[i * 2] - ax;
      let py = flat[i * 2 + 1] - ay;
      if (len2 > 0) {
        const t = Math.max(0, Math.min(1, (px * dx + py * dy) / len2));
        px -= t * dx;
        py -= t * dy;
      }
      const d = px * px + py * py;
      if (d > bestD) {
        bestD = d;
        best = i;
      }
    }
    if (best >= 0) {
      keep[best] = 1;
      stack.push(first, best, best, last);
    }
  }
  const out = [];
  for (let i = 0; i < n; i++) if (keep[i]) out.push(flat[i * 2], flat[i * 2 + 1]);
  return out;
}

const project = (pts) => pts.flatMap((p) => [mercX(p[0]), mercY(p[1])]);

function extent(flat) {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (let i = 0; i < flat.length; i += 2) {
    x0 = Math.min(x0, flat[i]);
    x1 = Math.max(x1, flat[i]);
    y0 = Math.min(y0, flat[i + 1]);
    y1 = Math.max(y1, flat[i + 1]);
  }
  return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0 };
}

const pxAt = (z) => 1 / (ART * 2 ** z);

/**
 * Polygons → projected rings per LOD. Tiny outer rings become one-point "dots" so islands stay
 * visible. `maxZ` caps the detail (sea depths need far less than coastlines).
 */
function polygonLods(geometry, maxZ = Infinity) {
  const polys = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
  const rings = [];
  for (const poly of polys)
    poly.forEach((ring, i) => {
      const clipped = clipRing(ring);
      if (clipped.length >= 3) rings.push({ outer: i === 0, flat: project(clipped) });
    });
  return LODS.map((lod) => {
    const px = pxAt(Math.min(lod.z, maxZ));
    const out = [];
    for (const r of rings) {
      const e = extent(r.flat);
      if (e.w < px * 1.5 && e.h < px * 1.5) {
        if (r.outer) out.push([(e.x0 + e.x1) / 2, (e.y0 + e.y1) / 2]);
        continue;
      }
      const s = simplify(r.flat, px * 0.35);
      if (s.length >= 6) out.push(s);
    }
    return out;
  });
}

/** A line at each level of detail; `keep` keeps every vertex (the hand-drawn railways' stations). */
function lineLods(geometry, keep = false) {
  const lines = geometry.type === "LineString" ? [geometry.coordinates] : geometry.coordinates;
  const runs = lines.flatMap(clipLine).map(project);
  return LODS.map((lod) => {
    const px = pxAt(lod.z);
    return runs
      .map((r) => (keep ? r.slice() : simplify(r, px * 0.4)))
      .filter((r) => r.length >= 4 && (keep || extent(r).w + extent(r).h > px));
  });
}

/** Binary layout: u32 [features, rings, floats] · u32 [attr, ringCount]×features · u32 ringLen×rings · f32 coords. */
function layerBytes(features) {
  const feats = features.filter((f) => f.rings.length);
  const rings = feats.flatMap((f) => f.rings);
  const floats = rings.reduce((n, r) => n + r.length, 0);
  const u32Count = 3 + feats.length * 2 + rings.length;
  const buf = new ArrayBuffer(u32Count * 4 + floats * 4);
  const u = new Uint32Array(buf, 0, u32Count);
  const f = new Float32Array(buf, u32Count * 4, floats);
  u[0] = feats.length;
  u[1] = rings.length;
  u[2] = floats;
  let o = 3;
  for (const ft of feats) {
    u[o++] = ft.attr;
    u[o++] = ft.rings.length;
  }
  for (const r of rings) u[o++] = r.length / 2;
  let k = 0;
  for (const r of rings) for (const v of r) f[k++] = v;
  return Buffer.from(buf);
}

// Level 0 is one file for the whole world. The finer levels are cut into chunks (Web Mercator
// tiles at CHUNK_Z[lod]), each holding every layer clipped to the chunk plus a margin wider than
// half a map tile at that level, so a tile only ever needs the one chunk its centre lies in.
const CHUNK_Z = [0, 2, 3, 4];
const CHUNK_MARGIN = 1 / 8;
const POLYGON_LAYERS = new Set(["countries", "lakes", "urban", "glaciers", "depth"]);
/** Whole-world copies the trains and ferries route on (and the tests read). */
const NET = { rails: [2], countries: [1, 2], lakes: [2] };
/** chunks[lod] = Map("cx-cy" → [[layer name, Buffer]…]) */
const chunks = LODS.map(() => new Map());
fs.rmSync(path.join(OUT, "chunks"), { recursive: true, force: true });
fs.rmSync(path.join(OUT, "net"), { recursive: true, force: true });
fs.mkdirSync(path.join(OUT, "net"), { recursive: true });
for (const f of fs.readdirSync(OUT)) if (/^[a-z]+-[1-9]\.bin$/.test(f)) fs.rmSync(path.join(OUT, f));

/** Sutherland–Hodgman on a flat projected ring against a box. */
function clipFlatRing(flat, b) {
  let pts = [];
  for (let i = 0; i < flat.length; i += 2) pts.push([flat[i], flat[i + 1]]);
  const box = { west: b.x0, east: b.x1, south: b.y0, north: b.y1 };
  // clipRing works in lon/lat (south < north); in Mercator y grows southwards, which is the same test
  pts = clipRing(pts, box);
  return pts.flat();
}
/** The runs of a flat projected line inside a box (one point beyond each end kept). */
function clipFlatLine(flat, b) {
  const inside = (i) => flat[i] >= b.x0 && flat[i] <= b.x1 && flat[i + 1] >= b.y0 && flat[i + 1] <= b.y1;
  const runs = [];
  let run = [];
  const n = flat.length;
  for (let i = 0; i < n; i += 2) {
    const keep = inside(i) || (i > 0 && inside(i - 2)) || (i + 2 < n && inside(i + 2));
    if (keep) run.push(flat[i], flat[i + 1]);
    else if (run.length) {
      if (run.length >= 4) runs.push(run);
      run = [];
    }
  }
  if (run.length >= 4) runs.push(run);
  return runs;
}

function writeLayerLods(name, items, lodFilter = () => true) {
  const poly = POLYGON_LAYERS.has(name);
  const sizes = LODS.map((lod, i) => {
    if (!lodFilter(lod, i)) return 0;
    const feats = items.filter((it) => it.show(lod)).map((it) => ({ attr: it.attr, rings: it.lods[i] }));
    if (i === 0 || NET[name]?.includes(i)) {
      const bytes = layerBytes(feats);
      fs.writeFileSync(path.join(OUT, i === 0 ? `${name}-0.bin` : `net/${name}-${i}.bin`), bytes);
      if (i === 0) return bytes.length;
    }
    // Chunks: bucket each ring by the chunks its box (plus margin) touches, then clip it there
    const n = 2 ** CHUNK_Z[i];
    const buckets = new Map();
    feats.forEach((ft, fi) => {
      for (const r of ft.rings) {
        const e = extent(r);
        const m = CHUNK_MARGIN / n;
        const cx0 = Math.max(0, Math.floor((e.x0 - m) * n));
        const cx1 = Math.min(n - 1, Math.floor((e.x1 + m) * n));
        const cy0 = Math.max(0, Math.floor((e.y0 - m) * n));
        const cy1 = Math.min(n - 1, Math.floor((e.y1 + m) * n));
        for (let cy = cy0; cy <= cy1; cy++)
          for (let cx = cx0; cx <= cx1; cx++) {
            const b = {
              x0: (cx - CHUNK_MARGIN) / n,
              x1: (cx + 1 + CHUNK_MARGIN) / n,
              y0: (cy - CHUNK_MARGIN) / n,
              y1: (cy + 1 + CHUNK_MARGIN) / n,
            };
            let parts;
            if (r.length === 2) parts = r[0] >= b.x0 && r[0] <= b.x1 && r[1] >= b.y0 && r[1] <= b.y1 ? [r] : [];
            else if (e.x0 >= b.x0 && e.x1 <= b.x1 && e.y0 >= b.y0 && e.y1 <= b.y1) parts = [r];
            else if (poly) {
              const c = clipFlatRing(r, b);
              parts = c.length >= 6 ? [c] : [];
            } else parts = clipFlatLine(r, b);
            if (!parts.length) continue;
            const k = `${cx}-${cy}`;
            if (!buckets.has(k)) buckets.set(k, new Map());
            const byFeat = buckets.get(k);
            if (!byFeat.has(fi)) byFeat.set(fi, { attr: ft.attr, rings: [] });
            byFeat.get(fi).rings.push(...parts);
          }
      }
    });
    let total = 0;
    for (const [k, byFeat] of buckets) {
      const bytes = layerBytes([...byFeat.values()]);
      total += bytes.length;
      if (!chunks[i].has(k)) chunks[i].set(k, []);
      chunks[i].get(k).push([name, bytes]);
    }
    return total;
  });
  console.log(name.padEnd(10), sizes.map((s) => (s / 1024).toFixed(0) + "k").join(" "));
}

/**
 * One file per chunk: u32 layerCount, then per layer u32 nameIndex (in LAYER_NAMES) and u32 byte
 * length, then the layers' bytes one after another (each a multiple of 4 bytes long).
 */
const LAYER_NAMES = ["countries", "depth", "lakes", "rivers", "regions", "urban", "glaciers", "roads", "rails"];
function writeChunks() {
  const have = {};
  LODS.forEach((lod, i) => {
    if (i === 0) return;
    fs.mkdirSync(path.join(OUT, "chunks", String(i)), { recursive: true });
    let bytes = 0;
    for (const [k, list] of chunks[i]) {
      const head = new Uint32Array(1 + list.length * 2);
      head[0] = list.length;
      list.forEach(([name, b], j) => {
        head[1 + j * 2] = LAYER_NAMES.indexOf(name);
        head[2 + j * 2] = b.length;
      });
      const file = Buffer.concat([Buffer.from(head.buffer), ...list.map(([, b]) => b)]);
      fs.writeFileSync(path.join(OUT, "chunks", String(i), `${k}.bin`), file);
      bytes += file.length;
    }
    have[i] = [...chunks[i].keys()].sort();
    console.log(`chunks ${i}  `, chunks[i].size, "files", (bytes / 1048576).toFixed(1) + " MB");
  });
  return have;
}

const touchesClip = (f) => {
  let hit = false;
  const visit = (c) => {
    if (hit) return;
    if (typeof c[0] === "number") hit = inClip(c);
    else c.forEach(visit);
  };
  visit(f.geometry.coordinates);
  return hit;
};

// ---------------------------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------------------------

// Only this script's own folders are cleared: elevation and colour come from their own scripts
fs.rmSync(path.join(OUT, "places"), { recursive: true, force: true });
fs.rmSync(path.join(OUT, "search"), { recursive: true, force: true });
fs.mkdirSync(path.join(OUT, "places"), { recursive: true });
fs.mkdirSync(path.join(OUT, "search"), { recursive: true });

// Countries ---------------------------------------------------------------------------------
const countries = [];
const countryIndex = new Map();
const countryItems = [];
for (const f of await geojson("countries")) {
  if (!f.geometry || !touchesClip(f) || DROP.has(f.properties.ADM0_A3) || !included(f.properties)) continue;
  const p = f.properties;
  const a3 = MERGE[p.ADM0_A3] ?? p.ADM0_A3;
  if (!countryIndex.has(a3)) {
    countryIndex.set(a3, countries.length + 1);
    countries.push({ a3, name: p.NAME, eu: EU.has(a3), label: null, labelRank: p.MIN_LABEL ?? p.LABELRANK ?? 5 });
  }
  const c = countries[countryIndex.get(a3) - 1];
  if (p.ADM0_A3 === a3) {
    c.name = p.NAME;
    c.iso2 = p.ISO_A2_EH;
    if (p.LABEL_X != null) c.label = [round7(mercX(p.LABEL_X)), round7(mercY(p.LABEL_Y))];
    c.labelRank = p.MIN_LABEL ?? c.labelRank;
  }
  countryItems.push({ attr: countryIndex.get(a3), lods: polygonLods(f.geometry), show: () => true });
}
const missing = [...EU].filter((a3) => !countryIndex.has(a3));
if (missing.length) throw new Error("EU countries missing from Natural Earth: " + missing);
// Countries whose label point lies outside the clip box (e.g. Russia) get one inside it
for (const c of countries) {
  const inView = (l) =>
    l && l[0] > mercX(CLIP.west) && l[0] < mercX(CLIP.east) && l[1] > mercY(CLIP.north) && l[1] < mercY(CLIP.south);
  if (LABEL_AT[c.a3]) c.label = [round7(mercX(LABEL_AT[c.a3][0])), round7(mercY(LABEL_AT[c.a3][1]))];
  if (!inView(c.label)) c.label = null;
}
writeLayerLods("countries", countryItems);
const ISO2 = new Set([...countries.map((c) => c.iso2).filter((c) => c && c !== "-99"), ...EXTRA_ISO2]);

// Land mask: which cells of a 20-per-degree grid lie in the countries on the map ---------------
const MASK_RES = 20;
const mw = (CLIP.east - CLIP.west) * MASK_RES;
const mh = (CLIP.north - CLIP.south) * MASK_RES;
const mask = new Uint8Array(mw * mh);
for (const f of await geojson("countries")) {
  if (!f.geometry || !touchesClip(f) || !included(f.properties)) continue;
  const polys = f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates;
  for (const poly of polys) {
    // Even-odd scanlines over every ring of the polygon (holes included)
    const rings = poly.map((r) => r.map(([lon, lat]) => [(lon - CLIP.west) * MASK_RES, (CLIP.north - lat) * MASK_RES]));
    let r0 = Infinity;
    let r1 = -Infinity;
    for (const r of rings) for (const [, y] of r) (r0 = Math.min(r0, y)), (r1 = Math.max(r1, y));
    for (let row = Math.max(0, Math.floor(r0)); row <= Math.min(mh - 1, Math.ceil(r1)); row++) {
      const y = row + 0.5;
      const xs = [];
      for (const r of rings)
        for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
          const [xi, yi] = r[i];
          const [xj, yj] = r[j];
          if (yi > y !== yj > y) xs.push(xi + ((y - yi) * (xj - xi)) / (yj - yi));
        }
      xs.sort((a, b) => a - b);
      for (let k = 0; k + 1 < xs.length; k += 2)
        for (let col = Math.max(0, Math.round(xs[k])); col < Math.min(mw, Math.round(xs[k + 1])); col++)
          mask[row * mw + col] = 1;
    }
  }
}
/** Whether a point is on the map's land, or within `near` cells (1/20°) of it. */
function onLand(lon, lat, near = 1) {
  const c = Math.floor((lon - CLIP.west) * MASK_RES);
  const r = Math.floor((CLIP.north - lat) * MASK_RES);
  for (let dr = -near; dr <= near; dr++)
    for (let dc = -near; dc <= near; dc++) {
      const cc = c + dc;
      const rr = r + dr;
      if (cc >= 0 && rr >= 0 && cc < mw && rr < mh && mask[rr * mw + cc]) return true;
    }
  return false;
}
/** Whether a feature has any vertex on (or right beside) the map's land. */
const onMapLand = (f) => {
  let hit = false;
  const visit = (c) => {
    if (hit) return;
    if (typeof c[0] === "number") hit = onLand(c[0], c[1], 2);
    else c.forEach(visit);
  };
  visit(f.geometry.coordinates);
  return hit;
};
// The colour and elevation scripts read the mask to skip open ocean
fs.mkdirSync(CACHE, { recursive: true });
fs.writeFileSync(path.join(CACHE, "landmask.json"), JSON.stringify({ ...CLIP, res: MASK_RES, w: mw, h: mh }));
fs.writeFileSync(path.join(CACHE, "landmask.bin"), mask);
const pointOnLand = (f) => f.geometry && onLand(f.geometry.coordinates[0], f.geometry.coordinates[1], 2);
console.log(
  "land mask ",
  `${mw}x${mh}`,
  mask.reduce((a, b) => a + b, 0),
  "cells"
);

// Water -------------------------------------------------------------------------------------
const lakeItems = [...(await geojson("lakes")), ...(await geojson("lakesEurope"))]
  .filter((f) => f.geometry && touchesClip(f) && f.properties.featurecla !== "Reservoir_dummy" && onMapLand(f))
  .map((f) => {
    const mz = f.properties.min_zoom ?? 5;
    return {
      attr: Math.round(mz * 10),
      lods: polygonLods(f.geometry),
      show: (lod) => mz <= (LODS[LODS.indexOf(lod) + 1]?.minZoom ?? 99) + 1,
    };
  });
writeLayerLods("lakes", lakeItems);

const riverItems = [...(await geojson("rivers")), ...(await geojson("riversEurope"))]
  .filter((f) => f.geometry && touchesClip(f) && f.properties.featurecla !== "Lake Centerline" && onMapLand(f))
  .map((f) => {
    const p = f.properties;
    const mz = p.min_zoom ?? 6;
    const wide = (p.scalerank ?? 9) <= 4 ? 1 : 0;
    return {
      attr: Math.round(mz * 10) | (wide << 8),
      lods: lineLods(f.geometry),
      show: (lod) => mz <= (LODS[LODS.indexOf(lod) + 1]?.minZoom ?? 99) + 1,
    };
  });
writeLayerLods("rivers", riverItems);

// Region (admin-1) lines inside the countries on the map ---------------------------------------------
const onMap = new Set(countries.map((c) => c.a3));
const regionItems = (await geojson("regions"))
  .filter((f) => f.geometry && onMap.has(MERGE[f.properties.ADM0_A3] ?? f.properties.ADM0_A3) && touchesClip(f))
  .map((f) => ({ attr: Math.round((f.properties.MIN_ZOOM ?? 6) * 10), lods: lineLods(f.geometry), show: () => true }));
writeLayerLods("regions", regionItems, (lod) => lod.minZoom >= 5);

// Urban areas and glaciers ------------------------------------------------------------------
const urbanItems = (await geojson("urban"))
  .filter((f) => f.geometry && touchesClip(f) && onMapLand(f))
  .map((f) => ({ attr: 0, lods: polygonLods(f.geometry), show: () => true }));
writeLayerLods("urban", urbanItems, (lod) => lod.minZoom >= 7);

const glacierItems = (await geojson("glaciers"))
  .filter((f) => f.geometry && touchesClip(f) && onMapLand(f))
  .map((f) => ({ attr: 0, lods: polygonLods(f.geometry), show: () => true }));
writeLayerLods("glaciers", glacierItems);

/** Whether something first shown at zoom `mz` belongs in a level of detail (or only in deeper ones). */
const inLod = (mz) => (lod) => mz <= (LODS[LODS.indexOf(lod) + 1]?.minZoom ?? 99) + 0.5;

// Sea depth (shallow first, so deeper shelves overwrite them) ------------------------------------
const DEPTHS = [
  ["bathy200", 1],
  ["bathy1000", 2],
  ["bathy2000", 3],
  ["bathy3000", 4],
  ["bathy4000", 5],
];
const depthItems = [];
for (const [key, level] of DEPTHS)
  for (const f of await geojson(key))
    if (f.geometry && touchesClip(f))
      depthItems.push({ attr: level, lods: polygonLods(f.geometry, 7), show: () => true });
writeLayerLods("depth", depthItems);

// Roads, railways, ferries ------------------------------------------------------------------
// Road classes: 0 motorway, 1 trunk, 2 primary, 3 minor, 4 ferry
const roadClass = (p) => {
  if (/Ferry/.test(p.type ?? "")) return 4;
  if (p.type === "Major Highway") return p.expressway ? 0 : 1;
  if (p.type === "Secondary Highway") return p.expressway ? 1 : 2;
  return 3;
};
const roadItems = (await geojson("roads"))
  .filter((f) => f.geometry && touchesClip(f) && f.properties.type !== "Track" && onMapLand(f))
  .map((f) => {
    const cls = roadClass(f.properties);
    // Natural Earth's min_zoom is for 256 px tiles; ours are wider, and motorways should show early
    const mz = Math.max(3, Math.min(f.properties.min_zoom ?? 8, [5, 5.5, 6.5, 8, 6][cls]));
    return { attr: cls | (Math.round(mz * 10) << 8), lods: lineLods(f.geometry), show: inLod(mz) };
  })
  .sort((a, b) => (b.attr & 255) - (a.attr & 255));
writeLayerLods("roads", roadItems);

/**
 * Natural Earth's railways plus the lines it is missing (extra-rails.mjs). Each extra line loses
 * the stretch at either end that runs along an existing line, then its ends are joined onto the
 * nearest line within 40 km: the existing line is split there, so the junction is a vertex of both
 * at every level of detail (the trains' graph joins lines at shared vertices).
 */
function withExtraRails(features) {
  const lines = []; // [featureIndex, lineIndex, coords]
  features.forEach((f, fi) => {
    if (!f.geometry || f.properties.featurecla !== "Railroad") return;
    const g = f.geometry;
    (g.type === "LineString" ? [g.coordinates] : g.coordinates).forEach((c, li) => lines.push([fi, li, c]));
  });
  const CELL = 0.1;
  const grid = new Map();
  lines.forEach(([, , c], k) => {
    for (let s = 0; s + 1 < c.length; s++) {
      const [x0, x1] = [Math.min(c[s][0], c[s + 1][0]), Math.max(c[s][0], c[s + 1][0])];
      const [y0, y1] = [Math.min(c[s][1], c[s + 1][1]), Math.max(c[s][1], c[s + 1][1])];
      for (let gx = Math.floor(x0 / CELL); gx <= Math.floor(x1 / CELL); gx++)
        for (let gy = Math.floor(y0 / CELL); gy <= Math.floor(y1 / CELL); gy++) {
          const key = gx + ":" + gy;
          if (!grid.has(key)) grid.set(key, []);
          grid.get(key).push([k, s]);
        }
    }
  });
  /** The nearest point on an existing line within `maxKm`: { d, p, k, s, t } or null. */
  const nearest = (lon, lat, maxKm, midOnly = false) => {
    const kx = 111.32 * Math.cos((lat * Math.PI) / 180);
    const ky = 110.57;
    const r = Math.ceil(maxKm / ky / CELL) + 1;
    const cx = Math.floor(lon / CELL);
    const cy = Math.floor(lat / CELL);
    let best = null;
    for (let gx = cx - r; gx <= cx + r; gx++)
      for (let gy = cy - r; gy <= cy + r; gy++)
        for (const [k, s] of grid.get(gx + ":" + gy) ?? []) {
          const c = lines[k][2];
          const ax = (c[s][0] - lon) * kx;
          const ay = (c[s][1] - lat) * ky;
          const bx = (c[s + 1][0] - lon) * kx;
          const by = (c[s + 1][1] - lat) * ky;
          const len = (bx - ax) ** 2 + (by - ay) ** 2;
          const t = len ? Math.max(0, Math.min(1, -(ax * (bx - ax) + ay * (by - ay)) / len)) : 0;
          const d = Math.hypot(ax + (bx - ax) * t, ay + (by - ay) * t);
          const loose = (s === 0 && t < 1e-9) || (s === c.length - 2 && t > 1 - 1e-9);
          if (midOnly && loose) continue;
          if (d <= maxKm && (!best || d < best.d)) best = { d, k, s, t };
        }
    if (best) {
      const c = lines[best.k][2];
      best.p = [
        round7(c[best.s][0] + (c[best.s + 1][0] - c[best.s][0]) * best.t),
        round7(c[best.s][1] + (c[best.s + 1][1] - c[best.s][1]) * best.t),
      ];
    }
    return best;
  };
  const splits = new Map(); // line k -> [{ s, t, p }]
  const extra = [];
  for (const line of EXTRA_RAILS) {
    // A vertex every 4 km or so: stations along a long straight stretch still find the line
    const pts = [];
    line.pts.forEach(([lat, lon], i) => {
      if (i) {
        const [plon, plat] = pts.at(-1);
        const km = Math.hypot((lon - plon) * 111.32 * Math.cos((lat * Math.PI) / 180), (lat - plat) * 110.57);
        const n = Math.ceil(km / 4);
        for (let k = 1; k < n; k++)
          pts.push([round7(plon + ((lon - plon) * k) / n), round7(plat + ((lat - plat) * k) / n)]);
      }
      pts.push([lon, lat]);
    });
    // Trim the ends while they run along an existing line (the whole step, not just its vertices)
    const near = (a, b) => [0, 0.5, 1].every((t) => nearest(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 3));
    if (line.trim !== false) {
      while (pts.length > 2 && near(pts[0], pts[1])) pts.shift();
      while (pts.length > 2 && near(pts.at(-1), pts.at(-2))) pts.pop();
    }
    for (const end of [0, 1]) {
      const p = end ? pts.at(-1) : pts[0];
      const n = nearest(p[0], p[1], 40, line.snap !== "any");
      if (!n || n.d < 1e-6) continue;
      if (!splits.has(n.k)) splits.set(n.k, []);
      splits.get(n.k).push(n);
      if (end) pts.push(n.p);
      else pts.unshift(n.p);
    }
    extra.push({
      type: "Feature",
      properties: { featurecla: "Railroad", category: 1, name: line.name, extra: true },
      geometry: { type: "LineString", coordinates: pts },
    });
  }
  // Split the existing lines at the junctions
  const pieces = new Map(); // feature index -> replaced lines
  lines.forEach(([fi, , c], k) => {
    const at = (splits.get(k) ?? []).sort((a, b) => a.s - b.s || a.t - b.t);
    let out = [c];
    if (at.length) {
      out = [];
      let cur = [c[0]];
      let s = 0;
      for (const sp of at) {
        for (; s < sp.s; s++) cur.push(c[s + 1]);
        cur.push(sp.p);
        out.push(cur);
        cur = [sp.p];
      }
      for (; s + 1 < c.length; s++) cur.push(c[s + 1]);
      out.push(cur);
    }
    if (!pieces.has(fi)) pieces.set(fi, []);
    pieces.get(fi).push(...out.filter((r) => r.length >= 2));
  });
  const joined = [...splits.values()].reduce((a, b) => a + b.length, 0);
  console.log(`  extra railways: ${extra.length} lines, ${joined} junctions`);
  return [
    ...features.map((f, fi) =>
      pieces.has(fi) ? { ...f, geometry: { type: "MultiLineString", coordinates: pieces.get(fi) } } : f
    ),
    ...extra,
  ];
}

const railItems = withExtraRails(await geojson("rails"))
  .filter((f) => f.geometry && touchesClip(f) && f.properties.featurecla === "Railroad" && onMapLand(f))
  .map((f) => {
    const cat = f.properties.category ?? 3;
    const mz = cat <= 1 ? 5.5 : cat === 2 ? 7 : 8;
    return { attr: Math.round(mz * 10), lods: lineLods(f.geometry, !!f.properties.extra), show: inLod(mz) };
  });
writeLayerLods("rails", railItems, (lod) => lod.minZoom >= 5);

// Static labels: seas, mountains, lakes, rivers, regions, airports, ports ---------------------
/** A point well inside a polygon (sampled "pole of inaccessibility"), clipped to the view, or null. */
function interiorPoint(geometry) {
  const polys = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
  let best = null;
  for (const poly of polys) {
    const rings = poly.map((r) => project(clipRing(r, VIEW))).filter((r) => r.length >= 6);
    if (!rings.length) continue;
    const e = extent(rings[0]);
    const N = 36;
    for (let a = 0; a < N; a++)
      for (let b = 0; b < N; b++) {
        const x = e.x0 + ((a + 0.5) / N) * e.w;
        const y = e.y0 + ((b + 0.5) / N) * e.h;
        let inside = false;
        let d2 = Infinity;
        for (const r of rings)
          for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) {
            const [xi, yi, xj, yj] = [r[i], r[i + 1], r[j], r[j + 1]];
            if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
            const dx = xj - xi;
            const dy = yj - yi;
            const t = Math.max(0, Math.min(1, ((x - xi) * dx + (y - yi) * dy) / (dx * dx + dy * dy || 1)));
            d2 = Math.min(d2, (xi + t * dx - x) ** 2 + (yi + t * dy - y) ** 2);
          }
        if (inside && (!best || d2 > best.d2)) best = { x, y, d2 };
      }
  }
  return best && [round7(best.x), round7(best.y)];
}

const inView = ([x, y]) =>
  x > mercX(VIEW.west) && x < mercX(VIEW.east) && y > mercY(VIEW.north) && y < mercY(VIEW.south);
const labels = [];
const addLabel = (name, pt, kind, minZoom) => {
  if (name && pt && inView(pt)) labels.push([name, pt[0], pt[1], kind, Math.round(minZoom * 10) / 10]);
};
// kind: 0 sea, 1 mountains, 2 lake, 3 river, 4 region, 5 airport, 6 port
for (const f of await geojson("marine")) {
  const p = f.properties;
  if (!f.geometry || !touchesClip(f) || !p.name || p.featurecla === "generic") continue;
  // A few come in capitals (INDIAN OCEAN): title-case them
  const nm = p.name === p.name.toUpperCase() ? p.name.toLowerCase().replace(/\b\w/g, (ch) => ch.toUpperCase()) : p.name;
  addLabel(nm.replace(/ Ocean$/, ""), interiorPoint(f.geometry), 0, Math.max(2.5, (p.min_label ?? 5) - 0.5));
}
for (const f of await geojson("geoRegions")) {
  const p = f.properties;
  if (!f.geometry || !touchesClip(f) || !/Range|Plateau|Plain|Peninsula|Island group|Geoarea/.test(p.FEATURECLA ?? ""))
    continue;
  const at = interiorPoint(f.geometry);
  if (!at) continue;
  const [lon, lat] = [at[0] * 360 - 180, (Math.atan(Math.sinh(Math.PI * (1 - 2 * at[1]))) * 180) / Math.PI];
  if (!onLand(lon, lat, 1)) continue;
  addLabel(p.NAME, at, 1, Math.max(4, (p.MIN_LABEL ?? 6) - 0.5));
}
for (const f of [...(await geojson("lakes")), ...(await geojson("lakesEurope"))]) {
  const p = f.properties;
  if (!f.geometry || !touchesClip(f) || !p.name || !onMapLand(f)) continue;
  addLabel(p.name, interiorPoint(f.geometry), 2, Math.max(5, (p.min_label ?? 8) - 0.5));
}
// Rivers: one label at the middle of each long run, more along the longest rivers
const riverSeen = new Map();
for (const f of [...(await geojson("rivers")), ...(await geojson("riversEurope"))]) {
  const p = f.properties;
  if (!f.geometry || !touchesClip(f) || !p.name || p.featurecla === "Lake Centerline" || !onMapLand(f)) continue;
  const lines = f.geometry.type === "LineString" ? [f.geometry.coordinates] : f.geometry.coordinates;
  for (const run of lines.flatMap(clipLine).map(project)) {
    let len = 0;
    for (let i = 2; i < run.length; i += 2) len += Math.hypot(run[i] - run[i - 2], run[i + 1] - run[i - 1]);
    const every = 0.006; // ≈ 150 km at 50°N
    const marks = Math.max(1, Math.floor(len / every));
    let walked = 0;
    let next = len / (marks + 1);
    for (let i = 2; i < run.length && next < len; i += 2) {
      walked += Math.hypot(run[i] - run[i - 2], run[i + 1] - run[i - 1]);
      if (walked >= next) {
        const key = `${p.name}:${Math.round(run[i] * 300)}:${Math.round(run[i + 1] * 300)}`;
        if (!riverSeen.has(key)) {
          riverSeen.set(key, 1);
          addLabel(p.name, [round7(run[i]), round7(run[i + 1])], 3, Math.max(6, (p.min_label ?? 8) - 0.5));
        }
        next += len / (marks + 1);
      }
    }
  }
}
for (const f of await geojson("regionPoints")) {
  const p = f.properties;
  if (!ISO2.has(p.iso_a2) || !p.name || !pointOnLand(f)) continue;
  const [lon, lat] = f.geometry.coordinates;
  addLabel(
    p.name,
    [round7(mercX(lon)), round7(mercY(lat))],
    4,
    Math.min(9, Math.max(5.5, 3.5 + (p.scalerank ?? 6) * 0.5))
  );
}
for (const f of await geojson("airports")) {
  const p = f.properties;
  if (!f.geometry || !touchesClip(f) || !p.name || !pointOnLand(f)) continue;
  const [lon, lat] = f.geometry.coordinates;
  const mz = p.type?.includes("major") ? 7 : p.type?.includes("mid") ? 8.5 : 9.5;
  addLabel(p.iata_code ? `${p.name} (${p.iata_code})` : p.name, [round7(mercX(lon)), round7(mercY(lat))], 5, mz);
}
for (const f of await geojson("ports")) {
  const p = f.properties;
  if (!f.geometry || !touchesClip(f) || !p.name || !pointOnLand(f)) continue;
  const [lon, lat] = f.geometry.coordinates;
  addLabel(p.name, [round7(mercX(lon)), round7(mercY(lat))], 6, Math.max(9, (p.scalerank ?? 8) + 1.5));
}
fs.writeFileSync(path.join(OUT, "labels.json"), JSON.stringify(labels));
console.log(
  "labels    ",
  labels.length,
  [0, 1, 2, 3, 4, 5, 6].map((k) => labels.filter((l) => l[3] === k).length).join("/")
);

// Terrain -----------------------------------------------------------------------------------
// The source raster is 30 cells per degree, equirectangular; the grid is half that (about 7 km a
// cell), small enough for every tile worker to keep a copy of the whole world. Each cell is classed
// by the hue of the hypsometric tint (green lowland → brown highland → pale peaks) and by its
// relief shading.
const SRC_RES = 30;
const RES = 15;
const tw = (CLIP.east - CLIP.west) * RES;
const th = (CLIP.north - CLIP.south) * RES;
const tifZip = unzipSync(fs.readFileSync(await cached(SOURCES.relief)), { filter: (f) => f.name.endsWith(".tif") });
const { data: rgb } = await sharp(Buffer.from(Object.values(tifZip)[0]), { limitInputPixels: false })
  .extract({
    left: (CLIP.west + 180) * SRC_RES,
    top: (90 - CLIP.north) * SRC_RES,
    width: (CLIP.east - CLIP.west) * SRC_RES,
    height: (CLIP.north - CLIP.south) * SRC_RES,
  })
  .removeAlpha()
  .resize(tw, th, { kernel: "mitchell" })
  .raw()
  .toBuffer({ resolveWithObject: true });
const lum = new Float32Array(tw * th);
for (let i = 0; i < tw * th; i++) lum[i] = rgb[i * 3] + rgb[i * 3 + 1] + rgb[i * 3 + 2];
const terrain = new Uint8Array(tw * th);
for (let y = 0; y < th; y++)
  for (let x = 0; x < tw; x++) {
    const i = y * tw + x;
    const r = rgb[i * 3];
    const g = rgb[i * 3 + 1];
    const L = lum[i];
    const hue = (g - r) / Math.max(1, L);
    let cls;
    if (L > 690 && hue > -0.035) cls = 6;
    else if (hue > 0.07) cls = 0;
    else if (hue > 0.05) cls = 1;
    else if (hue > 0.025) cls = 2;
    else if (hue > 0) cls = 3;
    else if (hue > -0.04) cls = 4;
    else cls = 5;
    // Relief: compare with the 5×5 neighbourhood
    let sum = 0;
    let n = 0;
    for (let dy = -2; dy <= 2; dy++)
      for (let dx = -2; dx <= 2; dx++) {
        const yy = y + dy;
        const xx = x + dx;
        if (yy < 0 || xx < 0 || yy >= th || xx >= tw) continue;
        sum += lum[yy * tw + xx];
        n++;
      }
    const d = L - sum / n;
    const shade = d < -28 ? 0 : d > 28 ? 2 : 1;
    terrain[i] = cls * 3 + shade;
  }
fs.writeFileSync(path.join(OUT, "terrain.bin"), zlib.deflateSync(terrain, { level: 9 }));
console.log("terrain   ", `${tw}x${th}`, (fs.statSync(path.join(OUT, "terrain.bin")).size / 1024).toFixed(0) + "k");

// Places ------------------------------------------------------------------------------------
const placeZip = unzipSync(fs.readFileSync(await cached(SOURCES.places)), {
  filter: (f) => f.name === "cities500.txt",
});
const places = [];
for (const line of strFromU8(placeZip["cities500.txt"]).split("\n")) {
  const c = line.split("\t");
  if (c.length < 15 || !ISO2.has(c[8]) || c[6] !== "P" || SKIP_CODES.has(c[7])) continue;
  const lat = +c[4];
  const lon = +c[5];
  if (lon < VIEW.west || lon > VIEW.east || lat < VIEW.south || lat > VIEW.north) continue;
  const pop = +c[14] || 0;
  const code = c[7];
  const capital = code === "PPLC";
  const kind = capital ? 3 : pop >= 100000 ? 2 : pop >= 10000 ? 1 : 0;
  const weight = code === "PPLA" ? 3 : code === "PPLA2" ? 1.5 : 1;
  // The map's font is Latin (with accents): other scripts fall back to GeoNames' ASCII name
  const name = /[^\u0020-\u024f\u1e00-\u1eff]/.test(c[1]) ? c[2] : c[1];
  if (!name) continue;
  places.push({
    name,
    x: mercX(lon),
    y: mercY(lat),
    pop,
    kind,
    cc: c[8] === "AX" ? "FI" : c[8],
    score: (capital ? 1e10 : 0) + pop * weight,
    minZoom: -1,
  });
}
places.sort((a, b) => b.score - a.score);
// Level by level, the most important places that keep their distance from those already shown
for (let z = MIN_PLACE_ZOOM; z <= MAX_PLACE_ZOOM; z++) {
  const cell = PLACE_SPACING / (TILE_PX * 2 ** z);
  const grid = new Map();
  const key = (gx, gy) => gx * 1e7 + gy;
  const add = (p) => {
    const k = key(Math.floor(p.x / cell), Math.floor(p.y / cell));
    const list = grid.get(k);
    if (list) list.push(p);
    else grid.set(k, [p]);
  };
  const free = (p) => {
    const gx = Math.floor(p.x / cell);
    const gy = Math.floor(p.y / cell);
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++)
        for (const q of grid.get(key(gx + dx, gy + dy)) ?? [])
          if (Math.hypot(q.x - p.x, (q.y - p.y) * 1.6) < cell) return false;
    return true;
  };
  for (const p of places) if (p.minZoom >= 0) add(p);
  for (const p of places) {
    if (p.minZoom >= 0) continue;
    if (z === MIN_PLACE_ZOOM && p.kind === 3) {
      p.minZoom = z;
      add(p);
    } else if (z === MAX_PLACE_ZOOM || free(p)) {
      p.minZoom = z;
      add(p);
    }
  }
}

const rec = (p) => [p.name, round7(p.x), round7(p.y), p.pop, p.kind, p.minZoom, p.cc];
const BASE_MAX = 5;
/** Tile zooms: a place lives in the deepest level at or below the zoom it appears at. */
const TILE_LEVELS = [6, 8];
const base = places.filter((p) => p.minZoom <= BASE_MAX);
fs.writeFileSync(path.join(OUT, "places", "base.json"), JSON.stringify(base.map(rec)));
const placeTiles = {};
for (const tz of TILE_LEVELS) {
  const tiles = new Map();
  for (const p of places) {
    const level = TILE_LEVELS.filter((l) => l <= Math.max(p.minZoom, TILE_LEVELS[0])).at(-1);
    if (p.minZoom <= BASE_MAX || level !== tz) continue;
    const k = `${tz}-${Math.floor(p.x * 2 ** tz)}-${Math.floor(p.y * 2 ** tz)}`;
    if (!tiles.has(k)) tiles.set(k, []);
    tiles.get(k).push(rec(p));
  }
  for (const [k, list] of tiles) fs.writeFileSync(path.join(OUT, "places", `${k}.json`), JSON.stringify(list));
  placeTiles[tz] = [...tiles.keys()].map((k) => k.split("-").slice(1).join("-")).sort();
  console.log(
    `places z${tz}`,
    tiles.size,
    "tiles",
    [...tiles.values()].reduce((n, l) => n + l.length, 0),
    "places"
  );
}
console.log("places    ", places.length, "in total,", base.length, "in base");

// Night lights: population spread over the terrain grid, log-scaled to a byte -------------------
const lightsGrid = new Float32Array(tw * th);
for (const p of places) {
  const lonDeg = p.x * 360 - 180;
  const latDeg = (Math.atan(Math.sinh(Math.PI * (1 - 2 * p.y))) * 180) / Math.PI;
  const col = (lonDeg - CLIP.west) * RES;
  const row = (CLIP.north - latDeg) * RES;
  const cellKm = 111.32 / RES;
  const sigma = Math.max(0.55, Math.sqrt(Math.max(p.pop, 300) / 7000) / cellKm);
  const reach = Math.ceil(sigma * 3);
  const norm = Math.max(p.pop, 300) / (2 * Math.PI * sigma * sigma);
  for (let dy = -reach; dy <= reach; dy++)
    for (let dx = -reach; dx <= reach; dx++) {
      const c = Math.floor(col) + dx;
      const r = Math.floor(row) + dy;
      if (c < 0 || r < 0 || c >= tw || r >= th) continue;
      const d2 = (c + 0.5 - col) ** 2 + (r + 0.5 - row) ** 2;
      lightsGrid[r * tw + c] += norm * Math.exp(-d2 / (2 * sigma * sigma));
    }
}
const lightBytes = new Uint8Array(tw * th);
for (let i = 0; i < tw * th; i++)
  lightBytes[i] = Math.max(0, Math.min(255, Math.round((255 * (Math.log10(1 + lightsGrid[i]) - 1.3)) / 3)));
fs.writeFileSync(path.join(OUT, "lights.bin"), zlib.deflateSync(lightBytes, { level: 9 }));
console.log("lights    ", (fs.statSync(path.join(OUT, "lights.bin")).size / 1024).toFixed(0) + "k");

// Search shards: first two letters of the plain (accent-free, lower-case) name
const fold = (s) =>
  s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/ß/g, "ss")
    .replace(/[øœ]/g, "o")
    .replace(/æ/g, "ae")
    .replace(/[łđ]/g, (ch) => (ch === "ł" ? "l" : "d"));
const shardKey = (name) => {
  const f = fold(name).replace(/[^a-z]/g, "");
  return (f + "__").slice(0, 2);
};
const shards = new Map();
for (const p of places) {
  const k = shardKey(p.name);
  if (!shards.has(k)) shards.set(k, []);
  shards.get(k).push(rec(p));
}
for (const [k, list] of shards) fs.writeFileSync(path.join(OUT, "search", `${k}.json`), JSON.stringify(list));
console.log("search    ", shards.size, "shards");

// Meta --------------------------------------------------------------------------------------
const chunkHave = writeChunks();
const meta = {
  art: ART,
  tilePx: TILE_PX,
  lods: LODS.map((l) => l.minZoom),
  bounds: { x0: mercX(VIEW.west), x1: mercX(VIEW.east), y0: mercY(VIEW.north), y1: mercY(VIEW.south) },
  home: { x0: mercX(HOME.west), x1: mercX(HOME.east), y0: mercY(HOME.north), y1: mercY(HOME.south) },
  terrain: { west: CLIP.west, north: CLIP.north, res: RES, w: tw, h: th },
  countries,
  placeTiles,
  baseMaxZoom: BASE_MAX,
  maxPlaceZoom: MAX_PLACE_ZOOM,
  searchShards: [...shards.keys()].sort(),
  layers: { regions: [1, 2, 3], urban: [2, 3], rails: [1, 2, 3] },
  chunks: { zoom: CHUNK_Z, margin: CHUNK_MARGIN, have: chunkHave },
};
fs.writeFileSync(path.join(OUT, "meta.json"), JSON.stringify(meta));
console.log("done:", countries.length, "countries,", countries.filter((c) => c.eu).length, "EU members");
