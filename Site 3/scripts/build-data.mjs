/**
 * Builds the compact map data the site loads, from open data:
 *   - Natural Earth 1:10m vectors (public domain): countries, lakes, rivers, region lines, urban areas, glaciers
 *   - Natural Earth 1:50m hypsometric raster (public domain): land tint and relief
 *   - GeoNames cities500 (CC BY 4.0): every settlement of 500+ people in Europe
 *
 * The map is the continent of Europe, with Turkey, Russia (west of the Urals), the Caucasus and
 * Cyprus, and North Africa. Land of Asia inside the box (the Middle East) is left as sea,
 * and everything drawn on it (rivers, roads, places, labels) is left out.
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
const CLIP = { west: -33, east: 66, south: 25, north: 81 };
const VIEW = { west: -31.5, east: 64, south: 26.5, north: 80 };
/** What the map opens on: Europe from Portugal to the Urals, the North African coast to the North Cape. */
const HOME = { west: -11, east: 52, south: 31, north: 71.5 };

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
/** Countries that reach into Asia but belong on this map (Natural Earth files them under Asia). */
const TRANSCONTINENTAL = new Set(["TUR", "CYP", "CYN", "CNM", "ESB", "WSB", "GEO", "ARM", "AZE", "KAZ"]);
const included = (p) => p.CONTINENT === "Europe" || p.CONTINENT === "Africa" || TRANSCONTINENTAL.has(p.ADM0_A3);
/** Label points for countries whose own lies outside the box (Russia's is in Siberia). */
const LABEL_AT = { RUS: [44, 58], KAZ: [55, 48.5], EGY: [30.5, 28.6] };
/** GeoNames codes of places that Natural Earth counts in a bigger country. */
const EXTRA_ISO2 = ["AX", "SJ", "FO", "GG", "JE", "IM", "GI", "XK"];
/** Natural Earth splits these off; on this map they belong to the member state. */
const MERGE = { ALD: "FIN", CYN: "CYP", CNM: "CYP" };
/** Mostly outside the map; a sliver of it would only show as a cut-off edge. */
const DROP = new Set(["GRL"]);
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

function lineLods(geometry) {
  const lines = geometry.type === "LineString" ? [geometry.coordinates] : geometry.coordinates;
  const runs = lines.flatMap(clipLine).map(project);
  return LODS.map((lod) => {
    const px = pxAt(lod.z);
    return runs.map((r) => simplify(r, px * 0.4)).filter((r) => r.length >= 4 && extent(r).w + extent(r).h > px);
  });
}

/** Binary layout: u32 [features, rings, floats] · u32 [attr, ringCount]×features · u32 ringLen×rings · f32 coords. */
function writeLayer(name, lodIndex, features) {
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
  fs.writeFileSync(path.join(OUT, `${name}-${lodIndex}.bin`), Buffer.from(buf));
  return buf.byteLength;
}

function writeLayerLods(name, items, lodFilter = () => true) {
  const sizes = LODS.map((lod, i) =>
    lodFilter(lod, i)
      ? writeLayer(
          name,
          i,
          items.filter((it) => it.show(lod)).map((it) => ({ attr: it.attr, rings: it.lods[i] }))
        )
      : 0
  );
  console.log(name.padEnd(10), sizes.map((s) => (s / 1024).toFixed(0) + "k").join(" "));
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

// Greenland's ice (everything west of Iceland) goes with Greenland
const maxLon = (c) => (typeof c[0] === "number" ? c[0] : Math.max(...c.map(maxLon)));
const glacierItems = (await geojson("glaciers"))
  .filter((f) => f.geometry && touchesClip(f) && maxLon(f.geometry.coordinates) > -25 && onMapLand(f))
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
// Land of other continents is open sea on this map (attr 6: drawn as deep water, and nothing that
// OpenStreetMap has there is drawn on it). Simplified like the countries, so the borders meet.
for (const f of await geojson("countries"))
  if (f.geometry && touchesClip(f) && !included(f.properties))
    depthItems.push({ attr: 6, lods: polygonLods(f.geometry), show: () => true });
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

const railItems = (await geojson("rails"))
  .filter((f) => f.geometry && touchesClip(f) && f.properties.featurecla === "Railroad" && onMapLand(f))
  .map((f) => {
    const cat = f.properties.category ?? 3;
    const mz = cat <= 1 ? 5.5 : cat === 2 ? 7 : 8;
    return { attr: Math.round(mz * 10), lods: lineLods(f.geometry), show: inLod(mz) };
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
  addLabel(p.name.replace(/ Ocean$/, ""), interiorPoint(f.geometry), 0, Math.max(2.5, (p.min_label ?? 5) - 0.5));
}
for (const f of await geojson("geoRegions")) {
  const p = f.properties;
  if (!f.geometry || !touchesClip(f) || !/Range|Plateau|Plain|Peninsula|Island group|Geoarea/.test(p.FEATURECLA ?? ""))
    continue;
  const at = interiorPoint(f.geometry);
  if (!at) continue;
  const [lon, lat] = [at[0] * 360 - 180, (Math.atan(Math.sinh(Math.PI * (1 - 2 * at[1]))) * 180) / Math.PI];
  if (p.REGION !== "Europe" && !onLand(lon, lat, 0)) continue;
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
// The raster is 30 cells per degree, equirectangular. Each cell is classed by the hue of the
// hypsometric tint (green lowland → brown highland → pale peaks) and by its relief shading.
const RES = 30;
const tw = (CLIP.east - CLIP.west) * RES;
const th = (CLIP.north - CLIP.south) * RES;
const tifZip = unzipSync(fs.readFileSync(await cached(SOURCES.relief)), { filter: (f) => f.name.endsWith(".tif") });
const { data: rgb } = await sharp(Buffer.from(Object.values(tifZip)[0]), { limitInputPixels: false })
  .extract({ left: (CLIP.west + 180) * RES, top: (90 - CLIP.north) * RES, width: tw, height: th })
  .removeAlpha()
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
  places.push({
    name: c[1],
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
};
fs.writeFileSync(path.join(OUT, "meta.json"), JSON.stringify(meta));
console.log("done:", countries.length, "countries,", countries.filter((c) => c.eu).length, "EU members");
