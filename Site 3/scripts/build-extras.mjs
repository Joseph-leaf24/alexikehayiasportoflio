/**
 * Builds the data behind the planes, ships, volcanoes and power stations: real flight routes, real
 * shipping lanes, the world's active volcanoes and its power plants. Each source is small once packed, so the map needs no internet
 * for any of it.
 *
 * Sources (downloaded into .cache/extras, git-ignored):
 *   - OpenFlights airports and routes (https://openflights.org/data, ODbL): about 67 000 airline
 *     routes between 3 300 airports (a 2014 snapshot, the last the project published).
 *   - Global Shipping Traffic Density (World Bank and IMF, CC BY 4.0): hourly AIS positions of every
 *     ship from 2015 to 2021 on a 0.005° grid.
 *   - Volcanoes of the World (Smithsonian Global Volcanism Program): the Holocene volcanoes and the
 *     year each last erupted.
 *   - Global Power Plant Database v1.3 (World Resources Institute, CC BY 4.0): about 35 000 power
 *     stations of 167 countries, with their fuel and capacity.
 *
 * Output, in public/data/extras/:
 *   flights.bin    zlib-packed: u32 airports, u32 routes; f32 lon/lat per airport; u16 pairs of
 *                  airport indices per route; u8 airlines flying each route (both ways together)
 *   lanes.bin      zlib-packed u8 grid, LANES × LANES over the Web Mercator square: how busy the
 *                  shipping is in each cell (0 none, 1 – 255 by rank among the cells ships pass)
 *   volcanoes.json [lon, lat, height m, 2 erupting lately | 1 steaming, name] for each
 *   plants.bin     zlib-packed, biggest first: u32 plants; f32 lon/lat per plant; u8 fuel (see
 *                  FUELS) per plant; u16 capacity in MW (at least 1) per plant
 *
 * Run with `npm run build:extras` (the shipping raster is a 535 MB download, taken once).
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import { fromFile } from "geotiff";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CACHE = path.join(ROOT, ".cache", "extras");
const OUT = path.join(ROOT, "public", "data", "extras");
fs.mkdirSync(CACHE, { recursive: true });
fs.mkdirSync(OUT, { recursive: true });

const SOURCES = {
  "airports.dat": "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat",
  "routes.dat": "https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat",
  "volcanoes.json":
    "https://webservices.volcano.si.edu/geoserver/GVP-VOTW/ows?service=WFS&version=2.0.0&request=GetFeature" +
    "&typeName=GVP-VOTW:Smithsonian_VOTW_Holocene_Volcanoes&outputFormat=application/json",
  "gppd.zip": "https://wri-dataportal-prod.s3.amazonaws.com/manual/global_power_plant_database_v_1_3.zip",
  "shipdensity_global.zip":
    "https://datacatalogfiles.worldbank.org/ddh-published/0037580/DR0045406/shipdensity_global.zip",
};

/** Power plant fuels, in the order of their codes (src/map/plants.ts keeps the same). */
const FUELS = ["Coal", "Gas", "Oil", "Nuclear", "Hydro", "Wind", "Solar", "Geothermal", "Biomass", "Other"];
const FUEL_OF = { Petcoke: "Oil", Waste: "Biomass", Cogeneration: "Gas", "Wave and Tidal": "Hydro" };

/** Shipping-lane grid size: about 10 km a cell at the equator. */
const LANES = 4096;

async function cached(name) {
  const file = path.join(CACHE, name);
  if (fs.existsSync(file)) return file;
  console.log(`downloading ${name}…`);
  const res = await fetch(SOURCES[name]);
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  fs.writeFileSync(file + ".part", Buffer.from(await res.arrayBuffer()));
  fs.renameSync(file + ".part", file);
  return file;
}

/** One line of an OpenFlights .dat file (CSV with quoted strings, \N for nothing). */
function csv(line) {
  const out = [];
  let cur = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else cur += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") {
      out.push(cur);
      cur = "";
    } else cur += ch;
  }
  out.push(cur);
  return out.map((v) => (v === "\\N" ? "" : v));
}

async function flights() {
  const airports = new Map();
  const byCode = new Map();
  for (const line of fs.readFileSync(await cached("airports.dat"), "latin1").split("\n")) {
    if (!line.trim()) continue;
    const f = csv(line);
    const lat = Number(f[6]);
    const lon = Number(f[7]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 85) continue;
    const a = { lon, lat, i: -1 };
    airports.set(f[0], a);
    if (f[4]) byCode.set(f[4], a);
    if (f[5]) byCode.set(f[5], a);
  }
  const pairs = new Map();
  const used = [];
  const index = (a) => {
    if (a.i < 0) a.i = used.push(a) - 1;
    return a.i;
  };
  for (const line of fs.readFileSync(await cached("routes.dat"), "latin1").split("\n")) {
    if (!line.trim()) continue;
    const f = csv(line);
    const a = airports.get(f[3]) ?? byCode.get(f[2]);
    const b = airports.get(f[5]) ?? byCode.get(f[4]);
    if (!a || !b || a === b) continue;
    const i = index(a);
    const j = index(b);
    const k = i < j ? i * 65536 + j : j * 65536 + i;
    pairs.set(k, (pairs.get(k) ?? 0) + 1);
  }
  if (used.length > 65535) throw new Error("too many airports for 16-bit indices");
  const nA = used.length;
  const nR = pairs.size;
  const buf = Buffer.alloc(8 + nA * 8 + nR * 4 + nR);
  buf.writeUInt32LE(nA, 0);
  buf.writeUInt32LE(nR, 4);
  const pos = new Float32Array(buf.buffer, buf.byteOffset + 8, nA * 2);
  used.forEach((a, i) => {
    pos[i * 2] = a.lon;
    pos[i * 2 + 1] = a.lat;
  });
  const ends = new Uint16Array(buf.buffer, buf.byteOffset + 8 + nA * 8, nR * 2);
  const weight = new Uint8Array(buf.buffer, buf.byteOffset + 8 + nA * 8 + nR * 4, nR);
  let r = 0;
  for (const [k, w] of pairs) {
    ends[r * 2] = Math.floor(k / 65536);
    ends[r * 2 + 1] = k % 65536;
    weight[r] = Math.min(255, w);
    r++;
  }
  const packed = zlib.deflateSync(buf, { level: 9 });
  fs.writeFileSync(path.join(OUT, "flights.bin"), packed);
  console.log(`flights.bin: ${nA} airports, ${nR} routes, ${(packed.length / 1024).toFixed(0)} KB`);
}

async function volcanoes() {
  const j = JSON.parse(fs.readFileSync(await cached("volcanoes.json"), "utf8"));
  const now = new Date().getUTCFullYear();
  const out = [];
  for (const f of j.features) {
    const p = f.properties;
    const year = p.Last_Eruption_Year;
    if (typeof year !== "number" || year < 1980) continue;
    const [lon, lat] = f.geometry.coordinates;
    if (Math.abs(lat) > 85) continue;
    // Erupting in the last couple of years: an ash plume and a glow by night; otherwise steam
    const level = year >= now - 2 ? 2 : 1;
    out.push([+lon.toFixed(4), +lat.toFixed(4), Math.round(p.Elevation ?? 0), level, p.Volcano_Name]);
  }
  fs.writeFileSync(path.join(OUT, "volcanoes.json"), JSON.stringify(out));
  console.log(`volcanoes.json: ${out.length} (${out.filter((v) => v[3] === 2).length} erupting lately)`);
}

const latToY = (lat) => {
  const s = Math.sin((Math.max(-85.0511, Math.min(85.0511, lat)) * Math.PI) / 180);
  return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
};

async function lanes() {
  const zip = await cached("shipdensity_global.zip");
  const dir = path.join(CACHE, "shipdensity");
  let tif = fs.existsSync(dir) ? fs.readdirSync(dir).find((f) => /\.tif$/i.test(f)) : null;
  if (!tif) {
    fs.mkdirSync(dir, { recursive: true });
    // bsdtar reads zip files (on Windows its own; Git's GNU tar takes "C:" for a remote host)
    const tar =
      process.platform === "win32" ? path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe") : "tar";
    execFileSync(tar, ["-xf", zip, "-C", dir, "shipdensity_global.tif"]);
    tif = fs.readdirSync(dir).find((f) => /\.tif$/i.test(f));
  }
  if (!tif) throw new Error("no GeoTIFF in shipdensity_global.zip");
  const image = await (await fromFile(path.join(dir, tif))).getImage();
  const w = image.getWidth();
  const h = image.getHeight();
  const [west, south, east, north] = image.getBoundingBox();
  console.log(`${tif}: ${w} × ${h}, ${west},${south} – ${east},${north}`);
  // The busiest count in each Mercator cell (narrow lanes keep their peak), read a strip at a time
  const peak = new Float64Array(LANES * LANES);
  const col = new Int32Array(w);
  for (let i = 0; i < w; i++)
    col[i] = Math.min(LANES - 1, Math.floor(((west + ((i + 0.5) / w) * (east - west) + 180) / 360) * LANES));
  const STRIP = 256;
  for (let r0 = 0; r0 < h; r0 += STRIP) {
    const r1 = Math.min(h, r0 + STRIP);
    const [band] = await image.readRasters({ window: [0, r0, w, r1] });
    for (let r = r0; r < r1; r++) {
      const lat = north - ((r + 0.5) / h) * (north - south);
      if (Math.abs(lat) > 85.05) continue;
      const row = Math.min(LANES - 1, Math.floor(latToY(lat) * LANES)) * LANES;
      const o = (r - r0) * w;
      for (let i = 0; i < w; i++) {
        const v = band[o + i];
        if (v > 0 && v > peak[row + col[i]]) peak[row + col[i]] = v;
      }
    }
    if ((r0 / STRIP) % 20 === 0) console.log(`  rows ${r1} / ${h}`);
  }
  // By rank among the cells ships pass at all: 1 the quietest – 255 the busiest straits (the counts
  // span eight orders of magnitude, bunched at the top)
  const sorted = Float64Array.from(peak.filter((v) => v > 0)).sort();
  const grid = new Uint8Array(LANES * LANES);
  for (let k = 0; k < grid.length; k++) {
    const v = peak[k];
    if (!(v > 0)) continue;
    let lo = 0;
    let hi = sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid] <= v) lo = mid + 1;
      else hi = mid;
    }
    grid[k] = 1 + Math.floor((254 * lo) / sorted.length);
  }
  const packed = zlib.deflateSync(grid, { level: 9 });
  fs.writeFileSync(path.join(OUT, "lanes.bin"), packed);
  console.log(`lanes.bin: ${LANES}², ${(packed.length / 1024 / 1024).toFixed(1)} MB`);
}

async function plants() {
  const zip = await cached("gppd.zip");
  const name = "global_power_plant_database.csv";
  const file = path.join(CACHE, name);
  if (!fs.existsSync(file)) {
    // Windows' own tar (bsdtar) reads zip files; Git's GNU tar does not
    const tar = process.platform === "win32" ? path.join(process.env.SystemRoot, "System32", "tar.exe") : "tar";
    execFileSync(tar, ["-xf", zip, "-C", CACHE, name]);
  }
  const lines = fs.readFileSync(file, "utf8").split(/\r?\n/);
  const head = csv(lines[0]);
  const col = (k) => head.indexOf(k);
  const [iLat, iLon, iFuel, iMw] = ["latitude", "longitude", "primary_fuel", "capacity_mw"].map(col);
  const rows = [];
  for (const line of lines.slice(1)) {
    if (!line) continue;
    const r = csv(line);
    const lat = Number(r[iLat]);
    const lon = Number(r[iLon]);
    const mw = Number(r[iMw]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || !(mw > 0)) continue;
    const fuel = FUELS.indexOf(FUEL_OF[r[iFuel]] ?? r[iFuel]);
    rows.push([lon, lat, fuel < 0 ? FUELS.length - 1 : fuel, Math.min(65535, Math.max(1, Math.round(mw)))]);
  }
  rows.sort((a, b) => b[3] - a[3]);
  const n = rows.length;
  const buf = Buffer.alloc(4 + n * 8 + n + n * 2 + 1);
  buf.writeUInt32LE(n, 0);
  rows.forEach(([lon, lat, fuel, mw], k) => {
    buf.writeFloatLE(lon, 4 + k * 8);
    buf.writeFloatLE(lat, 8 + k * 8);
    buf.writeUInt8(fuel, 4 + n * 8 + k);
    // Two-byte values start on an even offset
    buf.writeUInt16LE(mw, 4 + n * 9 + ((4 + n * 9) & 1) + k * 2);
  });
  const packed = zlib.deflateSync(buf, { level: 9 });
  fs.writeFileSync(path.join(OUT, "plants.bin"), packed);
  const by = FUELS.map((f, i) => `${f} ${rows.filter((r) => r[2] === i).length}`).join(", ");
  console.log(`plants.bin: ${n} plants (${by}), ${(packed.length / 1024).toFixed(0)} KB`);
}

const only = process.argv[2];
if (!only || only === "flights") await flights();
if (!only || only === "volcanoes") await volcanoes();
if (!only || only === "lanes") await lanes();
if (!only || only === "plants") await plants();
