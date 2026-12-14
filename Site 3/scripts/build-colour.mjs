/**
 * Builds the true-colour land raster the Terrain style paints with, from NASA's Blue Marble Next
 * Generation (public domain, 500 m), served as Web Mercator tiles by NASA GIBS.
 *
 * The whole world at the tiles' own zoom 7: 32 768 pixels across (about 1.2 km a pixel at the
 * equator, 800 m at 50°N), cut into 1024-pixel chunks the browser loads as you zoom in. Only
 * chunks with land in them are fetched and written (the land mask from build-data); the open
 * ocean needs no colour. A 4096-pixel overview stands in for the whole world and while chunks load.
 *
 * Output, in public/data/colour/:
 *   colour.json        { x0, y0, x1, y1, w, h, chunk, cols, rows, overview: [w, h], have: [index…] }
 *   overview.webp      the whole world at 4096 px across
 *   <col>-<row>.webp   the full raster in chunk × chunk tiles (land chunks only)
 *
 * Downloads are cached in .cache/bmng (git-ignored). Run `npm run build:data` first (it writes the
 * land mask), then `npm run build:colour`.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

sharp.cache(false);

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CACHE = path.join(ROOT, ".cache", "bmng");
const OUT = path.join(ROOT, "public", "data", "colour");
const URL = (z, x, y) =>
  `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_NextGeneration/default/GoogleMapsCompatible_Level8/${z}/${y}/${x}.jpeg`;

const Z = 7;
const N = 2 ** Z;
const CHUNK = 1024;
/** Source tiles per chunk edge. */
const PER = CHUNK / 256;
const WIDTH = N * 256;
const OVERVIEW = 4096;
const OV_CHUNK = (OVERVIEW / WIDTH) * CHUNK;
/** Open ocean in the overview (the map never shows it). */
const OCEAN = { r: 10, g: 22, b: 52 };

// Land mask from build-data: 1 where a country lies, on a lon/lat grid
const mi = JSON.parse(fs.readFileSync(path.join(ROOT, ".cache", "landmask.json"), "utf8"));
const mask = fs.readFileSync(path.join(ROOT, ".cache", "landmask.bin"));
const yToLat = (y) => (Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180) / Math.PI;
/** Whether any land lies in a Mercator box (with a margin of a few mask cells). */
function landIn(x0, y0, x1, y1) {
  const c0 = Math.max(0, Math.floor((x0 * 360 - 180 - mi.west) * mi.res) - 3);
  const c1 = Math.min(mi.w - 1, Math.ceil((x1 * 360 - 180 - mi.west) * mi.res) + 3);
  const r0 = Math.max(0, Math.floor((mi.north - yToLat(y0)) * mi.res) - 3);
  const r1 = Math.min(mi.h - 1, Math.ceil((mi.north - yToLat(y1)) * mi.res) + 3);
  for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) if (mask[r * mi.w + c]) return true;
  return false;
}

fs.mkdirSync(CACHE, { recursive: true });
fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(OUT, { recursive: true });

async function download(x, y) {
  const file = path.join(CACHE, `${Z}-${x}-${y}.jpg`);
  if (fs.existsSync(file) && fs.statSync(file).size > 0) return file;
  for (let attempt = 0; ; attempt++) {
    try {
      const res = await fetch(URL(Z, x, y));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      fs.writeFileSync(file, Buffer.from(await res.arrayBuffer()));
      return file;
    } catch (e) {
      if (attempt >= 5) throw new Error(`${URL(Z, x, y)}: ${e.message}`);
      await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)));
    }
  }
}

const cols = N / PER;
const rows = N / PER;
const land = [];
for (let cy = 0; cy < rows; cy++)
  for (let cx = 0; cx < cols; cx++)
    if (landIn(cx / cols, cy / rows, (cx + 1) / cols, (cy + 1) / rows)) land.push([cx, cy]);
const jobs = [];
for (const [cx, cy] of land)
  for (let j = 0; j < PER; j++)
    for (let i = 0; i < PER; i++) {
      const x = cx * PER + i;
      const y = cy * PER + j;
      if (landIn(x / N, y / N, (x + 1) / N, (y + 1) / N)) jobs.push([x, y]);
    }
console.log(`blue marble z${Z}: ${land.length} of ${cols * rows} chunks have land, ${jobs.length} tiles`);
const wanted = new Set(jobs.map(([x, y]) => `${x}-${y}`));
for (let i = 0; i < jobs.length; i += 16) {
  await Promise.all(jobs.slice(i, i + 16).map(([x, y]) => download(x, y)));
  if ((i / 16) % 50 === 0) console.log(`  ${Math.min(jobs.length, i + 16)}/${jobs.length}`);
}

// Each chunk: its 4 × 4 tiles at their own size (tiles without land are ocean-filled)
const ovParts = [];
let bytes = 0;
for (const [cx, cy] of land) {
  const parts = [];
  for (let j = 0; j < PER; j++)
    for (let i = 0; i < PER; i++) {
      const x = cx * PER + i;
      const y = cy * PER + j;
      if (wanted.has(`${x}-${y}`))
        parts.push({ input: path.join(CACHE, `${Z}-${x}-${y}.jpg`), left: i * 256, top: j * 256 });
    }
  const img = await sharp({ create: { width: CHUNK, height: CHUNK, channels: 3, background: OCEAN } })
    .composite(parts)
    .removeAlpha()
    .raw()
    .toBuffer();
  const file = path.join(OUT, `${cx}-${cy}.webp`);
  await sharp(img, { raw: { width: CHUNK, height: CHUNK, channels: 3 } })
    .webp({ quality: 86, effort: 5 })
    .toFile(file);
  bytes += fs.statSync(file).size;
  const small = await sharp(img, { raw: { width: CHUNK, height: CHUNK, channels: 3 } })
    .resize(OV_CHUNK, OV_CHUNK, { kernel: "lanczos3" })
    .png()
    .toBuffer();
  ovParts.push({ input: small, left: cx * OV_CHUNK, top: cy * OV_CHUNK });
}
await sharp({ create: { width: OVERVIEW, height: OVERVIEW, channels: 3, background: OCEAN } })
  .composite(ovParts)
  .webp({ quality: 86, effort: 5 })
  .toFile(path.join(OUT, "overview.webp"));
bytes += fs.statSync(path.join(OUT, "overview.webp")).size;
const have = land.map(([cx, cy]) => cy * cols + cx);
fs.writeFileSync(
  path.join(OUT, "colour.json"),
  JSON.stringify({
    x0: 0,
    y0: 0,
    x1: 1,
    y1: 1,
    w: WIDTH,
    h: WIDTH,
    chunk: CHUNK,
    cols,
    rows,
    overview: [OVERVIEW, OVERVIEW],
    have,
  })
);
console.log("colour    ", `${WIDTH}x${WIDTH}`, `${land.length} chunks`, (bytes / 1048576).toFixed(1) + " MB");
