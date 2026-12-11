/**
 * Builds the 8K true-colour land raster the Terrain style paints with, from NASA's Blue Marble
 * Next Generation (public domain, 500 m), served as Web Mercator tiles by NASA GIBS.
 *
 * The zoom-8 tiles over the map's data box are mosaicked, then scaled to 8192 pixels across
 * (about 1 km a pixel at 50°N) and cut into chunks the browser loads as you zoom in. A 1024-pixel
 * overview stands in for the whole continent and while chunks load.
 *
 * Output, in public/data/colour/:
 *   colour.json        { x0, y0, x1, y1, w, h, chunk, cols, rows, overview: [w, h] } in Mercator units
 *   overview.webp      the whole box at 1024 px across
 *   <col>-<row>.webp   8192-px raster in chunk × chunk tiles
 *
 * Downloads are cached in .cache/bmng (git-ignored). Run with `npm run build:colour`.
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

const Z = 8;
const WIDTH = 8192;
const CHUNK = 1024;
const OVERVIEW = 1024;

const meta = JSON.parse(fs.readFileSync(path.join(ROOT, "public", "data", "meta.json"), "utf8"));
const t = meta.terrain;
const lonToX = (lon) => (lon + 180) / 360;
const latToY = (lat) => (1 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) / 2;
const n = 2 ** Z;
const tx0 = Math.floor(lonToX(t.west) * n);
const tx1 = Math.floor(lonToX(t.west + t.w / t.res) * n);
const ty0 = Math.floor(latToY(t.north) * n);
const ty1 = Math.floor(latToY(t.north - t.h / t.res) * n);
const box = { x0: tx0 / n, x1: (tx1 + 1) / n, y0: ty0 / n, y1: (ty1 + 1) / n };
const mw = (tx1 - tx0 + 1) * 256;
const mh = (ty1 - ty0 + 1) * 256;

fs.mkdirSync(CACHE, { recursive: true });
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
      if (attempt >= 4) throw new Error(`${URL(Z, x, y)}: ${e.message}`);
      await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
    }
  }
}

const jobs = [];
for (let y = ty0; y <= ty1; y++) for (let x = tx0; x <= tx1; x++) jobs.push([x, y]);
console.log(`blue marble z${Z}: ${jobs.length} tiles, mosaic ${mw}x${mh}`);
let done = 0;
for (let i = 0; i < jobs.length; i += 16) {
  await Promise.all(jobs.slice(i, i + 16).map(([x, y]) => download(x, y)));
  done = Math.min(jobs.length, i + 16);
  if (done % 400 < 16) console.log(`  ${done}/${jobs.length}`);
}

// Mosaic one row of tiles at a time, scaled straight down into the 8K raster
const h = Math.round((WIDTH * mh) / mw);
const rows = [];
for (let y = ty0; y <= ty1; y++) {
  const strip = Buffer.alloc(mw * 256 * 3);
  for (let x = tx0; x <= tx1; x++) {
    const { data } = await sharp(path.join(CACHE, `${Z}-${x}-${y}.jpg`))
      .removeAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });
    const ox = (x - tx0) * 256;
    for (let j = 0; j < 256; j++) data.copy(strip, (j * mw + ox) * 3, j * 256 * 3, (j + 1) * 256 * 3);
  }
  rows.push(strip);
}
const full = Buffer.concat(rows);
rows.length = 0;
const raster = await sharp(full, { raw: { width: mw, height: mh, channels: 3 }, limitInputPixels: false })
  .resize(WIDTH, h, { kernel: "lanczos3" })
  .raw()
  .toBuffer();

const cols = Math.ceil(WIDTH / CHUNK);
const rowsN = Math.ceil(h / CHUNK);
let bytes = 0;
for (let cy = 0; cy < rowsN; cy++)
  for (let cx = 0; cx < cols; cx++) {
    const w = Math.min(CHUNK, WIDTH - cx * CHUNK);
    const ch = Math.min(CHUNK, h - cy * CHUNK);
    const file = path.join(OUT, `${cx}-${cy}.webp`);
    await sharp(raster, { raw: { width: WIDTH, height: h, channels: 3 }, limitInputPixels: false })
      .extract({ left: cx * CHUNK, top: cy * CHUNK, width: w, height: ch })
      .webp({ quality: 88, effort: 5 })
      .toFile(file);
    bytes += fs.statSync(file).size;
  }
const oh = Math.round((OVERVIEW * h) / WIDTH);
await sharp(raster, { raw: { width: WIDTH, height: h, channels: 3 }, limitInputPixels: false })
  .resize(OVERVIEW, oh, { kernel: "lanczos3" })
  .webp({ quality: 90 })
  .toFile(path.join(OUT, "overview.webp"));
bytes += fs.statSync(path.join(OUT, "overview.webp")).size;
fs.writeFileSync(
  path.join(OUT, "colour.json"),
  JSON.stringify({ ...box, w: WIDTH, h, chunk: CHUNK, cols, rows: rowsN, overview: [OVERVIEW, oh] })
);
console.log("colour    ", `${WIDTH}x${h}`, `${cols}x${rowsN} chunks`, (bytes / 1048576).toFixed(1) + " MB");
