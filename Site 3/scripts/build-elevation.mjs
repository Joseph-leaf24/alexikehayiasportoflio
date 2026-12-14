/**
 * Builds the elevation grid the 3D view stands on, from the open Terrain Tiles on AWS
 * (Mapzen "terrarium" PNGs: SRTM, GMTED2010, ETOPO1 and EU-DEM, among others).
 *
 * The tiles are Web Mercator XYZ, the same tiling as the map, so the grid is simply a mosaic of
 * zoom-5 tiles over the whole world, averaged down to GRID columns (about 10 km a cell at the
 * equator: from zoom 4 the map streams the fine tiles itself). Heights are whole metres; the sea is stored as 0 (the 3D view keeps it flat).
 *
 * Output, in public/data/:
 *   elevation.json   { x0, y0, x1, y1, w, h } — the grid's box in Mercator units and its size
 *   elevation.bin    zlib-packed Int16 rows, each value stored as the difference from the one
 *                    to its left (smooth relief packs far better that way)
 *
 * Downloads are cached in .cache/terrarium (git-ignored). Run with `npm run build:elevation`.
 * Deeper zooms stream the same tiles straight from AWS in the browser (src/map3d/dem.ts).
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CACHE = path.join(ROOT, ".cache", "terrarium");
const OUT = path.join(ROOT, "public", "data");
const URL = (z, x, y) => `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${z}/${x}/${y}.png`;

/** Source zoom: 256 px per tile, about 5 km per pixel at the equator. */
const Z = 5;
/** Grid columns written (rows follow the box's aspect). */
const GRID = 4096;
/** Margin around the map's bounds, in Mercator units, so the edge of the view is shaded too. */
const MARGIN = 0.01;

const meta = JSON.parse(fs.readFileSync(path.join(OUT, "meta.json"), "utf8"));
const b = meta.bounds;
const box = { x0: b.x0 - MARGIN, y0: b.y0 - MARGIN, x1: b.x1 + MARGIN, y1: b.y1 + MARGIN };
const n = 2 ** Z;
const tx0 = Math.max(0, Math.floor(box.x0 * n));
const tx1 = Math.min(n - 1, Math.floor(box.x1 * n));
const ty0 = Math.max(0, Math.floor(box.y0 * n));
const ty1 = Math.min(n - 1, Math.floor(box.y1 * n));
// Snap the box to whole tiles so source pixels map cleanly
box.x0 = tx0 / n;
box.x1 = (tx1 + 1) / n;
box.y0 = ty0 / n;
box.y1 = (ty1 + 1) / n;
const mw = (tx1 - tx0 + 1) * 256;
const mh = (ty1 - ty0 + 1) * 256;
const mosaic = new Float32Array(mw * mh);

fs.mkdirSync(CACHE, { recursive: true });

async function tile(x, y) {
  const file = path.join(CACHE, `${Z}-${x}-${y}.png`);
  if (!fs.existsSync(file)) {
    for (let attempt = 0; ; attempt++) {
      try {
        const res = await fetch(URL(Z, x, y));
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        fs.writeFileSync(file, Buffer.from(await res.arrayBuffer()));
        break;
      } catch (e) {
        if (attempt >= 3) throw new Error(`${URL(Z, x, y)}: ${e.message}`);
        await new Promise((r) => setTimeout(r, 500 * (attempt + 1)));
      }
    }
  }
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  if (info.width !== 256 || info.height !== 256) throw new Error(`${file}: unexpected size`);
  const ox = (x - tx0) * 256;
  const oy = (y - ty0) * 256;
  for (let j = 0; j < 256; j++)
    for (let i = 0; i < 256; i++) {
      const s = (j * 256 + i) * 3;
      mosaic[(oy + j) * mw + ox + i] = data[s] * 256 + data[s + 1] + data[s + 2] / 256 - 32768;
    }
}

const jobs = [];
for (let y = ty0; y <= ty1; y++) for (let x = tx0; x <= tx1; x++) jobs.push([x, y]);
console.log(`terrarium  z${Z}: ${jobs.length} tiles`);
// A few downloads at a time
for (let i = 0; i < jobs.length; i += 8) await Promise.all(jobs.slice(i, i + 8).map(([x, y]) => tile(x, y)));

// Box-filter the mosaic down to the grid
const w = GRID;
const h = Math.round((GRID * mh) / mw);
const grid = new Int16Array(w * h);
const fx = mw / w;
const fy = mh / h;
for (let r = 0; r < h; r++)
  for (let c = 0; c < w; c++) {
    const sx0 = Math.floor(c * fx);
    const sx1 = Math.max(sx0 + 1, Math.floor((c + 1) * fx));
    const sy0 = Math.floor(r * fy);
    const sy1 = Math.max(sy0 + 1, Math.floor((r + 1) * fy));
    let sum = 0;
    let cnt = 0;
    for (let y = sy0; y < sy1; y++)
      for (let x = sx0; x < sx1; x++) {
        sum += mosaic[y * mw + x];
        cnt++;
      }
    grid[r * w + c] = Math.max(0, Math.min(32767, Math.round(sum / cnt)));
  }

// Row-wise deltas, then deflate
const packed = new Int16Array(w * h);
for (let r = 0; r < h; r++) {
  let prev = 0;
  for (let c = 0; c < w; c++) {
    const v = grid[r * w + c];
    packed[r * w + c] = v - prev;
    prev = v;
  }
}
fs.writeFileSync(
  path.join(OUT, "elevation.bin"),
  zlib.deflateSync(Buffer.from(packed.buffer, packed.byteOffset, packed.byteLength), { level: 9 })
);
fs.writeFileSync(path.join(OUT, "elevation.json"), JSON.stringify({ ...box, w, h }));
let max = 0;
for (const v of grid) max = Math.max(max, v);
console.log(
  "elevation ",
  `${w}x${h}`,
  `max ${max} m`,
  (fs.statSync(path.join(OUT, "elevation.bin")).size / 1024).toFixed(0) + "k"
);
