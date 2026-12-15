/**
 * Serves the offline copies in local-data/ (downloaded by scripts/local-data.mjs) to the map, from
 * the dev and preview servers, under /local-data/:
 *
 *   osm/tiles.json, osm/{z}/{x}/{y}.pbf  OpenStreetMap vector tiles from the planet MBTiles
 *   terrarium/{z}/{x}/{y}.png            Terrain Tiles (a flat sea-level tile where none was kept)
 *   wsf?BBOX=…&WIDTH=…&HEIGHT=…          the settlement footprint, drawn from the COG as the DLR map
 *                                        server would: each pixel's opacity is the share built over
 *   overture/{z}/{x}/{y}.mvt             Overture's buildings, from its PMTiles archive: the local
 *                                        copy once downloaded, read from Overture's own server until then
 *   heights/{z}/{x}/{y}.bin              GHSL's average building height over a tile, 32 × 32 bytes
 *                                        (metres, 0 where nothing is built), from the COG: the local
 *                                        copy once downloaded, read from the JRC's bucket until then
 *
 * The map is told at start-up which parts are complete (`__LOCAL_DATA__`, see src/map/local.ts) and
 * streams the rest from the internet as before. Restart the dev server once a download finishes.
 */
import { existsSync, readdirSync } from "node:fs";
import { open, readFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { crc32, deflateSync } from "node:zlib";
import { openPmtiles } from "./pmtiles.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const LOCAL = join(ROOT, "local-data");
const MBTILES = join(LOCAL, "osm", "planet.mbtiles");
const WSF = join(LOCAL, "wsf", "WSF2019_cog.tif");
const TERRARIUM = join(LOCAL, "terrarium");
const OVERTURE = join(LOCAL, "overture", "buildings.pmtiles");
const HEIGHTS = join(LOCAL, "ghsl", "building-height.tif");
const HEIGHTS_WEB =
  "https://jrc-ghsl.s3.amazonaws.com/ghs-built-h-anbh/r2023a/4326/3asec/2018/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_4326_3ss_V1_0.tif";
/** Cells across a heights tile. */
export const HEIGHTS_GRID = 32;
const OVERTURE_WEB =
  "https://overturemaps-extras-us-west-2.s3.us-west-2.amazonaws.com/tiles/2026-11-18.0/buildings.pmtiles";
const R = 20037508.342789244;

/** Which offline parts are complete: the planet, the footprint, and the deepest terrain zoom. */
export function localStatus() {
  let terrain = 0;
  if (existsSync(TERRARIUM))
    for (const f of readdirSync(TERRARIUM)) {
      const m = /^\.complete-(\d+)$/.exec(f);
      if (m) terrain = Math.max(terrain, Number(m[1]));
    }
  // Overture's buildings are always on offer: from the local copy, or read from the web until then
  // So are the building heights
  return { osm: existsSync(MBTILES), wsf: existsSync(WSF), terrain, overture: true, heights: true };
}

// ---------------------------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------------------------

function chunk(type, data) {
  const head = Buffer.alloc(8);
  head.writeUInt32BE(data.length, 0);
  head.write(type, 4, "ascii");
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), data])) >>> 0, 0);
  return Buffer.concat([head, data, crc]);
}

/** An RGBA (channels 4) or RGB (3) image as a PNG. */
export function encodePng(px, w, h, channels) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = channels === 4 ? 6 : 2;
  const stride = w * channels;
  const raw = Buffer.alloc((stride + 1) * h);
  for (let y = 0; y < h; y++) raw.set(px.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

/** Terrain Tiles encode metres as R·256 + G + B/256 − 32768: sea level is (128, 0, 0). */
let flatTile = null;
function seaLevelTile() {
  if (!flatTile) {
    const px = Buffer.alloc(256 * 256 * 3);
    for (let i = 0; i < px.length; i += 3) px[i] = 128;
    flatTile = encodePng(px, 256, 256, 3);
  }
  return flatTile;
}

// ---------------------------------------------------------------------------------------------
// OpenStreetMap
// ---------------------------------------------------------------------------------------------

let db = null;
let tileQuery = null;
async function osmTile(z, x, y) {
  if (!tileQuery) {
    const { DatabaseSync } = await import("node:sqlite");
    db = new DatabaseSync(MBTILES, { readOnly: true });
    tileQuery = db.prepare("SELECT tile_data FROM tiles WHERE zoom_level = ? AND tile_column = ? AND tile_row = ?");
  }
  // MBTiles count rows from the south
  const row = tileQuery.get(z, x, 2 ** z - 1 - y);
  return row ? Buffer.from(row.tile_data) : null;
}

// ---------------------------------------------------------------------------------------------
// World Settlement Footprint
// ---------------------------------------------------------------------------------------------

let levels = null;
/**
 * The COG's full-resolution image and its overviews, finest first, with their pixel size in degrees.
 * Listed once: the first requests arrive together and all wait for the same complete list.
 */
function wsfLevels() {
  levels ??= (async () => {
    const { fromFile } = await import("geotiff");
    const tiff = await fromFile(WSF);
    const n = await tiff.getImageCount();
    const first = await tiff.getImage(0);
    const [ox, oy] = first.getOrigin();
    const [rx, ry] = first.getResolution();
    const fw = first.getWidth();
    const fh = first.getHeight();
    const nodata = first.getGDALNoData();
    const out = [];
    for (let i = 0; i < n; i++) {
      const img = await tiff.getImage(i);
      const w = img.getWidth();
      const h = img.getHeight();
      out.push({ img, w, h, ox, oy, rx: (rx * fw) / w, ry: (ry * fh) / h, nodata });
    }
    return out;
  })();
  return levels;
}

const mercToLon = (mx) => (mx / R) * 180;
const mercToLat = (my) => (Math.atan(Math.sinh((my / R) * Math.PI)) * 180) / Math.PI;
const latToMerc = (lat) => (Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) * R;

/** The share of each pixel built over, for a Web Mercator box, as the opacity of a PNG. */
async function wsfTile(bbox, W, H) {
  const [mx0, my0, mx1, my1] = bbox;
  const lon0 = mercToLon(mx0);
  const lon1 = mercToLon(mx1);
  const lat0 = mercToLat(my0);
  const lat1 = mercToLat(my1);
  const L = await wsfLevels();
  // About four samples across each output pixel: the coarsest level that still has them
  const want = (lon1 - lon0) / (W * 4);
  let li = 0;
  L.forEach((l, i) => {
    if (l.rx <= want) li = i;
  });
  // Never more than about four million samples for one tile (a tile far north spans many rows)
  const samples = (l) => (((lon1 - lon0) / l.rx) * (lat1 - lat0)) / -l.ry;
  while (li < L.length - 1 && samples(L[li]) > 4e6) li++;
  const lv = L[li];
  const c0 = Math.max(0, Math.floor((lon0 - lv.ox) / lv.rx));
  const c1 = Math.min(lv.w, Math.ceil((lon1 - lv.ox) / lv.rx));
  // Rows run south from the origin (ry is negative)
  const r0 = Math.max(0, Math.floor((lat1 - lv.oy) / lv.ry));
  const r1 = Math.min(lv.h, Math.ceil((lat0 - lv.oy) / lv.ry));
  const sum = new Float64Array(W * H);
  const cnt = new Uint32Array(W * H);
  if (c1 > c0 && r1 > r0) {
    const data = await lv.img.readRasters({ window: [c0, r0, c1, r1], samples: [0], interleave: true });
    const ww = c1 - c0;
    const colTo = new Int32Array(ww);
    for (let c = 0; c < ww; c++) {
      const lon = lv.ox + (c0 + c + 0.5) * lv.rx;
      colTo[c] = Math.floor(((lon - lon0) / (lon1 - lon0)) * W);
    }
    for (let r = r0; r < r1; r++) {
      const lat = lv.oy + (r + 0.5) * lv.ry;
      const j = Math.floor(((my1 - latToMerc(lat)) / (my1 - my0)) * H);
      if (j < 0 || j >= H) continue;
      const base = (r - r0) * ww;
      for (let c = 0; c < ww; c++) {
        const i = colTo[c];
        if (i < 0 || i >= W) continue;
        const k = j * W + i;
        // 255 is built over, 0 is not; an overview holds the share in between (no data counts as none)
        const v = data[base + c];
        sum[k] += v === lv.nodata ? 0 : v;
        cnt[k]++;
      }
    }
    // Close up a tile pixel is smaller than the footprint's own 10 m: the ones no sample fell in
    // take the footprint pixel under their centre
    for (let j = 0; j < H; j++) {
      const lat = mercToLat(my1 - ((j + 0.5) / H) * (my1 - my0));
      const r = Math.floor((lat - lv.oy) / lv.ry) - r0;
      if (r < 0 || r >= r1 - r0) continue;
      for (let i = 0; i < W; i++) {
        const k = j * W + i;
        if (cnt[k]) continue;
        const c = Math.floor((lon0 + ((i + 0.5) / W) * (lon1 - lon0) - lv.ox) / lv.rx) - c0;
        if (c < 0 || c >= ww) continue;
        const v = data[r * ww + c];
        sum[k] = v === lv.nodata ? 0 : v;
        cnt[k] = 1;
      }
    }
  }
  const px = Buffer.alloc(W * H * 4);
  for (let k = 0; k < W * H; k++) {
    px[k * 4] = 255;
    px[k * 4 + 3] = cnt[k] ? Math.round(sum[k] / cnt[k]) : 0;
  }
  return encodePng(px, W, H, 4);
}

// ---------------------------------------------------------------------------------------------
// Overture buildings
// ---------------------------------------------------------------------------------------------

let overture = null;

/** The buildings archive: the downloaded copy, or the one the download is fetching (by ranges). */
function overtureArchive() {
  if (overture) return overture;
  if (existsSync(OVERTURE)) {
    overture = open(OVERTURE, "r").then((fd) =>
      openPmtiles(async (offset, length) => {
        const buf = Buffer.alloc(length);
        await fd.read(buf, 0, length, offset);
        return buf;
      })
    );
  } else {
    overture = (async () => {
      let url = OVERTURE_WEB;
      try {
        url = JSON.parse(await readFile(OVERTURE + ".part.json", "utf8")).url ?? url;
      } catch {
        // no download begun: the release this was written against
      }
      return openPmtiles(async (offset, length) => {
        const res = await fetch(url, { headers: { Range: `bytes=${offset}-${offset + length - 1}` } });
        if (res.status !== 206 && res.status !== 200) throw new Error(`Overture: HTTP ${res.status}`);
        return Buffer.from(await res.arrayBuffer());
      });
    })();
  }
  // Tried afresh next time if it failed (offline before the download is done)
  overture.catch(() => (overture = null));
  return overture;
}

let heightsImage = null;

/** The building-height COG's full-resolution image: the local copy, or the web one until then. */
function heightsCog() {
  heightsImage ??= (async () => {
    const { fromFile, fromUrl } = await import("geotiff");
    const tiff = existsSync(HEIGHTS) ? await fromFile(HEIGHTS) : await fromUrl(HEIGHTS_WEB);
    const img = await tiff.getImage(0);
    const [ox, oy] = img.getOrigin();
    const [rx, ry] = img.getResolution();
    return { img, ox, oy, rx, ry, w: img.getWidth(), h: img.getHeight() };
  })();
  heightsImage.catch(() => (heightsImage = null));
  return heightsImage;
}

/** The average building height (metres) at each cell of a 32 × 32 grid over a Web Mercator tile. */
async function heightsTile(z, x, y) {
  const n = 2 ** z;
  const N = HEIGHTS_GRID;
  const lon0 = (x / n) * 360 - 180;
  const lon1 = ((x + 1) / n) * 360 - 180;
  const latAt = (t) => (Math.atan(Math.sinh(Math.PI * (1 - (2 * t) / n))) * 180) / Math.PI;
  const lat0 = latAt(y + 1);
  const lat1 = latAt(y);
  const cog = await heightsCog();
  const c0 = Math.max(0, Math.floor((lon0 - cog.ox) / cog.rx));
  const c1 = Math.min(cog.w, Math.ceil((lon1 - cog.ox) / cog.rx));
  const r0 = Math.max(0, Math.floor((lat1 - cog.oy) / cog.ry));
  const r1 = Math.min(cog.h, Math.ceil((lat0 - cog.oy) / cog.ry));
  const out = new Uint8Array(N * N);
  if (c1 <= c0 || r1 <= r0) return out;
  const data = await cog.img.readRasters({ window: [c0, r0, c1, r1], samples: [0], interleave: true });
  const ww = c1 - c0;
  for (let j = 0; j < N; j++) {
    // Each cell's middle, in latitude through Mercator, then the COG cell under it
    const lat = latAt(y + (j + 0.5) / N);
    const r = Math.floor((lat - cog.oy) / cog.ry) - r0;
    if (r < 0 || r >= r1 - r0) continue;
    for (let i = 0; i < N; i++) {
      const lon = lon0 + ((i + 0.5) / N) * (lon1 - lon0);
      const c = Math.floor((lon - cog.ox) / cog.rx) - c0;
      if (c < 0 || c >= ww) continue;
      const v = data[r * ww + c];
      out[j * N + i] = Number.isFinite(v) && v > 0 ? Math.min(255, Math.round(v)) : 0;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Middleware
// ---------------------------------------------------------------------------------------------

function send(res, status, type, body, extra = {}) {
  res.writeHead(status, { "Content-Type": type, "Cache-Control": "public, max-age=86400", ...extra });
  res.end(body);
}

async function handle(req, res, next) {
  const url = new URL(req.url ?? "/", "http://localhost");
  const p = url.pathname;
  if (!p.startsWith("/local-data/")) return next();
  try {
    let m;
    if (p === "/local-data/osm/tiles.json") {
      return send(
        res,
        200,
        "application/json",
        JSON.stringify({ tilejson: "3.0.0", tiles: ["/local-data/osm/{z}/{x}/{y}.pbf"] })
      );
    }
    if ((m = /^\/local-data\/osm\/(\d+)\/(\d+)\/(\d+)\.pbf$/.exec(p))) {
      const tile = await osmTile(+m[1], +m[2], +m[3]);
      // No tile is open sea: the worker reads 204 as an empty tile
      if (!tile) return send(res, 204, "application/x-protobuf", "");
      const gz = tile[0] === 0x1f && tile[1] === 0x8b;
      return send(res, 200, "application/x-protobuf", tile, gz ? { "Content-Encoding": "gzip" } : {});
    }
    if ((m = /^\/local-data\/overture\/(\d+)\/(\d+)\/(\d+)\.mvt$/.exec(p))) {
      const archive = await overtureArchive();
      const tile = await archive.tile(+m[1], +m[2], +m[3]);
      if (!tile) return send(res, 204, "application/x-protobuf", "");
      const gz = tile[0] === 0x1f && tile[1] === 0x8b;
      return send(res, 200, "application/x-protobuf", tile, gz ? { "Content-Encoding": "gzip" } : {});
    }
    if ((m = /^\/local-data\/heights\/(\d+)\/(\d+)\/(\d+)\.bin$/.exec(p))) {
      const grid = await heightsTile(+m[1], +m[2], +m[3]);
      return send(res, 200, "application/octet-stream", Buffer.from(grid.buffer));
    }
    if ((m = /^\/local-data\/terrarium\/(\d+)\/(\d+)\/(\d+)\.png$/.exec(p))) {
      const file = join(TERRARIUM, m[1], m[2], `${m[3]}.png`);
      // Tiles away from land were not kept: they are sea level all over
      const body = existsSync(file) ? await readFile(file) : seaLevelTile();
      return send(res, 200, "image/png", body);
    }
    if (p === "/local-data/wsf") {
      const q = (k) => url.searchParams.get(k) ?? url.searchParams.get(k.toLowerCase());
      const bbox = (q("BBOX") ?? "").split(",").map(Number);
      const W = Math.min(1024, Number(q("WIDTH")) || 256);
      const H = Math.min(1024, Number(q("HEIGHT")) || 256);
      if (bbox.length !== 4 || bbox.some((v) => !Number.isFinite(v))) return send(res, 400, "text/plain", "bad BBOX");
      return send(res, 200, "image/png", await wsfTile(bbox, W, H));
    }
    return send(res, 404, "text/plain", "not found");
  } catch (err) {
    return send(res, 500, "text/plain", String(err));
  }
}

/** The Vite plugin: tells the map what is local and serves it. */
export function localData() {
  return {
    name: "local-data",
    config() {
      return {
        define: { __LOCAL_DATA__: JSON.stringify(localStatus()) },
        // Millions of files: watching them would hold the dev server up for minutes
        server: { watch: { ignored: ["**/local-data/**"] } },
      };
    },
    configureServer(server) {
      server.middlewares.use(handle);
    },
    configurePreviewServer(server) {
      server.middlewares.use(handle);
    },
  };
}
