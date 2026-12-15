/**
 * Download everything the map otherwise streams at run time into local-data/ (git-ignored), so
 * Site 3 runs with no internet at all. The dev and preview servers serve it from there
 * (scripts/local-data-server.mjs) once each part is complete; until then the map streams as usual.
 *
 *   node scripts/local-data.mjs              everything (about 300 GB; resumes where it stopped)
 *   node scripts/local-data.mjs osm          OpenStreetMap: OpenFreeMap's planet MBTiles (~97 GB)
 *   node scripts/local-data.mjs wsf          World Settlement Footprint 2019, one COG (~19 GB)
 *   node scripts/local-data.mjs overture     Overture's buildings (OSM, Microsoft, Google, Esri), PMTiles (~181 GB)
 *   node scripts/local-data.mjs heights      GHSL average building height 2018, 100 m, one COG (~6 GB)
 *   node scripts/local-data.mjs terrain [z]  Terrain Tiles over land, zoom 4 to z (default 11)
 *   node scripts/local-data.mjs count [z]    how many terrain tiles that would be
 *   node scripts/local-data.mjs progress     live progress bars for the downloads above
 */
import { closeSync, existsSync, ftruncateSync, mkdirSync, openSync, writeSync } from "node:fs";
import { readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { inflateSync } from "node:zlib";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
export const LOCAL = join(ROOT, "local-data");
const TERRARIUM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium";
const OFM = "https://btrfs.openfreemap.com";
const OVERTURE = "https://overturemaps-extras-us-west-2.s3.us-west-2.amazonaws.com";
const WSF_COG = "https://download.geoservice.dlr.de/WSF2019/files/WSF2019_cog.tif";
/** GHSL's average net building height (the built-up volume over the built-up area), 3″ (~100 m). */
export const HEIGHTS_COG =
  "https://jrc-ghsl.s3.amazonaws.com/ghs-built-h-anbh/r2023a/4326/3asec/2018/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_4326_3ss_V1_0.tif";
const TERRAIN_FROM = 4;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const gb = (b) => (b / 1e9).toFixed(1) + " GB";

/** Fetch with a few retries (servers drop the odd connection over hours of downloading). */
async function fetchRetry(url, init = {}, tries = 6) {
  for (let i = 0; ; i++) {
    try {
      const res = await fetch(url, init);
      if (res.ok || res.status === 404 || res.status === 206) return res;
      throw new Error(`HTTP ${res.status}`);
    } catch (err) {
      if (i + 1 >= tries) throw err;
      await sleep(1000 * 2 ** i);
    }
  }
}

/**
 * A big file in 64 MB ranges over several connections, written in place into `<dest>.part`; the
 * ranges done are kept in `<dest>.part.json`, so a stopped download carries on. Renamed to `dest`
 * when complete.
 */
async function bigFile(url, dest, conns = 8) {
  if (existsSync(dest)) return console.log(`${dest}: already complete`);
  mkdirSync(dirname(dest), { recursive: true });
  const head = await fetchRetry(url, { method: "HEAD" });
  const size = Number(head.headers.get("content-length"));
  if (!size) throw new Error(`${url}: no size`);
  const CHUNK = 64 * 1024 * 1024;
  const chunks = Math.ceil(size / CHUNK);
  const part = dest + ".part";
  const statePath = part + ".json";
  let done = new Set();
  if (existsSync(statePath) && existsSync(part)) {
    // A state file cut short (stopped mid-write by an older version) only costs its ranges again
    try {
      const s = JSON.parse(await readFile(statePath, "utf8"));
      if (s.size === size && s.url === url) done = new Set(s.done);
    } catch {
      console.log(`${statePath}: unreadable, its ranges are fetched again`);
    }
  }
  // Never truncated once begun: ranges not marked done are simply written over
  const fd = openSync(part, existsSync(part) ? "r+" : "w");
  ftruncateSync(fd, size);
  // One save at a time, each written whole and then renamed over the last: a Ctrl+C can't leave half a file
  let saving = Promise.resolve();
  const save = () =>
    (saving = saving.then(async () => {
      await writeFile(statePath + ".tmp", JSON.stringify({ url, size, done: [...done] }));
      await rename(statePath + ".tmp", statePath);
    }));
  const todo = [];
  for (let i = 0; i < chunks; i++) if (!done.has(i)) todo.push(i);
  let bytes = done.size * CHUNK;
  const t0 = Date.now();
  const base = bytes;
  const report = setInterval(() => {
    const rate = (bytes - base) / ((Date.now() - t0) / 1000);
    const left = rate > 0 ? (size - bytes) / rate / 60 : Infinity;
    console.log(`${dest}: ${gb(bytes)} / ${gb(size)}, ${(rate / 1e6).toFixed(1)} MB/s, ~${Math.round(left)} min left`);
  }, 30000);
  const worker = async () => {
    while (todo.length) {
      const i = todo.shift();
      const from = i * CHUNK;
      const to = Math.min(size, from + CHUNK) - 1;
      for (let attempt = 0; ; attempt++) {
        try {
          const res = await fetchRetry(url, { headers: { Range: `bytes=${from}-${to}` } });
          if (res.status !== 206) throw new Error(`HTTP ${res.status} for a range`);
          let at = from;
          try {
            for await (const piece of res.body) {
              writeSync(fd, piece, 0, piece.length, at);
              at += piece.length;
              bytes += piece.length;
            }
            if (at !== to + 1) throw new Error("short range");
          } catch (err) {
            // The range starts again: take back what it had counted
            bytes -= at - from;
            throw err;
          }
          break;
        } catch (err) {
          if (attempt >= 8) throw err;
          await sleep(2000 * (attempt + 1));
        }
      }
      done.add(i);
      await save();
    }
  };
  try {
    await Promise.all(Array.from({ length: conns }, worker));
  } finally {
    clearInterval(report);
    closeSync(fd);
  }
  if (done.size !== chunks) throw new Error(`${dest}: incomplete`);
  await saving;
  await rename(part, dest);
  await rm(statePath, { force: true });
  await rm(statePath + ".tmp", { force: true });
  console.log(`${dest}: complete (${gb(size)})`);
}

/** The newest OpenFreeMap planet build that has its MBTiles up. */
async function latestPlanet() {
  const files = await (await fetchRetry(`${OFM}/files.txt`)).text();
  const runs = files
    .split("\n")
    .filter((l) => /^areas\/planet\/[^/]+\/tiles\.mbtiles$/.test(l.trim()))
    .map((l) => l.trim())
    .sort();
  if (!runs.length) throw new Error("no planet MBTiles listed");
  return `${OFM}/${runs[runs.length - 1]}`;
}

/** Land mask from the bundled elevation grid (4096 × 4096 cells over the Mercator square). */
async function landGrid() {
  const info = JSON.parse(await readFile(join(ROOT, "public/data/elevation.json"), "utf8"));
  const bytes = inflateSync(await readFile(join(ROOT, "public/data/elevation.bin")));
  const packed = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
  const { w, h } = info;
  const land = new Uint8Array(w * h);
  for (let r = 0; r < h; r++) {
    let v = 0;
    for (let c = 0; c < w; c++) {
      v += packed[r * w + c];
      if (v > 0) land[r * w + c] = 1;
    }
  }
  return { w, h, land };
}

/** Every terrain tile from zoom 4 to maxZ with land in it (or within a cell of it). */
async function landTiles(maxZ) {
  const { w, h, land } = await landGrid();
  // Summed-area table: is there any land in a block of cells?
  const sat = new Uint32Array((w + 1) * (h + 1));
  for (let r = 0; r < h; r++)
    for (let c = 0; c < w; c++)
      sat[(r + 1) * (w + 1) + c + 1] =
        land[r * w + c] + sat[r * (w + 1) + c + 1] + sat[(r + 1) * (w + 1) + c] - sat[r * (w + 1) + c];
  const any = (c0, r0, c1, r1) => {
    c0 = Math.max(0, c0);
    r0 = Math.max(0, r0);
    c1 = Math.min(w, c1);
    r1 = Math.min(h, r1);
    return sat[r1 * (w + 1) + c1] - sat[r0 * (w + 1) + c1] - sat[r1 * (w + 1) + c0] + sat[r0 * (w + 1) + c0] > 0;
  };
  const tiles = [];
  for (let z = TERRAIN_FROM; z <= maxZ; z++) {
    const n = 2 ** z;
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const c0 = Math.floor((x / n) * w) - 1;
        const c1 = Math.ceil(((x + 1) / n) * w) + 1;
        const r0 = Math.floor((y / n) * h) - 1;
        const r1 = Math.ceil(((y + 1) / n) * h) + 1;
        if (any(c0, r0, c1, r1)) tiles.push([z, x, y]);
      }
  }
  return tiles;
}

async function terrain(maxZ) {
  const dir = join(LOCAL, "terrarium");
  const marker = join(dir, `.complete-${maxZ}`);
  if (existsSync(marker)) return console.log(`terrain to zoom ${maxZ}: already complete`);
  const tiles = await landTiles(maxZ);
  console.log(`terrain: ${tiles.length} land tiles, zoom ${TERRAIN_FROM} – ${maxZ}`);
  let next = 0;
  let got = 0;
  let skipped = 0;
  let bytes = 0;
  const t0 = Date.now();
  const report = setInterval(() => {
    const doneN = got + skipped;
    const rate = got / ((Date.now() - t0) / 1000);
    const left = rate > 0 ? (tiles.length - doneN) / rate / 60 : Infinity;
    console.log(
      `terrain: ${doneN} / ${tiles.length} (${gb(bytes)} new), ${rate.toFixed(0)} tiles/s, ~${Math.round(left)} min left`
    );
  }, 30000);
  const made = new Set();
  const worker = async () => {
    while (next < tiles.length) {
      const [z, x, y] = tiles[next++];
      const file = join(dir, String(z), String(x), `${y}.png`);
      if (existsSync(file)) {
        skipped++;
        continue;
      }
      const res = await fetchRetry(`${TERRARIUM}/${z}/${x}/${y}.png`);
      if (res.status === 404) {
        skipped++;
        continue;
      }
      const buf = Buffer.from(await res.arrayBuffer());
      const folder = dirname(file);
      if (!made.has(folder)) {
        mkdirSync(folder, { recursive: true });
        made.add(folder);
      }
      // Written under another name first, so a stopped run never leaves half a tile
      await writeFile(file + ".tmp", buf);
      await rename(file + ".tmp", file);
      got++;
      bytes += buf.length;
    }
  };
  try {
    await Promise.all(Array.from({ length: 48 }, worker));
  } finally {
    clearInterval(report);
  }
  await writeFile(marker, new Date().toISOString());
  console.log(`terrain to zoom ${maxZ}: complete (${got} downloaded, ${skipped} already there)`);
}

async function osm() {
  const url = await latestPlanet();
  console.log(`osm: ${url}`);
  await bigFile(url, join(LOCAL, "osm", "planet.mbtiles"));
}

async function wsf() {
  await bigFile(WSF_COG, join(LOCAL, "wsf", "WSF2019_cog.tif"));
}

async function heights() {
  await bigFile(HEIGHTS_COG, join(LOCAL, "ghsl", "building-height.tif"));
}

/** The newest release of Overture's map tiles (a folder such as tiles/2026-11-18.0/). */
async function latestOverture() {
  const xml = await (await fetchRetry(`${OVERTURE}/?list-type=2&prefix=tiles/&delimiter=/`)).text();
  const runs = [...xml.matchAll(/<Prefix>tiles\/(\d{4}-\d\d-\d\d\.\d+)\/<\/Prefix>/g)].map((m) => m[1]).sort();
  if (!runs.length) throw new Error("no Overture releases listed");
  return `${OVERTURE}/tiles/${runs[runs.length - 1]}/buildings.pmtiles`;
}

async function overture() {
  const dest = join(LOCAL, "overture", "buildings.pmtiles");
  // A half-done download keeps to its release (the state file knows its size)
  const url = existsSync(dest + ".part.json")
    ? (JSON.parse(await readFile(dest + ".part.json", "utf8")).url ?? (await latestOverture()))
    : await latestOverture();
  console.log(`overture: ${url}`);
  await bigFile(url, dest);
}

/**
 * Live progress bars for the downloads, redrawn every two seconds (Ctrl+C to stop). The big files
 * are read from their `.part.json` state, the terrain from the last line of `terrain.log`.
 */
async function progress() {
  const CHUNK = 64 * 1024 * 1024;
  const history = new Map();
  /** Rate over the last minute, from the samples this view has taken. */
  const rate = (key, value) => {
    const now = Date.now();
    const h = history.get(key) ?? [];
    h.push([now, value]);
    while (h.length > 2 && now - h[0][0] > 60000) h.shift();
    history.set(key, h);
    const [t0, v0] = h[0];
    return now - t0 > 3000 ? ((value - v0) / (now - t0)) * 1000 : 0;
  };
  const bigState = async (dest) => {
    if (existsSync(dest)) return { done: 1, have: 1, total: 1, finished: true };
    try {
      const s = JSON.parse(await readFile(dest + ".part.json", "utf8"));
      const have = Math.min(s.size, s.done.length * CHUNK);
      return { done: have / s.size, have, total: s.size };
    } catch {
      return null;
    }
  };
  const terrainState = async () => {
    const dir = join(LOCAL, "terrarium");
    if (existsSync(join(dir, ".complete-11"))) return { done: 1, finished: true };
    try {
      const lines = (await readFile(join(LOCAL, "terrain.log"), "utf8")).trim().split("\n");
      for (let i = lines.length - 1; i >= 0; i--) {
        const m = /terrain: (\d+) \/ (\d+).*?(\d+) tiles\/s/.exec(lines[i]);
        if (m) return { done: +m[1] / +m[2], have: +m[1], total: +m[2], rate: +m[3] };
      }
    } catch {
      // not started yet
    }
    return null;
  };
  const bar = (f, width = 32) => {
    const full = Math.round(f * width);
    return "█".repeat(full) + "░".repeat(width - full);
  };
  const clock = (s) =>
    Number.isFinite(s) && s > 0
      ? new Date(Date.now() + s * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
      : "--:--";
  const span = (s) => {
    if (!Number.isFinite(s) || s <= 0) return "working it out";
    const m = Math.round(s / 60);
    return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`;
  };
  for (;;) {
    const rows = [
      ["OpenStreetMap planet", await bigState(join(LOCAL, "osm", "planet.mbtiles")), "bytes"],
      ["Settlement footprint", await bigState(join(LOCAL, "wsf", "WSF2019_cog.tif")), "bytes"],
      ["Overture buildings", await bigState(join(LOCAL, "overture", "buildings.pmtiles")), "bytes"],
      ["Building heights", await bigState(join(LOCAL, "ghsl", "building-height.tif")), "bytes"],
      ["Elevation (land, z4-11)", await terrainState(), "tiles"],
    ];
    const out = ["\x1b[2J\x1b[H  Site 3 offline data\n"];
    let last = 0;
    for (const [name, st, unit] of rows) {
      if (!st) {
        out.push(`  ${name.padEnd(24)} not started`);
        continue;
      }
      const pct = (st.done * 100).toFixed(1).padStart(5);
      if (st.finished) {
        out.push(`  ${name.padEnd(24)} ${bar(1)} 100.0%  done`);
        continue;
      }
      const r = st.rate ?? rate(name, st.have);
      const left = r > 0 ? (st.total - st.have) / r : Infinity;
      last = Math.max(last, left);
      const amount =
        unit === "bytes"
          ? `${gb(st.have)} / ${gb(st.total)}, ${(r / 1e6).toFixed(1)} MB/s`
          : `${st.have.toLocaleString()} / ${st.total.toLocaleString()} tiles, ${r.toFixed(0)}/s`;
      out.push(`  ${name.padEnd(24)} ${bar(st.done)} ${pct}%  ${amount}, ${span(left)} left (${clock(left)})`);
    }
    const allDone = rows.every(([, st]) => st?.finished);
    out.push("");
    out.push(allDone ? "  All done: restart npm run dev to use them." : `  All done around ${clock(last)}`);
    out.push("  (updates every 2 s; the elevation count moves every 30 s; Ctrl+C closes this view)");
    process.stdout.write(out.join("\n") + "\n");
    if (allDone) return;
    await sleep(2000);
  }
}

const [cmd = "all", arg] = process.argv.slice(2);
const maxZ = Number(arg ?? 11);
if (cmd === "progress") await progress();
else if (cmd === "count") {
  const t = await landTiles(maxZ);
  const per = {};
  for (const [z] of t) per[z] = (per[z] ?? 0) + 1;
  console.log(per, "total", t.length, `~${gb(t.length * 110e3)} at ~110 kB a tile`);
} else if (cmd === "osm") await osm();
else if (cmd === "wsf") await wsf();
else if (cmd === "overture") await overture();
else if (cmd === "heights") await heights();
else if (cmd === "terrain") await terrain(maxZ);
else if (cmd === "all") {
  // The three sources are different servers, so they download side by side
  await Promise.all([osm(), wsf(), terrain(11), overture(), heights()]);
} else {
  console.error(`unknown command ${cmd}`);
  process.exit(1);
}
