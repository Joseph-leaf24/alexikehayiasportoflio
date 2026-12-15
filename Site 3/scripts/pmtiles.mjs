/**
 * A small reader for PMTiles v3 archives (one file of map tiles, https://github.com/protomaps/PMTiles):
 * the header, the directories (cached) and the tiles. It reads through `read(offset, length)`, so the
 * same code serves a local file or ranges of a file on the web.
 */
import { gunzipSync } from "node:zlib";

/** The tile id of (z, x, y): the tiles of the zooms above, then the Hilbert curve's index. */
export function tileId(z, x, y) {
  let acc = 0;
  for (let t = 0; t < z; t++) acc += 4 ** t;
  const n = 2 ** z;
  let d = 0;
  let xx = x;
  let yy = y;
  for (let s = n / 2; s >= 1; s /= 2) {
    const rx = (xx & s) > 0 ? 1 : 0;
    const ry = (yy & s) > 0 ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) {
        xx = s - 1 - xx;
        yy = s - 1 - yy;
      }
      [xx, yy] = [yy, xx];
    }
  }
  return acc + d;
}

/** Varints past 2^32 (offsets into a 180 GB file): added up, not shifted. */
function varints(buf) {
  let pos = 0;
  return () => {
    let v = 0;
    let mul = 1;
    for (;;) {
      const b = buf[pos++];
      v += (b & 0x7f) * mul;
      if (b < 0x80) return v;
      mul *= 128;
    }
  };
}

/** A directory's entries: tile id, offset, length, run length (0 for a leaf directory). */
export function parseDirectory(buf) {
  const next = varints(buf);
  const n = next();
  const e = Array.from({ length: n }, () => ({ id: 0, offset: 0, length: 0, run: 0 }));
  let id = 0;
  for (let i = 0; i < n; i++) e[i].id = id += next();
  for (let i = 0; i < n; i++) e[i].run = next();
  for (let i = 0; i < n; i++) e[i].length = next();
  for (let i = 0; i < n; i++) {
    const v = next();
    e[i].offset = v === 0 && i > 0 ? e[i - 1].offset + e[i - 1].length : v - 1;
  }
  return e;
}

/** The entry holding tile `id`: the last one starting at or before it. */
function find(entries, id) {
  let lo = 0;
  let hi = entries.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (entries[mid].id <= id) lo = mid + 1;
    else hi = mid - 1;
  }
  const e = entries[hi];
  if (!e) return null;
  if (e.run === 0) return e;
  return id - e.id < e.run ? e : null;
}

/**
 * Open an archive read through `read(offset, length) -> Promise<Buffer>`. `tile(z, x, y)` gives
 * the tile's bytes as stored (gzip-compressed for most vector tiles), or null where there is none.
 */
export async function openPmtiles(read) {
  const h = await read(0, 127);
  if (h.toString("ascii", 0, 7) !== "PMTiles" || h[7] !== 3) throw new Error("not a PMTiles v3 archive");
  const u64 = (o) => Number(h.readBigUInt64LE(o));
  const header = {
    rootOffset: u64(8),
    rootLength: u64(16),
    leafOffset: u64(40),
    dataOffset: u64(56),
    internalGzip: h[97] === 2,
    tileGzip: h[98] === 2,
    minZoom: h[100],
    maxZoom: h[101],
  };
  const unpack = (b) => (header.internalGzip ? gunzipSync(b) : b);
  const root = parseDirectory(unpack(await read(header.rootOffset, header.rootLength)));
  // Leaf directories, the latest few hundred (one covers a patch of the map)
  const leaves = new Map();
  const leaf = async (offset, length) => {
    let p = leaves.get(offset);
    if (!p) {
      p = read(header.leafOffset + offset, length).then((b) => parseDirectory(unpack(b)));
      leaves.set(offset, p);
      if (leaves.size > 512) leaves.delete(leaves.keys().next().value);
      p.catch(() => leaves.delete(offset));
    }
    return p;
  };
  return {
    header,
    async tile(z, x, y) {
      if (z < header.minZoom || z > header.maxZoom) return null;
      const id = tileId(z, x, y);
      let dir = root;
      for (let depth = 0; depth < 4; depth++) {
        const e = find(dir, id);
        if (!e) return null;
        if (e.run > 0) return read(header.dataOffset + e.offset, e.length);
        dir = await leaf(e.offset, e.length);
      }
      return null;
    },
  };
}
