/**
 * Real elevation for the 3D view, in metres above sea level (the sea and land below it read 0).
 *
 * Two sources: the grid bundled in public/data/elevation.bin (built by scripts/build-elevation.mjs,
 * about 1.5 km a cell), and from zoom 4 the same open Terrain Tiles streamed from
 * AWS as you zoom in, down to about 20 m a pixel. Until a fine tile arrives, or if it never does
 * (offline), the coarser source stands in.
 */
import { LOCAL_DATA } from "./local";
import { inflate } from "../map/terrain";

/** Catmull-Rom weights of the four samples around a point a fraction `t` past the second. */
function catmull(t: number): [number, number, number, number] {
  const t2 = t * t;
  const t3 = t2 * t;
  return [(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2];
}

export interface GridInfo {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  w: number;
  h: number;
}

/** Terrain Tiles on AWS, or the offline copy when this PC has one. */
export const TERRARIUM = (z: number, x: number, y: number) =>
  LOCAL_DATA.terrain
    ? `/local-data/terrarium/${z}/${x}/${y}.png`
    : `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${z}/${x}/${y}.png`;
/**
 * Zoom from which map tiles stand on streamed elevation, and the deepest elevation zoom fetched
 * (the offline copy goes as deep as it was downloaded; deeper map tiles share its finest tiles).
 */
export const STREAM_FROM = 4;
export const STREAM_MAX = LOCAL_DATA.terrain || 15;
const MAX_IN_FLIGHT = 6;
/** Streamed elevation tiles kept (256 kB each): a 4K screen needs about 80. */
const MAX_TILES = 200;

/** Decode a grid written by build-elevation.mjs: row-wise Int16 deltas. */
export function undelta(packed: Int16Array, w: number, h: number) {
  const out = new Int16Array(w * h);
  for (let r = 0; r < h; r++) {
    let v = 0;
    for (let c = 0; c < w; c++) {
      v += packed[r * w + c];
      out[r * w + c] = v;
    }
  }
  return out;
}

/** Terrarium RGB to metres, clamped at sea level. */
export function decodeTerrarium(rgba: Uint8ClampedArray | Uint8Array, out: Float32Array) {
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    const m = rgba[p] * 256 + rgba[p + 1] + rgba[p + 2] / 256 - 32768;
    out[i] = m > 0 ? m : 0;
  }
  return out;
}

// 20 bits each for x and y (zoom 15 has 32 768 columns): exact far below 2^53
const keyOf = (z: number, x: number, y: number) => z * 2 ** 40 + x * 2 ** 20 + y;
/** A failed tile is asked for again after this long, and streaming pauses this long after a run of failures. */
const RETRY_MS = 30000;

export class Elevation {
  /** Bumped when a streamed tile arrives. */
  version = 0;
  onChange: () => void = () => {};
  private tiles = new Map<number, Float32Array | "loading" | "failed">();
  private used = new Map<number, number>();
  private queue: { z: number; x: number; y: number; k: number }[] = [];
  private inFlight = 0;
  private tick = 0;
  /** Streaming pauses after repeated failures (offline), and failed tiles wait before another try. */
  private failures = 0;
  private pausedUntil = 0;
  private failedAt = new Map<number, number>();

  constructor(
    readonly info: GridInfo | null,
    readonly grid: Int16Array | null,
    private stream = true
  ) {}

  static async load(base: string, fetcher: (p: string) => Promise<Response> = (p) => fetch(base + p)) {
    try {
      const info = (await (await fetcher("elevation.json")).json()) as GridInfo;
      const bytes = await inflate(await (await fetcher("elevation.bin")).arrayBuffer());
      const packed = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
      if (packed.length !== info.w * info.h) throw new Error("elevation.bin does not match elevation.json");
      return new Elevation(info, undelta(packed, info.w, info.h));
    } catch {
      // No relief data: the 3D view still works, flat
      return new Elevation(null, null);
    }
  }

  /** Bilinear sample of the bundled grid at a Mercator point. */
  baseAt(x: number, y: number) {
    const g = this.info;
    const d = this.grid;
    if (!g || !d) return 0;
    const fx = ((x - g.x0) / (g.x1 - g.x0)) * g.w - 0.5;
    const fy = ((y - g.y0) / (g.y1 - g.y0)) * g.h - 0.5;
    if (fx < -1 || fy < -1 || fx > g.w || fy > g.h) return 0;
    const cx = Math.min(g.w - 2, Math.max(0, Math.floor(fx)));
    const cy = Math.min(g.h - 2, Math.max(0, Math.floor(fy)));
    const tx = Math.min(1, Math.max(0, fx - cx));
    const ty = Math.min(1, Math.max(0, fy - cy));
    const i = cy * g.w + cx;
    const top = d[i] + (d[i + 1] - d[i]) * tx;
    const bottom = d[i + g.w] + (d[i + g.w + 1] - d[i + g.w]) * tx;
    return top + (bottom - top) * ty;
  }

  /** The finest loaded streamed tile at or below zoom `z` that covers (x, y), with its zoom. */
  private tileFor(x: number, y: number, z: number): [Float32Array, number] | null {
    for (let dz = Math.min(z, STREAM_MAX); dz >= STREAM_FROM; dz--) {
      const n = 2 ** dz;
      const k = keyOf(dz, Math.floor(x * n), Math.floor(y * n));
      const t = this.tiles.get(k);
      if (t instanceof Float32Array) {
        this.used.set(k, this.tick);
        return [t, dz];
      }
    }
    return null;
  }

  private sampleTile(t: Float32Array, z: number, x: number, y: number) {
    const n = 2 ** z;
    const X = Math.floor(x * n);
    const Y = Math.floor(y * n);
    const fx = (x * n - X) * 256 - 0.5;
    const fy = (y * n - Y) * 256 - 0.5;
    const cx = Math.floor(fx);
    const cy = Math.floor(fy);
    const tx = fx - cx;
    const ty = fy - cy;
    // Catmull-Rom across 4 × 4 samples: the slope runs on smoothly from one sample to the next.
    // Straight lines between them (bilinear) break the slope at every sample, and zoomed in past
    // the elevation data the hill shading turns those breaks into straight wedges and rays
    const wx = catmull(tx);
    const wy = catmull(ty);
    let h = 0;
    if (cx >= 1 && cy >= 1 && cx <= 253 && cy <= 253) {
      for (let b = 0; b < 4; b++) {
        const row = (cy + b - 1) * 256;
        let r = 0;
        for (let a = 0; a < 4; a++) r += t[row + cx + a - 1] * wx[a];
        h += r * wy[b];
      }
      return h;
    }
    // At the tile's edge the samples past it come from the tile next to it (else the slope flattens
    // along every edge and the hill shading draws the tiles' outlines across the mountains), or
    // from its own edge while that one has not arrived
    for (let b = 0; b < 4; b++) {
      const sy = cy + b - 1;
      let r = 0;
      for (let a = 0; a < 4; a++) {
        const sx = cx + a - 1;
        let src = t;
        let i = Math.min(255, Math.max(0, sx));
        let j = Math.min(255, Math.max(0, sy));
        if (i !== sx || j !== sy) {
          const ny = Y + Math.floor(sy / 256);
          const o =
            ny >= 0 && ny < n ? this.tiles.get(keyOf(z, (((X + Math.floor(sx / 256)) % n) + n) % n, ny)) : undefined;
          if (o instanceof Float32Array) {
            src = o;
            i = ((sx % 256) + 256) % 256;
            j = ((sy % 256) + 256) % 256;
          }
        }
        r += src[j * 256 + i] * wx[a];
      }
      h += r * wy[b];
    }
    return h;
  }

  /** Best height known at a Mercator point, for detail up to zoom `z`. */
  heightAt(x: number, y: number, z = STREAM_MAX) {
    const t = z >= STREAM_FROM ? this.tileFor(x, y, z) : null;
    return t ? this.sampleTile(t[0], t[1], x, y) : this.baseAt(x, y);
  }

  /** The elevation zoom a map tile at zoom z would like (0: the bundled grid is enough). */
  static wantedZoom(z: number) {
    return z >= STREAM_FROM ? Math.min(z, STREAM_MAX) : 0;
  }

  /** The finest elevation zoom loaded for map tile (z, x, y), 0 for the bundled grid. */
  loadedZoom(z: number, x: number, y: number) {
    const n = 2 ** z;
    const t = z >= STREAM_FROM ? this.tileFor((x + 0.5) / n, (y + 0.5) / n, z) : null;
    return t ? t[1] : 0;
  }

  /**
   * The loaded zoom, and which elevation tiles beside it (those the map tile touches) have
   * arrived: the hill shading at its edge takes their heights, so the map tile is drawn again then.
   */
  reliefStamp(z: number, x: number, y: number) {
    const n = 2 ** z;
    const t = z >= STREAM_FROM ? this.tileFor((x + 0.5) / n, (y + 0.5) / n, z) : null;
    if (!t) return 0;
    const dz = t[1];
    const s = 2 ** (z - dz);
    const m = 2 ** dz;
    const X = Math.floor(x / s);
    const Y = Math.floor(y / s);
    let bits = 0;
    const side = (bit: number, dx: number, dy: number) => {
      if (this.tiles.get(keyOf(dz, (((X + dx) % m) + m) % m, Y + dy)) instanceof Float32Array) bits |= bit;
    };
    if (x % s === 0) side(1, -1, 0);
    if (x % s === s - 1) side(2, 1, 0);
    if (y % s === 0) side(4, 0, -1);
    if (y % s === s - 1) side(8, 0, 1);
    return dz * 16 + bits;
  }

  /**
   * Heights at the centres of an N × N grid of cells over map tile (z, x, y), plus a one-cell ring
   * around it: (N + 2)² values, row by row, starting at cell (-1, -1).
   */
  cellHeights(z: number, x: number, y: number, N: number, out: Float32Array = new Float32Array((N + 2) ** 2)) {
    this.tick++;
    const n = 2 ** z;
    const step = 1 / (n * N);
    const want = Elevation.wantedZoom(z);
    let last: [Float32Array, number] | null = null;
    let lastBox = [1, 1, 0, 0];
    for (let j = -1; j <= N; j++) {
      const my = y / n + (j + 0.5) * step;
      for (let i = -1; i <= N; i++) {
        const mx = x / n + (i + 0.5) * step;
        let h: number;
        if (!want) h = this.baseAt(mx, my);
        else {
          // Most cells fall in the same elevation tile as the last one
          if (!last || mx < lastBox[0] || my < lastBox[1] || mx >= lastBox[2] || my >= lastBox[3]) {
            last = this.tileFor(mx, my, want);
            if (last) {
              const dn = 2 ** last[1];
              const bx = Math.floor(mx * dn);
              const by = Math.floor(my * dn);
              lastBox = [bx / dn, by / dn, (bx + 1) / dn, (by + 1) / dn];
            }
          }
          h = last ? this.sampleTile(last[0], last[1], mx, my) : this.baseAt(mx, my);
        }
        out[(j + 1) * (N + 2) + i + 1] = h;
      }
    }
    return out;
  }

  /** Ask for the streamed elevation map tile (z, x, y) needs; the newest requests go first. */
  request(z: number, x: number, y: number) {
    const dz = Elevation.wantedZoom(z);
    if (!dz || !this.stream || Date.now() < this.pausedUntil) return;
    const s = 2 ** (z - dz);
    const tx = Math.floor(x / s);
    const ty = Math.floor(y / s);
    const k = keyOf(dz, tx, ty);
    const have = this.tiles.get(k);
    if (have) {
      if (have instanceof Float32Array) this.used.set(k, this.tick);
      return;
    }
    const failed = this.failedAt.get(k);
    if (failed !== undefined) {
      if (Date.now() - failed < RETRY_MS) return;
      this.failedAt.delete(k);
    }
    this.tiles.set(k, "loading");
    this.queue.push({ z: dz, x: tx, y: ty, k });
    this.pump();
  }

  /** Forget queued requests the view no longer needs (called once per frame before new requests). */
  resetQueue() {
    this.tick++;
    for (const q of this.queue) this.tiles.delete(q.k);
    this.queue = [];
  }

  private pump() {
    while (this.inFlight < MAX_IN_FLIGHT && this.queue.length) {
      const q = this.queue.pop()!;
      this.inFlight++;
      this.fetchTile(q.z, q.x, q.y)
        .then((data) => {
          this.failures = 0;
          this.tiles.set(q.k, data);
          this.used.set(q.k, this.tick);
          this.trim();
          this.version++;
          this.onChange();
        })
        .catch(() => {
          // Tried again later: a dropped connection or a server hiccup isn't for the whole session
          this.tiles.delete(q.k);
          if (this.failedAt.size > 4096) this.failedAt.clear();
          this.failedAt.set(q.k, Date.now());
          if (++this.failures >= 8) {
            this.failures = 0;
            this.pausedUntil = Date.now() + RETRY_MS;
          }
        })
        .finally(() => {
          this.inFlight--;
          this.pump();
        });
    }
  }

  private async fetchTile(z: number, x: number, y: number) {
    const res = await fetch(TERRARIUM(z, x, y), { mode: "cors" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    // No colour management or premultiplying: the colours are numbers
    const bmp = await createImageBitmap(await res.blob(), {
      colorSpaceConversion: "none",
      premultiplyAlpha: "none",
    });
    const canvas =
      typeof OffscreenCanvas !== "undefined"
        ? new OffscreenCanvas(256, 256)
        : Object.assign(document.createElement("canvas"), { width: 256, height: 256 });
    const ctx = canvas.getContext("2d", { willReadFrequently: true }) as
      | CanvasRenderingContext2D
      | OffscreenCanvasRenderingContext2D
      | null;
    if (!ctx) throw new Error("no 2D canvas");
    ctx.drawImage(bmp, 0, 0, 256, 256);
    bmp.close?.();
    return decodeTerrarium(ctx.getImageData(0, 0, 256, 256).data, new Float32Array(256 * 256));
  }

  private trim() {
    const loaded = [...this.tiles.entries()].filter(([, v]) => v instanceof Float32Array);
    if (loaded.length <= MAX_TILES) return;
    loaded
      .map(([k]) => k)
      .sort((a, b) => (this.used.get(a) ?? 0) - (this.used.get(b) ?? 0))
      .slice(0, loaded.length - MAX_TILES)
      .forEach((k) => {
        this.tiles.delete(k);
        this.used.delete(k);
      });
  }
}
