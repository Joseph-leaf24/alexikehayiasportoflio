/**
 * Real elevation for the 3D view, in metres above sea level (the sea and land below it read 0).
 *
 * Two sources: the grid bundled in public/data/elevation.bin (built by scripts/build-elevation.mjs,
 * about 1.5 km a cell), and from zoom 4 the same open Terrain Tiles streamed from
 * AWS as you zoom in, down to about 20 m a pixel. Until a fine tile arrives, or if it never does
 * (offline), the coarser source stands in.
 */
import { inflate } from "../map/terrain";

export interface GridInfo {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  w: number;
  h: number;
}

export const TERRARIUM = (z: number, x: number, y: number) =>
  `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${z}/${x}/${y}.png`;
/** Zoom from which map tiles stand on streamed elevation, and the deepest elevation zoom fetched. */
export const STREAM_FROM = 4;
export const STREAM_MAX = 15;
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

const keyOf = (z: number, x: number, y: number) => z * 0x4000000 + x * 0x2000 + y;

export class Elevation {
  /** Bumped when a streamed tile arrives. */
  version = 0;
  onChange: () => void = () => {};
  private tiles = new Map<number, Float32Array | "loading" | "failed">();
  private used = new Map<number, number>();
  private queue: { z: number; x: number; y: number; k: number }[] = [];
  private inFlight = 0;
  private tick = 0;
  /** Streaming stays off after repeated failures (offline). */
  private failures = 0;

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

  private static sampleTile(t: Float32Array, z: number, x: number, y: number) {
    const n = 2 ** z;
    const fx = (x * n - Math.floor(x * n)) * 256 - 0.5;
    const fy = (y * n - Math.floor(y * n)) * 256 - 0.5;
    const cx = Math.min(254, Math.max(0, Math.floor(fx)));
    const cy = Math.min(254, Math.max(0, Math.floor(fy)));
    const tx = Math.min(1, Math.max(0, fx - cx));
    const ty = Math.min(1, Math.max(0, fy - cy));
    const i = cy * 256 + cx;
    const top = t[i] + (t[i + 1] - t[i]) * tx;
    const bottom = t[i + 256] + (t[i + 257] - t[i + 256]) * tx;
    return top + (bottom - top) * ty;
  }

  /** Best height known at a Mercator point, for detail up to zoom `z`. */
  heightAt(x: number, y: number, z = STREAM_MAX) {
    const t = z >= STREAM_FROM ? this.tileFor(x, y, z) : null;
    return t ? Elevation.sampleTile(t[0], t[1], x, y) : this.baseAt(x, y);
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
          h = last ? Elevation.sampleTile(last[0], last[1], mx, my) : this.baseAt(mx, my);
        }
        out[(j + 1) * (N + 2) + i + 1] = h;
      }
    }
    return out;
  }

  /** Ask for the streamed elevation map tile (z, x, y) needs; the newest requests go first. */
  request(z: number, x: number, y: number) {
    const dz = Elevation.wantedZoom(z);
    if (!dz || !this.stream) return;
    const s = 2 ** (z - dz);
    const tx = Math.floor(x / s);
    const ty = Math.floor(y / s);
    const k = keyOf(dz, tx, ty);
    const have = this.tiles.get(k);
    if (have) {
      if (have instanceof Float32Array) this.used.set(k, this.tick);
      return;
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
          this.tiles.set(q.k, "failed");
          if (++this.failures >= 8) this.stream = false;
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
