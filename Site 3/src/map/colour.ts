/**
 * The true colour of the land, from the Blue Marble raster in public/data/colour (built by
 * scripts/build-colour.mjs). A 4096-pixel overview loads first and serves the whole world; from
 * zoom 6 the full raster's chunks under the view load as you go (there are none over open ocean). Colours are kept as RGB565, which
 * is also the first step of turning them into pixel art, and brightened (the raw imagery is dark).
 */

export interface ColourInfo {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  w: number;
  h: number;
  chunk: number;
  cols: number;
  rows: number;
  overview: [number, number];
  /** Indices of the chunks that exist (every one, if absent). */
  have?: number[];
}

/** Map zoom from which the 8K chunks are used instead of the overview. */
export const DETAIL_FROM = 6;
const MAX_CHUNKS = 24;

/** Brighten and saturate a little: Blue Marble is a dark, hazy composite. */
const LIFT = new Uint8Array(256);
for (let v = 0; v < 256; v++) LIFT[v] = Math.min(255, Math.round(255 * (v / 255) ** 0.72 * 1.06));

function toRgb565(data: Uint8ClampedArray, n: number) {
  const out = new Uint16Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    let r = LIFT[data[p]];
    let g = LIFT[data[p + 1]];
    let b = LIFT[data[p + 2]];
    const l = r * 0.3 + g * 0.55 + b * 0.15;
    r = Math.max(0, Math.min(255, l + (r - l) * 1.18));
    g = Math.max(0, Math.min(255, l + (g - l) * 1.18));
    b = Math.max(0, Math.min(255, l + (b - l) * 1.18));
    out[i] = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
  }
  return out;
}

/** RGB565 to the palette's packed 0xAABBGGRR. */
const lut = new Uint32Array(65536);
for (let c = 0; c < 65536; c++) {
  const r = ((c >> 11) & 31) * 8.226;
  const g = ((c >> 5) & 63) * 4.048;
  const b = (c & 31) * 8.226;
  lut[c] = ((255 << 24) | (Math.round(b) << 16) | (Math.round(g) << 8) | Math.round(r)) >>> 0;
}

export interface Raster {
  w: number;
  h: number;
  px: Uint16Array;
}

async function decode(blob: Blob): Promise<Raster> {
  const bmp = await createImageBitmap(blob);
  const canvas =
    typeof OffscreenCanvas !== "undefined"
      ? new OffscreenCanvas(bmp.width, bmp.height)
      : Object.assign(document.createElement("canvas"), { width: bmp.width, height: bmp.height });
  const ctx = canvas.getContext("2d", { willReadFrequently: true }) as
    | CanvasRenderingContext2D
    | OffscreenCanvasRenderingContext2D
    | null;
  if (!ctx) throw new Error("no 2D canvas");
  ctx.drawImage(bmp, 0, 0);
  const { width: w, height: h } = bmp;
  bmp.close?.();
  return { w, h, px: toRgb565(ctx.getImageData(0, 0, w, h).data, w * h) };
}

/** A chunk that has arrived but is not decoded (see `light`). */
const ARRIVED: Raster = { w: 0, h: 0, px: new Uint16Array(0) };

export class ColourStore {
  /** Bumped whenever a chunk arrives. */
  version = 0;
  onChange: () => void = () => {};
  overview: Raster | null = null;
  private chunks = new Map<number, Raster | "loading" | "failed">();
  /** Chunks that exist; the rest (open ocean) stand on the overview. */
  private have: Set<number> | null = null;
  private used = new Map<number, number>();
  private tick = 0;
  /**
   * Only track which chunks have arrived, without decoding them: the page's copy when workers draw
   * the tiles (each decodes its own), so a megapixel decode never lands on a zooming frame.
   */
  light = false;

  constructor(
    readonly info: ColourInfo | null,
    private fetcher: (p: string) => Promise<Response>
  ) {
    if (info?.have) this.have = new Set(info.have);
  }

  /** A store whose overview has already been decoded elsewhere (the page's, handed to a worker). */
  static fromOverview(
    info: ColourInfo,
    overview: Raster,
    base: string,
    fetcher: (p: string) => Promise<Response> = (p) => fetch(base + p)
  ) {
    const store = new ColourStore(info, fetcher);
    store.overview = overview;
    return store;
  }

  static async load(base: string, fetcher: (p: string) => Promise<Response> = (p) => fetch(base + p)) {
    try {
      const info = (await (await fetcher("colour/colour.json")).json()) as ColourInfo;
      const store = new ColourStore(info, fetcher);
      store.overview = await decode(await (await fetcher("colour/overview.webp")).blob());
      return store;
    } catch {
      return new ColourStore(null, fetcher);
    }
  }

  /** Chunk index of the 8K pixel column/row, or -1 outside. */
  private chunkAt(col: number, row: number) {
    const i = this.info!;
    if (col < 0 || row < 0 || col >= i.w || row >= i.h) return -1;
    return Math.floor(row / i.chunk) * i.cols + Math.floor(col / i.chunk);
  }

  /** Called (and dropped) whenever a chunk arrives or fails. */
  private waiters = new Set<() => void>();

  /**
   * Resolves once the 8K chunks under a box have loaded (true), or after `timeout` ms (false):
   * woken as each chunk arrives, so a tile waits no longer than its chunks take.
   */
  async whenReady(x0: number, y0: number, x1: number, y1: number, timeout = 4000) {
    const end = Date.now() + timeout;
    for (;;) {
      if (this.ready(x0, y0, x1, y1, true)) return true;
      const left = end - Date.now();
      if (left <= 0) return false;
      await new Promise<void>((resolve) => {
        const waiters = this.waiters;
        const done = () => {
          clearTimeout(timer);
          waiters.delete(done);
          resolve();
        };
        const timer = setTimeout(done, left);
        waiters.add(done);
      });
    }
  }

  private wake() {
    const ws = [...this.waiters];
    this.waiters.clear();
    for (const w of ws) w();
  }

  /** Whether every 8K chunk under a Mercator box has loaded (asking for those that have not). */
  ready(x0: number, y0: number, x1: number, y1: number, ask = true) {
    const i = this.info;
    if (!i) return false;
    this.tick++;
    // The right and bottom edges are exclusive: a tile ending on a chunk's edge doesn't need the next
    const c0 = Math.floor(((x0 - i.x0) / (i.x1 - i.x0)) * i.w);
    const c1 = Math.ceil(((x1 - i.x0) / (i.x1 - i.x0)) * i.w) - 1;
    const r0 = Math.floor(((y0 - i.y0) / (i.y1 - i.y0)) * i.h);
    const r1 = Math.ceil(((y1 - i.y0) / (i.y1 - i.y0)) * i.h) - 1;
    let all = true;
    for (let cy = Math.max(0, Math.floor(r0 / i.chunk)); cy <= Math.min(i.rows - 1, Math.floor(r1 / i.chunk)); cy++)
      for (let cx = Math.max(0, Math.floor(c0 / i.chunk)); cx <= Math.min(i.cols - 1, Math.floor(c1 / i.chunk)); cx++) {
        const k = cy * i.cols + cx;
        if (this.have && !this.have.has(k)) continue;
        const v = this.chunks.get(k);
        if (v && v !== "loading" && v !== "failed") {
          this.used.set(k, this.tick);
          continue;
        }
        if (v === "failed") continue;
        all = false;
        if (ask && !v) this.load(k, cx, cy);
      }
    return all;
  }

  private load(k: number, cx: number, cy: number) {
    this.chunks.set(k, "loading");
    this.fetcher(`colour/${cx}-${cy}.webp`)
      .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
      .then((blob) => (this.light ? ARRIVED : decode(blob)))
      .then((raster) => {
        this.chunks.set(k, raster);
        this.used.set(k, this.tick);
        this.trim();
        this.version++;
        this.onChange();
        this.wake();
      })
      .catch(() => {
        this.chunks.set(k, "failed");
        this.wake();
      });
  }

  private trim() {
    const loaded = [...this.chunks.entries()].filter(([, v]) => typeof v === "object");
    if (loaded.length <= MAX_CHUNKS) return;
    loaded
      .map(([k]) => k)
      .sort((a, b) => (this.used.get(a) ?? 0) - (this.used.get(b) ?? 0))
      .slice(0, loaded.length - MAX_CHUNKS)
      .forEach((k) => {
        this.chunks.delete(k);
        this.used.delete(k);
      });
  }

  /** Size of the raster's pixels in Mercator units: the 8K chunks' (`detail`) or the overview's. */
  pixelSize(detail: boolean) {
    const i = this.info;
    if (!i) return 0;
    return (i.x1 - i.x0) / (detail ? i.w : (this.overview?.w ?? i.overview[0]));
  }

  /**
   * A sampler for one tile: true colour (packed like the palette) at a Mercator point, or 0 where
   * there is none. `detail` picks the 8K chunks (falling back to the overview where one is missing).
   */
  sampler(detail: boolean): ((x: number, y: number) => number) | null {
    const i = this.info;
    const ov = this.overview;
    if (!i || !ov) return null;
    const sx = 1 / (i.x1 - i.x0);
    const sy = 1 / (i.y1 - i.y0);
    let lastK = -2;
    let last: Raster | null = null;
    return (x, y) => {
      const u = (x - i.x0) * sx;
      const v = (y - i.y0) * sy;
      if (u < 0 || v < 0 || u >= 1 || v >= 1) return 0;
      if (detail) {
        const col = Math.floor(u * i.w);
        const row = Math.floor(v * i.h);
        const k = this.chunkAt(col, row);
        if (k !== lastK) {
          const c = this.chunks.get(k);
          last = c && typeof c === "object" && c.w ? c : null;
          lastK = k;
        }
        if (last) return lut[last.px[(row % i.chunk) * last.w + (col % i.chunk)]];
      }
      return lut[ov.px[Math.floor(v * ov.h) * ov.w + Math.floor(u * ov.w)]];
    };
  }
}
