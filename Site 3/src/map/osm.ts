/**
 * OpenStreetMap detail streamed as you zoom: roads down to footpaths, railways and trams, rivers to
 * ditches, land use, airports and every building with its height, from OpenFreeMap's vector tiles
 * (OpenMapTiles schema, © OpenStreetMap contributors). Tiles are fetched and decoded in a worker,
 * for the zoom being looked at; zooming out lets the fine ones fall out of the cache again.
 */
import { parseLayer, type Layer } from "./geometry";
import { OSM_LAYERS, type OsmLayerName } from "./osmCodes";

export const OSM_TILEJSON = "https://tiles.openfreemap.org/planet";
/** Map zoom from which OSM detail replaces the bundled roads and rails. */
export const OSM_FROM = 7;
/** Deepest zoom OpenFreeMap serves; deeper map tiles reuse it. */
export const OSM_MAX = 14;
const MAX_IN_FLIGHT = 6;
const CACHE = 220;

/** A name from the tile, placed in Mercator units. */
export interface OsmLabel {
  x: number;
  y: number;
  name: string;
  kind: number;
  rank: number;
}

export type OsmTile = Record<OsmLayerName, Layer> & {
  z: number;
  x: number;
  y: number;
  labels: OsmLabel[];
  /** The packed layers as they arrived, to hand to the tile workers. */
  raw?: Record<OsmLayerName, ArrayBuffer>;
};

const keyOf = (z: number, x: number, y: number) => `${z}/${x}/${y}`;

/** The OSM tile a map tile draws from, or null below OSM_FROM. */
export function osmTileFor(z: number, x: number, y: number) {
  if (z < OSM_FROM) return null;
  const oz = Math.min(z, OSM_MAX);
  const s = 2 ** (z - oz);
  return { z: oz, x: Math.floor(x / s), y: Math.floor(y / s) };
}

interface Reply {
  id: number;
  layers?: Record<OsmLayerName, ArrayBuffer>;
  labels?: OsmLabel[];
  error?: string;
}

export class OsmStore {
  /** Bumped when a tile arrives. */
  version = 0;
  onChange: () => void = () => {};
  private tiles = new Map<string, OsmTile | "loading" | "failed">();
  private used = new Map<string, number>();
  private queue: { z: number; x: number; y: number; k: string }[] = [];
  private pending = new Map<number, { k: string; z: number; x: number; y: number }>();
  private nextId = 1;
  private tick = 0;
  private template: string | null = null;
  private templateLoading = false;
  private failures = 0;
  private worker: Worker | null = null;
  enabled = true;

  constructor(private makeWorker: () => Worker | null = defaultWorker) {}

  /** The decoded tile for map tile (z, x, y), if it has arrived. */
  get(z: number, x: number, y: number): OsmTile | null {
    const t = osmTileFor(z, x, y);
    if (!t) return null;
    const k = keyOf(t.z, t.x, t.y);
    const v = this.tiles.get(k);
    if (v && v !== "loading" && v !== "failed") {
      this.used.set(k, this.tick);
      return v;
    }
    return null;
  }

  /** Whether the tile map tile (z, x, y) draws from is queued or on its way. */
  waiting(z: number, x: number, y: number) {
    const t = osmTileFor(z, x, y);
    return !!t && this.enabled && this.tiles.get(keyOf(t.z, t.x, t.y)) === "loading";
  }

  /** Ask for the tile map tile (z, x, y) draws from; the latest requests go first. */
  request(z: number, x: number, y: number) {
    if (!this.enabled) return;
    const t = osmTileFor(z, x, y);
    if (!t) return;
    const k = keyOf(t.z, t.x, t.y);
    const have = this.tiles.get(k);
    if (have) {
      if (have !== "loading" && have !== "failed") this.used.set(k, this.tick);
      return;
    }
    this.tiles.set(k, "loading");
    this.queue.push({ ...t, k });
    this.pump();
  }

  /** Drop queued requests the view no longer needs (once per frame, before new requests). */
  resetQueue() {
    this.tick++;
    for (const q of this.queue) this.tiles.delete(q.k);
    this.queue = [];
  }

  /** Accept a decoded tile (from the worker, or directly in tests). */
  accept(z: number, x: number, y: number, layers: Record<OsmLayerName, ArrayBuffer>, labels: OsmLabel[] = []) {
    const tile = { z, x, y, raw: layers } as OsmTile;
    const n = 2 ** z;
    const origin = { ox: x / n, oy: y / n, k: 1 / n };
    for (const name of OSM_LAYERS) tile[name] = parseLayer(layers[name], origin);
    // Names arrive in tile units too
    tile.labels = labels.map((l) => ({ ...l, x: origin.ox + l.x * origin.k, y: origin.oy + l.y * origin.k }));
    const k = keyOf(z, x, y);
    this.tiles.set(k, tile);
    this.used.set(k, this.tick);
    this.trim();
    this.version++;
    this.onChange();
  }

  private async loadTemplate() {
    if (this.template || this.templateLoading) return;
    this.templateLoading = true;
    try {
      const tj = (await (await fetch(OSM_TILEJSON)).json()) as { tiles?: string[] };
      if (!tj.tiles?.[0]) throw new Error("no tiles in TileJSON");
      this.template = tj.tiles[0];
      this.pump();
    } catch {
      this.enabled = false;
    } finally {
      this.templateLoading = false;
    }
  }

  private pump() {
    if (!this.template) {
      void this.loadTemplate();
      return;
    }
    if (!this.worker) {
      this.worker = this.makeWorker();
      if (!this.worker) {
        this.enabled = false;
        return;
      }
      this.worker.onmessage = (e: MessageEvent<Reply>) => this.onReply(e.data);
    }
    while (this.pending.size < MAX_IN_FLIGHT && this.queue.length) {
      const q = this.queue.pop()!;
      const id = this.nextId++;
      this.pending.set(id, q);
      const url = this.template.replace("{z}", String(q.z)).replace("{x}", String(q.x)).replace("{y}", String(q.y));
      this.worker.postMessage({ id, url, z: q.z, x: q.x, y: q.y });
    }
  }

  private onReply(r: Reply) {
    const q = this.pending.get(r.id);
    this.pending.delete(r.id);
    if (q) {
      if (r.layers) {
        this.failures = 0;
        this.accept(q.z, q.x, q.y, r.layers, r.labels);
      } else {
        this.tiles.set(q.k, "failed");
        // Offline or blocked: stop asking, the bundled data carries on
        if (++this.failures >= 10) this.enabled = false;
      }
    }
    this.pump();
  }

  private trim() {
    const loaded = [...this.tiles.entries()].filter(([, v]) => v !== "loading" && v !== "failed");
    if (loaded.length <= CACHE) return;
    loaded
      .map(([k]) => k)
      .sort((a, b) => (this.used.get(a) ?? 0) - (this.used.get(b) ?? 0))
      .slice(0, loaded.length - CACHE)
      .forEach((k) => {
        this.tiles.delete(k);
        this.used.delete(k);
      });
  }

  /** How many decoded tiles are held (for the status line). */
  get size() {
    let n = 0;
    for (const v of this.tiles.values()) if (v !== "loading" && v !== "failed") n++;
    return n;
  }

  destroy() {
    this.worker?.terminate();
    this.worker = null;
  }
}

function defaultWorker() {
  try {
    return new Worker(new URL("./osmWorker.ts", import.meta.url), { type: "module" });
  } catch {
    return null;
  }
}
