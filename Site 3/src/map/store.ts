/**
 * Loads map data on demand: meta and terrain up front, the whole world's coarsest level of detail,
 * then the finer levels chunk by chunk under the view as the zoom first needs them.
 */
import { parseLayer, type Layer } from "./geometry";
import { inflate, makeTerrain, type Terrain } from "./terrain";
import { toPlace, type LabelRec, type Meta, type Place, type PlaceRec } from "./types";

export const LAYERS = [
  "countries",
  "depth",
  "lakes",
  "rivers",
  "regions",
  "urban",
  "glaciers",
  "roads",
  "rails",
] as const;
export type LayerName = (typeof LAYERS)[number];

export type Fetcher = (path: string) => Promise<Response>;

export class MapData {
  /** Bumped whenever new geometry arrives, so tiles drawn from coarser data are redrawn. */
  version = 0;
  private layers = new Map<string, Layer>();
  private lodState: ("idle" | "loading" | "ready")[];
  /** Chunks of the finer levels: "lod/cx-cy" → state; and which exist. */
  private chunkState = new Map<string, "loading" | "ready" | Promise<void>>();
  private chunkHave: Set<string>[];
  private nets = new Map<string, Promise<Layer>>();
  /** Where the data files are (set by `load`), for workers that fetch their own. */
  base = "";
  onChange: () => void = () => {};

  /** Night lights on the terrain grid (0 dark – 255 brightest), and names of seas, rivers, regions… */
  lights: Uint8Array | null = null;
  /** Settles once the lights have arrived (or failed to). */
  lightsLoaded: Promise<void> = Promise.resolve();
  labels: LabelRec[] = [];

  constructor(
    readonly meta: Meta,
    readonly terrain: Terrain,
    private fetcher: Fetcher
  ) {
    this.lodState = meta.lods.map(() => "idle");
    this.chunkHave = meta.lods.map((_, i) => new Set(meta.chunks?.have[i] ?? []));
  }

  /** Any other file beside the map's data (the flight routes, the shipping lanes…). */
  file(name: string) {
    return this.fetcher(name);
  }

  /** Whether level `lod` comes in chunks. */
  private chunked(lod: number) {
    return lod > 0 && !!this.meta.chunks;
  }

  /** The chunk ("cx-cy") of level `lod` a Mercator point lies in. */
  chunkAt(lod: number, x: number, y: number) {
    const n = 2 ** this.meta.chunks!.zoom[lod];
    const cx = Math.max(0, Math.min(n - 1, Math.floor(x * n)));
    const cy = Math.max(0, Math.min(n - 1, Math.floor(y * n)));
    return `${cx}-${cy}`;
  }

  /** Whether the chunk of `lod` under a point is in (or there is none: open ocean). */
  private chunkReady(lod: number, x: number, y: number) {
    const k = this.chunkAt(lod, x, y);
    return !this.chunkHave[lod].has(k) || this.chunkState.get(`${lod}/${k}`) === "ready";
  }

  /** Load the chunk of `lod` under a point (resolves at once if it is in or does not exist). */
  private loadChunk(lod: number, x: number, y: number): Promise<void> {
    const k = this.chunkAt(lod, x, y);
    const id = `${lod}/${k}`;
    const st = this.chunkState.get(id);
    if (st === "ready" || !this.chunkHave[lod].has(k)) return Promise.resolve();
    if (st instanceof Promise) return st;
    const p = this.fetcher(`chunks/${id}.bin`)
      .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`chunks/${id}.bin: HTTP ${r.status}`))))
      .then((buf) => {
        const head = new Uint32Array(buf, 0, 1);
        const n = head[0];
        const dir = new Uint32Array(buf, 4, n * 2);
        let o = 4 + n * 8;
        for (let j = 0; j < n; j++) {
          const name = LAYERS[dir[j * 2]];
          const len = dir[j * 2 + 1];
          this.layers.set(`${name}-${lod}-${k}`, parseLayer(buf.slice(o, o + len)));
          o += len;
        }
        this.chunkState.set(id, "ready");
        this.version++;
        this.onChange();
      })
      .catch((e: unknown) => {
        this.chunkState.delete(id);
        throw e;
      });
    this.chunkState.set(id, p);
    return p;
  }

  /** Load every chunk of `lod` under a Mercator box (the view). */
  ensureView(lod: number, x0: number, y0: number, x1: number, y1: number) {
    if (!this.chunked(lod)) return this.ensureLod(lod);
    const n = 2 ** this.meta.chunks!.zoom[lod];
    const jobs: Promise<void>[] = [];
    for (let cy = Math.floor(Math.max(0, y0) * n); cy <= Math.floor(Math.min(0.999999, y1) * n); cy++)
      for (let cx = Math.floor(Math.max(0, x0) * n); cx <= Math.floor(Math.min(0.999999, x1) * n); cx++)
        jobs.push(this.loadChunk(lod, (cx + 0.5) / n, (cy + 0.5) / n));
    return Promise.all(jobs).then(() => {});
  }

  /**
   * A whole-world copy of a layer at one level (the railways and coasts the trains and ferries
   * route on), loaded on first ask.
   */
  net(name: "rails" | "countries" | "lakes", lod: number): Promise<Layer> {
    const key = `${name}-${lod}`;
    let p = this.nets.get(key);
    if (!p) {
      p = this.fetcher(this.meta.chunks ? `net/${key}.bin` : `${key}.bin`)
        .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`${key}: HTTP ${r.status}`))))
        .then((buf) => parseLayer(buf));
      p.catch(() => this.nets.delete(key));
      this.nets.set(key, p);
    }
    return p;
  }

  /** `labels: false` skips the names of seas, rivers and regions (the tile workers never draw them). */
  static async load(base: string, fetcher: Fetcher = (p) => fetch(base + p), { labels = true } = {}) {
    const meta = (await (await fetcher("meta.json")).json()) as Meta;
    const cells = await inflate(await (await fetcher("terrain.bin")).arrayBuffer());
    return MapData.fromParts(base, meta, cells, null, fetcher, { labels });
  }

  /**
   * The map data from what has already been loaded elsewhere (the page hands the tile workers its
   * terrain and lights, so each need not fetch and inflate its own); what is missing is fetched.
   */
  static async fromParts(
    base: string,
    meta: Meta,
    cells: Uint8Array,
    lights: Uint8Array | null,
    fetcher: Fetcher = (p) => fetch(base + p),
    { labels = true } = {}
  ) {
    const data = new MapData(meta, makeTerrain(meta.terrain, cells), fetcher);
    data.base = base;
    await data.ensureLod(0);
    // Lights and labels are extras: the map works without them while they load
    if (lights && lights.length === cells.length) data.lights = lights;
    else
      data.lightsLoaded = fetcher("lights.bin")
        .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(String(r.status)))))
        .then(inflate)
        .then((l) => {
          if (l.length !== cells.length) return;
          data.lights = l;
          data.version++;
          data.onChange();
        })
        .catch(() => {});
    if (labels)
      fetcher("labels.json")
        .then((r) => (r.ok ? (r.json() as Promise<LabelRec[]>) : []))
        .then((l) => {
          data.labels = l;
          data.onChange();
        })
        .catch(() => {});
    return data;
  }

  /** The level of detail meant for zoom `z`. */
  lodFor(z: number) {
    let best = 0;
    this.meta.lods.forEach((min, i) => {
      if (z >= min) best = i;
    });
    return best;
  }

  /** The best level of detail at or below `lod` that has finished loading (at a point, for chunks). */
  readyLod(lod: number, x = 0.5, y = 0.5) {
    for (let i = lod; i > 0; i--)
      if (this.chunked(i) ? this.chunkReady(i, x, y) : this.lodState[i] === "ready") return i;
    return 0;
  }

  hasLayer(name: LayerName, lod: number) {
    const only = this.meta.layers[name];
    return !only || only.includes(lod);
  }

  /** A layer at a level of detail; for a chunked level, the chunk under the Mercator point given. */
  layer(name: LayerName, lod: number, x = 0.5, y = 0.5): Layer | undefined {
    if (this.chunked(lod)) return this.layers.get(`${name}-${lod}-${this.chunkAt(lod, x, y)}`);
    return this.layers.get(`${name}-${lod}`);
  }

  /** Load a level of detail: the whole of it, or for a chunked level the chunk under a point. */
  async ensureLod(lod: number, x = 0.5, y = 0.5) {
    if (this.chunked(lod)) return this.loadChunk(lod, x, y);
    if (this.lodState[lod] !== "idle") return;
    this.lodState[lod] = "loading";
    try {
      await Promise.all(
        LAYERS.filter((n) => this.hasLayer(n, lod)).map(async (n) => {
          const res = await this.fetcher(`${n}-${lod}.bin`);
          if (!res.ok) throw new Error(`${n}-${lod}.bin: HTTP ${res.status}`);
          this.layers.set(`${n}-${lod}`, parseLayer(await res.arrayBuffer()));
        })
      );
      this.lodState[lod] = "ready";
      this.version++;
      this.onChange();
    } catch (e) {
      this.lodState[lod] = "idle";
      throw e;
    }
  }
}

/** Settlements: a base file of the biggest places, then quadtree tiles fetched as the view zooms in. */
export class PlaceStore {
  base: Place[] = [];
  /** Bumped whenever a place tile arrives (tiles that draw settlements depend on it). */
  version = 0;
  private tiles = new Map<string, Place[] | "loading">();
  /**
   * The tiles that have arrived, with the Mercator box they cover (places are filed by where they
   * stand, so a box is exact) and the version they arrived at.
   */
  private loaded: { places: Place[]; x0: number; y0: number; x1: number; y1: number; stamp: number }[] = [];
  private exists: Map<number, Set<string>>;
  onChange: () => void = () => {};

  constructor(
    meta: Meta,
    private fetcher: Fetcher
  ) {
    this.exists = new Map(Object.entries(meta.placeTiles).map(([z, keys]) => [+z, new Set(keys)]));
  }

  async loadBase() {
    this.base = ((await (await this.fetcher("places/base.json")).json()) as PlaceRec[]).map(toPlace);
  }

  get levels() {
    return [...this.exists.keys()].sort((a, b) => a - b);
  }

  /** Request the tiles of every level the zoom has reached, over the Mercator box given. */
  request(zoom: number, x0: number, y0: number, x1: number, y1: number) {
    for (const tz of this.levels) {
      if (zoom < tz - 0.75) continue;
      const n = 2 ** tz;
      const keys = this.exists.get(tz)!;
      for (let tx = Math.floor(x0 * n); tx <= Math.floor(x1 * n); tx++)
        for (let ty = Math.floor(y0 * n); ty <= Math.floor(y1 * n); ty++) {
          const k = `${tx}-${ty}`;
          const id = `${tz}-${k}`;
          if (!keys.has(k) || this.tiles.has(id)) continue;
          this.tiles.set(id, "loading");
          this.fetcher(`places/${id}.json`)
            .then((r) => r.json() as Promise<PlaceRec[]>)
            .then((recs) => {
              const places = recs.map(toPlace);
              this.tiles.set(id, places);
              this.version++;
              this.loaded.push({
                places,
                x0: tx / n,
                y0: ty / n,
                x1: (tx + 1) / n,
                y1: (ty + 1) / n,
                stamp: this.version,
              });
              this.onChange();
            })
            .catch(() => this.tiles.delete(id));
        }
    }
  }

  /** Every loaded place inside the box that shows at this zoom. */
  visible(zoom: number, x0: number, y0: number, x1: number, y1: number) {
    const out: Place[] = [];
    const take = (list: Place[]) => {
      for (const p of list) if (p.minZoom <= zoom && p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1) out.push(p);
    };
    take(this.base);
    // Only the tiles that overlap the box: after a tour of the world, tens of thousands are loaded
    for (const t of this.loaded) if (t.x1 >= x0 && t.x0 <= x1 && t.y1 >= y0 && t.y0 <= y1) take(t.places);
    return out;
  }

  /**
   * The version at which the places inside a box last changed: a map tile drawn with them is out of
   * date only when a place tile over it arrives, not one on the other side of the world.
   */
  versionIn(x0: number, y0: number, x1: number, y1: number) {
    let v = 0;
    for (const t of this.loaded) if (t.stamp > v && t.x1 >= x0 && t.x0 <= x1 && t.y1 >= y0 && t.y0 <= y1) v = t.stamp;
    return v;
  }
}
