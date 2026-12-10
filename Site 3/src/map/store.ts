/** Loads map data on demand: meta and terrain up front, each level of detail when the zoom first needs it. */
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
  onChange: () => void = () => {};

  /** Night lights on the terrain grid (0 dark – 255 brightest), and names of seas, rivers, regions… */
  lights: Uint8Array | null = null;
  labels: LabelRec[] = [];

  constructor(
    readonly meta: Meta,
    readonly terrain: Terrain,
    private fetcher: Fetcher
  ) {
    this.lodState = meta.lods.map(() => "idle");
  }

  static async load(base: string, fetcher: Fetcher = (p) => fetch(base + p)) {
    const meta = (await (await fetcher("meta.json")).json()) as Meta;
    const cells = await inflate(await (await fetcher("terrain.bin")).arrayBuffer());
    const data = new MapData(meta, makeTerrain(meta.terrain, cells), fetcher);
    await data.ensureLod(0);
    // Lights and labels are extras: the map works without them while they load
    fetcher("lights.bin")
      .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(String(r.status)))))
      .then(inflate)
      .then((l) => {
        if (l.length !== cells.length) return;
        data.lights = l;
        data.version++;
        data.onChange();
      })
      .catch(() => {});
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

  /** The best level of detail at or below `lod` that has finished loading. */
  readyLod(lod: number) {
    for (let i = lod; i > 0; i--) if (this.lodState[i] === "ready") return i;
    return 0;
  }

  hasLayer(name: LayerName, lod: number) {
    const only = this.meta.layers[name];
    return !only || only.includes(lod);
  }

  layer(name: LayerName, lod: number): Layer | undefined {
    return this.layers.get(`${name}-${lod}`);
  }

  async ensureLod(lod: number) {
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
              this.tiles.set(id, recs.map(toPlace));
              this.version++;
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
    for (const t of this.tiles.values()) if (t !== "loading") take(t);
    return out;
  }
}
