/**
 * OpenStreetMap detail streamed as you zoom: roads down to footpaths, railways and trams, rivers to
 * ditches, land use, airports and every building with its height, from OpenFreeMap's vector tiles
 * (OpenMapTiles schema, © OpenStreetMap contributors). Tiles are fetched and decoded in a worker,
 * for the zoom being looked at; zooming out lets the fine ones fall out of the cache again.
 */
import { parseLayer, type Layer } from "./geometry";
import { LOCAL_DATA } from "./local";
import { OSM_LAYERS, type OsmLayerName } from "./osmCodes";

/** OpenFreeMap's TileJSON, or the offline planet's when this PC has it. */
export const OSM_TILEJSON = LOCAL_DATA.osm ? "/local-data/osm/tiles.json" : "https://tiles.openfreemap.org/planet";
/** Map zoom from which OSM detail replaces the bundled roads and rails. */
export const OSM_FROM = 7;
/** Deepest zoom OpenFreeMap serves; deeper map tiles reuse it. */
export const OSM_MAX = 14;
const MAX_IN_FLIGHT = 6;
/** Decoded tiles kept at least; more when the view needs more (a big screen at zoom 12 – 13). */
const CACHE = 260;
/** A failed tile is asked for again after this long, and streaming pauses this long after a run of failures. */
const RETRY_MS = 30000;
/**
 * OpenMapTiles thins the buildings at zoom 13 (about two in three are kept, the small ones go):
 * a zoom-13 tile takes every footprint from its four zoom-14 children instead.
 */
const FULL = OSM_MAX - 1;
/**
 * The real built-up area, from the World Settlement Footprint 2019 (DLR, 10 m from Sentinel-1 and
 * -2, CC BY 4.0): one image per tile, where each pixel's opacity is the share of it built over.
 * At zoom 10 – 12 the tiles carry no buildings at all and it places the houses; at 13 and 14 (and
 * deeper, from the zoom-14 image at the footprint's own 10 m) it says where the buildings OSM has
 * not mapped yet stand.
 */
export const BUILT_FROM = 10;
export const BUILT_TO = 14;
/** Pixels across the footprint image of a tile: 10 m a pixel at zoom 14. */
const builtSize = (z: number) => (z >= 14 ? 256 : 128);
const WSF_WMS =
  (LOCAL_DATA.wsf ? "/local-data/wsf" : "https://geoservice.dlr.de/eoc/land/wms") +
  "?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS=WSF_2019&STYLES=" +
  "&CRS=EPSG:3857&FORMAT=image/png&TRANSPARENT=true";
const WSF_IN_FLIGHT = 4;
const R = 20037508.342789244;

/** A name from the tile, placed in Mercator units. */
export interface OsmLabel {
  x: number;
  y: number;
  name: string;
  kind: number;
  rank: number;
  /** A station's type (STATION): which trains stop there. */
  sub?: number;
}

export type OsmTile = Record<OsmLayerName, Layer> & {
  z: number;
  x: number;
  y: number;
  labels: OsmLabel[];
  /** The packed layers as they arrived, to hand to the tile workers. */
  raw?: Record<OsmLayerName, ArrayBuffer>;
  /** Cache key for the workers: it changes as the footprints or the built-up area come in. */
  key?: string;
  /** Every building, from the four tiles a zoom deeper (zoom-13 tiles). */
  full?: boolean;
  /** Share of each art pixel built over (0 – 255, art × art), from the settlement footprint. */
  built?: Uint8Array;
  /** The average building height (metres) on a HEIGHTS_GRID² grid over the tile, where known. */
  heights?: Uint8Array;
  /** How many neighbouring tiles lent it their tall buildings (see withNeighbours). */
  near?: number;
};

/**
 * How complete a tile is: 0 none, then one more for the full footprints, the built-up area and
 * each neighbour whose tall buildings it has.
 */
export const osmLevel = (t: OsmTile | null | undefined) =>
  t ? 1 + (t.full ? 1 : 0) + (t.built ? 1 : 0) + (t.near ?? 0) : 0;

/**
 * The neighbours whose tall buildings reach into a tile: a tower's raised roof leans north into
 * the tile above it, and shadows fall to the south-east, from the tiles north and west of it.
 */
export const NEAR_TILES: readonly [number, number][] = [
  [0, 1],
  [0, -1],
  [-1, 0],
  [-1, -1],
];
/** Buildings this tall (decimetres) or taller come along, from this far (tile units) past the edge. */
const NEAR_MIN_DM = 150;
const NEAR_REACH = 0.25;

/**
 * A tile's building layer with the tall buildings of its neighbours added after its own (so its
 * own keep their places), in its tile units: `parts[k].dx` and `.dy` say where each one lies.
 */
export function withNeighbours(own: ArrayBuffer, parts: { buf: ArrayBuffer; dx: number; dy: number }[]) {
  type F = { attr: number; more: number; rings: Float32Array[] };
  const read = (buf: ArrayBuffer, dx: number, dy: number, keep: (f: F) => boolean, out: F[]) => {
    const [nf, nr, nfl] = new Uint32Array(buf, 0, 3);
    const words = 3 + nf * 2 + nr;
    const u = new Uint32Array(buf, 0, words);
    const c = new Float32Array(buf, words * 4, nfl);
    const more = buf.byteLength >= (words + nfl + nf) * 4 ? new Uint32Array(buf, (words + nfl) * 4, nf) : null;
    let ro = 3 + nf * 2;
    let co = 0;
    for (let f = 0; f < nf; f++) {
      const rings: Float32Array[] = [];
      for (let r = 0; r < u[4 + f * 2]; r++) {
        const n = u[ro++] * 2;
        const ring = c.slice(co, co + n);
        co += n;
        if (dx || dy)
          for (let i = 0; i < n; i += 2) {
            ring[i] += dx;
            ring[i + 1] += dy;
          }
        rings.push(ring);
      }
      const feat = { attr: u[3 + f * 2], more: more ? more[f] : 0, rings };
      if (keep(feat)) out.push(feat);
    }
  };
  const feats: F[] = [];
  read(own, 0, 0, () => true, feats);
  const ownCount = feats.length;
  for (const p of parts)
    read(
      p.buf,
      p.dx,
      p.dy,
      (f) => {
        if ((f.attr & 0xffff) < NEAR_MIN_DM) return false;
        // Close enough to the tile for its roof or its shadow to reach in
        let x0 = Infinity;
        let y0 = Infinity;
        let x1 = -Infinity;
        let y1 = -Infinity;
        for (const r of f.rings)
          for (let i = 0; i < r.length; i += 2) {
            x0 = Math.min(x0, r[i]);
            x1 = Math.max(x1, r[i]);
            y0 = Math.min(y0, r[i + 1]);
            y1 = Math.max(y1, r[i + 1]);
          }
        return x1 > -NEAR_REACH && x0 < 1 + NEAR_REACH && y1 > -NEAR_REACH && y0 < 1 + NEAR_REACH;
      },
      feats
    );
  if (feats.length === ownCount) return own;
  let nr = 0;
  let nfl = 0;
  for (const f of feats) {
    nr += f.rings.length;
    for (const r of f.rings) nfl += r.length;
  }
  const words = 3 + feats.length * 2 + nr;
  const out = new ArrayBuffer((words + nfl + feats.length) * 4);
  const u = new Uint32Array(out, 0, words);
  const c = new Float32Array(out, words * 4, nfl);
  const more = new Uint32Array(out, (words + nfl) * 4, feats.length);
  u.set([feats.length, nr, nfl]);
  let w = 3;
  for (const f of feats) {
    u[w++] = f.attr;
    u[w++] = f.rings.length;
  }
  let co = 0;
  feats.forEach((f, k) => {
    more[k] = f.more;
    for (const r of f.rings) {
      u[w++] = r.length / 2;
      c.set(r, co);
      co += r.length;
    }
  });
  return out;
}

/**
 * Join the building layers of a tile's four children into one in the parent's tile units
 * (parts[k].dx and .dy say which quarter each came from).
 */
export function mergeBuildings(parts: { buf: ArrayBuffer; dx: number; dy: number }[]): ArrayBuffer {
  let nf = 0;
  let nr = 0;
  let nfl = 0;
  // (the roofs' second words come along if any child has them; 0 for the others)
  let more = false;
  for (const p of parts) {
    const h = new Uint32Array(p.buf, 0, 3);
    nf += h[0];
    nr += h[1];
    nfl += h[2];
    if (p.buf.byteLength >= (3 + h[0] * 3 + h[1] + h[2]) * 4 && h[0]) more = true;
  }
  const words = 3 + nf * 2 + nr;
  const out = new ArrayBuffer((words + nfl + (more ? nf : 0)) * 4);
  const extra = more ? new Uint32Array(out, (words + nfl) * 4, nf) : null;
  let eo = 0;
  const u = new Uint32Array(out, 0, words);
  const c = new Float32Array(out, words * 4, nfl);
  u.set([nf, nr, nfl]);
  let fo = 3;
  let ro = 3 + nf * 2;
  let co = 0;
  for (const p of parts) {
    const [pf, pr, pfl] = new Uint32Array(p.buf, 0, 3);
    const pw = 3 + pf * 2 + pr;
    const pu = new Uint32Array(p.buf, 0, pw);
    u.set(pu.subarray(3, 3 + pf * 2), fo);
    u.set(pu.subarray(3 + pf * 2), ro);
    fo += pf * 2;
    ro += pr;
    const pc = new Float32Array(p.buf, pw * 4, pfl);
    if (extra && p.buf.byteLength >= (pw + pfl + pf) * 4) extra.set(new Uint32Array(p.buf, (pw + pfl) * 4, pf), eo);
    eo += pf;
    for (let i = 0; i < pfl; i += 2) {
      c[co + i] = (pc[i] + p.dx) / 2;
      c[co + i + 1] = (pc[i + 1] + p.dy) / 2;
    }
    co += pfl;
  }
  return out;
}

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
  heights?: Uint8Array;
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
  /** After a run of failures (offline) nothing is asked for until then; failed tiles wait before another try. */
  private pausedUntil = 0;
  private failedAt = new Map<string, number>();
  private worker: Worker | null = null;
  /** Zoom-13 tiles with their children's footprints merged in. */
  private full = new Map<string, OsmTile>();
  /** Zoom-14 tiles with their neighbours' tall buildings, and what they were made from. */
  private near = new Map<string, { base: OsmTile; mask: number; built?: Uint8Array; tile: OsmTile }>();
  private wsfQueue: OsmTile[] = [];
  private wsfBusy = 0;
  private wsfFailures = 0;
  private wsfPausedUntil = 0;
  /** Tiles whose built-up area has been asked for, and the tiles the view draws from. */
  private wsfAsked = new WeakSet<OsmTile>();
  private wantBuilt = new Set<string>();
  /** Tiles asked for since the last resetQueue, and the most any frame has asked for lately. */
  private asked = 0;
  private need = 0;
  /** False for good only without a worker; a pause after failures ends by itself. */
  private off = false;
  get enabled() {
    return !this.off && Date.now() >= this.pausedUntil;
  }

  constructor(private makeWorker: () => Worker | null = defaultWorker) {}

  /** The decoded tile for map tile (z, x, y), if it has arrived. */
  get(z: number, x: number, y: number): OsmTile | null {
    const t = osmTileFor(z, x, y);
    if (!t) return null;
    const v = this.loaded(t.z, t.x, t.y);
    if (!v) return null;
    if (t.z === FULL) return this.merged(v) ?? v;
    return t.z === OSM_MAX && z >= OSM_MAX ? this.neighboured(v) : v;
  }

  /** A zoom-14 tile with the tall buildings of the neighbours that have arrived (withNeighbours). */
  private neighboured(base: OsmTile) {
    if (!base.raw) return base;
    const n = 2 ** base.z;
    const parts: { buf: ArrayBuffer; dx: number; dy: number }[] = [];
    let mask = 0;
    NEAR_TILES.forEach(([dx, dy], i) => {
      const c = this.loaded(base.z, (((base.x + dx) % n) + n) % n, base.y + dy);
      if (c?.raw) {
        parts.push({ buf: c.raw.building, dx, dy });
        mask |= 1 << i;
      }
    });
    const k = keyOf(base.z, base.x, base.y);
    const have = this.near.get(k);
    if (have && have.base === base && have.mask === mask && have.built === base.built) return have.tile;
    let tile = base;
    if (mask) {
      const building = withNeighbours(base.raw.building, parts);
      if (building !== base.raw.building)
        tile = {
          ...base,
          key: (base.key ?? k) + "n" + mask,
          near: parts.length,
          raw: { ...base.raw, building },
          building: parseLayer(building, { ox: base.x / n, oy: base.y / n, k: 1 / n }),
        };
    }
    this.near.set(k, { base, mask, built: base.built, tile });
    return tile;
  }

  private loaded(z: number, x: number, y: number) {
    const k = keyOf(z, x, y);
    const v = this.tiles.get(k);
    if (v && v !== "loading" && v !== "failed") {
      this.used.set(k, this.tick);
      return v;
    }
    return null;
  }

  /** A zoom-13 tile with every footprint of its four children, once they have all arrived. */
  private merged(base: OsmTile) {
    const k = keyOf(base.z, base.x, base.y);
    const kids: { buf: ArrayBuffer; dx: number; dy: number }[] = [];
    for (let dy = 0; dy < 2; dy++)
      for (let dx = 0; dx < 2; dx++) {
        const c = this.loaded(base.z + 1, base.x * 2 + dx, base.y * 2 + dy);
        if (c?.raw) kids.push({ buf: c.raw.building, dx, dy });
      }
    const have = this.full.get(k);
    if (have) {
      // The built-up area may arrive after the footprints were merged
      if (base.built && !have.built) {
        have.built = base.built;
        have.key = k + "fw";
      }
      return have;
    }
    if (kids.length < 4 || !base.raw) return null;
    const building = mergeBuildings(kids);
    const n = 2 ** base.z;
    const tile: OsmTile = {
      ...base,
      key: k + (base.built ? "fw" : "f"),
      full: true,
      raw: { ...base.raw, building },
      building: parseLayer(building, { ox: base.x / n, oy: base.y / n, k: 1 / n }),
    };
    this.full.set(k, tile);
    return tile;
  }

  /**
   * Whether the tile map tile (z, x, y) draws from is queued or on its way (for a zoom-13 tile, also
   * the four children that lend it their footprints).
   */
  waiting(z: number, x: number, y: number) {
    const t = osmTileFor(z, x, y);
    if (!t || !this.enabled) return false;
    if (this.tiles.get(keyOf(t.z, t.x, t.y)) === "loading") return true;
    if (t.z !== FULL || this.full.has(keyOf(t.z, t.x, t.y))) return false;
    for (let dy = 0; dy < 2; dy++)
      for (let dx = 0; dx < 2; dx++)
        if (this.tiles.get(keyOf(t.z + 1, t.x * 2 + dx, t.y * 2 + dy)) === "loading") return true;
    return false;
  }

  /** Ask for the tile map tile (z, x, y) draws from; the latest requests go first. */
  request(z: number, x: number, y: number) {
    if (!this.enabled) return;
    const t = osmTileFor(z, x, y);
    if (!t) return;
    this.asked += t.z === FULL ? 5 : 1;
    // The four children first: the queue serves the newest first, so the tile itself comes before
    if (t.z === FULL)
      for (let dy = 1; dy >= 0; dy--) for (let dx = 1; dx >= 0; dx--) this.ask(t.z + 1, t.x * 2 + dx, t.y * 2 + dy);
    // Close in, the neighbours whose towers lean in (their raised roofs, their walls) come too, so
    // a skyscraper just past the edge of what is loaded is not cut off at the tile's edge
    if (t.z === OSM_MAX && z >= OSM_MAX) {
      const n = 2 ** t.z;
      for (const [dx, dy] of NEAR_TILES)
        if (t.y + dy >= 0 && t.y + dy < n) this.ask(t.z, (((t.x + dx) % n) + n) % n, t.y + dy);
    }
    this.ask(t.z, t.x, t.y);
    // The built-up area only for tiles drawn from (not the children lending a zoom-13 tile their
    // footprints), and once each
    const k = keyOf(t.z, t.x, t.y);
    this.wantBuilt.add(k);
    const have = this.tiles.get(k);
    if (have && have !== "loading" && have !== "failed") this.askBuilt(have);
  }

  private askBuilt(tile: OsmTile) {
    if (!this.worker || tile.built || tile.z < BUILT_FROM || tile.z > BUILT_TO) return;
    // After a run of failures, a pause before the built-up area is tried again
    if (this.wsfFailures >= 10) {
      if (Date.now() < this.wsfPausedUntil) return;
      this.wsfFailures = 0;
    }
    const k = keyOf(tile.z, tile.x, tile.y);
    if (!this.wantBuilt.has(k) || this.wsfAsked.has(tile)) return;
    this.wsfAsked.add(tile);
    this.wsfQueue.push(tile);
    // Panning on leaves old requests behind: the newest go first and the oldest are dropped
    if (this.wsfQueue.length > 48) this.wsfAsked.delete(this.wsfQueue.shift()!);
    this.pumpWsf();
  }

  private ask(z: number, x: number, y: number) {
    const t = { z, x, y };
    const k = keyOf(z, x, y);
    const have = this.tiles.get(k);
    if (have) {
      if (have !== "loading" && have !== "failed") this.used.set(k, this.tick);
      return;
    }
    const failed = this.failedAt.get(k);
    if (failed !== undefined) {
      if (Date.now() - failed < RETRY_MS) return;
      this.failedAt.delete(k);
    }
    this.tiles.set(k, "loading");
    this.queue.push({ ...t, k });
    this.pump();
  }

  /** Drop queued requests the view no longer needs (once per frame, before new requests). */
  resetQueue() {
    this.tick++;
    // Room for what the view needs and as much again, so panning back finds its tiles still here
    this.need = Math.max(this.asked, Math.floor(this.need * 0.999));
    this.asked = 0;
    for (const q of this.queue) {
      this.tiles.delete(q.k);
      // Asked for again next frame if still wanted
      this.wantBuilt.delete(q.k);
    }
    this.queue = [];
  }

  /** Accept a decoded tile (from the worker, or directly in tests). */
  accept(
    z: number,
    x: number,
    y: number,
    layers: Record<OsmLayerName, ArrayBuffer>,
    labels: OsmLabel[] = [],
    heights?: Uint8Array
  ) {
    const tile = { z, x, y, raw: layers, heights } as OsmTile;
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
    // Live only (tests hand tiles in directly): the built-up area
    this.askBuilt(tile);
  }

  private pumpWsf() {
    while (this.wsfBusy < WSF_IN_FLIGHT && this.wsfQueue.length) {
      const tile = this.wsfQueue.pop()!;
      if (this.tiles.get(keyOf(tile.z, tile.x, tile.y)) !== tile) continue;
      this.wsfBusy++;
      void loadBuilt(tile.z, tile.x, tile.y).then(
        (built) => {
          this.wsfBusy--;
          this.wsfFailures = 0;
          tile.built = built;
          tile.key = keyOf(tile.z, tile.x, tile.y) + "w";
          this.version++;
          this.onChange();
          this.pumpWsf();
        },
        () => {
          this.wsfBusy--;
          if (++this.wsfFailures === 10) this.wsfPausedUntil = Date.now() + RETRY_MS;
          this.wsfAsked.delete(tile);
          this.pumpWsf();
        }
      );
    }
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
      this.pausedUntil = Date.now() + RETRY_MS;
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
        this.off = true;
        return;
      }
      this.worker.onmessage = (e: MessageEvent<Reply>) => this.onReply(e.data);
    }
    while (this.pending.size < MAX_IN_FLIGHT && this.queue.length) {
      const q = this.queue.pop()!;
      const id = this.nextId++;
      this.pending.set(id, q);
      const url = this.template.replace("{z}", String(q.z)).replace("{x}", String(q.x)).replace("{y}", String(q.y));
      // The deepest tiles also take Overture's buildings OSM lacks (zoom 13 merges them from these)
      const extra =
        LOCAL_DATA.overture && q.z === OSM_MAX ? `/local-data/overture/${q.z}/${q.x}/${q.y}.mvt` : undefined;
      // and the average building heights, for the buildings with none mapped
      const heights =
        LOCAL_DATA.heights && q.z === OSM_MAX ? `/local-data/heights/${q.z}/${q.x}/${q.y}.bin` : undefined;
      this.worker.postMessage({ id, url, z: q.z, x: q.x, y: q.y, extra, heights });
    }
  }

  private onReply(r: Reply) {
    const q = this.pending.get(r.id);
    this.pending.delete(r.id);
    if (q) {
      if (r.layers) {
        this.failures = 0;
        this.accept(q.z, q.x, q.y, r.layers, r.labels, r.heights);
      } else {
        // Tried again later; offline or blocked, a pause (the bundled data carries on meanwhile)
        this.tiles.delete(q.k);
        if (this.failedAt.size > 4096) this.failedAt.clear();
        this.failedAt.set(q.k, Date.now());
        if (++this.failures >= 10) {
          this.failures = 0;
          this.pausedUntil = Date.now() + RETRY_MS;
        }
      }
    }
    this.pump();
  }

  private trim() {
    const loaded = [...this.tiles.entries()].filter(([, v]) => v !== "loading" && v !== "failed");
    const keep = Math.max(CACHE, this.need * 2);
    if (loaded.length <= keep) return;
    loaded
      .map(([k]) => k)
      .sort((a, b) => (this.used.get(a) ?? 0) - (this.used.get(b) ?? 0))
      .slice(0, loaded.length - keep)
      .forEach((k) => {
        this.tiles.delete(k);
        this.used.delete(k);
        this.full.delete(k);
        this.near.delete(k);
        this.wantBuilt.delete(k);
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

/** The settlement footprint over tile (z, x, y): the opacity of each of its pixels (see builtSize). */
async function loadBuilt(z: number, x: number, y: number) {
  const n = 2 ** z;
  const x0 = -R + (2 * R * x) / n;
  const y1 = R - (2 * R * y) / n;
  const size = (2 * R) / n;
  const bbox = [x0, y1 - size, x0 + size, y1].map((v) => v.toFixed(2)).join(",");
  const n2 = builtSize(z);
  const res = await fetch(`${WSF_WMS}&WIDTH=${n2}&HEIGHT=${n2}&BBOX=${bbox}`);
  if (!res.ok || !(res.headers.get("content-type") ?? "").startsWith("image/")) throw new Error("no image");
  const bmp = await createImageBitmap(await res.blob());
  const cv = new OffscreenCanvas(n2, n2);
  const ctx = cv.getContext("2d")!;
  ctx.drawImage(bmp, 0, 0, n2, n2);
  const px = ctx.getImageData(0, 0, n2, n2).data;
  const raw = new Uint8Array(n2 * n2);
  for (let i = 0; i < raw.length; i++) raw[i] = px[i * 4 + 3];
  // Coarser than the footprint's own 10 m each pixel is one sample of it, built or not: a speckle
  // of dots over a suburb. The share of the pixels round about says how built up the ground is.
  return z >= 14 ? raw : spread(raw, n2, z >= 12 ? 2 : 1);
}

/** Box blur of an n × n image, radius r (summed-area table). */
export function spread(img: Uint8Array, n: number, r: number) {
  const sat = new Float64Array((n + 1) * (n + 1));
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++)
      sat[(j + 1) * (n + 1) + i + 1] =
        img[j * n + i] + sat[j * (n + 1) + i + 1] + sat[(j + 1) * (n + 1) + i] - sat[j * (n + 1) + i];
  const out = new Uint8Array(n * n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const x0 = Math.max(0, i - r);
      const y0 = Math.max(0, j - r);
      const x1 = Math.min(n, i + r + 1);
      const y1 = Math.min(n, j + r + 1);
      const sum = sat[y1 * (n + 1) + x1] - sat[y0 * (n + 1) + x1] - sat[y1 * (n + 1) + x0] + sat[y0 * (n + 1) + x0];
      out[j * n + i] = Math.round(sum / ((x1 - x0) * (y1 - y0)));
    }
  return out;
}

function defaultWorker() {
  try {
    return new Worker(new URL("./osmWorker.ts", import.meta.url), { type: "module" });
  } catch {
    return null;
  }
}
