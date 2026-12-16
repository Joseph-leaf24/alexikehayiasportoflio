/**
 * A tile-drawing worker: keeps its own copy of the map data, the true-colour raster and the
 * streamed OpenStreetMap tiles it has been sent, and draws tiles on request, so the page never
 * stalls while a dense city fills in. Several run side by side (see tilePool.ts).
 */
import { ColourStore, type ColourInfo, type Raster } from "./colour";
import { parseLayer } from "./geometry";
import type { OsmLabel, OsmTile } from "./osm";
import { OSM_LAYERS, type OsmLayerName } from "./osmCodes";
import { renderTile } from "./render";
import type { StyleName } from "./palette";
import { MapData } from "./store";
import { WORKER_OSM_CACHE } from "./tilePool";
import type { Meta, Place } from "./types";

/**
 * What the page has already loaded and decoded, handed to each worker at its start (copied), so
 * it need not fetch, inflate and decode the same files again.
 */
export interface SharedData {
  meta: Meta;
  terrain: Uint8Array;
  lights: Uint8Array | null;
  colour: { info: ColourInfo; overview: Raster } | null;
}

export interface RenderRequest {
  type: "render";
  id: number;
  z: number;
  x: number;
  y: number;
  lod: number;
  style: StyleName;
  towns: Place[];
  /** Landfill outlines reaching into the tile (Mercator x, y pairs), from LANDFILL_ZOOM. */
  landfills: Float32Array[] | null;
  osmKey: string | null;
  colourLevel: number;
  relief: Float32Array | null;
  winter: number;
  month: number;
  wantNight: boolean;
}

export interface OsmMessage {
  type: "osm";
  key: string;
  z: number;
  x: number;
  y: number;
  layers: Record<OsmLayerName, ArrayBuffer>;
  labels: OsmLabel[];
  full?: boolean;
  built?: Uint8Array;
  heights?: Uint8Array;
}

export interface RenderReply {
  id: number;
  day?: Uint32Array;
  night?: Uint32Array | null;
  feat?: Uint16Array;
  /** Whether the city-lights raster was in when the night pixels were drawn. */
  lit?: boolean;
  error?: string;
}

let data: MapData | null = null;
let colour: ColourStore | null = null;
let ready: Promise<void> | null = null;
const osmTiles = new Map<string, OsmTile>();

const post = (msg: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(msg, transfer);

async function init(base: string, shared?: SharedData) {
  const [d, c] = await Promise.all([
    shared
      ? MapData.fromParts(base, shared.meta, shared.terrain, shared.lights, undefined, { labels: false })
      : MapData.load(base, undefined, { labels: false }),
    shared?.colour
      ? ColourStore.fromOverview(shared.colour.info, shared.colour.overview, base)
      : ColourStore.load(base),
  ]);
  data = d;
  colour = c;
}

function acceptOsm(m: OsmMessage) {
  const n = 2 ** m.z;
  const origin = { ox: m.x / n, oy: m.y / n, k: 1 / n };
  const tile = {
    z: m.z,
    x: m.x,
    y: m.y,
    labels: m.labels,
    full: m.full,
    built: m.built,
    heights: m.heights,
  } as OsmTile;
  for (const name of OSM_LAYERS) tile[name] = parseLayer(m.layers[name], origin);
  osmTiles.set(m.key, tile);
  // Keep the cache bounded: the oldest go first
  if (osmTiles.size > WORKER_OSM_CACHE) osmTiles.delete(osmTiles.keys().next().value!);
}

async function render(r: RenderRequest) {
  // Taken now: while the waits below run, the next job's OSM tile could push this one out of the cache
  const osm = r.osmKey ? (osmTiles.get(r.osmKey) ?? null) : null;
  await ready;
  const d = data!;
  const tn = 2 ** r.z;
  await d.ensureLod(r.lod, (r.x + 0.5) / tn, (r.y + 0.5) / tn);
  let sampler: ((x: number, y: number) => number) | null = null;
  let px = 0;
  if (r.colourLevel && colour?.info) {
    const n = 2 ** r.z;
    // Wait (briefly) for the same 8K chunks the page has, so the tile matches what it expects
    const detail = r.colourLevel === 2 && (await colour.whenReady(r.x / n, r.y / n, (r.x + 1) / n, (r.y + 1) / n));
    sampler = colour.sampler(detail);
    px = colour.pixelSize(detail);
  }
  const art = d.meta.art;
  const day = new Uint32Array(art * art);
  const night = r.wantNight ? new Uint32Array(art * art) : null;
  const feat = new Uint16Array(art * art);
  renderTile(
    d,
    r.z,
    r.x,
    r.y,
    r.lod,
    {
      style: r.style,
      places: r.towns,
      landfills: r.landfills,
      osm,
      colour: sampler ? { at: sampler, px } : null,
      relief: r.relief,
      winter: r.winter,
      month: r.month,
    },
    day,
    night,
    feat
  );
  const reply: RenderReply = { id: r.id, day, night, feat, lit: d.lights !== null };
  post(reply, [day.buffer, feat.buffer, ...(night ? [night.buffer] : [])]);
}

type Incoming = { type: "init"; base: string; shared?: SharedData } | RenderRequest | OsmMessage;

// Only when running as a worker (tests import nothing from here)
const scope = globalThis as unknown as { WorkerGlobalScope?: unknown };
if (typeof scope.WorkerGlobalScope !== "undefined") {
  (self as unknown as { onmessage: (e: MessageEvent<Incoming>) => void }).onmessage = (e) => {
    const m = e.data;
    if (m.type === "init") {
      ready = init(m.base, m.shared).then(
        () => post({ type: "ready" }),
        (err: unknown) => post({ type: "failed", error: String(err) })
      );
    } else if (m.type === "osm") acceptOsm(m);
    else render(m).catch((err: unknown) => post({ id: m.id, error: String(err) } satisfies RenderReply));
  };
}
