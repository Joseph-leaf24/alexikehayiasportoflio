/**
 * A pool of tile-drawing workers (tileWorker.ts). The page asks for a tile and gets its pixels back
 * a moment later, drawn on another core, so panning and zooming never wait for a dense city.
 * Each worker is sent a streamed OpenStreetMap tile once and keeps it.
 */
import type { OsmTile } from "./osm";
import type { RenderReply, RenderRequest, SharedData } from "./tileWorker";

interface Slot {
  worker: Worker;
  ready: boolean;
  busy: number;
  /** Streamed tiles this worker already has. */
  osm: Set<string>;
}

/** osmLevel: how complete the OSM tile was when the job was made (it may fill in while drawing). */
export type TileJob = Omit<RenderRequest, "type" | "id" | "osmKey"> & { osm: OsmTile | null; osmLevel: number };

/**
 * OpenStreetMap tiles each worker keeps (the pool tracks the same count of those it has sent):
 * enough for a few screens, as tiles go to the worker that already holds theirs.
 */
export const WORKER_OSM_CACHE = 48;

/** Tiles each worker may be drawing at once. */
const PER_WORKER = 2;

export class TilePool {
  private slots: Slot[] = [];
  private waiting = new Map<number, { resolve: (r: RenderReply) => void; slot: Slot }>();
  private nextId = 1;
  onReady: () => void = () => {};

  /** `shared`: what the page has loaded already, copied to each worker so it starts at once. */
  constructor(base: string, size = TilePool.defaultSize(), shared?: SharedData) {
    for (let i = 0; i < size; i++) {
      let worker: Worker;
      try {
        worker = new Worker(new URL("./tileWorker.ts", import.meta.url), { type: "module" });
      } catch {
        break;
      }
      const slot: Slot = { worker, ready: false, busy: 0, osm: new Set() };
      worker.onmessage = (e: MessageEvent<RenderReply & { type?: string }>) => {
        const m = e.data;
        if (m.type === "ready") {
          slot.ready = true;
          this.onReady();
        } else if (m.type === "failed") slot.ready = false;
        else this.reply(m);
      };
      worker.postMessage({ type: "init", base, shared });
      this.slots.push(slot);
    }
  }

  /** One worker per spare core: two to four of them, six on a machine with 12 cores or more. */
  static defaultSize() {
    const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
    return Math.max(2, Math.min(cores >= 12 ? 6 : 4, cores - 1));
  }

  /** Whether any worker is ready to draw. */
  get ready() {
    return this.slots.some((s) => s.ready);
  }

  /** Whether a job can be taken now. */
  get hasRoom() {
    return this.slots.some((s) => s.ready && s.busy < PER_WORKER);
  }

  /**
   * Draw a tile on a worker that already holds its OpenStreetMap tile, if one has room, else on the
   * least busy; null when every worker is busy. Close up a dozen map tiles share one OSM tile
   * (about a megabyte decoded): sent to one worker, it is copied and parsed once, not once a worker.
   */
  render(job: TileJob): Promise<RenderReply> | null {
    const free = this.slots.filter((s) => s.ready && s.busy < PER_WORKER);
    if (!free.length) return null;
    const osmKey = job.osm ? (job.osm.key ?? `${job.osm.z}/${job.osm.x}/${job.osm.y}`) : null;
    const slot = (osmKey !== null && free.find((s) => s.osm.has(osmKey))) || free.sort((a, b) => a.busy - b.busy)[0];
    if (job.osm && osmKey !== null) {
      if (!slot.osm.has(osmKey) && job.osm.raw) {
        slot.worker.postMessage({
          type: "osm",
          key: osmKey,
          z: job.osm.z,
          x: job.osm.x,
          y: job.osm.y,
          layers: job.osm.raw,
          labels: job.osm.labels,
          full: job.osm.full,
          built: job.osm.built,
          heights: job.osm.heights,
        });
        slot.osm.add(osmKey);
        if (slot.osm.size > WORKER_OSM_CACHE) slot.osm.delete(slot.osm.values().next().value!);
      }
    }
    const id = this.nextId++;
    const { osm: _osm, ...rest } = job;
    void _osm;
    const req: RenderRequest = { ...rest, type: "render", id, osmKey };
    slot.busy++;
    return new Promise((resolve) => {
      this.waiting.set(id, { resolve, slot });
      slot.worker.postMessage(req, req.relief ? [req.relief.buffer] : []);
    });
  }

  private reply(r: RenderReply) {
    const w = this.waiting.get(r.id);
    if (!w) return;
    this.waiting.delete(r.id);
    w.slot.busy--;
    w.resolve(r);
  }

  destroy() {
    for (const s of this.slots) s.worker.terminate();
    this.slots = [];
  }
}
