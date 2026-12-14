/**
 * The timetabled trains' and ferries' routes, laid by railWorker.ts and filled in here as they
 * arrive. Where workers aren't available (tests, tools) the routes are laid on this thread a few
 * at a time instead.
 */
import { FERRIES, SeaNet, type FerryLine } from "./ferries";
import type { Layer } from "./geometry";
import { RailNet, ROUTES, type LaidRoute, type Route, type Timetabled } from "./railways";
import type { RailBatch } from "./railWorker";

/** Routes laid so far, and whether they all are. */
export interface Laying<R extends Timetabled> {
  readonly laid: LaidRoute<R>[];
  readonly ready: boolean;
  /** Lay some more for up to `ms` (only when laying on this thread). */
  step(ms: number): void;
}

class Fed<R extends Timetabled> implements Laying<R> {
  laid: LaidRoute<R>[] = [];
  ready = false;
  step() {}
}

/** Start laying both nets. `urls` are the railway and coast files; `local` loads them here instead. */
export function layNets(
  urls: { rails: string; land: string } | null,
  local: () => Promise<[Layer, Layer]>
): { rail: Laying<Route>; sea: Promise<Laying<FerryLine>> } {
  if (urls && typeof Worker !== "undefined") {
    try {
      const worker = new Worker(new URL("./railWorker.ts", import.meta.url), { type: "module" });
      const rail = new Fed<Route>();
      const sea = new Fed<FerryLine>();
      worker.onmessage = (e: MessageEvent<RailBatch>) => {
        const { kind, laid, done } = e.data;
        if (kind === "rail") {
          for (const w of laid) rail.laid.push({ ...w, route: ROUTES[w.i] });
          rail.ready = done;
        } else {
          for (const w of laid) sea.laid.push({ ...w, route: FERRIES[w.i] });
          sea.ready = done;
          if (done) worker.terminate();
        }
      };
      worker.postMessage(urls);
      return { rail, sea: Promise.resolve(sea) };
    } catch {
      // fall through to laying here
    }
  }
  const both = local();
  const rail = new Lazy<Route>(both.then(([r]) => new RailNet(r)));
  const sea = both.then(([, land]) => new SeaNet(land) as Laying<FerryLine>);
  return { rail, sea };
}

/** A net laid on this thread once its data is in. */
class Lazy<R extends Timetabled> implements Laying<R> {
  private net: Laying<R> | null = null;
  constructor(p: Promise<Laying<R>>) {
    p.then((n) => (this.net = n)).catch(() => {});
  }
  get laid() {
    return this.net?.laid ?? [];
  }
  get ready() {
    return !!this.net?.ready;
  }
  step(ms: number) {
    this.net?.step(ms);
  }
}
