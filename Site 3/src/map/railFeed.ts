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

/** Filled in by the worker, or (should it fail) laid on this thread after all. */
class Fed<R extends Timetabled> implements Laying<R> {
  private own: LaidRoute<R>[] = [];
  private done = false;
  private instead: Laying<R> | null = null;
  get laid() {
    return this.instead ? this.instead.laid : this.own;
  }
  get ready() {
    return this.instead ? this.instead.ready : this.done;
  }
  add(laid: LaidRoute<R>[], done: boolean) {
    for (const l of laid) this.own.push(l);
    this.done = done;
  }
  fallBack(net: Laying<R>) {
    if (!this.done) this.instead = net;
  }
  step(ms: number) {
    this.instead?.step(ms);
  }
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
      // A worker that fails (its data didn't load, say): whatever isn't laid yet is laid here
      let failed = false;
      const fail = () => {
        if (failed) return;
        failed = true;
        worker.terminate();
        const both = local();
        rail.fallBack(new Lazy<Route>(both.then(([r]) => new RailNet(r))));
        sea.fallBack(new Lazy<FerryLine>(both.then(([, land]) => new SeaNet(land) as Laying<FerryLine>)));
      };
      worker.onerror = fail;
      worker.onmessage = (e: MessageEvent<RailBatch>) => {
        const { kind, laid, done } = e.data;
        if (kind === "error") fail();
        else if (kind === "rail")
          rail.add(
            laid.map((w) => ({ ...w, route: ROUTES[w.i] })),
            done
          );
        else {
          sea.add(
            laid.map((w) => ({ ...w, route: FERRIES[w.i] })),
            done
          );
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
