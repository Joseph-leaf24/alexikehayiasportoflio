/**
 * Lays the timetabled trains' and ferries' routes off the page's thread: building the world's
 * railway graph and routing a thousand services takes seconds, which would otherwise stall
 * zooming. Routes go back in batches as they are laid (see railFeed.ts).
 */
import { FERRIES, SeaNet } from "./ferries";
import { parseLayer } from "./geometry";
import { RailNet, ROUTES, type LaidRoute } from "./railways";
import type { Timetabled } from "./railways";

/** A laid route as sent to the page: its route by index into ROUTES or FERRIES. */
export type WireRoute = Omit<LaidRoute<Timetabled>, "route"> & { i: number };

export interface RailBatch {
  /** "error": the data didn't load, nothing more will come. */
  kind: "rail" | "sea" | "error";
  laid: WireRoute[];
  done: boolean;
}

const load = async (url: string) => {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return parseLayer(await res.arrayBuffer());
};

function send(kind: RailBatch["kind"], laid: LaidRoute<Timetabled>[], from: number, done: boolean) {
  const out: WireRoute[] = laid.slice(from).map((l, k) => {
    const { route: _route, ...rest } = l;
    void _route;
    return { ...rest, i: from + k };
  });
  const transfer = out.flatMap((w) => [w.pts.buffer, w.cum.buffer]);
  postMessage({ kind, laid: out, done } satisfies RailBatch, { transfer });
}

/** Lay a whole net, sending what is laid every 40 ms or so. */
function run(kind: RailBatch["kind"], net: { laid: LaidRoute<Timetabled>[]; ready: boolean; step(ms: number): void }) {
  let sent = 0;
  while (!net.ready) {
    net.step(40);
    send(kind, net.laid, sent, net.ready);
    sent = net.laid.length;
  }
  if (!sent) send(kind, net.laid, 0, true);
}

self.onmessage = async (e: MessageEvent<{ rails: string; land: string }>) => {
  const { rails, land } = e.data;
  try {
    const coast = load(land);
    // Not left unhandled while the railways are laid
    coast.catch(() => {});
    run("rail", new RailNet(await load(rails), ROUTES));
    run("sea", new SeaNet(await coast, FERRIES));
  } catch {
    postMessage({ kind: "error", laid: [], done: true } satisfies RailBatch);
  }
};
