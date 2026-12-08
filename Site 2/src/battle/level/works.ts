/**
 * Vehicles at work on the generator's "haul" spawns: at a power station dump trucks run between the coal mountains
 * and the boiler house, at a military base a patrol lorry does the rounds of the wire, at an airport a baggage train
 * shuttles along the stands. Each drives up and down its road, stops at either end for a while (the trucks tip their
 * load with a cloud of coal dust) and turns back. Worked out from the clock, so it costs no entities.
 *
 * System: level.works (late, for the dust). Pass: works 151.
 */
import { TILE } from "@/engine";
import { assetArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import type { LevelSource } from "./generator";

/** The vehicle on each kind of haul road (`extra[2]`), its speed, px/s, and its stop at each end, s. */
export const HAULERS = [
  { id: "dumptruck", speed: 26, wait: 4, dust: true },
  { id: "camotruck", speed: 34, wait: 6, dust: false },
  { id: "baggagetrain", speed: 22, wait: 5, dust: false },
] as const;

interface Haul {
  x0: number;
  x1: number;
  y: number;
  kind: number;
  phase: number;
}

/** Where along its road a vehicle is at time `t`: [offset px, heading 1 or -1, moving]. */
export function haulAt(t: number, run: number, speed: number, wait: number): [number, 1 | -1, boolean] {
  const leg = run / speed;
  const cycle = 2 * (leg + wait);
  const u = ((t % cycle) + cycle) % cycle;
  if (u < leg) return [u * speed, 1, true];
  if (u < leg + wait) return [run, 1, false];
  if (u < 2 * leg + wait) return [run - (u - leg - wait) * speed, -1, true];
  return [0, -1, false];
}

export function installWorks(game: BattleGame, level: LevelSource): void {
  const hauls: Haul[] = [];
  level.onSpawn((s) => {
    if (s.kind !== "haul") return;
    const ex = s.extra ?? [];
    hauls.push({
      x0: ex[0] ?? s.x,
      x1: ex[1] ?? s.x + 120,
      y: s.y,
      kind: Math.max(0, Math.min(HAULERS.length - 1, ex[2] ?? 0)),
      phase: game.rng.fx.next() * 60,
    });
  });
  game.world.addSystem({
    name: "level.works",
    phase: "late",
    every: 3,
    run() {
      const off = game.origin.cols * TILE;
      const cam = game.camera;
      for (let k = hauls.length - 1; k >= 0; k--) {
        const h = hauls[k];
        if (h.x1 - off < cam.left - 400) {
          hauls.splice(k, 1);
          continue;
        }
        const spec = HAULERS[h.kind];
        if (!spec.dust) continue;
        const [at, , moving] = haulAt(game.now + h.phase, h.x1 - h.x0, spec.speed, spec.wait);
        const x = h.x0 + at - off;
        // Tipping at the boiler house end: coal dust
        if (!moving && at > 0 && x > cam.left && x < cam.right && game.rng.fx.chance(0.4))
          emitEffect(game, "level.exhaust", x - 10, h.y - 12, { vx: (game.rng.fx.next() - 0.5) * 20 });
      }
    },
  });
  game.frames.add(worksPass(hauls));
}

function worksPass(hauls: Haul[]): RenderPass {
  let arts: number[] | null = null;
  return {
    name: "works",
    order: 151,
    draw(g, f, v) {
      if (!arts) {
        const art = artLookup(g);
        arts = HAULERS.map((h) => art(assetArt(h.id)));
      }
      const off = g.origin.cols * TILE;
      for (const h of hauls) {
        if (h.x1 - off < v.left - 60 || h.x0 - off > v.right + 60) continue;
        const spec = HAULERS[h.kind];
        const [at, dir] = haulAt(v.time + h.phase, h.x1 - h.x0, spec.speed, spec.wait);
        const x = h.x0 + at - off;
        const fr = g.art.frame(arts[h.kind], 0, dir);
        if (fr >= 0) f.sprites.push(fr, Math.round(x), h.y, LAYER.PROPS, 0, 0xffffffff, 1, 0);
        if (f.lights.count < g.budgets.maxLights - 4) f.lights.push(x + dir * 16, h.y - 6, 16, 0xfff0c0, 0.4);
      }
    },
  };
}
