/**
 * Dam bursts (the generator's "dam" spawns): as the squad closes on a dam, charges on its wall blink red for a few
 * seconds, then go off top to bottom. The wall is gone and the reservoir behind it floods the valley below through
 * the liquid sim, sweeping across the camp there. Each dam goes once.
 *
 * System: level.dams (late). Pass: dams 159.
 */
import { materials as M, TILE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { RenderPass } from "../render";
import { SQUAD } from "../squad/squad";
import { highlight } from "./director";
import type { Spawn } from "./blocks";
import type { LevelSource } from "./generator";

interface Dam {
  /** The wall's first true column, its top row and the row it is cleared down to. */
  col: number;
  top: number;
  bottom: number;
  /** Seconds since the charges were armed, or −1 while they wait. */
  t: number;
}

/** How near (px) the squad comes before the charges arm, how long they blink, and the gap between blasts. */
const ARM = 170;
const FUSE = 2.4;
const GAP = 0.22;
const WIDTH = 3;

export function installDams(game: BattleGame, level: LevelSource): void {
  const dams: Dam[] = [];
  level.onSpawn((s: Spawn) => {
    if (s.kind !== "dam" || !s.extra) return;
    dams.push({ col: s.extra[0], top: s.extra[1], bottom: s.extra[2], t: -1 });
  });
  // The ground carries on across levels, so a dam placed ahead stays armed for the next one: none is dropped at a
  // level's start, only once the camera has left it behind

  game.world.addSystem({
    name: "level.dams",
    phase: "late",
    run(w, dt) {
      const sq = w.tryRes(SQUAD);
      if (!sq) return;
      const oc = game.origin.cols;
      for (let k = dams.length - 1; k >= 0; k--) {
        const d = dams[k];
        const x = (d.col - oc) * TILE;
        if (x < game.camera.left - 800) {
          dams.splice(k, 1);
          continue;
        }
        if (d.t < 0) {
          if (sq.advance > x - ARM && x < game.camera.right) {
            d.t = 0;
            game.popup("CHARGES SET", x + 12, d.top * TILE - 16, 0xff5a3aff);
          }
          continue;
        }
        d.t += dt;
        if (d.t < FUSE) continue;
        burst(game, d, x);
        dams.splice(k, 1);
      }
    },
  });
  game.frames.add(damPass(dams));
}

/** The charges go off down the wall and the wall's cells clear, letting the reservoir out. */
function burst(game: BattleGame, d: Dam, x: number): void {
  const rows = d.bottom - d.top;
  const steps = Math.max(3, Math.ceil(rows / 3));
  game.banner("DAM BREACHED", "", 0x6ac8ffff);
  highlight(game, x + 60);
  game.shake(10);
  for (let k = 0; k < steps; k++) {
    game.at(k * GAP, (g) => {
      const oc = g.origin.cols;
      const r0 = d.top + Math.floor((k * rows) / steps),
        r1 = d.top + Math.floor(((k + 1) * rows) / steps);
      for (let c = d.col; c < d.col + WIDTH; c++)
        for (let r = r0; r <= r1; r++) if (g.terrain.get(c - oc, r) !== M.WATER) g.terrain.set(c - oc, r, M.AIR);
      const y = ((r0 + r1) / 2) * TILE;
      g.explode(x + 12, y, { r: 26, dig: 0.3 }, 0, 0);
      g.flash(x + 12, y, 90, 0xffd890, 1, 0.3);
    });
  }
}

function damPass(dams: Dam[]): RenderPass {
  return {
    name: "dams",
    order: 159,
    draw(g, f, v) {
      const oc = g.origin.cols;
      for (const d of dams) {
        if (d.t < 0) continue;
        const x = (d.col - oc) * TILE + 12;
        if (x < v.left - 40 || x > v.right + 40) continue;
        // Faster and faster as the fuse burns down
        const rate = 2 + (d.t / FUSE) * 8;
        if (Math.floor(v.time * rate) % 2) continue;
        const rows = d.bottom - d.top;
        for (let k = 0; k < 4 && f.lights.count < g.budgets.maxLights; k++)
          f.lights.push(x, (d.top + ((k + 0.5) * rows) / 4) * TILE, 10, 0xff2a1a, 0.9);
      }
    },
  };
}
