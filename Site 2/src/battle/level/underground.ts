/**
 * The war underground: subway trains run through the tunnels under city junctions (the generator's "subway"
 * spawns), lit windows flickering past behind the tunnel walls; and every minute or so allied sappers tunnel
 * ahead of the squad under the ground, cell by cell with dirt flying, set a charge at the end and blow it, bringing
 * down whatever stands above.
 *
 * System: level.underground (late). Pass: underground 154.
 */
import { materials as M, TILE } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { TEAM_SQUAD } from "../game/teams";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import { SQUAD } from "../squad/squad";
import type { Spawn } from "./blocks";
import type { LevelSource } from "./generator";

interface Sapper {
  /** World column and row of the tunnel face, and how many cells are left to dig. */
  col: number;
  row: number;
  left: number;
  /** Seconds to the next cell, or once dug through, of the fuse. */
  t: number;
  fuse: boolean;
}

const ROOFED = new Set(["cave", "hive", "depths", "inferno", "metroline"]);
const CAR = 40;
const CARS = 3;
const SUBWAY_SPEED = 90;
const DIG = 0.14;
const FUSE = 2;
const DIRT = [0x6a4a2aff, 0x8a6a44ff];

export function installUnderground(game: BattleGame, level: LevelSource): void {
  registerShapeArt(game.content, "subway.car", { w: CAR, h: 22, ox: CAR / 2, oy: 21, poses: 2, paint: car });
  registerShapeArt(game.content, "sapper", { w: 9, h: 9, ox: 4, oy: 8, poses: 2, paint: sapper });
  const tunnels: Spawn[] = [];
  const sappers: Sapper[] = [];
  let sapT = 45;
  level.onSpawn((s) => {
    if (s.kind === "subway") tunnels.push(s);
  });
  game.world.events.on("originShift", (e) => {
    for (const s of sappers) s.col += Math.round(e.dx / TILE);
  });
  game.world.events.on("levelStart", () => {
    // Tunnels ahead stay (the ground carries on across levels); sappers mid-dig are called off
    sappers.length = 0;
    sapT = 40 + game.rng.fx.next() * 30;
  });

  game.world.addSystem({
    name: "level.underground",
    phase: "late",
    run(w, dt) {
      const sq = w.tryRes(SQUAD);
      if (!sq) return;
      const off = game.origin.cols * TILE;
      for (let k = tunnels.length - 1; k >= 0; k--)
        if ((tunnels[k].extra?.[1] ?? 0) - off < game.camera.left - 400) tunnels.splice(k, 1);

      if ((sapT -= dt) <= 0) {
        sapT = 60 + game.rng.fx.next() * 30;
        const x = sq.advance + 40;
        const y = game.terrain.surfaceY(x, Math.max(0, game.camera.top - 40));
        if (!ROOFED.has(level.biome.key) && !game.terrain.liquidAt(x, y - 2) && y < game.camera.bottom) {
          sappers.push({
            col: Math.floor(x / TILE),
            row: Math.floor(y / TILE) + 3,
            left: 18 + game.rng.fx.int(9),
            t: 0,
            fuse: false,
          });
          game.popup("SAPPERS DIGGING IN", x, y - 24, 0x9ad0ffff);
        }
      }
      for (let k = sappers.length - 1; k >= 0; k--) {
        const s = sappers[k];
        if ((s.t -= dt) > 0) continue;
        if (s.fuse) {
          const x = (s.col + 0.5) * TILE,
            y = (s.row + 0.5) * TILE;
          game.explode(x, y, { r: 42, dig: 0.9 }, 0, TEAM_SQUAD);
          game.shake(8);
          sappers.splice(k, 1);
          continue;
        }
        if (s.left-- <= 0) {
          s.fuse = true;
          s.t = FUSE;
          continue;
        }
        s.col++;
        s.t = DIG;
        // Back up out of anything it can't dig through: water, or open air (a cave, the tunnel's end)
        for (const r of [s.row - 1, s.row])
          if (game.terrain.get(s.col, r) !== M.WATER) game.terrain.set(s.col, r, M.AIR);
        if (game.rng.fx.chance(0.5 * game.detail))
          emitEffect(game, "level.splash", (s.col - 0.5) * TILE, s.row * TILE, { count: 2, colors: DIRT, speed: 0.6 });
      }
    },
  });
  game.frames.add(undergroundPass(tunnels, sappers));
}

function undergroundPass(tunnels: Spawn[], sappers: Sapper[]): RenderPass {
  let kc = -1,
    ks = -1;
  return {
    name: "underground",
    order: 154,
    draw(g, f, v) {
      if (kc < 0) {
        const art = artLookup(g);
        kc = art("subway.car");
        ks = art("sapper");
      }
      const off = g.origin.cols * TILE;
      for (const s of tunnels) {
        const x0 = (s.extra?.[0] ?? s.x) - off,
          x1 = (s.extra?.[1] ?? s.x + 200) - off;
        if (x1 < v.left || x0 > v.right) continue;
        // Back and forth on a clock: through, a pause out of sight, back the other way
        const span = x1 - x0 + CARS * CAR + 400;
        const t = (v.time * SUBWAY_SPEED + s.x) % (span * 2);
        const dir = t < span ? 1 : -1;
        const head = dir > 0 ? x0 - 200 + t : x1 + 200 - (t - span);
        for (let c = 0; c < CARS; c++) {
          const x = head - dir * (c * CAR + CAR / 2);
          if (x < v.left - CAR || x > v.right + CAR) continue;
          const fr = g.art.frame(kc, Math.floor(v.time * 8 + c) % 2, 1);
          if (fr >= 0) f.sprites.push(fr, Math.round(x), s.y, LAYER.BEHIND, 0, 0xffffffff, 1, 0);
          if (f.lights.count < g.budgets.maxLights - 8) f.lights.push(x, s.y - 12, 22, 0xfff0c0, 0.5);
        }
      }
      for (const s of sappers) {
        const x = s.col * TILE,
          y = (s.row + 1) * TILE;
        if (x < v.left - 10 || x > v.right + 10) continue;
        if (s.fuse) {
          if (Math.floor(v.time * 8) % 2 && f.lights.count < g.budgets.maxLights)
            f.lights.push(x + 4, y - 4, 10, 0xff2a1a, 1);
          continue;
        }
        const fr = g.art.frame(ks, Math.floor(v.time * 6) % 2, 1);
        if (fr >= 0) f.sprites.push(fr, x - 2, y, LAYER.FX, 0, 0xffffffff, 1, 0);
      }
    },
  };
}

/** A subway car: grey-blue body, a stripe, a row of lit windows (flickering between poses), wheels. Facing right. */
function car(c: CanvasRenderingContext2D, pose: number): void {
  const h = CAR / 2;
  c.fillStyle = "#4a5866";
  c.fillRect(-h + 1, -19, CAR - 2, 16);
  c.fillStyle = "#8aa0b4";
  c.fillRect(-h + 1, -19, CAR - 2, 2);
  c.fillStyle = "#d84a3a";
  c.fillRect(-h + 1, -8, CAR - 2, 1);
  for (let k = 0; k < 5; k++) {
    c.fillStyle = (k + pose) % 4 === 0 ? "#c8b880" : "#fff0b0";
    c.fillRect(-h + 4 + k * 7, -15, 5, 5);
  }
  c.fillStyle = "#1c2026";
  c.fillRect(-h + 5, -3, 6, 3);
  c.fillRect(h - 11, -3, 6, 3);
}

/** A sapper on his knees with a shovel, two strokes. */
function sapper(c: CanvasRenderingContext2D, pose: number): void {
  c.fillStyle = "#5a6a7a";
  c.fillRect(-2, -8, 4, 2);
  c.fillStyle = "#e8b890";
  c.fillRect(-1, -6, 3, 2);
  c.fillStyle = "#4a5a3a";
  c.fillRect(-2, -4, 4, 4);
  c.fillStyle = "#8a8a80";
  if (pose === 0) c.fillRect(2, -5, 3, 1);
  else c.fillRect(2, -3, 3, 1);
  c.fillRect(4, pose === 0 ? -6 : -2, 1, 2);
}
