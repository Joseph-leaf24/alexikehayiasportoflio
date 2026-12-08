/**
 * Night operations, after dark only: illumination flares pop high over the fighting and drift down under their
 * chutes, lighting the ground and trailing smoke; searchlights ahead sweep the sky; and the regime's infantry wear
 * night-vision, two green points where their eyes are.
 *
 * System: level.night (late). Pass: night 205 (over the units).
 */
import { TILE } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { TAG_INFANTRY } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import type { LevelSource } from "./generator";

interface Flare {
  /** True-column px. */
  x: number;
  y: number;
  t: number;
}

interface Beam {
  x: number;
  y: number;
  phase: number;
}

const DARK = 0.35;
const FLARE_LIFE = 12;

export function installNight(game: BattleGame, _level: LevelSource): void {
  registerShapeArt(game.content, "night.flare", {
    w: 3,
    h: 3,
    ox: 1,
    oy: 1,
    paint: (c) => ((c.fillStyle = "#fffbe8"), c.fillRect(-1, -1, 3, 3)),
  });
  const flares: Flare[] = [];
  const beams: Beam[] = [];
  let flareT = 2,
    beamT = 1;
  game.world.events.on("levelStart", () => {
    flares.length = beams.length = 0;
  });

  game.world.addSystem({
    name: "level.night",
    phase: "late",
    run(_w, dt) {
      const rng = game.rng.fx;
      const off = game.origin.cols * TILE;
      const cam = game.camera;
      const dark = game.sky.night > DARK;
      if (dark && (flareT -= dt) <= 0) {
        flareT = 5 + rng.next() * 7;
        if (flares.length < 4)
          flares.push({
            x: cam.left + (0.35 + rng.next() * 0.6) * (cam.right - cam.left) + off,
            y: cam.top + 12,
            t: 0,
          });
      }
      if (dark && (beamT -= dt) <= 0) {
        beamT = 12 + rng.next() * 14;
        const x = cam.right + 40 + rng.next() * 200;
        if (beams.length < 2)
          beams.push({ x: x + off, y: game.terrain.surfaceY(x, Math.max(0, cam.top)), phase: rng.next() * 6 });
      }
      for (let k = flares.length - 1; k >= 0; k--) {
        const fl = flares[k];
        fl.t += dt;
        fl.y += 14 * dt;
        fl.x += Math.sin(fl.t * 0.9) * 6 * dt;
        if (rng.chance(0.25 * game.detail)) emitEffect(game, "level.exhaust", fl.x - off, fl.y + 2);
        if (fl.t > FLARE_LIFE) flares.splice(k, 1);
      }
      for (let k = beams.length - 1; k >= 0; k--) if (beams[k].x - off < cam.left - 300) beams.splice(k, 1);
    },
  });
  game.frames.add(nightPass(game, flares, beams));
}

function nightPass(game: BattleGame, flares: Flare[], beams: Beam[]): RenderPass {
  const { pos, prev, team, kind } = game.core;
  const { unit } = game.c;
  const q = game.world.query(pos, prev, unit, kind, team);
  let chute = -1,
    dot = -1,
    beam = -1;
  return {
    name: "night",
    order: 205,
    draw(g, f, v) {
      const night = g.sky.night;
      if (night <= DARK) return;
      if (chute < 0) {
        const art = artLookup(g);
        chute = art("sky.chute");
        dot = art("night.flare");
        beam = art("sky.beam");
      }
      const a = Math.min(1, (night - DARK) * 3);
      const off = g.origin.cols * TILE;
      const room = () => f.lights.count < g.budgets.maxLights - 4;

      for (const b of beams) {
        const x = b.x - off;
        if (x < v.left - 260 || x > v.right + 260) continue;
        const fr = g.art.frame(beam, 0, 1);
        const rot = -Math.PI / 2 + Math.sin(v.time * 0.5 + b.phase) * 0.7;
        if (fr >= 0)
          f.sprites.push(fr, x, b.y - 4, LAYER.BACK, 0, ((0xfff4d0 << 8) | Math.round(110 * a)) >>> 0, 1, rot);
        if (room()) f.lights.push(x, b.y - 6, 26, 0xfff4d0, 0.8 * a);
      }

      for (const fl of flares) {
        const x = fl.x - off;
        if (x < v.left - 140 || x > v.right + 140) continue;
        const life = Math.min(1, (FLARE_LIFE - fl.t) / 2);
        const c = g.art.frame(chute, 0, 1),
          d = g.art.frame(dot, 0, 1);
        if (c >= 0) f.sprites.push(c, x, fl.y - 6, LAYER.FX, 0, 0xffffffff, 1, 0);
        if (d >= 0) f.sprites.push(d, x, fl.y + 1, LAYER.FX, 0, 0xffffffff, 1, 0);
        const flicker = 0.85 + 0.15 * Math.sin(v.time * 23 + fl.x);
        if (room()) f.lights.push(x, fl.y, 150, 0xfff0d0, 1.2 * flicker * life * a);
      }

      // Night-vision on the regime's foot soldiers
      const n = q.collect();
      const idx = q.idx;
      for (let k = 0; k < n && room(); k++) {
        const i = idx[k];
        if (team.id[i] !== TEAM_REGIME || unit.deadT[i] > 0) continue;
        const x = prev.x[i] + (pos.x[i] - prev.x[i]) * v.alpha;
        if (x < v.left || x > v.right) continue;
        const def = g.content.units.get(kind.def[i]);
        if (!def || !((def.tags ?? 0) & TAG_INFANTRY)) continue;
        const y = prev.y[i] + (pos.y[i] - prev.y[i]) * v.alpha;
        f.lights.push(x + unit.facing[i] * 2, y - def.h + 3, 5, 0x5aff6a, 0.9 * a);
      }
    },
  };
}
