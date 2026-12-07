/**
 * Boss: the gunship (`updateGunship`, game.ts:5640-5676; `drawGunship`, art.ts:2210-2238). It hovers over the battle
 * well into the view, drifting and bobbing, rakes the squad with its chin gun and fires four-rocket salvos; below half
 * health it drops paratroopers, and at night its spotlight sweeps the ground. Destroyed, it goes up in the director's
 * chain of blasts, then falls burning and crashes with a big blast.
 */
import { indexOf, PARTICLE_EMISSIVE } from "@/engine";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_BOSS, TAG_FLYING, type AiMachine, type UnitDef, type WeaponDef } from "../../game/defs";
import { UNIT_DEAD } from "../../game/components";
import { TEAM_REGIME } from "../../game/teams";
import { GUNSHIP_WRECK, ROTOR_FRAMES } from "../../art/vehicles";
import { LAYER } from "../../render/layers";
import { steer } from "../heli";
import { REGIME_RIFLE } from "../infantry";
import { scratch } from "../state";
import { crash, scanFor } from "../vehicle";
import { bossDown, type BossEntry } from "./index";

const RANGE = 300;
const SALVO_EVERY = 3.2;

export const GUNSHIP_GUN: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Chin gun",
  range: RANGE,
  speed: 200,
  cadence: 0.07,
  burst: 8,
  burstPause: 1.2,
  pauseJitter: 0,
  lead: false,
  muzzleX: 20,
  muzzleY: 6,
};

const GUNSHIP_AI: AiMachine = {
  initial: "hover",
  states: {
    hover: {
      run(game, id, i, dt) {
        const { intent, ai } = game.c;
        const { pos, health } = game.core;
        const cam = game.camera;
        const w = cam.viewW / cam.zoom;
        steer(
          game,
          i,
          cam.left + w * (0.7 + 0.12 * Math.sin(game.now * 0.35)),
          cam.top + 48 + 6 * Math.sin(game.now * 1.7)
        );
        if ((ai.scanT[i] -= dt) <= 0) {
          ai.scanT[i] = 0.3;
          intent.target[i] = scanFor(game, i, RANGE, 300, false, 0);
        }
        const tgt = intent.target[i];
        if (tgt !== 0 && !game.fighting(tgt)) intent.target[i] = 0;
        intent.fire[i] = intent.target[i] !== 0 ? 1 : 0;
        // a: the salvo; n: 1 once it has dropped its paratroopers
        const s = scratch(game, id);
        if (s.n === 0 && health.hp[i] < health.max[i] / 2) {
          s.n = 1;
          const count = 2 + game.rng.spawn.int(3);
          for (let k = 0; k < count; k++)
            game.spawn("regime.trooper", pos.x[i] + (k - count / 2) * 10, pos.y[i] + 4, { facing: -1, chute: true });
        }
        if ((s.a -= dt) > 0 || intent.target[i] === 0) return;
        s.a = SALVO_EVERY;
        for (let k = 0; k < 4; k++)
          game.at(k * 0.14, (g) => {
            if (!g.fighting(id) || !g.fighting(tgt)) return;
            const ii = indexOf(id),
              jj = indexOf(tgt);
            const p = g.core.pos;
            const x = p.x[ii] + g.c.unit.facing[ii] * 6,
              y = p.y[ii] + 4;
            const a = Math.atan2(p.y[jj] - 8 - y, p.x[jj] - x) + (g.rng.combat.next() - 0.5) * 0.3;
            g.shoot("regime.rocket", x, y, Math.cos(a) * 120, Math.sin(a) * 120, { owner: id });
          });
      },
    },
  },
};

export const GUNSHIP: UnitDef = {
  name: "Gunship",
  hw: 30,
  h: 16,
  hp: 260 * 1.6,
  team: TEAM_REGIME,
  score: 5500,
  art: "boss.gunship",
  pose: (game, i) => (game.c.unit.flags[i] & UNIT_DEAD ? GUNSHIP_WRECK : Math.floor(game.now * 24) % ROTOR_FRAMES),
  layer: LAYER.VEHICLES,
  weapon: "boss.gunship.gun",
  ai: { think: machine(GUNSHIP_AI), every: 3 },
  move: { fly: true, speed: 50 },
  tags: TAG_BOSS | TAG_FLYING,
  corpse: 14,
  draw(game, i, x, y, sink) {
    // At night a spotlight sweeps the ground below
    const night = game.sky.night;
    if (night < 0.25 || game.c.unit.flags[i] & UNIT_DEAD) return;
    const sweep = Math.sin(game.now * 0.9) * 50;
    const gy = Math.min(game.terrain.surfaceY(x + sweep, y), y + 160);
    for (let t = 0.08; t < 1; t += 0.05) {
      const px = x + sweep * t,
        py = y + 2 + (gy - y - 2) * t;
      sink.particle(Math.round(px), Math.round(py), 1, 0xfff4c838, PARTICLE_EMISSIVE);
      sink.particle(Math.round(px + 6 * t), Math.round(py), 1, 0xfff4c828, PARTICLE_EMISSIVE);
    }
    sink.light(x + sweep, gy - 2, 30, 0xfff4c8, night);
  },
  onDeath(game, id) {
    bossDown(game, id);
    crash(game, id, 44, game.core.vel.vx[indexOf(id)] * 0.5);
  },
};

export const GUNSHIP_BOSS: BossEntry = { id: "boss.gunship", name: "Gunship", air: true };

export function installGunship(game: BattleGame): void {
  game.content.weapons.register("boss.gunship.gun", GUNSHIP_GUN);
  game.content.units.register("boss.gunship", GUNSHIP);
}
