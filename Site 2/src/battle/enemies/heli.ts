/**
 * The helicopter (`updateHeli`, game.ts:5620-5639; arrivals, game.ts:6921-6936; `drawHeli`, art.ts:2183-2209): it
 * flies in, hovers over the front of the squad, drifting and bobbing, strafes with its door gun and every 6 s puts a
 * pair of rockets into the thickest knot of the squad; at night its searchlight sweeps the ground. After its stay it
 * leaves to the right. Shot down, it falls spinning and smoking and explodes where it hits.
 */
import { indexOf, PARTICLE_EMISSIVE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_FLYING, type AiMachine, type UnitDef, type WeaponDef } from "../game/defs";
import { UNIT_DEAD } from "../game/components";
import { hostileTo, TEAM_REGIME } from "../game/teams";
import { ROTOR_FRAMES } from "../art/vehicles";
import { LAYER } from "../render/layers";
import { REGIME_RIFLE } from "./infantry";
import type { ScheduleEntry } from "./schedule";
import { scratch } from "./state";
import { crash, scanFor } from "./vehicle";

const RANGE = 220;
const ROCKETS_EVERY = 6;
const clamp1 = (v: number) => Math.max(-1, Math.min(1, v));

export const HELI_GUN: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Door gun",
  range: RANGE,
  spread: 0.18,
  cadence: 0.12,
  burst: 4,
  burstPause: 1.4,
  pauseJitter: 0,
  lead: false,
  muzzleX: 4,
  muzzleY: 4,
};

/** Steer a flier toward (x, y), eased over the last 40 px. */
export function steer(game: BattleGame, i: number, x: number, y: number): void {
  const { intent } = game.c;
  intent.move[i] = clamp1((x - game.core.pos.x[i]) / 40);
  intent.up[i] = clamp1((game.core.pos.y[i] - y) / 40);
}

/** Leave to the right, and go once well off screen (not a kill). */
export function leave(game: BattleGame, id: number, i: number): void {
  game.c.intent.move[i] = 1;
  game.c.intent.up[i] = 0;
  game.c.intent.fire[i] = 0;
  if (game.core.pos.x[i] > game.camera.right + 60) game.world.destroy(id);
}

const near: number[] = [];
const knot: number[] = [];

/** The squad member with the most of the squad within 40 px of them, in reach of x; or 0. */
export function densest(game: BattleGame, x: number, y: number, r: number): number {
  const { pos } = game.core;
  const n = game.world.spatial.inRadius(x, y, r, hostileTo(TEAM_REGIME), near);
  let best = 0,
    most = 0;
  for (let k = 0; k < n; k++) {
    const j = indexOf(near[k]);
    if (game.c.unit.$.sparse[j] < 0 || game.c.unit.flags[j] & UNIT_DEAD) continue;
    const m = game.world.spatial.inRadius(pos.x[j], pos.y[j] - 8, 40, hostileTo(TEAM_REGIME), knot);
    if (m > most) {
      most = m;
      best = near[k];
    }
  }
  return best;
}

const HELI_AI: AiMachine = {
  initial: "hover",
  states: {
    hover: {
      enter(game, id) {
        // a: when it leaves (`game.now`); y: its height below the view's top; b: the next rocket pair
        const s = scratch(game, id);
        const r = game.rng.ai;
        s.a = game.now + 20 + r.next() * 10;
        s.y = 30 + r.next() * 30;
        s.b = game.now + ROCKETS_EVERY;
        s.x = r.next() * Math.PI * 2;
      },
      run(game, id, i, dt) {
        const { intent, ai } = game.c;
        const cam = game.camera;
        const s = scratch(game, id);
        if (game.now >= s.a) return "leave";
        const w = cam.viewW / cam.zoom;
        const hx = cam.left + w * (0.68 + 0.1 * Math.sin(game.now * 0.4 + s.x));
        steer(game, i, hx, cam.top + s.y + 3 * Math.sin(game.now * 2 + s.x));
        if ((ai.scanT[i] -= dt) <= 0) {
          ai.scanT[i] = 0.3;
          intent.target[i] = scanFor(game, i, RANGE, 240, true, 0);
        }
        if (intent.target[i] !== 0 && !game.fighting(intent.target[i])) intent.target[i] = 0;
        intent.fire[i] = intent.target[i] !== 0 ? 1 : 0;
        if (game.now < s.b) return;
        s.b = game.now + ROCKETS_EVERY;
        const { pos } = game.core;
        const tgt = densest(game, pos.x[i], pos.y[i], RANGE);
        if (tgt === 0) return;
        const j = indexOf(tgt);
        for (let k = 0; k < 2; k++) {
          const a = Math.atan2(pos.y[j] - 6 - pos.y[i], pos.x[j] - pos.x[i]) + (k - 0.5) * 0.12;
          game.shoot("regime.rocket", pos.x[i] + (k ? 6 : -6), pos.y[i] + 2, Math.cos(a) * 110, Math.sin(a) * 110, {
            owner: id,
          });
        }
      },
    },
    leave: {
      run(game, id, i) {
        leave(game, id, i);
      },
    },
  },
};

export const HELI: UnitDef = {
  name: "Helicopter",
  hw: 16,
  h: 12,
  hp: 24 * 1.6,
  team: TEAM_REGIME,
  score: 1000,
  art: "vehicle.heli",
  pose: (game, i) => (game.c.unit.flags[i] & UNIT_DEAD ? ROTOR_FRAMES : (Math.floor(game.now * 24) + i) % ROTOR_FRAMES),
  layer: LAYER.VEHICLES,
  weapon: "regime.heli.gun",
  ai: { think: machine(HELI_AI), every: 3 },
  move: { fly: true, speed: 60 },
  tags: TAG_FLYING,
  corpse: 12,
  draw(game, i, x, y, sink) {
    // At night, a searchlight cone from the nose down to the ground
    const night = game.sky.night;
    if (night < 0.25 || game.c.unit.flags[i] & UNIT_DEAD) return;
    const f = game.c.unit.facing[i];
    const nx = x + f * 12,
      ny = y - 4;
    const gy = Math.min(game.terrain.surfaceY(nx + f * 20, ny), ny + 120);
    const color = 0xfff4c838;
    for (let ray = -1; ray <= 1; ray++)
      for (let t = 0.1; t < 1; t += 0.06) {
        const px = nx + (f * 20 + ray * 12) * t,
          py = ny + (gy - ny) * t;
        sink.particle(Math.round(px), Math.round(py), 1, color, PARTICLE_EMISSIVE);
      }
    sink.light(nx + f * 20, gy - 2, 22, 0xfff4c8, night * 0.9);
  },
  onDeath(game, id) {
    crash(game, id, 30, game.c.unit.facing[indexOf(id)] * 40);
  },
};

export const HELI_ENTRY: ScheduleEntry = { id: "regime.heli", every: [35, 60], max: 1, air: true };

export function installHeli(game: BattleGame): void {
  game.content.weapons.register("regime.heli.gun", HELI_GUN);
  game.content.units.register("regime.heli", HELI);
}
