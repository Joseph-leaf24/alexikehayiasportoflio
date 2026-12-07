/**
 * Drone swarms (`updateDrone`, game.ts:5454-5477; arrivals, game.ts:7063; `drawDrone`, art.ts:2281-2303): three to
 * six small drones spread out over the front of the squad, keeping apart, wobbling, shooting down at the squad and
 * dropping grenades on whoever is right below. A badly hurt drone dives at the nearest squad member and blows up on
 * them. At night each one blinks a red light. After their stay they leave to the right.
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_FLYING, type AiMachine, type UnitDef, type WeaponDef } from "../game/defs";
import { UNIT_DEAD } from "../game/components";
import { only, TEAM_REGIME } from "../game/teams";
import { DRONE_FRAMES } from "../art/vehicles";
import { fireWeapon } from "../physics/weapons";
import { LAYER } from "../render/layers";
import { REGIME_RIFLE } from "./infantry";
import type { ScheduleEntry } from "./schedule";
import { scratch } from "./state";
import { leave, steer } from "./heli";
import { advanceX, scanFor } from "./vehicle";

const REACH = 160;
const APART = 10;

export const DRONE_GUN: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Drone gun",
  range: REACH + 40,
  spread: 0.15,
  lead: false,
  muzzleX: 0,
  muzzleY: 2,
  flash: { color: 0xff6a4a, radius: 10 },
  muzzleFx: undefined,
};

const near: number[] = [];

/** Nudge away from the nearest other drone within 10 px. */
function keepApart(game: BattleGame, i: number): void {
  const { pos } = game.core;
  const n = game.world.spatial.inRadius(pos.x[i], pos.y[i] - 2, APART, only(TEAM_REGIME), near);
  const drone = game.core.kind.def[i];
  for (let k = 0; k < n; k++) {
    const j = indexOf(near[k]);
    if (j === i || game.core.kind.def[j] !== drone) continue;
    game.c.intent.move[i] += pos.x[i] >= pos.x[j] ? 0.5 : -0.5;
    break;
  }
}

const DRONE_AI: AiMachine = {
  initial: "hover",
  states: {
    hover: {
      enter(game, id) {
        // n: its number in the swarm (from the spawn); y: its hover height; a: when it leaves; b: its next attack
        const s = scratch(game, id);
        const r = game.rng.ai;
        s.y = r.next() * 30;
        s.a = game.now + 18 + r.next() * 8;
        s.b = game.now + 0.9 + r.next() * 0.6;
      },
      run(game, id, i, dt) {
        const { health, pos } = game.core;
        const s = scratch(game, id);
        if (game.now >= s.a) return "leave";
        if (health.hp[i] < health.max[i] / 2) return "dive";
        const hx = advanceX(game) + 50 + ((s.n * 37) % 130);
        const hy = game.camera.top + 26 + s.y + 5 * Math.sin(game.now * 3 + s.n);
        steer(game, i, hx, hy);
        keepApart(game, i);
        const { ai, intent } = game.c;
        if ((ai.scanT[i] -= dt) <= 0) {
          ai.scanT[i] = 0.3;
          intent.target[i] = scanFor(game, i, REACH, 220, false, 0);
        }
        const tgt = intent.target[i];
        if (game.now < s.b || tgt === 0 || !game.fighting(tgt)) return;
        s.b = game.now + 0.9 + game.rng.ai.next() * 0.6;
        const j = indexOf(tgt);
        // Right above: half the time a grenade straight down, else a shot
        if (Math.abs(pos.x[j] - pos.x[i]) < 14 && game.rng.ai.chance(0.5))
          game.shoot("regime.grenade", pos.x[i], pos.y[i] + 5, 0, 20, { owner: id });
        else fireWeapon(game, id, pos.x[j], pos.y[j] - 8);
      },
    },
    dive: {
      enter(game, _id, i) {
        game.c.intent.target[i] = scanFor(game, i, 260, 260, false, 0);
      },
      run(game, id, i) {
        const tgt = game.c.intent.target[i];
        if (tgt === 0 || !game.fighting(tgt)) return "leave";
        const j = indexOf(tgt);
        const { pos } = game.core;
        steer(game, i, pos.x[j], pos.y[j] - 6);
        game.c.intent.move[i] *= 2;
        game.c.intent.up[i] *= 2;
        if (Math.hypot(pos.x[j] - pos.x[i], pos.y[j] - 6 - pos.y[i]) < 10) {
          game.explode(pos.x[i], pos.y[i], { r: 14 }, id, TEAM_REGIME);
          game.kill(id);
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

export const DRONE: UnitDef = {
  name: "Drone",
  hw: 6,
  h: 5,
  hp: 2 * 1.6,
  team: TEAM_REGIME,
  score: 120,
  art: "vehicle.drone",
  pose: (game, i) => (Math.floor(game.now * 20) + i) % DRONE_FRAMES,
  layer: LAYER.VEHICLES,
  weapon: "regime.drone.gun",
  ai: { think: machine(DRONE_AI), every: 3 },
  move: { fly: true, speed: 70 },
  tags: TAG_FLYING,
  blastKills: true,
  deathFx: "death.trooper",
  corpse: 1,
  draw(game, i, x, y, sink) {
    const night = game.sky.night;
    if (night > 0.2 && !(game.c.unit.flags[i] & UNIT_DEAD) && Math.floor(game.now * 3 + i) % 2)
      sink.light(x + 3, y - 3, 6, 0xff3b3b, night);
  },
};

/** A swarm of 3–6, each with its number for its spot over the front. */
export const DRONE_ENTRY: ScheduleEntry = {
  id: "regime.drone",
  every: [45, 80],
  max: 6,
  air: true,
  spawn(game, x, y) {
    const n = 3 + game.rng.spawn.int(4);
    let made = 0;
    for (let k = 0; k < n; k++) {
      const id = game.spawn("regime.drone", x + k * 14, y + (k % 2) * 8, { facing: -1 });
      if (!id) break;
      scratch(game, id).n = k;
      made++;
    }
    return made;
  },
};

export function installDrone(game: BattleGame): void {
  game.content.weapons.register("regime.drone.gun", DRONE_GUN);
  game.content.units.register("regime.drone", DRONE);
}
