/**
 * The troop truck (`updateTruck`, game.ts:5478-5506; `drawTruck`, art.ts:2304-2363): it drives up, exhaust puffing,
 * parks near the squad, drops its tailgate and up to five troops pile out of the back, already alert; empty, it drives
 * back off to the right. Destroyed, it explodes with whoever is still in it and leaves a burning wreck.
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_ARMOURED, type AiMachine, type UnitDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { troopArt, type TroopKind } from "../art";
import { truckArt, TRUCK_POSES, WHEEL_FRAMES } from "../art/vehicles";
import { LEVEL } from "../level";
import { LAYER } from "../render/layers";
import { wheelPose } from "./jeep";
import { ROSTER } from "./roster";
import type { ScheduleEntry } from "./schedule";
import { scratch } from "./state";
import { advanceX, leaveWreck } from "./vehicle";

const LOAD = 5;
const UNLOAD_EVERY = 0.35;

/** Who rides in the back: 20% rocket, 12% heavy, 13% grenadier, the rest troopers. */
function rider(game: BattleGame): TroopKind {
  const r = game.rng.spawn.next();
  return r < 0.2 ? "rocket" : r < 0.32 ? "heavy" : r < 0.45 ? "grenadier" : "mook";
}

/** One rider out of a vehicle at (x, y), thrown out at `vx`, already alert, in the level's uniform; false if none. */
export function dropRider(game: BattleGame, x: number, y: number, vx: number): boolean {
  const kind = rider(game);
  const t = game.spawn(ROSTER[kind] ?? "regime.trooper", x, y, { facing: -1 });
  if (!t) return false;
  const j = indexOf(t);
  game.core.vel.vx[j] = vx;
  game.core.vel.vy[j] = -110;
  game.c.ai.alert[j] = 1;
  game.c.ai.home[j] = x + 12;
  const art = game.art.index(troopArt(game.world.tryRes(LEVEL)?.biome.look ?? "jungle", kind));
  if (art !== 0) game.c.unit.art[j] = art;
  return true;
}

function exhaust(game: BattleGame, i: number): void {
  if (game.rng.fx.chance(0.4)) game.effect("enemies.smoke", game.core.pos.x[i] + 22, game.core.pos.y[i] - 5);
}

const TRUCK_AI: AiMachine = {
  initial: "drive",
  states: {
    drive: {
      run(game, _id, i) {
        const x = game.core.pos.x[i];
        const adv = advanceX(game);
        game.c.intent.move[i] = x > adv + 190 && x < adv + 400 ? -1 : 0;
        exhaust(game, i);
        if (game.c.intent.move[i] === 0 && x < adv + 260) return "parked";
      },
    },
    parked: {
      run(game, id, i) {
        game.c.intent.move[i] = 0;
        exhaust(game, i);
        // n: troops unloaded so far; a: the next one's time (`game.now`)
        const s = scratch(game, id);
        if (s.n >= LOAD) return "leave";
        if (game.now < s.a || game.stats.enemies >= game.enemyCap) return;
        s.a = game.now + UNLOAD_EVERY;
        const { pos } = game.core;
        if (dropRider(game, pos.x[i] + 18, pos.y[i] - 4, 30)) s.n++;
      },
    },
    leave: {
      run(game, id, i) {
        game.c.intent.move[i] = 1;
        game.c.unit.facing[i] = 1;
        exhaust(game, i);
        if (game.core.pos.x[i] > game.camera.right + 80) game.world.destroy(id);
      },
    },
  },
};

const PARKED = Object.keys(TRUCK_AI.states).indexOf("parked") + 1;

export const TRUCK: UnitDef = {
  name: "Troop truck",
  hw: 20,
  h: 18,
  hp: 20 * 1.6,
  team: TEAM_REGIME,
  score: 800,
  art: truckArt("jungle"),
  // The tailgate drops once it's parked
  pose: (game, i) => wheelPose(game, i) + (game.c.ai.state[i] === PARKED ? WHEEL_FRAMES : 0),
  layer: LAYER.VEHICLES,
  ai: { think: machine(TRUCK_AI), every: 3 },
  move: { speed: 30, jump: 0, climb: 0, stepUp: 1 },
  tags: TAG_ARMOURED,
  armour: 0.8,
  corpse: 0.05,
  onSpawn(game, id) {
    const art = game.art.index(truckArt(game.world.tryRes(LEVEL)?.biome.look ?? "jungle"));
    if (art !== 0) game.c.unit.art[indexOf(id)] = art;
  },
  onDeath(game, id) {
    // Whoever was still in the back goes up with it
    const i = indexOf(id);
    const left = LOAD - scratch(game, id).n;
    for (let k = 0; k < left; k++)
      game.effect("death.trooper", game.core.pos.x[i] + 8 + k * 3, game.core.pos.y[i] - 14);
    leaveWreck(game, id, TRUCK_POSES, 30);
  },
};

export const TRUCK_ENTRY: ScheduleEntry = { id: "regime.truck", every: [40, 70], max: 1, air: false };

export function installTruck(game: BattleGame): void {
  game.content.units.register("regime.truck", TRUCK);
}
