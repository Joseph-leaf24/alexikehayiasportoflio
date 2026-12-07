/**
 * The jeep (`updateJeep`, game.ts:5600-5619; `drawJeep`, art.ts:2239-2262): it drives up in the theme's colours,
 * kicking up dust, stops short of the squad and its gunner hoses them with the mounted gun. The gunner can be shot
 * off it (the first 4 hp of damage), after which it only drives; destroyed, it explodes and leaves a burning wreck.
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_ARMOURED, type AiMachine, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { jeepArt, JEEP_POSES, WHEEL_FRAMES } from "../art/vehicles";
import { LEVEL } from "../level";
import { LAYER } from "../render/layers";
import { REGIME_RIFLE } from "./infantry";
import type { ScheduleEntry } from "./schedule";
import { scratch } from "./state";
import { advanceX, leaveWreck, scanFor } from "./vehicle";

const SPEED = 26;
const RANGE = 210;
/** Damage that kills the gunner first. */
const GUNNER_HP = 4;

export const JEEP_GUN: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Jeep gun",
  range: RANGE,
  speed: 180,
  spread: 0.2,
  cadence: 0.09,
  burst: 6,
  burstPause: 1.4,
  pauseJitter: 0,
  muzzleX: 10,
  muzzleY: -16,
};

/** Rolling: a wheel frame from the clock. */
export function wheelPose(game: BattleGame, i: number): number {
  return game.core.vel.vx[i] !== 0 ? Math.floor(game.now * 8) % WHEEL_FRAMES : 0;
}

const JEEP_AI: AiMachine = {
  initial: "drive",
  states: {
    drive: {
      run(game, id, i, dt) {
        const { intent, ai } = game.c;
        const { pos } = game.core;
        const adv = advanceX(game);
        const x = pos.x[i];
        intent.move[i] = x > adv + 90 && x < adv + 320 ? -1 : 0;
        if (intent.move[i] !== 0 && game.rng.fx.chance(0.5)) game.effect("dust.kick", x + 10, pos.y[i]);
        // c: damage taken; past the gunner's share there's nobody on the gun
        if (scratch(game, id).c >= GUNNER_HP) {
          intent.fire[i] = 0;
          intent.target[i] = 0;
          return;
        }
        if ((ai.scanT[i] -= dt) <= 0) {
          ai.scanT[i] = 0.3;
          intent.target[i] = game.camera.inViewX(x, 0) ? scanFor(game, i, RANGE, 120, true, 16) : 0;
        }
        if (intent.target[i] !== 0 && !game.fighting(intent.target[i])) intent.target[i] = 0;
        intent.fire[i] = intent.target[i] !== 0 ? 1 : 0;
      },
    },
  },
};

export const JEEP: UnitDef = {
  name: "Jeep",
  hw: 14,
  h: 14,
  hp: 14 * 1.6,
  team: TEAM_REGIME,
  score: 500,
  art: jeepArt("jungle"),
  pose: wheelPose,
  layer: LAYER.VEHICLES,
  weapon: "regime.jeep.gun",
  ai: { think: machine(JEEP_AI), every: 3 },
  move: { speed: SPEED, jump: 0, climb: 0, stepUp: 1 },
  tags: TAG_ARMOURED,
  armour: 0.7,
  corpse: 0.05,
  onSpawn(game, id) {
    const art = game.art.index(jeepArt(game.world.tryRes(LEVEL)?.biome.look ?? "jungle"));
    if (art !== 0) game.c.unit.art[indexOf(id)] = art;
  },
  onHurt(game, id, dmg) {
    const s = scratch(game, id);
    const before = s.c;
    s.c += dmg;
    if (before < GUNNER_HP && s.c >= GUNNER_HP) {
      const i = indexOf(id);
      game.effect("death.trooper", game.core.pos.x[i] + 3, game.core.pos.y[i] - 18);
    }
    return dmg;
  },
  onDeath(game, id) {
    leaveWreck(game, id, JEEP_POSES, 26);
  },
};

export const JEEP_ENTRY: ScheduleEntry = { id: "regime.jeep", every: [30, 50], max: 1, air: false };

export function installJeep(game: BattleGame): void {
  game.content.weapons.register("regime.jeep.gun", JEEP_GUN);
  game.content.units.register("regime.jeep", JEEP);
}
