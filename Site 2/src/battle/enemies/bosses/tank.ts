/**
 * Boss: the siege tank (`updateWalker`'s tank branch, game.ts:5677-5734; `drawTank`, art.ts:2679-2714). It rolls in
 * to 170 px ahead of the squad, rakes them with its MG and every 2.2 s lobs a big shell; below half health its hull
 * smokes and sparks. Destroyed, its wreck burns for the rest of the level.
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import {
  TAG_ARMOURED,
  TAG_BOSS,
  type AiMachine,
  type ProjectileDef,
  type UnitDef,
  type WeaponDef,
} from "../../game/defs";
import { TEAM_REGIME } from "../../game/teams";
import { SIEGE_AIMS, SIEGE_TREADS, SIEGE_WRECK } from "../../art/vehicles";
import { lobAt } from "../../physics/weapons";
import { muzzle } from "../../render/beams";
import { LAYER } from "../../render/layers";
import { REGIME_RIFLE } from "../infantry";
import { scratch } from "../state";
import { advanceX, leaveWreck, scanFor } from "../vehicle";
import { bossDown, type BossEntry } from "./index";

const SHELL_GRAVITY = 300;
const RELOAD = 2.2;

export const SIEGE_SHELL: ProjectileDef = {
  speed: 220,
  life: 4,
  damage: 0,
  gravity: SHELL_GRAVITY,
  radius: 2,
  explode: { r: 32 },
  look: { colors: [0xffe27aff, 0x3a3a34ff], size: 3 },
};

export const SIEGE_MG: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Siege MG",
  range: 260,
  speed: 190,
  cadence: 0.08,
  burst: 4,
  burstPause: 1.3,
  pauseJitter: 0,
  muzzleX: 22,
  muzzleY: -20,
};

/** How far the target is above level, as a positive angle, for the gun's pose and the shell. */
export function raise(game: BattleGame, i: number, tgt: number, fromY: number): number {
  const { pos } = game.core;
  const j = indexOf(tgt);
  return -Math.atan2(pos.y[j] - 9 - (pos.y[i] - fromY), Math.abs(pos.x[j] - pos.x[i]));
}

/** The nearest of the gun angles to `a`. */
export function nearestAim(aims: readonly number[], a: number): number {
  let best = 0;
  for (let k = 1; k < aims.length; k++) if (Math.abs(aims[k] - a) < Math.abs(aims[best] - a)) best = k;
  return best;
}

const v = { vx: 0, vy: 0 };

function fight(game: BattleGame, id: number, i: number, dt: number): void {
  const { intent, ai, unit } = game.c;
  const { pos, health } = game.core;
  if (health.hp[i] < health.max[i] / 2 && game.rng.fx.chance(0.4)) {
    game.effect("enemies.smoke", pos.x[i] + (game.rng.fx.next() - 0.5) * 40, pos.y[i] - 20);
    if (game.rng.fx.chance(0.3)) game.effect("enemies.spark", pos.x[i], pos.y[i] - 22, { count: 0.5 });
  }
  if ((ai.scanT[i] -= dt) <= 0) {
    ai.scanT[i] = 0.3;
    intent.target[i] = scanFor(game, i, 300, 200, false, 20);
  }
  const tgt = intent.target[i];
  if (tgt === 0 || !game.fighting(tgt)) {
    intent.target[i] = 0;
    intent.fire[i] = 0;
    return;
  }
  const j = indexOf(tgt);
  unit.facing[i] = pos.x[j] >= pos.x[i] ? 1 : -1;
  intent.fire[i] = 1;
  // a: the cannon's reload
  const s = scratch(game, id);
  if ((s.a -= dt) > 0) return;
  s.a = RELOAD;
  const f = unit.facing[i];
  const gx = pos.x[i] + f * 30,
    gy = pos.y[i] - 26;
  lobAt(gx, gy, pos.x[j] + (game.rng.combat.next() - 0.5) * 16, pos.y[j], SHELL_GRAVITY, 220, v);
  game.shoot("boss.tank.shell", gx, gy, v.vx, v.vy, { owner: id });
  muzzle(game, gx, gy, 0xffe27a);
  game.flash(gx, gy, 34, 0xffe27a, 1.8, 0.12);
  game.effect("enemies.puff", gx, gy);
  game.shake(2.5);
}

const SIEGE_AI: AiMachine = {
  initial: "advance",
  states: {
    advance: {
      run(game, id, i, dt) {
        const go = game.core.pos.x[i] > advanceX(game) + 170;
        game.c.intent.move[i] = go ? -1 : 0;
        fight(game, id, i, dt);
        if (!go) return "fight";
      },
    },
    fight: {
      run(game, id, i, dt) {
        game.c.intent.move[i] = 0;
        fight(game, id, i, dt);
      },
    },
  },
};

export const SIEGE_TANK: UnitDef = {
  name: "Siege tank",
  hw: 28,
  h: 26,
  hp: 240 * 1.6,
  team: TEAM_REGIME,
  score: 5000,
  art: "boss.tank",
  pose(game, i) {
    const tgt = game.c.intent.target[i];
    const aim = tgt !== 0 && game.fighting(tgt) ? nearestAim(SIEGE_AIMS, raise(game, i, tgt, 26)) : 0;
    const tread = game.core.vel.vx[i] !== 0 ? Math.floor(game.now * 8) % SIEGE_TREADS : 0;
    return aim * SIEGE_TREADS + tread;
  },
  layer: LAYER.VEHICLES,
  weapon: "boss.tank.mg",
  ai: { think: machine(SIEGE_AI), every: 3 },
  move: { speed: 26, jump: 0, climb: 0, stepUp: 2 },
  tags: TAG_BOSS | TAG_ARMOURED,
  armour: 0.7,
  corpse: 0.05,
  onDeath(game, id) {
    bossDown(game, id);
    // The wreck burns for the rest of the level
    leaveWreck(game, id, SIEGE_WRECK, 34, 600);
  },
};

export const SIEGE_BOSS: BossEntry = { id: "boss.tank", name: "Siege tank", air: false };

export function installSiegeTank(game: BattleGame): void {
  const c = game.content;
  c.projectiles.register("boss.tank.shell", SIEGE_SHELL);
  c.weapons.register("boss.tank.mg", SIEGE_MG);
  c.units.register("boss.tank", SIEGE_TANK);
}
