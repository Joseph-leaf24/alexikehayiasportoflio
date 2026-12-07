/**
 * The tank (`updateArmour`, game.ts:4202-4446, the `lighttank` and `medtank`; `drawLightTank`, art.ts:2379-2391): it
 * rolls in, stops at range, rakes the squad with its coaxial MG and lobs a cannon shell every few seconds, its turret
 * training on the target. Below half health its hull smokes; destroyed, it leaves a burning wreck. From level 4,
 * three in ten are the medium tank: tougher, faster-firing, flatter shells, in a darker hull.
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_ARMOURED, type AiMachine, type ProjectileDef, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { TANK_AIMS, TANK_POSES, WHEEL_FRAMES } from "../art/vehicles";
import { lobAt } from "../physics/weapons";
import { muzzle } from "../render/beams";
import { LAYER } from "../render/layers";
import { REGIME_RIFLE } from "./infantry";
import type { ScheduleEntry } from "./schedule";
import { scratch } from "./state";
import { wheelPose } from "./jeep";
import { advanceX, leaveWreck, scanFor } from "./vehicle";

/** The old cannon shell's fall (`SHOT_GRAV[CANNON]`). */
const SHELL_GRAVITY = 300;
const RANGE = 260;

interface TankSpec {
  stop: number;
  shell: number;
  /** The cannon's interval, before the old 1.3× clock. */
  reload: number;
  /** Pose offset into the art set: 0 the light tank, the second half the medium. */
  hull: number;
}

const LIGHT: TankSpec = { stop: 240, shell: 230, reload: 2.8, hull: 0 };
const MEDIUM: TankSpec = { stop: 230, shell: 290, reload: 2.5, hull: WHEEL_FRAMES * TANK_AIMS.length };

export const TANK_SHELL: ProjectileDef = {
  speed: 230,
  life: 4,
  damage: 0,
  gravity: SHELL_GRAVITY,
  radius: 1,
  explode: { r: 26 },
  look: { colors: [0xffe27aff, 0x3a3f4fff], size: 2 },
};

/** The coaxial MG: the old 6-shot bursts on its 1.4× clock. */
export const TANK_MG: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Tank MG",
  range: RANGE,
  speed: 190,
  spread: 0.2,
  cadence: 0.065,
  burst: 6,
  burstPause: 1,
  pauseJitter: 0,
  muzzleX: 14,
  muzzleY: -15,
};

/** The turret's angle at the target, facing right (negative is up), as the old `aimA` from 18 px up. */
function aimAngle(game: BattleGame, i: number, tgt: number): number {
  const { pos } = game.core;
  const j = indexOf(tgt);
  return Math.atan2(pos.y[j] - 9 - (pos.y[i] - 18), Math.abs(pos.x[j] - pos.x[i]));
}

const v = { vx: 0, vy: 0 };

function tankAi(spec: TankSpec): AiMachine {
  const fight = (game: BattleGame, id: number, i: number, dt: number) => {
    const { intent, ai, unit } = game.c;
    const { pos, health } = game.core;
    if (health.hp[i] < health.max[i] / 2 && game.rng.fx.chance(0.3))
      game.effect("enemies.smoke", pos.x[i] - unit.facing[i] * 6, pos.y[i] - 12);
    if ((ai.scanT[i] -= dt) <= 0) {
      ai.scanT[i] = 0.3;
      intent.target[i] = game.camera.inViewX(pos.x[i], 0) ? scanFor(game, i, RANGE, 200, false, 18) : 0;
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
    s.a = (spec.reload + game.rng.combat.next()) / 1.3;
    const f = unit.facing[i];
    const aim = aimAngle(game, i, tgt);
    const gx = pos.x[i] + f * Math.cos(aim) * 16,
      gy = pos.y[i] - 17 + Math.sin(aim) * 16;
    lobAt(gx, gy, pos.x[j] + (game.rng.combat.next() - 0.5) * 16, pos.y[j], SHELL_GRAVITY, spec.shell, v);
    game.shoot("regime.tank.shell", gx, gy, v.vx, v.vy, { owner: id });
    muzzle(game, gx, gy, 0xffe27a);
    game.flash(gx, gy, 26, 0xffe27a, 1.6, 0.1);
    game.effect("enemies.puff", gx, gy);
    game.shake(1.5);
  };
  return {
    initial: "advance",
    states: {
      advance: {
        run(game, id, i, dt) {
          const go = game.core.pos.x[i] > advanceX(game) + spec.stop;
          game.c.intent.move[i] = go ? -1 : 0;
          if (!go) return "fight";
          fight(game, id, i, dt);
        },
      },
      fight: {
        run(game, id, i, dt) {
          game.c.intent.move[i] = 0;
          if (game.core.pos.x[i] > advanceX(game) + spec.stop + 40) return "advance";
          fight(game, id, i, dt);
        },
      },
    },
  };
}

/** Its track frame while it rolls, × the turret angle nearest its aim, in its hull. */
function tankPose(spec: TankSpec) {
  return (game: BattleGame, i: number): number => {
    const tgt = game.c.intent.target[i];
    let k = 0;
    if (tgt !== 0 && game.fighting(tgt)) {
      const aim = aimAngle(game, i, tgt);
      let best = Infinity;
      for (let a = 0; a < TANK_AIMS.length; a++) {
        const d = Math.abs(TANK_AIMS[a] - aim);
        if (d < best) {
          best = d;
          k = a;
        }
      }
    }
    return spec.hull + k * WHEEL_FRAMES + wheelPose(game, i);
  };
}

function tankDef(name: string, spec: TankSpec, hp: number, score: number, speed: number, h: number): UnitDef {
  return {
    name,
    hw: 20,
    h,
    hp: hp * 1.6,
    team: TEAM_REGIME,
    score,
    art: "vehicle.tank",
    pose: tankPose(spec),
    layer: LAYER.VEHICLES,
    weapon: "regime.tank.mg",
    ai: { think: machine(tankAi(spec)), every: 3 },
    move: { speed, jump: 0, climb: 0, stepUp: 1 },
    tags: TAG_ARMOURED,
    armour: 0.6,
    corpse: 0.05,
    onDeath(game, id) {
      leaveWreck(game, id, TANK_POSES, 30);
    },
  };
}

export const TANK = tankDef("Light tank", LIGHT, 36, 1500, 30, 14);
export const MEDIUM_TANK = tankDef("Medium tank", MEDIUM, 50, 2000, 32, 15);

export const TANK_ENTRY: ScheduleEntry = {
  id: "regime.tank",
  every: [50, 90],
  max: 1,
  counts: ["regime.tank.medium"],
  air: false,
  spawn(game, x, y) {
    const medium = game.level.no >= 4 && game.rng.spawn.chance(0.3);
    return game.spawn(medium ? "regime.tank.medium" : "regime.tank", x, y, { facing: -1 }) ? 1 : 0;
  },
};

export function installTank(game: BattleGame): void {
  const c = game.content;
  c.projectiles.register("regime.tank.shell", TANK_SHELL);
  c.weapons.register("regime.tank.mg", TANK_MG);
  c.units.register("regime.tank", TANK);
  c.units.register("regime.tank.medium", MEDIUM_TANK);
}
