/**
 * Allies (`manageAllies`, `makeAlly`, `updateAlly`, game.ts:4739-4900; `drawArmor`'s scout car and tank): blue-grey
 * scout cars roll up from behind and keep pace 40 and 80 px behind the squad, raking any enemy in sight with their
 * MG; now and then an allied main battle tank comes instead, lobbing shells too. They're on the squad's team, so the
 * enemy shoots at them; destroyed, they leave a burning wreck. Outside the enemy budget and spawner.
 *
 * System: allies.arrive (spawn, every 15 ticks).
 */
import { indexOf, resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { UNIT_DEAD } from "../game/components";
import { TAG_ARMOURED, type AiMachine, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { ALLY_AIMS, ALLY_WRECK } from "../art/vehicles";
import { lobAt } from "../physics/weapons";
import { muzzle } from "../render/beams";
import { LAYER } from "../render/layers";
import { REGIME_RIFLE } from "./infantry";
import { wheelPose } from "./jeep";
import { scratch } from "./state";
import { nearestAim, raise } from "./bosses/tank";
import { advanceX, leaveWreck, scanFor } from "./vehicle";

/** Two slots behind the squad: at most two allies at a time. */
const SLOTS = [40, 80];
const SHELL_GRAVITY = 300;

export const ALLY_MG: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Ally MG",
  range: 200,
  cadence: 0.1,
  burst: 5,
  burstPause: 1.2,
  pauseJitter: 0,
  flash: { color: 0x9ad0ff, radius: 18 },
  muzzleX: 10,
  muzzleY: -17,
};

const v = { vx: 0, vy: 0 };

function allyAi(cannon: boolean): AiMachine {
  return {
    initial: "follow",
    states: {
      follow: {
        run(game, id, i, dt) {
          const { intent, ai, unit } = game.c;
          const { pos } = game.core;
          // n: its slot behind the squad (from the arrival)
          const s = scratch(game, id);
          const want = advanceX(game) - SLOTS[s.n];
          const gap = want - pos.x[i];
          // Home is wherever it is now: it never patrols, and an old spawn point behind it would only lose precision
          ai.home[i] = pos.x[i];
          intent.move[i] = Math.abs(gap) < 4 ? 0 : Math.max(-1, Math.min(1, gap / 20));
          if ((ai.scanT[i] -= dt) <= 0) {
            ai.scanT[i] = 0.3;
            intent.target[i] = scanFor(game, i, 200, 120, true, 16);
          }
          const tgt = intent.target[i];
          if (tgt === 0 || !game.fighting(tgt)) {
            intent.target[i] = 0;
            intent.fire[i] = 0;
            unit.facing[i] = 1;
            return;
          }
          intent.fire[i] = 1;
          // a: the tank's cannon
          if (!cannon || (s.a -= dt) > 0) return;
          s.a = 2.4 + game.rng.combat.next();
          const j = indexOf(tgt);
          const f = unit.facing[i];
          const gx = pos.x[i] + f * 18,
            gy = pos.y[i] - 16;
          lobAt(gx, gy, pos.x[j], pos.y[j], SHELL_GRAVITY, 320, v);
          game.shoot("regime.tank.shell", gx, gy, v.vx, v.vy, { owner: id });
          muzzle(game, gx, gy, 0x9ad0ff);
          game.effect("enemies.puff", gx, gy);
        },
      },
    },
  };
}

function allyDef(name: string, art: string, hp: number, hw: number, h: number, cannon: boolean): UnitDef {
  return {
    name,
    hw,
    h,
    hp: hp * 1.6,
    team: TEAM_SQUAD,
    score: 0,
    art,
    pose(game, i) {
      const tgt = game.c.intent.target[i];
      const aim = tgt !== 0 && game.fighting(tgt) ? nearestAim(ALLY_AIMS, raise(game, i, tgt, 16)) : 0;
      return aim * 4 + wheelPose(game, i);
    },
    layer: LAYER.VEHICLES,
    weapon: "ally.mg",
    ai: { think: machine(allyAi(cannon)), every: 3 },
    move: { speed: 52, jump: 0, climb: 0, stepUp: 1 },
    tags: TAG_ARMOURED,
    corpse: 0.05,
    onDeath(game, id) {
      leaveWreck(game, id, ALLY_WRECK, 24);
    },
  };
}

export const SCOUT_CAR = allyDef("Scout car", "ally.scoutcar", 28, 16, 12, false);
export const ALLY_TANK = allyDef("Allied tank", "ally.mbt", 40, 20, 14, true);

/** When the next ally comes, and when the next one may be a tank (`game.now`). */
const ARRIVALS = resource<{ next: number; tank: number }>("enemies.allies");

export function installAllies(game: BattleGame): void {
  const c = game.content;
  c.weapons.register("ally.mg", ALLY_MG);
  c.units.register("ally.scoutcar", SCOUT_CAR);
  c.units.register("ally.mbt", ALLY_TANK);
  game.world.setRes(ARRIVALS, { next: 20, tank: 60 });
  const { kind } = game.core;
  const { unit } = game.c;
  const q = game.world.query(unit, kind);
  game.world.addSystem({
    name: "allies.arrive",
    phase: "spawn",
    every: 15,
    run(w) {
      const a = w.res(ARRIVALS);
      if (game.now < a.next) return;
      const car = c.units.index("ally.scoutcar"),
        mbt = c.units.index("ally.mbt");
      // Which slots are taken
      let taken = 0;
      const n = q.collect(true),
        idx = q.idx;
      for (let k = 0; k < n; k++) {
        const i = idx[k];
        if (unit.flags[i] & UNIT_DEAD || (kind.def[i] !== car && kind.def[i] !== mbt)) continue;
        taken |= 1 << scratch(game, w.idOf(i)).n;
      }
      const r = game.rng.spawn;
      a.next = game.now + (20 + r.next() * 20) / game.more(3);
      const slot = taken & 1 ? (taken & 2 ? -1 : 1) : 0;
      if (slot < 0) return;
      const tank = game.now >= a.tank;
      if (tank) a.tank = game.now + (60 + r.next() * 30) / game.more(3);
      const x = game.camera.left - 20;
      const id = game.spawn(tank ? "ally.mbt" : "ally.scoutcar", x, game.terrain.surfaceY(x, 0), {
        facing: 1,
        team: TEAM_SQUAD,
      });
      if (id) scratch(game, id).n = slot;
    },
  });
}
