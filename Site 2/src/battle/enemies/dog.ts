/**
 * The attack dog (the old `updateDog`, game.ts:4124-4150): it waits until it scents a squad member within 230 px,
 * sprints at them, leaps when close and bites.
 */
import { BODY_GROUNDED, indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type AiMachine, type UnitDef } from "../game/defs";
import { UNIT_DEAD } from "../game/components";
import { hostileTo, TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { scratch } from "./state";

const SPEED = 105;
const SCENT = 230;
const HEIGHT = 60;
const LEAP_AT = 30;
const LEAP_VY = -150;
const LEAP_CD = 1.2;
const BITE_CD = 0.7;

const near: number[] = [];

/** The nearest squad member within 230 px across and 60 px up or down; dogs need no line of sight. */
function scent(game: BattleGame, i: number): number {
  const { pos } = game.core;
  const x = pos.x[i];
  const n = game.world.spatial.inRadius(x, pos.y[i] - 4, SCENT, hostileTo(game.core.team.id[i]), near);
  let best = 0,
    bestD = SCENT;
  for (let k = 0; k < n; k++) {
    const j = indexOf(near[k]);
    if (game.c.unit.$.sparse[j] < 0 || game.c.unit.flags[j] & UNIT_DEAD) continue;
    const d = Math.abs(pos.x[j] - x);
    if (d >= bestD || Math.abs(pos.y[j] - pos.y[i]) > HEIGHT) continue;
    best = near[k];
    bestD = d;
  }
  return best;
}

function track(game: BattleGame, i: number, dt: number): number {
  const { ai, intent } = game.c;
  if ((ai.scanT[i] -= dt) <= 0) {
    ai.scanT[i] = 0.15;
    const t = scent(game, i);
    if (t && !ai.alert[i]) {
      ai.alert[i] = 1;
      game.popup("!", game.core.pos.x[i], game.core.pos.y[i] - 14, 0xff3b3bff);
    }
    intent.target[i] = t;
  }
  if (intent.target[i] !== 0 && !game.fighting(intent.target[i])) intent.target[i] = 0;
  return intent.target[i];
}

const DOG_AI: AiMachine = {
  initial: "idle",
  states: {
    idle: {
      run(game, _id, i, dt) {
        game.c.intent.move[i] = 0;
        if (track(game, i, dt)) return "chase";
      },
    },
    chase: {
      run(game, id, i, dt) {
        const { intent, unit } = game.c;
        const { pos, vel, body } = game.core;
        const tgt = track(game, i, dt);
        if (!tgt) return "idle";
        const j = indexOf(tgt);
        const dx = pos.x[j] - pos.x[i];
        const face = dx >= 0 ? 1 : -1;
        unit.facing[i] = face;
        intent.move[i] = face;
        // a: the leap's cooldown; b: the bite's
        const s = scratch(game, id);
        s.a -= dt;
        s.b -= dt;
        const gap = Math.abs(dx);
        if (body.flags[i] & BODY_GROUNDED && gap < LEAP_AT && s.a <= 0) {
          vel.vy[i] = LEAP_VY;
          vel.vx[i] = face * SPEED;
          s.a = LEAP_CD;
          game.effect("dust.kick", pos.x[i], pos.y[i]);
        }
        if (gap < 9 && Math.abs(pos.y[j] - pos.y[i]) < 12 && s.b <= 0) {
          game.hurt(tgt, 1, id);
          s.b = BITE_CD;
        }
      },
    },
  },
};

export const DOG: UnitDef = {
  name: "Attack dog",
  hw: 5,
  h: 8,
  hp: 2 * 1.6,
  team: TEAM_REGIME,
  score: 80,
  art: troopArt("jungle", "dog"),
  ai: { think: machine(DOG_AI), every: 3 },
  move: { speed: SPEED, jump: 190, autoJump: true },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "death.trooper",
  corpse: 1.2,
  onDeath(game, id) {
    const i = indexOf(id);
    game.popup("YIP", game.core.pos.x[i], game.core.pos.y[i] - 12, 0xffffffff);
  },
};

export function installDog(game: BattleGame): void {
  game.content.units.register("regime.dog", DOG);
}
