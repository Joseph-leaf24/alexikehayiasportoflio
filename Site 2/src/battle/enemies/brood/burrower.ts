/**
 * The Brood's burrower: it travels under the ground (hidden, out of reach of shots and blasts) toward the nearest
 * squad member at 50 px/s, the surface rumbling above it; within 30 px the ground cracks (dust, loose cells) for
 * 0.5 s, then it erupts from a fresh hole with a leap, fights like a crawler with a 2-damage bite, and after 6 s sinks
 * back down.
 */
import { BODY_UNINDEXED, indexOf, materials as M, TILE } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { UNIT_HIDDEN } from "../../game/components";
import { machine } from "../../game/core";
import { TAG_INFANTRY, type AiMachine, type UnitDef } from "../../game/defs";
import { TEAM_REGIME } from "../../game/teams";
import { chaseStep, leapPose, sense, type LeapSpec } from "../leap";
import { scratch } from "../state";
import { BASE, DIRT, LIGHT, OUTLINE, pen, SHADOW, splat, VIOLET, VIOLET_LIGHT } from "./palette";

const DIG_SPEED = 50;
const ERUPT_AT = 30;
const CRACK = 0.5;
const FIGHT = 6;
const RUMBLE = 0.2;
const WALKS = 4;
const POSE_ERUPT = WALKS;

const BITE: LeapSpec = {
  sight: 220,
  height: 80,
  leapAt: 40,
  leapVx: 120,
  leapVy: -180,
  leapCd: 1.1,
  damage: 2,
  biteCd: 0.9,
  landFx: "dust.kick",
};

/** 12×11, facing right: a horned head with heavy foreclaws, a segmented green body flecked with dirt. */
function paintBurrower(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const erupt = pose === POSE_ERUPT;
  const step = erupt ? 0 : [1, 0, -1, 0][pose];
  // Hind legs
  px(-5 - step, -3, 2, 3, SHADOW);
  px(-2 + step, -3, 2, 3, SHADOW);
  // Body: three segments, arched up in the eruption
  const arch = erupt ? -2 : 0;
  px(-6, -8 + arch, 9, 6, OUTLINE);
  for (let s = 0; s < 3; s++) {
    px(-5 + s * 3, -7 + arch + (s === 1 ? -1 : 0), 2, 4, BASE);
    px(-5 + s * 3, -7 + arch + (s === 1 ? -1 : 0), 2, 1, LIGHT);
  }
  px(-4, -4 + arch, 1, 1, DIRT);
  px(0, -5 + arch, 1, 1, DIRT);
  // The head with two violet horns
  px(2, -9 + arch, 5, 5, OUTLINE);
  px(3, -8 + arch, 3, 3, BASE);
  px(5, -7 + arch, 1, 1, "#e8ff9a");
  px(3, -11 + arch, 1, 2, VIOLET);
  px(5, -11 + arch, 1, 2, VIOLET_LIGHT);
  // Foreclaws: down to the ground, or raised high to burst out
  if (erupt) {
    px(5, -12, 2, 3, SHADOW);
    px(7, -13, 1, 2, OUTLINE);
  } else {
    px(4 + step, -4, 2, 4, SHADOW);
    px(6 + step, -1, 2, 1, OUTLINE);
  }
}

/** Hide it underground: not drawn, out of the spatial hash (so nothing can target or hit it). */
function bury(game: BattleGame, i: number, on: boolean): void {
  const { unit } = game.c;
  const { body } = game.core;
  if (on) {
    unit.flags[i] |= UNIT_HIDDEN;
    body.flags[i] |= BODY_UNINDEXED;
  } else {
    unit.flags[i] &= ~UNIT_HIDDEN;
    body.flags[i] &= ~BODY_UNINDEXED;
  }
}

const BURROWER_AI: AiMachine = {
  initial: "tunnel",
  states: {
    tunnel: {
      enter(game, id, i) {
        bury(game, i, true);
        game.c.motor.speed[i] = DIG_SPEED;
        scratch(game, id).x = 0;
      },
      run(game, id, i, dt) {
        const { intent, unit } = game.c;
        const { pos } = game.core;
        const tgt = sense(game, i, 400, 120);
        intent.target[i] = tgt;
        // x: until the next rumble at the surface above it
        const s = scratch(game, id);
        if ((s.x -= dt) <= 0) {
          s.x = RUMBLE;
          game.effect("brood.rumble", pos.x[i], game.terrain.surfaceY(pos.x[i], pos.y[i] - 20));
        }
        if (tgt === 0) {
          intent.move[i] = -0.5;
          return;
        }
        const dx = game.core.pos.x[indexOf(tgt)] - pos.x[i];
        unit.facing[i] = dx >= 0 ? 1 : -1;
        intent.move[i] = unit.facing[i];
        if (Math.abs(dx) < ERUPT_AT) return "crack";
      },
    },
    crack: {
      enter(game, _id, i) {
        loosen(game, i);
      },
      run(game, _id, i) {
        // The ground cracks first: dust and a tremor
        game.c.intent.move[i] = 0;
        const { pos } = game.core;
        game.effect("brood.rumble", pos.x[i] + (game.rng.fx.next() - 0.5) * 10, pos.y[i]);
        if (game.c.ai.t[i] >= CRACK) return "fight";
      },
    },
    fight: {
      enter(game, id, i) {
        const { pos, vel } = game.core;
        bury(game, i, false);
        game.c.motor.speed[i] = 64;
        // Out of a fresh hole: a blast that only digs, and a leap
        game.explode(pos.x[i], pos.y[i] - 4, { r: 14, damage: 0, knock: 0 }, id, TEAM_REGIME);
        vel.vy[i] = -260;
        scratch(game, id).c = 1;
        if (game.camera.inViewX(pos.x[i], 0)) game.shake(1);
      },
      run(game, id, i, dt) {
        const tgt = sense(game, i, BITE.sight, BITE.height);
        if (tgt !== 0) chaseStep(game, id, i, dt, tgt, BITE);
        else game.c.intent.move[i] = 0;
        if (game.c.ai.t[i] >= FIGHT) {
          // It sinks back: a dig at its feet, and under
          const { pos } = game.core;
          game.explode(pos.x[i], pos.y[i], { r: 10, damage: 0, knock: 0 }, id, TEAM_REGIME);
          return "tunnel";
        }
      },
    },
  },
};

/** As the ground cracks, the soft surface cells over it (its column and the two beside) work loose into rubble. */
function loosen(game: BattleGame, i: number): void {
  const t = game.terrain;
  const { pos } = game.core;
  const soft = M.MATERIALS[M.DIRT].hp;
  for (let k = -1; k <= 1; k++) {
    const x = pos.x[i] + k * TILE;
    const sy = t.surfaceY(x, pos.y[i] - 3 * TILE);
    if (sy > pos.y[i] + 2 * TILE) continue;
    const col = Math.floor(x / TILE),
      row = Math.floor(sy / TILE);
    const m = M.MATERIALS[t.get(col, row)];
    if (m && m.solid && !m.liquid && !m.loose && m.hp <= soft) t.set(col, row, M.RUBBLE);
  }
}

/** States, in key order + 1. */
const ST_CRACK = 2;
const ST_FIGHT = 3;

export const BURROWER: UnitDef = {
  name: "Burrower",
  hw: 5,
  h: 10,
  hp: 6 * 1.6,
  team: TEAM_REGIME,
  score: 250,
  art: "brood.burrower",
  pose(game, i) {
    const { ai } = game.c;
    if (ai.state[i] === ST_FIGHT && ai.t[i] < 0.5) return POSE_ERUPT;
    if (ai.state[i] === ST_CRACK) return POSE_ERUPT;
    return leapPose(game, i, WALKS, POSE_ERUPT);
  },
  ai: { think: machine(BURROWER_AI), every: 3 },
  move: { speed: DIG_SPEED, jump: 180, autoJump: true },
  tags: TAG_INFANTRY,
  deathFx: "brood.splat",
  corpse: 0.8,
  onDeath(game, id) {
    const i = indexOf(id);
    // Seen again where it fell (the kill keeps it out of the spatial hash)
    game.c.unit.flags[i] &= ~UNIT_HIDDEN;
    splat(game, game.core.pos.x[i], game.core.pos.y[i] - 5);
  },
};

export function installBurrower(game: BattleGame): void {
  registerShapeArt(game.content, "brood.burrower", {
    w: 16,
    h: 14,
    ox: 7,
    oy: 14,
    poses: WALKS + 1,
    paint: paintBurrower,
  });
  game.content.units.register("brood.burrower", BURROWER);
}
