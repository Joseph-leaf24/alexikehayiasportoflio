/**
 * The Brood's brute: a hulking armoured beast that walks at its target, and with one 40–160 px away paws the ground
 * for 1.2 s, then charges at 140 px/s for up to a second, smashing weak cells in its way and hitting each squad
 * member once (2 damage, flung back); running into a wall stuns it for a second, stars circling its head. Its bony
 * front takes half damage; from behind it's soft.
 */
import { indexOf, materials, PARTICLE_EMISSIVE, resource, TILE } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_ARMOURED, type AiMachine, type UnitDef } from "../../game/defs";
import { hostileTo, TEAM_REGIME } from "../../game/teams";
import { HIT } from "../../physics/damage";
import { knock } from "../../physics/locomotion";
import { infantryOptions, patrolStep } from "../infantry";
import { sense } from "../leap";
import { scratch } from "../state";
import { ACID, BASE, LIGHT, OUTLINE, pen, SHADOW, splat, VIOLET, VIOLET_LIGHT } from "./palette";

const WALK = 22;
const CHARGE_SPEED = 140;
const NEAR = 40;
const FAR = 160;
const WINDUP = 1.2;
const CHARGE = 1;
const STUN = 1;
const FRONT = 0.5;
/** Poses: 4 walking, wind-up, charge, stunned. */
const WALKS = 4;
const POSE_WINDUP = 4;
const POSE_CHARGE = 5;
const POSE_STUN = 6;
/** Cells a charge smashes through. */
const WEAK = new Set<number>([
  materials.WOOD,
  materials.WINDOW,
  materials.GLASS,
  materials.CRATE,
  materials.FENCE,
  materials.LEAF,
  materials.PLASTER,
  materials.BAMBOO,
]);

/** 16×23, facing right: hunched, huge forearms, a bony violet head plate low at the front, small acid eyes. */
function paintBrute(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const walk = pose < WALKS ? pose : 0;
  const step = pose < WALKS ? [1, 0, -1, 0][walk] : 0;
  const lean = pose === POSE_CHARGE ? 3 : pose === POSE_WINDUP ? 1 : 0;
  const stun = pose === POSE_STUN;
  // Legs: short and thick
  px(-5 - step, -6, 4, 6, SHADOW);
  px(-6 - step, -1, 5, 1, OUTLINE);
  px(0 + step, -6, 4, 6, BASE);
  px(0 + step, -1, 5, 1, OUTLINE);
  // The hunched body, leaning forward for the charge
  px(-7 + lean, -19, 13, 14, OUTLINE);
  px(-6 + lean, -18, 11, 12, BASE);
  px(-6 + lean, -18, 9, 2, LIGHT);
  px(-6 + lean, -8, 11, 2, SHADOW);
  for (let k = 0; k < 3; k++) px(-5 + lean + k * 3, -16, 1, 1, VIOLET);
  // The head: low at the front under a bony plate; tipped and dim-eyed when stunned
  const hx = 4 + lean,
    hy = (pose === POSE_WINDUP || pose === POSE_CHARGE ? -13 : -16) + (stun ? 1 : 0);
  px(hx, hy, 6, 6, OUTLINE);
  px(hx + 1, hy + 1, 4, 4, BASE);
  px(hx, hy - 1, 6, 3, VIOLET);
  px(hx + 1, hy - 1, 3, 1, VIOLET_LIGHT);
  px(hx + 3, hy + 2, 1, 1, stun ? SHADOW : ACID);
  // Forearms: huge, one raised for the wind-up, both forward for the charge
  if (pose === POSE_WINDUP) {
    px(5 + lean, -23, 4, 8, OUTLINE);
    px(6 + lean, -22, 2, 6, SHADOW);
  } else {
    const fx = pose === POSE_CHARGE ? 8 + lean : 3 + lean - step;
    px(fx, -11, 5, 9, OUTLINE);
    px(fx + 1, -10, 3, 7, SHADOW);
    px(fx + 1, -3, 4, 1, LIGHT);
  }
  px(-9 + lean, -12, 4, 9, OUTLINE);
  px(-8 + lean, -11, 2, 7, SHADOW);
}

const PATROL = infantryOptions({ patrol: 10 });
const near: number[] = [];

/** States: patrol, approach, windup, charge, stunned (key order + 1). */
const ST_WINDUP = 3;
const ST_CHARGE = 4;
const ST_STUN = 5;

/** Who each charge has already hit (scratch can't hold a list): entity → the start time of the charge that hit it. */
const STRUCK = resource<Map<number, number>>("brood.brute.struck");

const BRUTE_AI: AiMachine = {
  initial: "patrol",
  states: {
    patrol: {
      run(game, _id, i) {
        patrolStep(game, i, PATROL);
        const t = sense(game, i, 220, 60);
        game.c.intent.target[i] = t;
        if (t) return "approach";
      },
    },
    approach: {
      run(game, _id, i) {
        const { intent, unit } = game.c;
        const tgt = sense(game, i, 220, 60);
        intent.target[i] = tgt;
        if (!tgt) return "patrol";
        const dx = game.core.pos.x[indexOf(tgt)] - game.core.pos.x[i];
        unit.facing[i] = dx >= 0 ? 1 : -1;
        intent.move[i] = unit.facing[i];
        const d = Math.abs(dx);
        if (d >= NEAR && d <= FAR && game.c.ai.t[i] > 0.6) return "windup";
      },
    },
    windup: {
      run(game, _id, i) {
        game.c.intent.move[i] = 0;
        // Pawing the ground
        if (game.rng.fx.chance(0.4)) game.effect("dust.kick", game.core.pos.x[i], game.core.pos.y[i]);
        if (game.c.ai.t[i] >= WINDUP) return "charge";
      },
    },
    charge: {
      enter(game, id, i) {
        game.c.motor.speed[i] = CHARGE_SPEED;
        scratch(game, id).a = game.now;
      },
      run(game, id, i) {
        const { intent, unit, motor } = game.c;
        const { pos, vel } = game.core;
        const f = unit.facing[i];
        intent.move[i] = f;
        // Weak cells in its way go to pieces
        const t = game.terrain;
        const col = Math.floor((pos.x[i] + f * 10) / TILE);
        for (let r = 1; r <= 3; r++) {
          const row = Math.floor((pos.y[i] - r * 6) / TILE);
          if (WEAK.has(t.get(col, row))) {
            t.set(col, row, materials.AIR);
            game.effect("impact.dust", col * TILE + 4, row * TILE + 4);
          }
        }
        // Each squad member in its path, once per charge: 2 and flung back
        const s = scratch(game, id);
        const struck = game.world.res(STRUCK);
        const n = game.world.spatial.rect(
          pos.x[i] - 9,
          pos.y[i] - 22,
          pos.x[i] + 9,
          pos.y[i],
          hostileTo(TEAM_REGIME),
          near
        );
        for (let k = 0; k < n; k++) {
          const e = near[k];
          if (!game.fighting(e) || struck.get(e) === s.a) continue;
          struck.set(e, s.a);
          game.hurt(e, 2, id);
          knock(game, e, f * 260, -120);
        }
        const t0 = game.c.ai.t[i];
        // A wall stops it dead: stunned
        if (t0 > 0.15 && vel.vx[i] === 0) {
          motor.speed[i] = WALK;
          game.shake(1.5);
          game.effect("impact.dust", pos.x[i] + f * 8, pos.y[i] - 12);
          return "stunned";
        }
        if (t0 >= CHARGE) {
          motor.speed[i] = WALK;
          return "approach";
        }
      },
    },
    stunned: {
      run(game, _id, i) {
        game.c.intent.move[i] = 0;
        if (game.c.ai.t[i] >= STUN) return "approach";
      },
    },
  },
};

export const BRUTE: UnitDef = {
  name: "Brute",
  hw: 7,
  h: 22,
  hp: 30 * 1.6,
  team: TEAM_REGIME,
  score: 900,
  art: "brood.brute",
  pose(game, i) {
    const st = game.c.ai.state[i];
    if (st === ST_WINDUP) return POSE_WINDUP;
    if (st === ST_CHARGE) return POSE_CHARGE;
    if (st === ST_STUN) return POSE_STUN;
    return game.core.vel.vx[i] !== 0 ? Math.floor(game.now * 6 + i) % WALKS : 0;
  },
  ai: { think: machine(BRUTE_AI), every: 2 },
  move: { speed: WALK, jump: 160, autoJump: true },
  tags: TAG_ARMOURED,
  deathFx: "brood.splat",
  corpse: 1.4,
  draw(game, i, x, y, sink) {
    // Stars circling its head while stunned
    if (game.c.ai.state[i] !== ST_STUN) return;
    const hx = x + game.c.unit.facing[i] * 6;
    for (let k = 0; k < 3; k++) {
      const a = game.now * 6 + (k * Math.PI * 2) / 3;
      sink.particle(
        Math.round(hx + Math.cos(a) * 5),
        Math.round(y - 24 + Math.sin(a) * 2),
        1,
        0xffe04aff,
        PARTICLE_EMISSIVE
      );
    }
  },
  onHurt(game, id, dmg, source) {
    // The bony front takes half: from where the hit landed, or else where it came from
    const i = indexOf(id);
    const x = game.core.pos.x[i];
    let from = HIT.x;
    if (Number.isNaN(from) && game.world.alive(source)) from = game.core.pos.x[indexOf(source)];
    if (Number.isNaN(from)) return dmg;
    const front = (from - x) * game.c.unit.facing[i] > 0;
    if (front) game.effect("hit.spark", from, game.core.pos.y[i] - 14);
    return front ? dmg * FRONT : dmg;
  },
  onDeath(game, id) {
    const i = indexOf(id);
    splat(game, game.core.pos.x[i], game.core.pos.y[i] - 10);
    splat(game, game.core.pos.x[i], game.core.pos.y[i] - 4);
  },
};

export function installBrute(game: BattleGame): void {
  registerShapeArt(game.content, "brood.brute", { w: 20, h: 25, ox: 9, oy: 25, poses: 7, paint: paintBrute });
  game.content.units.register("brood.brute", BRUTE);
  game.world.setRes(STRUCK, new Map());
  game.world.events.on("levelStart", () => game.world.res(STRUCK).clear());
}
