/**
 * The leap-and-bite of small fast things (the Legion's scuttler, the Brood's crawler and burrower; after the dog):
 * patrol until a squad member is in reach (no line of sight needed), run at them, leap when close, and sting
 * on contact. A landing kicks sparks or dust; a wall run into is clung to for a moment before it climbs or drops.
 */
import { BODY_GROUNDED, indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_DEAD } from "../game/components";
import type { AiMachine, AiState } from "../game/defs";
import { hostileTo } from "../game/teams";
import { infantryOptions, patrolStep } from "./infantry";
import { scratch } from "./state";

export interface LeapSpec {
  /** Sight across, and up or down, px. */
  sight: number;
  height: number;
  /** Leaps at a target closer than this, with this velocity, then waits. */
  leapAt: number;
  leapVx: number;
  leapVy: number;
  leapCd: number;
  /** Damage on contact, then a wait. */
  damage: number;
  biteCd: number;
  /** The effect where it lands from a leap. */
  landFx: string;
  /** Seconds it clings to a wall it runs into (0: never). */
  cling?: number;
}

const near: number[] = [];

/** The nearest squad member in reach across and up or down. */
export function sense(game: BattleGame, i: number, sight: number, height: number): number {
  const { pos } = game.core;
  const x = pos.x[i];
  const n = game.world.spatial.inRadius(x, pos.y[i] - 4, sight, hostileTo(game.core.team.id[i]), near);
  let best = 0,
    bestD = sight;
  for (let k = 0; k < n; k++) {
    const j = indexOf(near[k]);
    if (game.c.unit.$.sparse[j] < 0 || game.c.unit.flags[j] & UNIT_DEAD) continue;
    const d = Math.abs(pos.x[j] - x);
    if (d >= bestD || Math.abs(pos.y[j] - pos.y[i]) > height) continue;
    best = near[k];
    bestD = d;
  }
  return best;
}

function track(game: BattleGame, i: number, dt: number, spec: LeapSpec): number {
  const { ai, intent } = game.c;
  if ((ai.scanT[i] -= dt) <= 0) {
    ai.scanT[i] = 0.15;
    intent.target[i] = sense(game, i, spec.sight, spec.height);
  }
  if (intent.target[i] !== 0 && !game.fighting(intent.target[i])) intent.target[i] = 0;
  return intent.target[i];
}

const PATROL = infantryOptions({ patrol: 14 });

/**
 * One step of the chase: run at the target, leap when close, sting on contact. Scratch: a the leap's wait, b the
 * sting's, c 1 while airborne from a leap, x the cling left.
 */
export function chaseStep(game: BattleGame, id: number, i: number, dt: number, tgt: number, spec: LeapSpec): void {
  const { intent, unit, motor } = game.c;
  const { pos, vel, body } = game.core;
  const j = indexOf(tgt);
  const dx = pos.x[j] - pos.x[i];
  const face = dx >= 0 ? 1 : -1;
  const s = scratch(game, id);
  s.a -= dt;
  s.b -= dt;
  const grounded = (body.flags[i] & BODY_GROUNDED) !== 0;
  if (grounded && s.c === 1) {
    s.c = 0;
    game.effect(spec.landFx, pos.x[i], pos.y[i]);
  }
  // Clinging to a wall: no gravity for a moment, then it lets go (and climbs or drops)
  if (s.x > 0) {
    if ((s.x -= dt) <= 0) motor.grav[i] = 1;
    else vel.vy[i] = Math.min(vel.vy[i], 0);
  } else if (spec.cling && intent.move[i] !== 0 && vel.vx[i] === 0 && !grounded && s.c === 0) {
    s.x = spec.cling;
    motor.grav[i] = 0;
    vel.vy[i] = 0;
  }
  unit.facing[i] = face;
  intent.move[i] = face;
  const gap = Math.abs(dx);
  if (grounded && gap < spec.leapAt && s.a <= 0) {
    vel.vy[i] = spec.leapVy;
    vel.vx[i] = face * spec.leapVx;
    body.flags[i] &= ~BODY_GROUNDED;
    s.a = spec.leapCd;
    s.c = 1;
    game.effect("dust.kick", pos.x[i], pos.y[i]);
  }
  if (gap < body.hw[i] + 5 && Math.abs(pos.y[j] - pos.y[i]) < 12 && s.b <= 0) {
    game.hurt(tgt, spec.damage, id);
    s.b = spec.biteCd;
  }
}

/** Patrol → chase, with `spec`'s numbers; `extra` adds states (a burrower's tunnel). */
export function leapAi(spec: LeapSpec, extra: Record<string, AiState> = {}): AiMachine {
  return {
    initial: "patrol",
    states: {
      patrol: {
        run(game, _id, i, dt) {
          patrolStep(game, i, PATROL);
          if (track(game, i, dt, spec)) return "chase";
        },
      },
      chase: {
        run(game, id, i, dt) {
          const tgt = track(game, i, dt, spec);
          if (!tgt) {
            game.c.motor.grav[i] = 1;
            return "patrol";
          }
          chaseStep(game, id, i, dt, tgt, spec);
        },
      },
      ...extra,
    },
  };
}

/** A small thing's pose: the leap pose (`leap`) while airborne, `walks` frames from the clock while it moves. */
export function leapPose(game: BattleGame, i: number, walks: number, leap: number): number {
  if (!(game.core.body.flags[i] & BODY_GROUNDED) && game.c.motor.grav[i] !== 0) return leap;
  return game.core.vel.vx[i] !== 0 ? Math.floor(game.now * 12 + i) % walks : 0;
}
