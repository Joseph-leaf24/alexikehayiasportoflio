/**
 * Pose pickers: which frame of a unit's art set to draw from its state. Troop and player sprites share one
 * layout (`FRAMES` in `art/sprites.ts`), so `humanoidPose` serves every soldier. A set painted with the full layout
 * also gets the livelier poses: catching a breath now and then at rest, climbing hand over hand, crouching off a
 * hard landing and jolting with each shot; an older six-pose set keeps to idle, run and jump.
 *
 * System: fx.poses (late): times the kicks and landings.
 */
import { BODY_GROUNDED, indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { MODE_CHUTE, MODE_CLIMB, MODE_SWIM, UNIT_DEAD } from "../game/components";

export const POSE_IDLE = 0;
const POSE_RUN = 1;
export const POSE_JUMP = 5;
const POSE_BREATHE = 6;
const POSE_CLIMB = 7;
const POSE_CROUCH = 9;
const POSE_KICK = 10;
/** Poses in a full soldier set. */
const FULL = 11;
/** Seconds a shot's kick shows, a landing's crouch, and how long a fall must be to crouch at all. */
const KICK = 0.07;
const LAND = 0.16;
const DROP = 0.4;

export function humanoidPose(game: BattleGame, i: number, poses = POSE_JUMP + 1): number {
  const { unit, motor } = game.c;
  if (unit.flags[i] & UNIT_DEAD) return POSE_IDLE;
  const full = poses >= FULL;
  const mode = motor.mode[i];
  if (mode === MODE_CLIMB) return full ? POSE_CLIMB + (Math.floor(game.core.pos.y[i] / 5) & 1) : POSE_JUMP;
  if (mode === MODE_CHUTE) return POSE_JUMP;
  const grounded = (game.core.body.flags[i] & BODY_GROUNDED) !== 0;
  if (!grounded && mode !== MODE_SWIM) return POSE_JUMP;
  if (full && unit.land[i] > 0) return POSE_CROUCH;
  const vx = game.core.vel.vx[i];
  if (vx > 1 || vx < -1) return POSE_RUN + (Math.floor(unit.anim[i]) & 3);
  if (!full) return POSE_IDLE;
  if (unit.kick[i] > 0) return POSE_KICK;
  // A breath every couple of seconds, each soldier on its own beat
  return (game.now * 0.7 + i * 0.37) % 1 < 0.3 ? POSE_BREATHE : POSE_IDLE;
}

export function installPoses(game: BattleGame): void {
  const { unit, motor } = game.c;
  game.world.events.on("weaponFired", (e) => {
    if (game.world.alive(e.id) && game.world.has(e.id, unit)) unit.kick[indexOf(e.id)] = KICK;
  });
  const q = game.world.query(unit, motor);
  game.world.addSystem({
    name: "fx.poses",
    phase: "late",
    run(_w, dt) {
      const flags = game.core.body.flags;
      const n = q.collect(true),
        idx = q.idx;
      for (let k = 0; k < n; k++) {
        const i = idx[k];
        if (unit.kick[i] > 0) unit.kick[i] -= dt;
        if (unit.land[i] > 0) unit.land[i] -= dt;
        if (flags[i] & BODY_GROUNDED || motor.mode[i] === MODE_CLIMB || motor.mode[i] === MODE_SWIM) {
          if (unit.air[i] > DROP) unit.land[i] = LAND;
          unit.air[i] = 0;
        } else unit.air[i] += dt;
      }
    },
  });
}
