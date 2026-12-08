/**
 * The Iron Legion's hover tank: a long wedge floating 4 px over the ground on a red-glowing drive. It glides in to
 * 240 px ahead of the squad, then charges its emitter (a red dot growing at the muzzle, 0.8 s) and fires a 0.4 s beam
 * along its aim that burns whoever stands in it and scorches the ground, every 3.5 s. Below half health it backs off
 * 40 px before each beam. Its drive lights the ground at night and sheds a heat shimmer.
 */
import { indexOf, PARTICLE_EMISSIVE } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_ARMOURED, type AiMachine, type UnitDef } from "../../game/defs";
import { hostileTo, TEAM_REGIME } from "../../game/teams";
import { beam } from "../../render/beams";
import { LAYER } from "../../render/layers";
import { steer } from "../heli";
import type { ScheduleEntry } from "../schedule";
import { scratch } from "../state";
import { advanceX, leaveWreck, scanFor } from "../vehicle";
import { BASE, char, LIGHT, OPTIC, OPTIC_DIM, OPTIC_HOT, OUTLINE, pen, SHADOW, TRIM } from "./palette";

const HOVER = 4;
const STAND = 240;
const CHARGE = 0.8;
const FIRE = 0.4;
const TICK_HURT = 0.1;
const REST = 3.5;
const BACK = 40;
/** Poses: idle, charging, firing, the wreck. */
const POSE_IDLE = 0;
const POSE_CHARGE = 1;
const POSE_FIRE = 2;
const POSE_WRECK = 3;
/** The emitter's muzzle from its feet, facing right. */
const MX = 15,
  MY = -13;

/** 36×16, facing right: a low wedge hull sloping up at the front, two-tone plates, a trim line, the drive strip under it. */
function paintHoverTank(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const lit = pose === POSE_CHARGE || pose === POSE_FIRE;
  // Hull outline: long and low, the front rising to a point
  px(-17, -9, 30, 6, OUTLINE);
  px(13, -11, 3, 7, OUTLINE);
  px(16, -9, 2, 4, OUTLINE);
  // Plates: the upper in base with a light top, the lower in shadow
  px(-16, -8, 28, 2, BASE);
  px(-16, -8, 28, 1, LIGHT);
  px(-16, -6, 30, 2, SHADOW);
  px(12, -10, 3, 4, BASE);
  px(12, -10, 3, 1, LIGHT);
  px(15, -8, 2, 2, SHADOW);
  // Trim line along the hull, and rivets
  px(-15, -6, 27, 1, TRIM);
  for (let x = -13; x < 10; x += 6) px(x, -8, 1, 1, TRIM);
  // A turret block and the short emitter barrel on top
  px(-4, -12, 10, 3, OUTLINE);
  px(-3, -11, 8, 2, BASE);
  px(-3, -11, 8, 1, LIGHT);
  px(6, -13, 8, 2, OUTLINE);
  px(6, -12, 8, 1, SHADOW);
  px(14, -13, 1, 1, lit ? OPTIC_HOT : OPTIC_DIM);
  // The hover drive: a 20 px strip under the hull, dim at rest
  px(-11, -3, 20, 1, lit ? OPTIC_HOT : OPTIC);
  px(-11, -2, 20, 1, lit ? OPTIC : OPTIC_DIM);
  if (pose === POSE_WRECK) char(c);
}

const near: number[] = [];

/** Each think: glide to (x, the surface under it − 4). */
function hover(game: BattleGame, i: number, x: number): void {
  const { pos } = game.core;
  steer(game, i, x, game.terrain.surfaceY(pos.x[i], pos.y[i] - 30) - HOVER);
}

/** The beam along its aim from the muzzle: to the first squad member within 4 px or solid ground; returns its end. */
function trace(game: BattleGame, id: number, i: number, out: { x: number; y: number; hit: number }): void {
  const { pos, body } = game.core;
  const f = game.c.unit.facing[i];
  const x0 = pos.x[i] + f * MX,
    y0 = pos.y[i] + MY;
  const s = scratch(game, id);
  const dx = Math.cos(s.y) * f,
    dy = Math.sin(s.y);
  out.hit = 0;
  for (let d = 2; d < 320; d += 2) {
    const x = x0 + dx * d,
      y = y0 + dy * d;
    out.x = x;
    out.y = y;
    if (game.terrain.solidAt(x, y)) return;
    const n = game.world.spatial.inRadius(x, y, 4, hostileTo(TEAM_REGIME), near);
    for (let k = 0; k < n; k++) {
      const e = near[k];
      const j = indexOf(e);
      if (!game.fighting(e) || y < pos.y[j] - body.h[j] - 2 || y > pos.y[j] + 2) continue;
      out.hit = e;
      return;
    }
  }
}

const end = { x: 0, y: 0, hit: 0 };

/** Look for a target and keep its aim angle (scratch y, radians, down positive). */
function aim(game: BattleGame, id: number, i: number, dt: number): number {
  const { intent, ai, unit } = game.c;
  const { pos } = game.core;
  if ((ai.scanT[i] -= dt) <= 0) {
    ai.scanT[i] = 0.3;
    intent.target[i] = scanFor(game, i, 300, 120, true, 12);
  }
  const tgt = intent.target[i];
  if (tgt === 0 || !game.fighting(tgt)) return (intent.target[i] = 0);
  const j = indexOf(tgt);
  unit.facing[i] = pos.x[j] >= pos.x[i] ? 1 : -1;
  const f = unit.facing[i];
  scratch(game, id).y = Math.atan2(pos.y[j] - 8 - (pos.y[i] + MY), Math.abs(pos.x[j] - (pos.x[i] + f * MX)));
  return tgt;
}

const HOVER_AI: AiMachine = {
  initial: "advance",
  states: {
    advance: {
      run(game, id, i, dt) {
        const want = advanceX(game) + STAND;
        hover(game, i, Math.min(game.core.pos.x[i], want));
        aim(game, id, i, dt);
        if (game.core.pos.x[i] <= want + 4) return "hold";
      },
    },
    hold: {
      enter(game, id, i) {
        // b: where it holds, in true px (it outlasts an origin shift); below half health it backs off first
        const s = scratch(game, id);
        const { health, pos } = game.core;
        s.b = pos.x[i] + (health.hp[i] < health.max[i] / 2 ? BACK : 0) + game.origin.x;
      },
      run(game, id, i, dt) {
        const s = scratch(game, id);
        hover(game, i, s.b - game.origin.x);
        const tgt = aim(game, id, i, dt);
        if (game.c.ai.t[i] >= REST && tgt !== 0) return "charge";
      },
    },
    charge: {
      run(game, id, i, dt) {
        hover(game, i, game.core.pos.x[i]);
        aim(game, id, i, dt);
        if (game.c.ai.t[i] >= CHARGE) return "fire";
      },
    },
    fire: {
      enter(game, id) {
        scratch(game, id).a = 0;
      },
      run(game, id, i, dt) {
        hover(game, i, game.core.pos.x[i]);
        // a: until the beam's next burn
        const s = scratch(game, id);
        if ((s.a -= dt) <= 0) {
          s.a = TICK_HURT;
          trace(game, id, i, end);
          const f = game.c.unit.facing[i];
          beam(
            game,
            game.core.pos.x[i] + f * MX,
            game.core.pos.y[i] + MY,
            end.x,
            end.y,
            0xff3b3bff,
            2,
            TICK_HURT + 0.02
          );
          if (end.hit) game.hurt(end.hit, 1, id);
          else game.explode(end.x, end.y, { r: 6, damage: 0, knock: 0 }, id, TEAM_REGIME);
          game.flash(end.x, end.y, 14, 0xff3b3b, 1, 0.1);
        }
        if (game.c.ai.t[i] >= FIRE) return "hold";
      },
    },
  },
};

/** States, in key order + 1. */
const ST_CHARGE = 3;
const ST_FIRE = 4;

export const HOVER_TANK: UnitDef = {
  name: "Hover tank",
  hw: 17,
  h: 14,
  hp: 45 * 1.6,
  team: TEAM_REGIME,
  score: 1800,
  art: "legion.hovertank",
  pose(game, i) {
    const st = game.c.ai.state[i];
    return st === ST_CHARGE ? POSE_CHARGE : st === ST_FIRE ? POSE_FIRE : POSE_IDLE;
  },
  layer: LAYER.VEHICLES,
  ai: { think: machine(HOVER_AI), every: 3 },
  move: { fly: true, speed: 28 },
  tags: TAG_ARMOURED,
  armour: 0.6,
  corpse: 0.05,
  draw(game, i, x, y, sink) {
    const f = game.c.unit.facing[i];
    // The charge: a red dot at the muzzle, growing from 1 to 4 px
    if (game.c.ai.state[i] === ST_CHARGE) {
      const k = Math.min(1, game.c.ai.t[i] / CHARGE);
      sink.particle(
        Math.round(x + f * (MX + 1)),
        Math.round(y + MY),
        1 + Math.round(k * 3),
        0xffb0a0ff,
        PARTICLE_EMISSIVE
      );
      sink.light(x + f * MX, y + MY, 10 + 10 * k, 0xff3b3b, 0.8);
    }
    // Heat shimmer drifting down from the drive, and its glow on the ground at night
    const r = game.frames.rng;
    if (r.chance(0.3))
      sink.particle(Math.round(x + (r.next() - 0.5) * 20), Math.round(y + r.next() * 3), 1, 0xff8a7a30, 0);
    if (game.sky.night > 0.2) sink.light(x, y + 2, 26, 0xff3b3b, game.sky.night * 0.7);
  },
  onDeath(game, id) {
    leaveWreck(game, id, POSE_WRECK, 26);
  },
};

export const HOVER_ENTRY: ScheduleEntry = {
  id: "legion.hovertank",
  every: [50, 80],
  max: 1,
  air: false,
  faction: "legion",
};

export function installHoverTank(game: BattleGame): void {
  registerShapeArt(game.content, "legion.hovertank", {
    w: 38,
    h: 16,
    ox: 18,
    oy: 16,
    poses: 4,
    paint: paintHoverTank,
  });
  game.content.units.register("legion.hovertank", HOVER_TANK);
}
