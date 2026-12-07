/**
 * The Iron Legion's sentry: a turret dropped onto the field by parachute that unfolds over 0.8 s once down, then
 * watches 260 px ahead and fires bursts of three red laser bolts; its lens turns to aim, and while it searches a faint
 * red scan line sweeps the ground in front of it.
 */
import { BODY_GROUNDED, indexOf, PARTICLE_EMISSIVE } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_STRUCTURE, type AiMachine, type ProjectileDef, type UnitDef, type WeaponDef } from "../../game/defs";
import { TEAM_REGIME } from "../../game/teams";
import { LAYER } from "../../render/layers";
import { scanFor } from "../vehicle";
import { BASE, LIGHT, machineDown, OPTIC, OPTIC_DIM, OPTIC_HOT, OUTLINE, pen, SHADOW, TRIM } from "./palette";

const RANGE = 260;
const UNFOLD = 0.8;
const CADENCE = 0.12;
const PAUSE = 1.8;
const STILL = { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false };

/** Poses: folded, two unfolding, deployed, firing, then deployed aiming up and down. */
const POSE_FOLDED = 0;
const POSE_DEPLOYED = 3;
const POSE_FIRING = 4;
const POSE_UP = 5;
const POSE_DOWN = 6;

/** 12×14 on its feet: a tripod splayed 10 px wide, a boxy head 8×6 with a trim stripe and a red lens 2×2 in front. */
function paintSentry(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const open = pose === POSE_FOLDED ? 0 : pose === 1 ? 1 : pose === 2 ? 2 : 3;
  // The tripod: legs together when folded, splayed to 10 px once deployed
  const spread = [1, 2, 4, 5][open];
  const hy = [-8, -10, -11, -12][open];
  for (const s of [-1, 1]) {
    for (let k = 0; k < 4; k++) px(Math.round((s * spread * (k + 1)) / 4), hy + 6 + k, 1, 1, SHADOW);
    px(s * spread, -1, 1, 1, OUTLINE);
  }
  px(0, hy + 6, 1, -hy - 6, LIGHT);
  // The head, tipped down while folded
  const recoil = pose === POSE_FIRING ? -1 : 0;
  const x0 = -4 + recoil;
  px(x0 - 1, hy - 1, 10, 8, OUTLINE);
  px(x0, hy, 8, 6, BASE);
  px(x0, hy + 4, 8, 2, SHADOW);
  px(x0, hy, 8, 1, LIGHT);
  px(x0, hy + 2, 8, 1, TRIM);
  px(x0 + 1, hy + 1, 1, 1, LIGHT);
  // The lens: at the front, up or down with the aim; dark until deployed, bright while firing
  const ly = hy + (pose === POSE_UP ? 1 : pose === POSE_DOWN ? 4 : 2) - (open === 0 ? -2 : 0);
  const lens = open < 3 ? OPTIC_DIM : pose === POSE_FIRING ? OPTIC_HOT : OPTIC;
  px(x0 + 7, ly, 2, 2, lens);
  if (open === 3) px(x0 + 9, ly, 1, 1, pose === POSE_FIRING ? OPTIC_HOT : OUTLINE);
}

export const LEGION_LASER: ProjectileDef = {
  speed: 420,
  life: 1,
  damage: 1.5,
  radius: 1,
  impact: "hit.spark",
  look: { colors: [0xffb0a0ff, 0xff3b3bff, 0xff3b3bc0, 0xff3b3b60], spacing: 1, flags: PARTICLE_EMISSIVE },
  glow: { color: 0xff3b3b, radius: 8, intensity: 0.6 },
};

export const SENTRY_LASER: WeaponDef = {
  name: "Sentry laser",
  range: RANGE,
  cadence: CADENCE,
  burst: 3,
  burstPause: PAUSE,
  spread: 0.03,
  projectile: "legion.laser",
  flash: { color: 0xff3b3b, radius: 12 },
  muzzleX: 6,
  muzzleY: -9,
};

/** The angle up to its target, signed (up positive), for the lens. */
function aimPose(game: BattleGame, i: number): number {
  const tgt = game.c.intent.target[i];
  if (tgt === 0 || !game.fighting(tgt)) return POSE_DEPLOYED;
  const j = indexOf(tgt);
  const { pos } = game.core;
  const a = -Math.atan2(pos.y[j] - 8 - (pos.y[i] - 9), Math.abs(pos.x[j] - pos.x[i]));
  return a > 0.3 ? POSE_UP : a < -0.3 ? POSE_DOWN : POSE_DEPLOYED;
}

const SENTRY_AI: AiMachine = {
  initial: "landing",
  states: {
    landing: {
      run(game, _id, i) {
        game.c.intent.fire[i] = 0;
        if (game.core.body.flags[i] & BODY_GROUNDED) return "unfold";
      },
    },
    unfold: {
      run(game, _id, i) {
        if (game.c.ai.t[i] >= UNFOLD) return "watch";
      },
    },
    watch: {
      run(game, _id, i, dt) {
        const { intent, ai, unit } = game.c;
        if ((ai.scanT[i] -= dt) <= 0) {
          ai.scanT[i] = 0.3;
          intent.target[i] = scanFor(game, i, RANGE, 140, true, 9);
        }
        const tgt = intent.target[i];
        if (tgt !== 0 && !game.fighting(tgt)) intent.target[i] = 0;
        intent.fire[i] = intent.target[i] !== 0 ? 1 : 0;
        if (intent.target[i] !== 0)
          unit.facing[i] = game.core.pos.x[indexOf(intent.target[i])] >= game.core.pos.x[i] ? 1 : -1;
      },
    },
  },
};

/** States, in key order + 1: landing 1, unfold 2, watch 3. */
const ST_UNFOLD = 2;
const ST_WATCH = 3;

export const SENTRY: UnitDef = {
  name: "Sentry",
  hw: 5,
  h: 12,
  hp: 10 * 1.6,
  team: TEAM_REGIME,
  score: 300,
  art: "legion.sentry",
  layer: LAYER.ENEMIES,
  pose(game, i) {
    const { ai, weapon, intent } = game.c;
    if (ai.state[i] === ST_UNFOLD) return 1 + Math.min(1, Math.floor((ai.t[i] / UNFOLD) * 2));
    if (ai.state[i] !== ST_WATCH) return POSE_FOLDED;
    const cd = weapon.cd[i];
    if (intent.fire[i] && ((cd > CADENCE - 0.05 && cd <= CADENCE) || cd > PAUSE - 0.05)) return POSE_FIRING;
    return aimPose(game, i);
  },
  weapon: "legion.sentry.laser",
  ai: { think: machine(SENTRY_AI), every: 3 },
  move: STILL,
  tags: TAG_STRUCTURE,
  corpse: 0.5,
  draw(game, i, x, y, sink) {
    const { ai, intent, unit } = game.c;
    if (ai.state[i] !== ST_WATCH) return;
    const f = unit.facing[i];
    if (game.sky.night > 0.3) sink.light(x + f * 4, y - 9, 8, 0xff3b3b, game.sky.night * 0.5);
    if (intent.target[i] !== 0) return;
    // Searching: a faint red line sweeps the ground from 20 to 120 px ahead and back
    const reach = 20 + 100 * (0.5 + 0.5 * Math.sin(game.now * 1.6 + i));
    const gx = x + f * reach;
    const gy = Math.min(game.terrain.surfaceY(gx, y - 20), y + 40);
    for (let t = 0.1; t < 1; t += 0.06) {
      const px = x + f * 4 + (gx - x - f * 4) * t,
        py = y - 9 + (gy - y + 9) * t;
      sink.particle(Math.round(px), Math.round(py), 1, 0xff3b3b30, PARTICLE_EMISSIVE);
    }
    sink.particle(Math.round(gx), Math.round(gy) - 1, 1, 0xff3b3b90, PARTICLE_EMISSIVE);
  },
  onDeath(game, id) {
    const i = indexOf(id);
    machineDown(game, game.core.pos.x[i], game.core.pos.y[i] - 8, 12);
  },
};

export function installSentry(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "legion.sentry", { w: 16, h: 16, ox: 7, oy: 16, poses: 7, paint: paintSentry });
  c.projectiles.register("legion.laser", LEGION_LASER);
  c.weapons.register("legion.sentry.laser", SENTRY_LASER);
  c.units.register("legion.sentry", SENTRY);
}
