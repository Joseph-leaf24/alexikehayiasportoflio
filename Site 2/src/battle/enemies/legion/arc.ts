/**
 * The Iron Legion's arc trooper: a plated soldier with a coil pack whose shot arcs from its target to up to two more
 * squad members within 60 px of the last, 1 damage each, every 1.6 s; an arc that finds nobody forks down to the
 * ground. Its coils glow brighter as the next shot charges.
 */
import { indexOf } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_INFANTRY, type FireFn, type UnitDef, type WeaponDef } from "../../game/defs";
import { hostileTo, TEAM_REGIME } from "../../game/teams";
import { humanoidPose, POSE_IDLE } from "../../render/poses";
import { zap } from "../../render/beams";
import { infantryAi } from "../infantry";
import { BASE, LIGHT, machineDown, OPTIC, OUTLINE, pen, SHADOW, TRIM } from "./palette";

const RANGE = 180;
const EVERY = 1.6;
const JUMP = 60;
const LINKS = 3;
const SPARK = "#9ff0ff";
/** Poses: idle, four running, jumping (as a trooper's), firing, then idle with the coils charged half and full. */
const POSE_FIRING = 6;
const POSE_CHARGED = 7;

/** 8×16, facing right: gunmetal plate, a visored helmet with a red visor line, a coil pack on the back. */
function paintArc(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const run = pose >= 1 && pose <= 4 ? pose - 1 : -1;
  const jump = pose === 5;
  const firing = pose === POSE_FIRING;
  const glow = firing ? 2 : pose === POSE_CHARGED ? 1 : pose === POSE_CHARGED + 1 ? 2 : 0;
  const bob = run === 1 || run === 3 ? -1 : 0;
  // Legs
  if (jump) {
    px(-2, -5, 2, 3, SHADOW);
    px(1, -6, 2, 3, SHADOW);
  } else {
    const step = run < 0 ? 0 : [1, 0, -1, 0][run];
    px(-2 - step, -5, 2, 5, SHADOW);
    px(1 + step, -5, 2, 5, BASE);
    px(-2 - step, -1, 2, 1, OUTLINE);
    px(1 + step, -1, 2, 1, OUTLINE);
  }
  // The coil pack: two 2×6 coils on the back with sparks between them
  px(-4, -13 + bob, 2, 6, TRIM);
  px(-3, -13 + bob, 1, 6, SHADOW);
  for (let k = 0; k < 3; k++) if (glow > 0 && (k + glow) % 2 === 0) px(-4, -12 + bob + k * 2, 1, 1, SPARK);
  if (glow === 2) px(-5, -11 + bob, 1, 2, SPARK);
  // Torso
  px(-2, -11 + bob, 5, 6, OUTLINE);
  px(-1, -10 + bob, 3, 5, BASE);
  px(-1, -10 + bob, 3, 1, LIGHT);
  px(1, -9 + bob, 1, 4, SHADOW);
  px(0, -7 + bob, 1, 1, TRIM);
  // Helmet with the red visor line
  px(-2, -16 + bob, 5, 5, OUTLINE);
  px(-1, -15 + bob, 3, 3, BASE);
  px(-1, -15 + bob, 2, 1, LIGHT);
  px(0, -13 + bob, 3, 1, OPTIC);
  // The arm: forward with the emitter when firing, else at the side
  if (firing) {
    px(1, -9 + bob, 5, 1, SHADOW);
    px(6, -10 + bob, 1, 2, SPARK);
  } else px(2, -9 + bob, 1, 4, SHADOW);
}

const chain: number[] = [];
const near: number[] = [];

/** The nearest squad member within `r` of (x, y), not already struck. */
function nextLink(game: BattleGame, x: number, y: number, r: number): number {
  const { pos, body } = game.core;
  const n = game.world.spatial.inRadius(x, y, r, hostileTo(TEAM_REGIME), near);
  let best = 0,
    bd = r;
  for (let k = 0; k < n; k++) {
    const id = near[k];
    if (chain.includes(id) || !game.fighting(id)) continue;
    const j = indexOf(id);
    const d = Math.hypot(pos.x[j] - x, pos.y[j] - body.h[j] / 2 - y);
    if (d < bd) {
      bd = d;
      best = id;
    }
  }
  return best;
}

/** The arc: its target, then on to the nearest squad member within 60 px of the last, three in all. */
const arc: FireFn = (game, shooter, gx, gy, ax, ay) => {
  const { pos, body } = game.core;
  let cur = game.c.intent.target[indexOf(shooter)];
  if (!game.fighting(cur)) cur = 0;
  chain.length = 0;
  let x = gx,
    y = gy;
  for (let k = 0; k < LINKS && cur !== 0; k++) {
    const j = indexOf(cur);
    const qx = pos.x[j],
      qy = pos.y[j] - body.h[j] / 2;
    zap(game, x, y, qx, qy, 0.14);
    chain.push(cur);
    game.hurt(cur, 1, shooter);
    x = qx;
    y = qy;
    cur = nextLink(game, qx, qy, JUMP);
  }
  if (chain.length > 0) return;
  // Nobody there: it crackles out to the aim point and forks down to the ground
  zap(game, gx, gy, ax, ay, 0.14);
  const gyd = game.terrain.surfaceY(ax, ay);
  if (gyd - ay < 80) zap(game, ax, ay, ax + (game.rng.fx.next() - 0.5) * 16, gyd, 0.12);
};

export const ARC_GUN: WeaponDef = {
  name: "Arc coil",
  range: RANGE,
  cadence: EVERY,
  fire: arc,
  flash: { color: 0x9ff0ff, radius: 16 },
  muzzleX: 6,
  muzzleY: -9,
};

export const ARC_TROOPER: UnitDef = {
  name: "Arc trooper",
  hw: 3,
  h: 15,
  hp: 4 * 1.6,
  team: TEAM_REGIME,
  score: 300,
  art: "legion.arc",
  pose(game, i) {
    const p = humanoidPose(game, i);
    const cd = game.c.weapon.cd[i];
    if (game.c.intent.fire[i] && cd > EVERY - 0.15) return POSE_FIRING;
    if (p !== POSE_IDLE) return p;
    // The coils brighten as the next shot comes round
    return cd < 0.4 ? POSE_CHARGED + 1 : cd < 0.9 ? POSE_CHARGED : POSE_IDLE;
  },
  weapon: "legion.arc.gun",
  ai: { think: machine(infantryAi({ range: RANGE, push: 26, grenades: false })), every: 3 },
  move: { speed: 26, jump: 200 },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "hit.spark",
  corpse: 1.2,
  draw(game, i, x, y, sink) {
    if (game.sky.night > 0.3) sink.light(x, y - 13, 6, 0xff3b3b, game.sky.night * 0.4);
  },
  onDeath(game, id) {
    const i = indexOf(id);
    machineDown(game, game.core.pos.x[i], game.core.pos.y[i] - 8, 6);
  },
};

export function installArc(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "legion.arc", { w: 12, h: 18, ox: 5, oy: 18, poses: 9, paint: paintArc });
  c.weapons.register("legion.arc.gun", ARC_GUN);
  c.units.register("legion.arc", ARC_TROOPER);
}
