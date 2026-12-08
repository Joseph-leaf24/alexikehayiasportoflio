/**
 * The Iron Legion's boss, the Colossus: a four-legged siege engine that walks in to 200 px ahead of the squad, each
 * step shaking the ground. Its shoulder cannons lob a shell every 2.5 s, one side then the other; every 8 s its core
 * laser sweeps the ground from far to near. Only its glowing core (the chest, 44 px up) is soft: hits within 10 px of
 * it take × 3, anywhere else × 0.3 with sparks off the armour. Plates break away at 75%, 50% and 25% health; downed,
 * it sinks to its knees and the core blows out before the chain of blasts.
 */
import { indexOf, PARTICLE_EMISSIVE } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import {
  TAG_ARMOURED,
  TAG_BOSS,
  type AiMachine,
  type EffectDef,
  type ProjectileDef,
  type UnitDef,
} from "../../game/defs";
import { hostileTo, TEAM_REGIME } from "../../game/teams";
import { HIT } from "../../physics/damage";
import { lobAt } from "../../physics/weapons";
import { beam, muzzle } from "../../render/beams";
import { LAYER } from "../../render/layers";
import { bossDown, type BossEntry } from "../bosses";
import { scratch } from "../state";
import { advanceX, leaveWreck, scanFor, wreckPose } from "../vehicle";
import { BASE, char, LIGHT, OPTIC, OPTIC_DIM, OPTIC_HOT, OUTLINE, pen, SHADOW, TRIM, type Px } from "./palette";

const STAND = 200;
const STEPS = 6;
const STRIDE = 3;
const SHELL_EVERY = 2.5;
const SHELL_GRAVITY = 300;
const SWEEP_EVERY = 8;
const SWEEP = 1.5;
const SWEEP_FAR = 220;
const SWEEP_NEAR = 20;
const BURN = 0.1;
/** The core, from its feet facing right; hits this close count as on it. */
const CORE_X = 8;
const CORE_Y = -44;
const CORE_R = 10;
const SOFT = 3;
const HARD = 0.3;

/** Poses: 10 per armour state (0–3 plates gone): 6 walking, firing, sweeping, then kneeling twice. */
const PER = 10;
const POSE_FIRE = 6;
const POSE_SWEEP = 7;
const POSE_KNEEL = 8;

/** A thick line from (x0, y0) to (x1, y1), `w` px wide, in whole pixels. */
function limb(px: Px, x0: number, y0: number, x1: number, y1: number, w: number, col: string): void {
  const n = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0), 1);
  for (let k = 0; k <= n; k++) {
    const x = Math.round(x0 + ((x1 - x0) * k) / n),
      y = Math.round(y0 + ((y1 - y0) * k) / n);
    px(x - Math.floor(w / 2), y, w, 1, col);
  }
}

/** One leg: thick at the hip, a knee bending forward, a clawed foot on the ground. */
function leg(px: Px, hx: number, hy: number, fx: number, lift: number, far: boolean): void {
  const kx = Math.round((hx + fx) / 2) + 4,
    ky = Math.round((hy - lift) / 2) - 2;
  const fy = -1 - lift;
  const tone = far ? SHADOW : BASE;
  limb(px, hx, hy, kx, ky, 7, OUTLINE);
  limb(px, kx, ky, fx, fy - 1, 5, OUTLINE);
  limb(px, hx, hy, kx, ky, 5, tone);
  limb(px, kx, ky, fx, fy - 1, 3, far ? OUTLINE : SHADOW);
  px(kx - 2, ky - 1, 4, 3, far ? SHADOW : LIGHT);
  // The foot, with two claws forward
  px(fx - 4, fy - 1, 8, 2, OUTLINE);
  px(fx - 3, fy - 1, 6, 1, tone);
  px(fx + 4, fy, 1, 1, OUTLINE);
  px(fx + 3, fy, 1, 1, OUTLINE);
}

/** 64×72, facing right. */
function paintColossus(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const broken = Math.floor(pose / PER);
  const b = pose % PER;
  const walk = b < STEPS ? b : 0;
  const kneel = b >= POSE_KNEEL ? b - POSE_KNEEL + 1 : 0;
  const drop = [0, 10, 20][kneel];
  const bob = b < STEPS && walk % 3 === 1 ? 1 : 0;
  const dy = drop + bob;
  const hipY = -34 + dy;
  const ph = (walk / STEPS) * Math.PI * 2;
  const foot = (home: number, phase: number) => ({
    x: Math.round(home + (kneel ? 0 : 5 * Math.sin(phase))),
    lift: kneel ? 0 : Math.round(Math.max(0, Math.cos(phase)) * 3),
  });
  // Far legs first, in shadow
  let f = foot(18, ph + Math.PI);
  leg(px, 10, hipY, f.x, f.lift, true);
  f = foot(-16, ph);
  leg(px, -12, hipY, f.x, f.lift, true);
  // The body: a broad hull of overlapping plates
  const top = -63 + dy;
  px(-26, top + 1, 52, 30, OUTLINE);
  px(-24, top, 48, 1, OUTLINE);
  px(-25, top + 1, 50, 28, BASE);
  for (let row = 0; row < 3; row++) {
    const y = top + 2 + row * 9;
    // Each row of plates overlaps the one below: a light lip, a dark underside, seams staggered
    px(-25, y, 50, 1, LIGHT);
    px(-25, y + 7, 50, 1, SHADOW);
    for (let x = -24 + (row % 2) * 5; x < 24; x += 10) {
      px(x, y, 1, 8, OUTLINE);
      px(x + 2, y + 2, 1, 1, TRIM);
    }
  }
  px(-25, top + 26, 50, 3, SHADOW);
  // Plates broken away: dark frame and cabling showing through
  const hole = (x: number, y: number, w: number, h: number) => {
    px(x, y, w, h, OUTLINE);
    px(x + 1, y + 1, w - 2, h - 2, SHADOW);
    for (let k = 1; k < w - 1; k += 3) px(x + k, y + 1 + (k % 2), 1, h - 3, OPTIC_DIM);
  };
  if (broken >= 1) hole(-22, top + 3, 10, 7);
  if (broken >= 2) hole(-14, top + 19, 12, 7);
  if (broken >= 3) hole(14, top + 2, 9, 6);
  // The sensor head at the front, with its optic slit
  px(17, top - 4, 10, 8, OUTLINE);
  px(18, top - 3, 8, 6, BASE);
  px(18, top - 3, 8, 1, LIGHT);
  px(21, top, 5, 1, OPTIC);
  // Shoulder cannons: housings and barrels, recoiled 2 px when firing
  const rec = b === POSE_FIRE ? -2 : 0;
  for (const [y, far] of [
    [top - 6, true],
    [top - 3, false],
  ] as const) {
    px(-8, y - 1, 14, 6, OUTLINE);
    px(-7, y, 12, 4, far ? SHADOW : BASE);
    if (!far) px(-7, y, 12, 1, LIGHT);
    px(5 + rec, y + 1, 20, 3, OUTLINE);
    px(6 + rec, y + 2, 18, 1, far ? SHADOW : TRIM);
    px(24 + rec, y + 1, 2, 3, OUTLINE);
  }
  // The core in the chest: 6×6 with a hot centre; flared to 8×8 for the sweep
  const cy = CORE_Y + dy;
  if (b === POSE_SWEEP) {
    px(CORE_X - 5, cy - 5, 10, 10, OUTLINE);
    px(CORE_X - 4, cy - 4, 8, 8, OPTIC_HOT);
    px(CORE_X - 2, cy - 2, 4, 4, "#ffffff");
  } else {
    px(CORE_X - 4, cy - 4, 8, 8, OUTLINE);
    px(CORE_X - 3, cy - 3, 6, 6, OPTIC);
    px(CORE_X - 1, cy - 1, 2, 2, OPTIC_HOT);
  }
  // Near legs over the body's skirt
  f = foot(14, ph);
  leg(px, 12, hipY, f.x, f.lift, false);
  f = foot(-18, ph + Math.PI);
  leg(px, -10, hipY, f.x, f.lift, false);
  if (kneel === 2) char(c);
}

export const COLOSSUS_SHELL: ProjectileDef = {
  art: "ord.shell",
  speed: 200,
  life: 4,
  damage: 0,
  gravity: SHELL_GRAVITY,
  radius: 2,
  explode: { r: 30 },
  look: { colors: [0xffb0a0ff, 0x4a5058ff], size: 3 },
  glow: { color: 0xff3b3b, radius: 10, intensity: 0.6 },
};

const PLATES: EffectDef = {
  count: [10, 14],
  speed: [40, 110],
  angle: -Math.PI / 2,
  spread: 2.4,
  life: [0.8, 1.4],
  gravity: 420,
  size: [1, 2],
  colors: [0x4a5058ff, 0x7a828cff, 0x2a2e34ff, 0xc8ced9ff],
  collide: true,
  fade: true,
};

/** Its walk frame now, from the clock while it walks. */
const step = (game: BattleGame, i: number) => (game.core.vel.vx[i] !== 0 ? Math.floor(game.now * STRIDE) % STEPS : 0);

const v = { vx: 0, vy: 0 };
const hits: number[] = [];

/** Each think: footfalls, the target, and the cannons (scratch: n the walk frame, a the next shell, c its side). */
function fight(game: BattleGame, id: number, i: number, dt: number): number {
  const { intent, ai, unit } = game.c;
  const { pos } = game.core;
  const s = scratch(game, id);
  const fr = step(game, i);
  if (fr !== s.n && game.core.vel.vx[i] !== 0 && (fr === 0 || fr === STEPS / 2)) {
    game.shake(2.5);
    game.effect("dust.kick", pos.x[i] - 16, pos.y[i]);
    game.effect("dust.kick", pos.x[i] + 16, pos.y[i]);
  }
  s.n = fr;
  if ((ai.scanT[i] -= dt) <= 0) {
    ai.scanT[i] = 0.3;
    intent.target[i] = scanFor(game, i, 320, 240, false, 44);
  }
  const tgt = intent.target[i];
  if (tgt === 0 || !game.fighting(tgt)) return (intent.target[i] = 0);
  const j = indexOf(tgt);
  unit.facing[i] = pos.x[j] >= pos.x[i] ? 1 : -1;
  if ((s.a -= dt) > 0) return tgt;
  s.a = SHELL_EVERY;
  s.c = 1 - s.c;
  const f = unit.facing[i];
  const gx = pos.x[i] + f * 25,
    gy = pos.y[i] - 63 + (s.c ? 3 : 0);
  lobAt(gx, gy, pos.x[j] + (game.rng.combat.next() - 0.5) * 20, pos.y[j], SHELL_GRAVITY, 200, v);
  game.shoot("legion.shell", gx, gy, v.vx, v.vy, { owner: id });
  muzzle(game, gx, gy, 0xff8a7a);
  game.flash(gx, gy, 30, 0xff8a7a, 1.5, 0.12);
  game.effect("enemies.puff", gx, gy);
  s.b = game.now + 0.2;
  return tgt;
}

const COLOSSUS_AI: AiMachine = {
  initial: "advance",
  states: {
    advance: {
      run(game, id, i, dt) {
        const go = game.core.pos.x[i] > advanceX(game) + STAND;
        game.c.intent.move[i] = go ? -1 : 0;
        fight(game, id, i, dt);
        if (!go) return "fight";
      },
    },
    fight: {
      run(game, id, i, dt) {
        game.c.intent.move[i] = 0;
        const tgt = fight(game, id, i, dt);
        if (tgt !== 0 && game.c.ai.t[i] >= SWEEP_EVERY) return "sweep";
      },
    },
    sweep: {
      enter(game, id) {
        scratch(game, id).x = 0;
      },
      run(game, id, i, dt) {
        game.c.intent.move[i] = 0;
        const { pos } = game.core;
        const f = game.c.unit.facing[i];
        const k = Math.min(1, game.c.ai.t[i] / SWEEP);
        const gx = pos.x[i] + f * (SWEEP_FAR + (SWEEP_NEAR - SWEEP_FAR) * k);
        const gy = game.terrain.surfaceY(gx, pos.y[i] - 60);
        const cx = pos.x[i] + f * CORE_X,
          cy = pos.y[i] + CORE_Y;
        // x: until the beam's next burn
        const s = scratch(game, id);
        if ((s.x -= dt) <= 0) {
          s.x = BURN;
          beam(game, cx, cy, gx, gy, 0xff3b3bff, 3, BURN + 0.02);
          const n = game.world.spatial.segment(cx, cy, gx, gy, 6, hostileTo(TEAM_REGIME), hits);
          for (let h = 0; h < n; h++) if (game.fighting(hits[h])) game.hurt(hits[h], 1, id);
          game.explode(gx, gy, { r: 5, damage: 0, knock: 0 }, id, TEAM_REGIME);
        }
        if (k >= 1) return "fight";
      },
    },
  },
};

/** States, in key order + 1. */
const ST_SWEEP = 3;

export const COLOSSUS: UnitDef = {
  name: "Colossus",
  hw: 30,
  h: 70,
  hp: 600 * 1.6,
  team: TEAM_REGIME,
  score: 9000,
  art: "legion.colossus",
  pose(game, i) {
    const broken = Math.min(3, scratch(game, game.world.idOf(i)).y);
    let b = game.core.vel.vx[i] !== 0 ? step(game, i) : 0;
    if (game.c.ai.state[i] === ST_SWEEP) b = POSE_SWEEP;
    else if (game.now < scratch(game, game.world.idOf(i)).b) b = POSE_FIRE;
    return broken * PER + b;
  },
  layer: LAYER.VEHICLES,
  ai: { think: machine(COLOSSUS_AI), every: 3 },
  move: { speed: 14, jump: 0, climb: 0, stepUp: 4 },
  tags: TAG_BOSS | TAG_ARMOURED,
  corpse: 0.05,
  draw(game, i, x, y, sink) {
    // The core's pulse ring, and its glow
    const f = game.c.unit.facing[i];
    const cx = x + f * CORE_X,
      cy = y + CORE_Y;
    const r = 4 + ((game.now * 6) % 4);
    for (let k = 0; k < 12; k++) {
      const a = (k / 12) * Math.PI * 2;
      sink.particle(
        Math.round(cx + Math.cos(a) * r),
        Math.round(cy + Math.sin(a) * r),
        1,
        0xff3b3b80,
        PARTICLE_EMISSIVE
      );
    }
    sink.light(cx, cy, 18, 0xff3b3b, 0.5 + 0.5 * game.sky.night);
  },
  onHurt(game, id, dmg) {
    const i = indexOf(id);
    const { pos, health } = game.core;
    const f = game.c.unit.facing[i];
    const cx = pos.x[i] + f * CORE_X,
      cy = pos.y[i] + CORE_Y;
    let k = 1;
    if (!Number.isNaN(HIT.x)) {
      k = Math.hypot(HIT.x - cx, HIT.y - cy) <= CORE_R ? SOFT : HARD;
      if (k === HARD) game.effect("hit.spark", HIT.x, HIT.y);
    }
    dmg *= k;
    // y: plates broken off so far; one more at each quarter of health lost
    const s = scratch(game, id);
    const after = (health.hp[i] - dmg) / health.max[i];
    const broken = after <= 0.25 ? 3 : after <= 0.5 ? 2 : after <= 0.75 ? 1 : 0;
    if (broken > s.y && after > 0) {
      s.y = broken;
      game.effect("legion.plates", pos.x[i] + (game.rng.fx.next() - 0.5) * 30, pos.y[i] - 50);
      game.shake(2);
    }
    return dmg;
  },
  onDeath(game, id) {
    // It sinks to its knees, 0.35 s a stage, the core blows out, then the chain
    const i = indexOf(id);
    const s = scratch(game, id);
    const base = Math.min(3, s.y) * PER;
    const { pos } = game.core;
    const f = game.c.unit.facing[i];
    const cx = pos.x[i] + f * CORE_X,
      cy = pos.y[i] + CORE_Y;
    const w = leaveWreck(game, id, base + POSE_KNEEL, 0, 600);
    game.at(0.35, (g) => wreckPose(g, w, base + POSE_KNEEL + 1));
    game.at(0.7, (g) => {
      g.flash(cx, cy + 20, 120, 0xffb0a0, 3, 0.3);
      g.explode(cx, cy + 20, { r: 40, dig: 0.4 }, 0, TEAM_REGIME);
      g.shake(5);
    });
    bossDown(game, id, 0.8);
  },
};

export const COLOSSUS_BOSS: BossEntry = { id: "legion.colossus", name: "Colossus", air: false };

export function installColossus(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "legion.colossus", {
    w: 76,
    h: 78,
    ox: 38,
    oy: 78,
    poses: PER * 4,
    paint: paintColossus,
  });
  c.projectiles.register("legion.shell", COLOSSUS_SHELL);
  c.effects.register("legion.plates", PLATES);
  c.units.register("legion.colossus", COLOSSUS);
}
