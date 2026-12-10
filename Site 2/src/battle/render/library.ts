/**
 * The shared effect library: fireballs, smoke, sparks, dust, splashes and casings.
 * Content refers to them by id ("blast.fire"); a feature adds its own effects the same way, under its own prefix.
 */
import { PARTICLE_ADDITIVE, PARTICLE_EMISSIVE } from "@/engine";
import type { Content } from "../game/content";
import type { EffectDef } from "../game/defs";

const GLOW = PARTICLE_EMISSIVE | PARTICLE_ADDITIVE;
const UP = -Math.PI / 2;

export const EFFECTS: Readonly<Record<string, EffectDef>> = {
  /** The fireball of an ordinary blast: white-hot to red, rising a little. */
  "blast.fire": {
    count: [16, 22],
    speed: [30, 150],
    life: [0.25, 0.6],
    gravity: -40,
    drag: 2.2,
    size: [1, 3],
    colors: [0xfff3b0ff, 0xffd23fff, 0xff8a1aff, 0xc8341aff],
    ramp: true,
    flags: GLOW,
    jitter: 3,
    light: { color: 0xffa050, radius: 70, intensity: 1.8, life: 0.3 },
  },
  "blast.smoke": {
    count: [6, 10],
    speed: [8, 40],
    life: [0.9, 1.6],
    gravity: -26,
    drag: 1.2,
    size: [2, 3],
    // Lit orange from the fire under it at first, then sooty, then a pale grey-violet as it thins
    colors: [0xd0703ae0, 0x5b5866d0, 0x6a5a70c0, 0x9a90a8a0],
    ramp: true,
    fade: true,
    jitter: 6,
  },
  /** The white-hot heart of a blast: a tight, brief burst. */
  "blast.core": {
    count: [5, 7],
    speed: [10, 50],
    life: [0.06, 0.14],
    size: [2, 3],
    colors: [0xffffffff, 0xfff8d0ff],
    flags: GLOW,
    jitter: 2,
  },
  /** A ring of sparks racing out from a blast, flat and quick. */
  "blast.ring": {
    count: [18, 22],
    speed: [150, 175],
    life: [0.12, 0.2],
    drag: 3,
    colors: [0xfff4c0ff, 0xffc040ff, 0xff7a20ff],
    ramp: true,
    flags: GLOW,
  },
  /** Embers drifting up off a blast, flickering out over a couple of seconds. */
  "blast.embers": {
    count: [5, 9],
    speed: [20, 70],
    angle: UP,
    spread: 2.2,
    lift: 30,
    life: [1, 2.4],
    gravity: -18,
    drag: 0.9,
    colors: [0xffe080ff, 0xff9a30ff, 0xff4a2aff, 0xa02a2a80],
    ramp: true,
    fade: true,
    flags: GLOW,
    jitter: 5,
  },
  /** A bullet striking rock. */
  "hit.spark": {
    count: [2, 4],
    speed: [30, 90],
    angle: UP,
    spread: 2.4,
    life: [0.1, 0.22],
    gravity: 300,
    colors: [0xffe27aff, 0xffb020ff],
    ramp: true,
    flags: GLOW,
  },
  /** A bullet striking a body. */
  "hit.flesh": {
    count: [2, 3],
    speed: [20, 60],
    angle: UP,
    spread: 2,
    life: [0.15, 0.3],
    gravity: 400,
    colors: [0xc8302aff, 0x8a1e1eff],
  },
  "dust.kick": {
    count: 1,
    speed: [4, 14],
    angle: UP,
    spread: 1.5,
    life: [0.35, 0.6],
    gravity: -8,
    colors: [0x9a8a78c0],
    fade: true,
  },
  /** Landing in water, or a body falling in. */
  splash: {
    count: [6, 10],
    speed: [40, 110],
    angle: UP,
    spread: 1.3,
    life: [0.3, 0.55],
    gravity: 420,
    colors: [0xe0f6ffff, 0x8fd3ffff],
  },
  /** A spent case, flicked up and out, lying where it lands a moment. */
  casing: {
    count: 1,
    speed: [30, 60],
    angle: UP,
    spread: 0.9,
    life: [1.6, 2.6],
    gravity: 620,
    colors: [0xc8a050ff],
    collide: true,
  },
  "muzzle.smoke": {
    count: 1,
    speed: [4, 12],
    life: [0.3, 0.5],
    gravity: -20,
    size: [1, 2],
    colors: [0x8a8490a0],
    fade: true,
  },
  /** A soldier going down: a puff of dust and a few dark chips. */
  "death.trooper": {
    count: [4, 6],
    speed: [20, 70],
    angle: UP,
    spread: 2.2,
    life: [0.3, 0.7],
    gravity: 380,
    colors: [0x5a4a3aff, 0x8a7a68ff, 0x3a3630ff],
    collide: true,
  },
  /** A falling structure hitting the ground. */
  "impact.dust": {
    count: [14, 20],
    speed: [20, 70],
    angle: UP,
    spread: 2.6,
    life: [0.8, 1.6],
    gravity: -10,
    drag: 1.5,
    size: [2, 3],
    colors: [0x9a9088c0, 0x7e7670a0],
    fade: true,
    jitter: 12,
  },
  /** Steam where lava meets water. */
  steam: {
    count: [3, 5],
    speed: [10, 30],
    angle: UP,
    spread: 1,
    life: [0.6, 1.1],
    gravity: -30,
    colors: [0xe8eef4b0],
    fade: true,
  },
  /** Fire licking up from a burning cell. */
  flame: {
    count: 1,
    speed: [6, 20],
    angle: UP,
    spread: 0.8,
    life: [0.25, 0.45],
    gravity: -40,
    colors: [0xffd23fff, 0xff8a1aff, 0xc8341aff],
    ramp: true,
    flags: GLOW,
  },
};

export function registerEffects(content: Content): void {
  for (const [id, def] of Object.entries(EFFECTS)) content.effects.register(id, def);
}
