/**
 * The level's ambient effects, as the old game's `ambient` made them: flames over
 * fires, braziers and the sprite props that burn (`asset(id).flames`), smoke from their `smoke`, and spray at a
 * waterfall's foot. The old ran every frame, about 60 times a second; this runs 15 times, so it makes four times as
 * much per run (two flames where the old made one at even odds, and so on). Campfires and braziers also spit embers
 * and campfires send up a column of wood smoke; after dark moths flutter round the lamps.
 */
import { asset } from "@/battle/art/assets";
import { PARTICLE_ADDITIVE, PARTICLE_EMISSIVE, TILE, type System } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { Content } from "../game/content";
import type { EffectDef } from "../game/defs";
import { emitEffect } from "../render";
import type { LevelSource } from "./generator";

const UP = -Math.PI / 2;

const EFFECTS: Readonly<Record<string, EffectDef>> = {
  /** The old `flame`: a lick of fire rising off a campfire, a brazier or a wreck. */
  "level.flame": {
    count: 1,
    speed: [26, 46],
    angle: UP,
    spread: 0.3,
    life: [0.4, 0.7],
    gravity: -20,
    size: [1, 2],
    colors: [0xfff3b0ff, 0xffb020ff, 0xff5a1aff],
    ramp: true,
    flags: PARTICLE_EMISSIVE | PARTICLE_ADDITIVE,
  },
  /** The old `puff`: dark smoke drifting up. */
  "level.smoke": {
    count: 1,
    speed: [8, 22],
    angle: UP,
    spread: 1,
    life: [1, 2],
    gravity: -4,
    size: [2, 4],
    colors: [0x2b2830c0, 0x5b5866a0],
    ramp: true,
    fade: true,
  },
  /** Embers spat up off a campfire or a brazier, drifting high and winking out. */
  "level.ember": {
    count: 1,
    speed: [30, 60],
    angle: UP,
    spread: 0.6,
    life: [0.8, 1.6],
    gravity: -12,
    size: [1, 1],
    colors: [0xffe080ff, 0xff8a20ff, 0xc03a10ff],
    ramp: true,
    flags: PARTICLE_EMISSIVE | PARTICLE_ADDITIVE,
  },
  /** A campfire's tall column of grey wood smoke, lighter than a wreck's. */
  "level.woodsmoke": {
    count: 1,
    speed: [10, 18],
    angle: UP,
    spread: 0.35,
    life: [2, 3.4],
    gravity: -6,
    size: [2, 5],
    colors: [0x6a6870a0, 0x9a98a060, 0xb8b6be30],
    ramp: true,
    fade: true,
  },
  /** A moth fluttering round a lamp after dark: a pale speck darting every which way. */
  "level.moth": {
    count: 1,
    speed: [8, 20],
    angle: 0,
    spread: Math.PI,
    life: [0.3, 0.7],
    size: [1, 1],
    colors: [0xfff0c8ff, 0xe8d8b0ff],
    flags: PARTICLE_EMISSIVE,
  },
  /** A puff of exhaust from a car's tail pipe. */
  "level.exhaust": {
    count: 1,
    speed: [4, 10],
    angle: UP,
    spread: 0.8,
    life: [0.6, 1.1],
    gravity: -3,
    size: [1, 2],
    colors: [0x8a8a92a0, 0xb0b0b850],
    ramp: true,
    fade: true,
  },
  /** Droplets thrown up where a waterfall crashes down, falling back. */
  "level.splash": {
    count: 1,
    speed: [30, 70],
    angle: UP,
    spread: 0.9,
    life: [0.4, 0.8],
    gravity: 240,
    size: [1, 1],
    colors: [0xf4fcffff, 0xb8e8f8ff],
  },
  /** Spray at a waterfall's foot, blown a little left. */
  "level.mist": {
    count: 1,
    speed: [8, 22],
    angle: UP,
    spread: 1,
    life: [1.2, 2.2],
    size: [2, 4],
    colors: [0xe8f6fa99],
    fade: true,
  },
};

export function registerAmbientEffects(content: Content): void {
  for (const [id, def] of Object.entries(EFFECTS)) content.effects.register(id, def);
}

/** Two flames at (x, y), each up to 4 px either side, as two frames of the old. */
function flames(game: BattleGame, x: number, y: number): void {
  for (let k = 0; k < 2; k++) emitEffect(game, "level.flame", x + (game.rng.fx.next() - 0.5) * 8, y);
}

/** The `level.ambient` system: the props in view (and 20 px either side) burn, smoke and spray. */
export function ambientSystem(game: BattleGame, level: LevelSource): System {
  return {
    name: "level.ambient",
    phase: "effects",
    every: 2,
    run() {
      const r = game.rng.fx;
      const cam = game.camera;
      const off = game.origin.cols * TILE;
      const night = game.sky.night > 0.4;
      for (const p of level.old.props) {
        const x = p.x - off;
        if (x < cam.left - 20 || x > cam.right + 20) continue;
        if (p.kind === "fire" || p.kind === "brazier") {
          const fy = p.kind === "brazier" ? p.y - 8 : p.y;
          flames(game, x, fy);
          if (r.next() < 0.5) emitEffect(game, "level.ember", x + (r.next() - 0.5) * 6, fy - 2);
          if (p.kind === "fire" && r.next() < 0.45) emitEffect(game, "level.woodsmoke", x, fy - 8, { vx: 3 });
        } else if (night && (p.kind === "floodlight" || p.kind === "lantern" || p.kind === "streetlight")) {
          // Moths round the lamps after dark
          if (r.next() < 0.35) {
            const [mx, my] = p.kind === "floodlight" ? [0, -27] : p.kind === "lantern" ? [3, -10] : [5, -24];
            emitEffect(game, "level.moth", x + mx + (r.next() - 0.5) * 8, p.y + my + (r.next() - 0.5) * 6);
          }
        } else if (p.kind === "sprite" && !p.back) {
          const a = asset(p.id);
          // Spots are from its top-left, mirrored when it faces left
          const at = (fx: number) => x + (p.flip ? a.w / 2 - fx : fx - a.w / 2);
          if (a.flames) for (const [fx, fy] of a.flames) flames(game, at(fx), p.y - a.h + fy);
          if (a.smoke && r.next() < 0.6)
            for (const [fx, fy] of a.smoke) emitEffect(game, "level.smoke", at(fx), p.y - a.h + fy);
        } else if (p.kind === "waterfall") {
          for (let k = 0; k < 3; k++) emitEffect(game, "level.mist", x + r.next() * p.w, p.y + p.h - 2, { vx: -4 });
          for (let k = 0; k < 3; k++) emitEffect(game, "level.splash", x + r.next() * p.w, p.y + p.h - 1);
        }
      }
    },
  };
}
