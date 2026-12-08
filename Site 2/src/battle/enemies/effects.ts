/**
 * The army's own effects (the squad's look, registered here so the enemies work without the squad feature): rocket
 * smoke, the launch puff, a flame's fire and the sparks off armour.
 */
import { PARTICLE_EMISSIVE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { EffectDef } from "../game/defs";

const UP = -Math.PI / 2;
const GLOW = PARTICLE_EMISSIVE;

export const EFFECTS: Record<string, EffectDef> = {
  "enemies.smoke": {
    count: 1,
    speed: [4, 12],
    angle: UP,
    spread: 1.2,
    life: [0.8, 1.6],
    gravity: -10,
    size: [1, 2],
    colors: [0x5b5866c0, 0x8a8490a0],
    fade: true,
  },
  "enemies.puff": {
    count: [3, 5],
    speed: [4, 18],
    angle: UP,
    spread: 1.4,
    life: [0.8, 1.6],
    gravity: -10,
    drag: 1,
    size: [2, 3],
    colors: [0x5b5866d0, 0x8a8490a0],
    fade: true,
  },
  /** A burning wreck's tall column of black smoke, rising high and spreading as it goes. */
  "enemies.column": {
    count: 1,
    speed: [22, 34],
    angle: UP,
    spread: 0.25,
    life: [2.6, 3.8],
    gravity: -6,
    drag: 0.3,
    size: [3, 5],
    colors: [0x1c1a20e0, 0x3a3640c0, 0x6a667260],
    ramp: true,
    fade: true,
  },
  "enemies.fire": {
    count: 1,
    speed: [0, 10],
    angle: UP,
    spread: 1.6,
    lift: 20,
    life: [0.2, 0.3],
    size: [1, 2],
    colors: [0xfff3b0ff, 0xffb020ff, 0xff5a1aff],
    ramp: true,
    flags: GLOW,
  },
  "enemies.spark": {
    count: 4,
    speed: [20, 80],
    angle: UP,
    spread: 2.4,
    life: [0.15, 0.25],
    gravity: 160,
    colors: [0xffffffff, 0xfff6c8ff, 0xffd84aff],
    flags: GLOW,
  },
};

export function installEffects(game: BattleGame): void {
  for (const [id, def] of Object.entries(EFFECTS)) game.content.effects.register(id, def);
}
