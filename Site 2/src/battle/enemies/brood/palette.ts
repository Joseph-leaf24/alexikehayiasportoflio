/**
 * The Brood's look: green flesh with a light top and a shadow underside, a dark olive outline, violet
 * carapace and sacs, and acid that glows at night. Creatures: on death, a green splat that stains the ground a while,
 * never sparks. Shared by every Brood unit's hand-drawn art.
 */
import { PARTICLE_EMISSIVE } from "@/engine";
import type { BattleGame } from "../../game/BattleGame";
import type { EffectDef } from "../../game/defs";

export const BASE = "#7fbf3f";
export const SHADOW = "#3d5a1e";
export const LIGHT = "#c8e08a";
export const OUTLINE = "#1e2a10";
export const VIOLET = "#8a4fbf";
export const VIOLET_DARK = "#5a2f80";
export const VIOLET_LIGHT = "#b88ae0";
export const ACID = "#b6ff3a";
export const DIRT = "#6a5034";
export const ACID_RGB = 0xb6ff3a;

export { char, pen, type Px } from "../legion/palette";

export const BROOD_EFFECTS: Record<string, EffectDef> = {
  /** The splat: a burst of green and acid. */
  "brood.splat": {
    count: [8, 12],
    speed: [30, 90],
    angle: -Math.PI / 2,
    spread: 2.2,
    life: [0.4, 0.8],
    gravity: 380,
    size: [1, 2],
    colors: [0x7fbf3fff, 0x3d5a1eff, 0xb6ff3aff, 0xc8e08aff],
    collide: true,
    fade: true,
  },
  /** The stain it leaves: a few drops that lie on the ground 3 s. */
  "brood.stain": {
    count: [4, 6],
    speed: [10, 40],
    angle: -Math.PI / 2,
    spread: 2.6,
    life: [3, 3.2],
    gravity: 420,
    size: [1, 1],
    colors: [0x3d5a1eff, 0x7fbf3fe0],
    collide: true,
    fade: true,
  },
  /** Acid rising off a puddle or a drip from a mouth. */
  "brood.acid": {
    count: 1,
    speed: [4, 14],
    angle: -Math.PI / 2,
    spread: 0.8,
    life: [0.3, 0.7],
    gravity: -20,
    size: [1, 1],
    colors: [0xb6ff3ac0, 0xe0ff9aa0],
    flags: PARTICLE_EMISSIVE,
    fade: true,
  },
  /** Dirt thrown up where something tunnels or bursts out. */
  "brood.rumble": {
    count: [2, 4],
    speed: [10, 40],
    angle: -Math.PI / 2,
    spread: 1.4,
    life: [0.3, 0.6],
    gravity: 300,
    size: [1, 2],
    colors: [0x6a5034ff, 0x8a7050ff, 0x4a3824ff],
    collide: true,
    fade: true,
  },
};

/** A creature's end: the splat and the stain. */
export function splat(game: BattleGame, x: number, y: number): void {
  game.effect("brood.splat", x, y);
  game.effect("brood.stain", x, y);
}

/** Register the Brood's effects (once). */
export function installBroodEffects(game: BattleGame): void {
  for (const [id, def] of Object.entries(BROOD_EFFECTS))
    if (!game.content.effects.has(id)) game.content.effects.register(id, def);
}
