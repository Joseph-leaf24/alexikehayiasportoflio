/**
 * The Iron Legion's look: gunmetal plate with a light top-left and a shadow bottom-right, a near-black
 * outline, pale trim, rivets as single light pixels, and red optics that glow at night. Machines: on death, sparks
 * and a small blast, never blood. Shared by every Legion unit's hand-drawn art.
 */
import type { BattleGame } from "../../game/BattleGame";
import { TEAM_REGIME } from "../../game/teams";

export const BASE = "#4a5058";
export const SHADOW = "#2a2e34";
export const LIGHT = "#7a828c";
export const OUTLINE = "#14161a";
export const TRIM = "#c8ced9";
export const OPTIC = "#ff3b3b";
export const OPTIC_DIM = "#8a1e1e";
export const OPTIC_HOT = "#ffb0a0";
/** The optics' RGB, for lights and beams. */
export const OPTIC_RGB = 0xff3b3b;

export type Px = (x: number, y: number, w: number, h: number, col: string) => void;

/** A pixel pen on a context: whole-pixel rectangles in one colour. */
export const pen =
  (c: CanvasRenderingContext2D): Px =>
  (x, y, w, h, col) => {
    c.fillStyle = col;
    c.fillRect(x, y, w, h);
  };

/** Darken what's drawn so far to a charred wreck (only where there's paint). */
export function char(c: CanvasRenderingContext2D): void {
  c.save();
  c.globalCompositeOperation = "source-atop";
  c.fillStyle = "rgba(18,14,12,0.62)";
  c.fillRect(-200, -200, 400, 400);
  c.restore();
}

/** A machine's end: sparks, a puff and a small blast that doesn't dig. */
export function machineDown(game: BattleGame, x: number, y: number, r: number): void {
  game.effect("hit.spark", x, y, { count: 3 });
  game.effect("impact.dust", x, y);
  game.explode(x, y, { r, dig: 0, damage: 2 }, 0, TEAM_REGIME);
}
