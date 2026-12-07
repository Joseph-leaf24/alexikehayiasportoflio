/**
 * The Iron Legion's scuttler: a spider drone that skitters at the squad in packs, leaps onto them and stings; it clings
 * a moment to a wall it runs into, sparks when it lands, and goes up in a small blast when destroyed.
 */
import { indexOf } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_INFANTRY, type UnitDef } from "../../game/defs";
import { TEAM_REGIME } from "../../game/teams";
import { leapAi, leapPose, type LeapSpec } from "../leap";
import { BASE, LIGHT, machineDown, OPTIC, OUTLINE, pen, SHADOW, TRIM } from "./palette";

const WALKS = 4;
const POSE_LEAP = WALKS;

export const SCUTTLER_LEAP: LeapSpec = {
  sight: 200,
  height: 60,
  leapAt: 80,
  leapVx: 160,
  leapVy: -220,
  leapCd: 1,
  damage: 1,
  biteCd: 0.8,
  landFx: "hit.spark",
  cling: 0.5,
};

/**
 * 12×8, facing right: a flat oval body 8×3 on top (plates, a trim ridge, a rivet), a red eye slit at the front, and
 * four 2 px legs bending down to the corners; walking, front and back pairs lift and reach by turns; leaping, tucked.
 */
function paintScuttler(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const tucked = pose === POSE_LEAP;
  const lift = tucked ? 0 : pose % 2;
  const front = pose === 1 || pose === 2;
  // Legs: from the body's edge out and down to the ground at the corners (2 px thick)
  const leg = (dir: number, near: boolean, up: number) => {
    if (tucked) {
      px(dir > 0 ? 1 : -3, -3, 2, 2, SHADOW);
      return;
    }
    const reach = near ? 4 : 6;
    const x0 = dir > 0 ? 2 : -4;
    px(x0, -5, 2, 1, SHADOW);
    px(dir > 0 ? reach - 1 : -reach - 1, -4 - up, 2, 2, SHADOW);
    px(dir > 0 ? reach : -reach - 1, -2 - up, 1, 2 - (up ? 0 : 0), OUTLINE);
  };
  leg(1, false, front ? lift : 0);
  leg(-1, false, front ? 0 : lift);
  // Body: outline, plates in two tones, light top-left, a trim ridge and a rivet
  px(-4, -8, 8, 1, OUTLINE);
  px(-5, -7, 10, 2, OUTLINE);
  px(-3, -7, 7, 1, BASE);
  px(-4, -6, 8, 1, SHADOW);
  px(-3, -7, 3, 1, LIGHT);
  px(-1, -8, 3, 1, TRIM);
  px(-2, -6, 1, 1, LIGHT);
  // The red eye slit at the front
  px(3, -6, 3, 1, OPTIC);
  // Near legs, drawn over the body's lower edge
  leg(1, true, front ? 0 : lift);
  leg(-1, true, front ? lift : 0);
}

export const SCUTTLER: UnitDef = {
  name: "Scuttler",
  hw: 6,
  h: 8,
  hp: 3 * 1.6,
  team: TEAM_REGIME,
  score: 120,
  art: "legion.scuttler",
  pose: (game, i) => leapPose(game, i, WALKS, POSE_LEAP),
  ai: { think: machine(leapAi(SCUTTLER_LEAP)), every: 3 },
  move: { speed: 60, jump: 180, autoJump: true },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "hit.spark",
  corpse: 0.4,
  draw(game, i, x, y, sink) {
    // The eye glows at night
    if (game.sky.night > 0.3) sink.light(x + game.c.unit.facing[i] * 4, y - 6, 8, 0xff3b3b, game.sky.night * 0.6);
  },
  onDeath(game, id) {
    const i = indexOf(id);
    machineDown(game, game.core.pos.x[i], game.core.pos.y[i] - 4, 10);
  },
};

export function installScuttler(game: BattleGame): void {
  registerShapeArt(game.content, "legion.scuttler", {
    w: 14,
    h: 9,
    ox: 7,
    oy: 9,
    poses: WALKS + 1,
    paint: paintScuttler,
  });
  game.content.units.register("legion.scuttler", SCUTTLER);
}
