/**
 * The Brood's crawler: a fast low bug that comes in packs of 4–8, runs at the squad, pounces from 50 px and bites;
 * it climbs walls rather than jumping them, and bursts in a green splat that stains the ground.
 */
import { indexOf } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_INFANTRY, type UnitDef } from "../../game/defs";
import { TEAM_REGIME } from "../../game/teams";
import { leapAi, leapPose, type LeapSpec } from "../leap";
import { BASE, LIGHT, OUTLINE, pen, SHADOW, splat, VIOLET, VIOLET_LIGHT } from "./palette";

const WALKS = 4;
const POSE_POUNCE = WALKS;

export const CRAWLER_LEAP: LeapSpec = {
  sight: 180,
  height: 60,
  leapAt: 50,
  leapVx: 140,
  leapVy: -180,
  leapCd: 0.9,
  damage: 1,
  biteCd: 0.9,
  landFx: "dust.kick",
};

/** 10×6, facing right: three body segments with a violet back stripe, mandibles at the front, six 1 px legs. */
function paintCrawler(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const pounce = pose === POSE_POUNCE;
  // Legs: three pairs rippling front to back
  for (let k = 0; k < 3; k++) {
    const x = -3 + k * 3;
    const up = !pounce && (pose + k) % 2 === 1 ? 1 : 0;
    px(x - 1, -2 - up, 1, 1 + up, SHADOW);
    px(x - 1 + (pounce ? -1 : 0), -1, 1, 1, OUTLINE);
    px(x + 1, -2, 1, 2 - up, OUTLINE);
  }
  // The body: stretched long in the pounce
  const len = pounce ? 10 : 8;
  const x0 = pounce ? -5 : -4;
  px(x0, -5, len, 3, OUTLINE);
  for (let s = 0; s < 3; s++) {
    const sx = x0 + 1 + s * Math.floor(len / 3);
    px(sx, -4, Math.floor(len / 3) - 1, 2, BASE);
    px(sx, -4, Math.floor(len / 3) - 1, 1, LIGHT);
  }
  px(x0 + 1, -5, len - 3, 1, VIOLET);
  px(x0 + 2, -5, 1, 1, VIOLET_LIGHT);
  // The head and mandibles, open in the pounce
  const hx = x0 + len;
  px(hx - 1, -4, 2, 2, BASE);
  px(hx + 1, -4, 1, 1, OUTLINE);
  px(hx + 1, pounce ? -2 : -3, 1, 1, OUTLINE);
  if (pounce) px(hx + 2, -5, 1, 1, OUTLINE);
}

export const CRAWLER: UnitDef = {
  name: "Crawler",
  hw: 5,
  h: 6,
  hp: 2 * 1.6,
  team: TEAM_REGIME,
  score: 50,
  art: "brood.crawler",
  pose: (game, i) => leapPose(game, i, WALKS, POSE_POUNCE),
  ai: { think: machine(leapAi(CRAWLER_LEAP)), every: 3 },
  move: { speed: 70, jump: 150, climb: 60, ladders: true, autoJump: true },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "brood.splat",
  corpse: 0.3,
  onDeath(game, id) {
    const i = indexOf(id);
    splat(game, game.core.pos.x[i], game.core.pos.y[i] - 3);
  },
};

export function installCrawler(game: BattleGame): void {
  registerShapeArt(game.content, "brood.crawler", {
    w: 14,
    h: 7,
    ox: 6,
    oy: 7,
    poses: WALKS + 1,
    paint: paintCrawler,
  });
  game.content.units.register("brood.crawler", CRAWLER);
}
