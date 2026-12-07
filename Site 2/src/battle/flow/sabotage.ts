/**
 * Sabotage: three relay masts stand along the way, at the squad's advance + 600, + 1,000 and + 1,400 from the level's
 * start, each placed on the surface as the view nears it with 2–3 troopers guarding it. A mast never moves or fires;
 * the squad attacks it like any enemy. Destroyed, it topples over 0.75 s and bursts; the last one sets off a chain of
 * 8 blasts toward it over 1.5 s, and the mission is done. Art drawn by hand (original).
 *
 * System: flow.sabotage (spawn, every 10 ticks).
 */
import { indexOf } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { TAG_STRUCTURE, type UnitDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { LAYER } from "../render/layers";
import { SQUAD } from "../squad/squad";
import { leaveWreck, wreckPose } from "../enemies/vehicle";
import { completeMission, MISSION, type Mission } from "./missions";

const SPOTS = [600, 1000, 1400];
/** How far past the view's right edge a mast is placed. */
const LEAD = 60;
const STILL = { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false };
/** Poses: the tip light off and on, then three toppling further. */
const BLINK = 2;
export const MAST_FALL = BLINK;
const FALLS = 3;

const OUTLINE = "#14121a";
const STEEL = "#8a909c";
const STEEL_DARK = "#4e5460";
const DISH = "#c8ccd4";
const RED = "#ff3b30";
const RED_DIM = "#6a1a18";

/**
 * 12×42, feet at the bottom centre: two uprights with 1 px diagonal bracing, a dish near the top, a red light on the
 * tip. Toppling poses shear each row sideways (whole pixels, so the art stays crisp) and drop it lower as it goes.
 */
function paintMast(c: CanvasRenderingContext2D, pose: number): void {
  const fall = pose >= BLINK ? pose - BLINK + 1 : 0;
  const lean = [0, 0.35, 0.9, 2.2][fall];
  const drop = [0, 2, 8, 22][fall];
  const H = 42 - drop;
  const row = (y: number) => Math.round(-y * lean * (H / 42));
  const px = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = col;
    for (let k = 0; k < h; k++) {
      const yy = Math.round((y + k) * (H / 42));
      c.fillRect(x + row(y + k), yy, w, 1);
    }
  };
  // Uprights: light on the left, the shadow side on the right
  px(-4, -41, 1, 41, STEEL);
  px(3, -41, 1, 41, STEEL_DARK);
  px(-5, -1, 10, 1, OUTLINE);
  // Diagonal bracing, one cross every 8 px, narrowing to the top
  for (let y = -40; y < -2; y++) {
    const t = ((y % 8) + 8) % 8;
    px(-3 + Math.min(t, 6), y, 1, 1, STEEL_DARK);
    px(2 - Math.min(t, 6), y, 1, 1, STEEL);
  }
  // Cross-bars
  for (let y = -40; y < 0; y += 8) px(-4, y, 8, 1, STEEL);
  // The dish, facing left near the top
  px(-6, -36, 2, 5, DISH);
  px(-7, -35, 1, 3, STEEL_DARK);
  px(-4, -34, 1, 1, STEEL_DARK);
  // The tip and its light
  px(-1, -42, 2, 1, STEEL);
  px(0, -43, 1, 1, pose === 1 ? RED : RED_DIM);
}

export const MAST: UnitDef = {
  name: "Relay mast",
  hw: 5,
  h: 42,
  hp: 40,
  team: TEAM_REGIME,
  score: 500,
  art: "mission.mast",
  layer: LAYER.PROPS,
  // The tip light blinks once a second
  pose: (game, i) => (Math.floor(game.now * 2 + i * 0.37) & 1 ? 1 : 0),
  move: STILL,
  tags: TAG_STRUCTURE,
  corpse: 0.05,
  onDeath(game, id) {
    const i = indexOf(id);
    const { pos } = game.core;
    const x = pos.x[i],
      y = pos.y[i];
    const m = game.world.res(MISSION);
    const at = m.ids.indexOf(id);
    if (at >= 0) m.ids.splice(at, 1);
    const last = m.kind === "sabotage" && --m.left <= 0;
    if (m.kind === "sabotage") m.line = last ? "" : `${m.left} mast${m.left === 1 ? "" : "s"} left`;
    // It topples, a stage every 0.25 s, then bursts
    const w = game.content.units.index("regime.wreck") ? leaveWreck(game, id, MAST_FALL, 0, 1) : 0;
    for (let k = 1; k < FALLS; k++) game.at(k * 0.25, (g) => wreckPose(g, w, MAST_FALL + k));
    game.at(0.75, (g) => {
      g.explode(x + 14, y - 6, { r: 22 }, 0, TEAM_REGIME);
      if (w && g.world.alive(w)) g.world.destroy(w);
    });
    if (!last) return;
    // The last one: a chain of 8 blasts running toward it from the squad over 1.5 s, then the mission is done
    const from = game.world.res(SQUAD).advance + 40;
    const r = game.rng.fx;
    for (let k = 0; k < 8; k++)
      game.at(0.2 + k * 0.19, (g) => {
        const bx = from + ((x - from) * (k + 1)) / 8 + (r.next() - 0.5) * 20;
        g.explode(bx, g.terrain.surfaceY(bx, y - 80) - r.next() * 16, { r: 18 + r.next() * 12 }, 0, TEAM_REGIME);
        g.shake(2);
      });
    game.at(1.8, (g) => completeMission(g));
  },
};

/** A sabotage level: three places ahead of the squad, and the line counting them down. */
export function placeSabotage(game: BattleGame, m: Mission): void {
  const a = game.world.res(SQUAD).advance;
  for (const d of SPOTS) m.places.push(a + d);
  m.left = SPOTS.length;
  m.line = `${m.left} masts left`;
}

/** Place a mast (and its guards) at x on the surface. */
function raise(game: BattleGame, m: Mission, x: number): void {
  const y = game.terrain.surfaceY(x, 0);
  const id = game.spawn("mission.mast", x, y, { facing: 1, force: true });
  if (!id) {
    // Nowhere to stand it: count it as down so the mission can still be won
    if (--m.left <= 0) completeMission(game);
    return;
  }
  m.ids.push(id);
  const guards = 2 + game.rng.spawn.int(2);
  for (let k = 0; k < guards; k++) {
    const gx = x + (k - (guards - 1) / 2) * 16 + 8;
    if (game.content.units.index("regime.trooper"))
      game.spawn("regime.trooper", gx, game.terrain.surfaceY(gx, y - 60), { facing: -1 });
  }
}

export function installSabotage(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "mission.mast", { w: 52, h: 46, ox: 8, oy: 45, poses: BLINK + FALLS, paint: paintMast });
  c.units.register("mission.mast", MAST);
  game.world.addSystem({
    name: "flow.sabotage",
    phase: "spawn",
    every: 10,
    run(w) {
      const m = w.res(MISSION);
      if (m.kind !== "sabotage" || m.done) return;
      // A mast left behind and cleared away still standing: it goes up again further on
      for (let k = m.ids.length - 1; k >= 0; k--)
        if (!w.alive(m.ids[k])) {
          m.places.push(game.camera.right + 200);
          m.ids.splice(k, 1);
        }
      while (m.places.length && m.places[0] < game.camera.right + LEAD) raise(game, m, m.places.shift()!);
    },
  });
}
