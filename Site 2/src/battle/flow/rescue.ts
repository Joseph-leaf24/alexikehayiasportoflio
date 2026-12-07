/**
 * Rescue: three cages at the squad's advance + 500, + 900 and + 1,300 from the level's start, each with a hostage
 * inside, placed on the surface as the view nears them. A cage (a regime structure) broken frees its hostage, who
 * follows the squad 20–40 px behind its advance, ducks when hit and then runs to the nearest squad member. With all
 * three free, the transport jet flies over and lifts each out ("RESCUED"), and the mission is done. A hostage killed:
 * a new one waits in a cage further ahead, so the mission can still be won. Art drawn by hand (original).
 *
 * System: flow.rescue (spawn).
 */
import { indexOf, resource } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_DEAD, UNIT_HIDDEN } from "../game/components";
import { TAG_INFANTRY, TAG_STRUCTURE, type UnitDef } from "../game/defs";
import { TEAM_REGIME, TEAM_SQUAD } from "../game/teams";
import { DEFAULT_MOVE } from "../physics/locomotion";
import { LAYER } from "../render/layers";
import { SQUAD, SQUAD_SIZE } from "../squad/squad";
import { completeMission, MISSION, type Mission } from "./missions";

const SPOTS = [500, 900, 1300];
const LEAD = 60;
/** How far behind the squad's advance each freed hostage keeps, px. */
const BEHIND = [20, 30, 40];
/** A replacement cage for a killed hostage: this far past the view. */
const AGAIN = 160;
const JET_SPEED = 150;
const STILL = { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false };
/** Seconds a hit hostage runs for cover by a squad member. */
const RUN_TIME = 1.5;

const WALKS = 4;
const POSE_WAVE = WALKS;

export class Rescue {
  /** Cages standing, and hostages freed and following, by entity. */
  readonly cages: number[] = [];
  readonly hostages: number[] = [];
  /** The extraction jet, or 0. */
  jet = 0;
}

export const RESCUE = resource<Rescue>("flow.rescue");

/* ---------------------------------------------------------------- art */

const BAR = "#2a2630";
const BAR_HI = "#4a4452";
const LOCK = "#d8b040";
const SKIN = "#e0b090";
const HAIR = "#4a3020";
const SHIRT = "#e8e4d8";
const SHIRT_DARK = "#b8b4a8";
const TROUSERS = "#34384a";
const SHOES = "#1a1820";

type Px = (x: number, y: number, w: number, h: number, col: string) => void;
const pen =
  (c: CanvasRenderingContext2D): Px =>
  (x, y, w, h, col) => {
    c.fillStyle = col;
    c.fillRect(x, y, w, h);
  };

/** The cage, 14×14 on its base: a top and a base bar, dark bars every 2 px, a lock pixel. */
function paintCage(c: CanvasRenderingContext2D): void {
  const px = pen(c);
  px(-7, -14, 14, 1, BAR_HI);
  px(-7, -1, 14, 1, BAR);
  px(-7, -13, 14, 1, BAR);
  for (let x = -7; x < 7; x += 2) px(x, -12, 1, 11, BAR);
  px(-7, -12, 1, 11, BAR_HI);
  px(1, -7, 1, 2, LOCK);
}

/** The hostage, 6×15: bare head, a light shirt, dark trousers; four walking poses and a wave. */
function paintHostage(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  // Head and hair
  px(-1, -15, 3, 1, HAIR);
  px(-1, -14, 3, 3, SKIN);
  px(1, -13, 1, 1, "#2a2026");
  // Shirt, shaded on its back
  px(-2, -11, 4, 5, SHIRT);
  px(-2, -11, 1, 5, SHIRT_DARK);
  // Arms: down at the sides, or one waving overhead
  if (pose === POSE_WAVE) {
    px(2, -14, 1, 3, SKIN);
    px(3, -16, 1, 2, SKIN);
    px(-3, -10, 1, 3, SKIN);
  } else {
    const swing = pose === 1 ? 1 : pose === 3 ? -1 : 0;
    px(2 + Math.max(0, swing), -10, 1, 3, SKIN);
    px(-3 + Math.min(0, swing), -10, 1, 3, SHIRT_DARK);
  }
  // Legs: apart and together by turns
  px(-2, -6, 4, 1, TROUSERS);
  const step = pose === POSE_WAVE ? 0 : [0, 1, 0, -1][pose];
  px(-2 - step, -5, 1, 4, TROUSERS);
  px(1 + step, -5, 1, 4, TROUSERS);
  px(-2 - step, -1, 2, 1, SHOES);
  px(1 + step, -1, 2, 1, SHOES);
}

/* ---------------------------------------------------------------- units */

export const CAGE: UnitDef = {
  name: "Cage",
  hw: 7,
  h: 14,
  hp: 10,
  team: TEAM_REGIME,
  score: 0,
  art: "mission.cage",
  layer: LAYER.VEHICLES,
  move: STILL,
  tags: TAG_STRUCTURE,
  corpse: 0.05,
  // The hostage inside, behind the bars, waving now and then
  draw(game, i, x, y, sink) {
    if (game.c.unit.flags[i] & UNIT_DEAD) return;
    const wave = Math.floor(game.now * 1.5 + i) % 3 === 0;
    sink.sprite(game.art.index("mission.hostage"), wave ? POSE_WAVE : 0, -1, x, y - 1, LAYER.PROPS);
  },
  onDeath(game, id) {
    const i = indexOf(id);
    const { pos } = game.core;
    const x = pos.x[i],
      y = pos.y[i];
    game.c.unit.flags[i] |= UNIT_HIDDEN;
    game.effect("impact.dust", x, y - 6);
    game.effect("hit.spark", x, y - 8, { count: 2 });
    const r = game.world.res(RESCUE);
    const k = r.cages.indexOf(id);
    if (k >= 0) r.cages.splice(k, 1);
    const m = game.world.res(MISSION);
    if (m.kind !== "rescue" || m.done || m.failed) return;
    const h = game.spawn("mission.hostage", x, y - 1, { facing: 1, team: TEAM_SQUAD, force: true });
    if (!h) return;
    game.c.ai.alert[indexOf(h)] = r.hostages.length % BEHIND.length;
    r.hostages.push(h);
    game.popup("FREED", x, y - 20, 0x8cf0a0ff);
    lineFor(game, m);
  },
};

/** The nearest squad member still fighting to x, or NaN. */
function nearestPlayer(game: BattleGame, x: number): number {
  const sq = game.world.res(SQUAD);
  let best = Number.NaN,
    bestD = Infinity;
  for (let p = 0; p < SQUAD_SIZE; p++) {
    const id = sq.players[p];
    if (id === undefined || !game.fighting(id)) continue;
    const px = game.core.pos.x[indexOf(id)];
    if (Math.abs(px - x) < bestD) {
      bestD = Math.abs(px - x);
      best = px;
    }
  }
  return best;
}

export const HOSTAGE: UnitDef = {
  name: "Hostage",
  hw: 3,
  h: 15,
  hp: 6,
  team: TEAM_SQUAD,
  score: 0,
  art: "mission.hostage",
  layer: LAYER.PLAYERS,
  pose(game, i) {
    if (game.world.res(RESCUE).jet && Math.floor(game.now * 3 + i) & 1) return POSE_WAVE;
    return game.core.vel.vx[i] !== 0 ? Math.floor(game.now * 8) % WALKS : 0;
  },
  ai: {
    think(game, _id, i, dt) {
      const { intent, ai, unit } = game.c;
      const { pos } = game.core;
      const x = pos.x[i];
      // Hit: duck (stand still) while it stings, then run to the nearest squad member for a moment
      if (unit.hitT[i] > 0) {
        intent.move[i] = 0;
        ai.cover[i] = RUN_TIME;
        return;
      }
      let want = game.world.res(SQUAD).advance - BEHIND[ai.alert[i] % BEHIND.length];
      if ((ai.cover[i] -= dt) > 0) {
        const p = nearestPlayer(game, x);
        if (!Number.isNaN(p)) want = p;
      }
      const gap = want - x;
      intent.move[i] = Math.abs(gap) < 4 ? 0 : Math.sign(gap);
      unit.facing[i] = gap < 0 ? -1 : 1;
    },
    every: 3,
  },
  move: { ...DEFAULT_MOVE, speed: 48 },
  tags: TAG_INFANTRY,
  deathFx: "impact.dust",
  corpse: 1.2,
  onDeath(game, id) {
    const r = game.world.res(RESCUE);
    const k = r.hostages.indexOf(id);
    if (k >= 0) r.hostages.splice(k, 1);
    const m = game.world.res(MISSION);
    if (m.kind !== "rescue" || m.done || m.failed) return;
    // Another waits in a cage further on
    const last = m.places.length ? m.places[m.places.length - 1] : game.camera.right;
    m.places.push(Math.max(last, game.camera.right) + AGAIN);
    lineFor(game, m);
  },
};

/** The objective line: hostages still caged, or on their way out. */
function lineFor(game: BattleGame, m: Mission): void {
  const free = game.world.res(RESCUE).hostages.length;
  const caged = m.left - free;
  m.line = caged > 0 ? `${caged} hostage${caged === 1 ? "" : "s"} to free` : "Extraction inbound";
}

/** A rescue level: three cage places ahead of the squad. */
export function placeRescue(game: BattleGame, m: Mission): void {
  const a = game.world.res(SQUAD).advance;
  for (const d of SPOTS) m.places.push(a + d);
  m.left = SPOTS.length;
  lineFor(game, m);
}

/** Every hostage freed: the jet comes in from the left edge, high up. */
function callJet(game: BattleGame, r: Rescue): void {
  const cam = game.camera;
  const id = game.spawn("squad.jet", cam.left - 60, cam.top + cam.viewH * 0.2, { force: true });
  if (!id) return;
  r.jet = id;
  const i = indexOf(id);
  if (game.world.has(id, game.core.life)) game.core.life.t[i] = 30;
}

/** Fly the jet on; lift out each hostage it passes over; done when all are out. */
function flyJet(game: BattleGame, r: Rescue, m: Mission): void {
  const i = indexOf(r.jet);
  const { pos, vel } = game.core;
  vel.vx[i] = JET_SPEED;
  vel.vy[i] = 0;
  const jx = pos.x[i];
  const gone = jx > game.camera.right + 60;
  for (let k = r.hostages.length - 1; k >= 0; k--) {
    const h = r.hostages[k];
    const j = indexOf(h);
    if (!gone && Math.abs(pos.x[j] - jx) > 8) continue;
    game.popup("RESCUED", pos.x[j], pos.y[j] - 20, 0x8cf0a0ff);
    game.c.unit.flags[j] |= UNIT_HIDDEN;
    game.world.destroy(h);
    r.hostages.splice(k, 1);
    m.left--;
  }
  if (gone) {
    game.world.destroy(r.jet);
    r.jet = 0;
  }
  if (m.left <= 0) completeMission(game);
}

export function installRescue(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "mission.cage", { w: 16, h: 16, ox: 7, oy: 15, poses: 1, paint: paintCage });
  registerShapeArt(c, "mission.hostage", { w: 8, h: 18, ox: 3, oy: 17, poses: WALKS + 1, paint: paintHostage });
  c.units.register("mission.cage", CAGE);
  c.units.register("mission.hostage", HOSTAGE);
  game.world.setRes(RESCUE, new Rescue());
  game.world.events.on("levelStart", () => {
    const r = game.world.res(RESCUE);
    r.cages.length = 0;
    r.hostages.length = 0;
    r.jet = 0;
  });
  game.world.addSystem({
    name: "flow.rescue",
    phase: "spawn",
    run(w) {
      const m = w.res(MISSION);
      const r = w.res(RESCUE);
      if (r.jet && !w.alive(r.jet)) r.jet = 0;
      if (m.kind !== "rescue" || m.done || m.failed) return;
      while (m.places.length && m.places[0] < game.camera.right + LEAD) {
        const x = m.places.shift()!;
        const id = game.spawn("mission.cage", x, game.terrain.surfaceY(x, 0), { facing: 1, force: true });
        if (id) r.cages.push(id);
      }
      for (let k = r.hostages.length - 1; k >= 0; k--) if (!w.alive(r.hostages[k])) r.hostages.splice(k, 1);
      // A cage left behind and cleared away unbroken: another waits further on
      for (let k = r.cages.length - 1; k >= 0; k--)
        if (!w.alive(r.cages[k])) {
          r.cages.splice(k, 1);
          m.places.push(game.camera.right + AGAIN);
        }
      if (r.jet) flyJet(game, r, m);
      else if (m.left > 0 && r.hostages.length >= m.left && r.cages.length === 0 && m.places.length === 0)
        callJet(game, r);
    },
  });
}
