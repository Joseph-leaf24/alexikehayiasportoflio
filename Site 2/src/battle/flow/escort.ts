/**
 * Escort: in the city the squad sometimes gets a VIP to see through, a dignitary in a pale suit with a briefcase. For
 * that level the squad changes into black suits, white shirts and shades (each in a puff of smoke, their colour only
 * in the tie). The VIP walks in the middle of the squad, ducks when hit and runs to the nearest agent; a black
 * motorcade car waits 1,500 px on. The VIP reaching it gets in and the car drives off ("VIP SECURE"): the mission is
 * done. The VIP killed loses it. Every other level the squad is back in combat kit. Art drawn by hand (original).
 *
 * System: flow.escort (spawn).
 */
import { indexOf, resource } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_DEAD, UNIT_HIDDEN } from "../game/components";
import { TAG_INFANTRY, TAG_STRUCTURE, type UnitDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { DEFAULT_MOVE } from "../physics/locomotion";
import { LAYER } from "../render/layers";
import { dress } from "../squad/arms";
import { SQUAD, SQUAD_SIZE } from "../squad/squad";
import { completeMission, loseMission, MISSION, type Mission } from "./missions";

/** How far ahead of the squad the motorcade waits, and how far behind the advance the VIP keeps. */
const DISTANCE = 1500;
const BEHIND = 16;
const LEAD = 60;
const RUN_TIME = 1.5;
const DRIVE = 110;
const STILL = { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false };
const WALKS = 4;
const POSE_DUCK = WALKS;

class Escort {
  vip = 0;
  car = 0;
  /** Seconds the car has been driving off (−1 while it waits). */
  away = -1;
}

export const ESCORT = resource<Escort>("flow.escort");

/* ---------------------------------------------------------------- art */

type Px = (x: number, y: number, w: number, h: number, col: string) => void;
const pen =
  (c: CanvasRenderingContext2D): Px =>
  (x, y, w, h, col) => {
    c.fillStyle = col;
    c.fillRect(x, y, w, h);
  };

const SUIT = "#c8c4b8";
const SUIT_DARK = "#9a968c";

/** The VIP: silver hair, a pale suit and red tie, briefcase in hand; walking, or ducked with an arm over the head. */
function paintVip(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const duck = pose === POSE_DUCK;
  const dy = duck ? 3 : 0;
  px(-1, -16 + dy, 3, 1, "#e8e8ec");
  px(-1, -15 + dy, 3, 3, "#e8b890");
  px(1, -14 + dy, 1, 1, "#2a2026");
  px(-2, -12 + dy, 4, 6, SUIT);
  px(-2, -12 + dy, 1, 6, SUIT_DARK);
  px(0, -12 + dy, 1, 1, "#ffffff");
  px(0, -11 + dy, 1, 3, "#c02a2a");
  if (duck) px(1, -17 + dy, 3, 1, SUIT);
  else {
    const swing = pose === 1 ? 1 : pose === 3 ? -1 : 0;
    px(2, -11, 1, 4, SUIT_DARK);
    // The briefcase swings with the stride
    px(2 + swing, -7, 3, 3, "#5a3a22");
    px(3 + swing, -8, 1, 1, "#d8b040");
  }
  const step = duck ? 0 : [0, 1, 0, -1][pose];
  px(-2, -6 + dy, 4, 1, SUIT_DARK);
  if (duck) {
    px(-2, -2, 4, 1, SUIT_DARK);
    px(-3, -1, 3, 1, "#1a1418");
    px(1, -1, 2, 1, "#1a1418");
  } else {
    px(-2 - step, -5, 1, 4, SUIT_DARK);
    px(1 + step, -5, 1, 4, SUIT_DARK);
    px(-2 - step, -1, 2, 1, "#1a1418");
    px(1 + step, -1, 2, 1, "#1a1418");
  }
}

/** The motorcade car: a long black saloon with tinted glass, chrome and two pennants on the bonnet. */
function paintCar(c: CanvasRenderingContext2D): void {
  const px = pen(c);
  px(-26, -9, 52, 6, "#14141a");
  px(-18, -15, 30, 6, "#14141a");
  px(-16, -14, 12, 4, "#2a3444");
  px(-2, -14, 12, 4, "#2a3444");
  px(-15, -14, 2, 1, "#5a6a80");
  px(-1, -14, 2, 1, "#5a6a80");
  px(-26, -6, 52, 1, "#8a8e9a");
  px(-26, -9, 52, 1, "#3a3a44");
  px(24, -8, 2, 2, "#fff4c0");
  px(-26, -8, 2, 2, "#c02a2a");
  for (const x of [-18, 14]) {
    px(x, -4, 8, 4, "#08080a");
    px(x + 3, -3, 2, 2, "#8a8e9a");
  }
  px(20, -14, 1, 5, "#c8ccd4");
  px(21, -14, 3, 2, "#2a5ac8");
  px(-22, -14, 1, 5, "#c8ccd4");
  px(-21, -14, 3, 2, "#c02a2a");
}

/* ---------------------------------------------------------------- units */

/** The squad member nearest x still fighting, or NaN. */
function nearestAgent(game: BattleGame, x: number): number {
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

const VIP: UnitDef = {
  name: "VIP",
  hw: 3,
  h: 16,
  hp: 40,
  team: TEAM_SQUAD,
  score: 0,
  art: "mission.vip",
  layer: LAYER.PLAYERS,
  pose(game, i) {
    if (game.c.unit.hitT[i] > 0 || game.c.ai.cover[i] > RUN_TIME - 0.4) return POSE_DUCK;
    return game.core.vel.vx[i] !== 0 ? Math.floor(game.now * 8) % WALKS : 0;
  },
  ai: {
    think(game, _id, i, dt) {
      const { intent, ai, unit } = game.c;
      const x = game.core.pos.x[i];
      if (unit.hitT[i] > 0) {
        intent.move[i] = 0;
        ai.cover[i] = RUN_TIME;
        return;
      }
      const e = game.world.res(ESCORT);
      // The car in reach: make for its door
      let want = game.world.res(SQUAD).advance - BEHIND;
      if (e.car && game.world.alive(e.car)) {
        const cx = game.core.pos.x[indexOf(e.car)];
        if (cx - x < 120) want = cx;
      }
      if ((ai.cover[i] -= dt) > 0) {
        const p = nearestAgent(game, x);
        if (!Number.isNaN(p)) want = p;
      }
      const gap = want - x;
      intent.move[i] = Math.abs(gap) < 3 ? 0 : Math.sign(gap);
      unit.facing[i] = gap < 0 ? -1 : 1;
    },
    every: 3,
  },
  move: { ...DEFAULT_MOVE, speed: 50 },
  tags: TAG_INFANTRY,
  deathFx: "impact.dust",
  corpse: 1.4,
  onDeath(game, id) {
    // Only the VIP of the escort under way counts (a stray one left from another level never does)
    const e = game.world.res(ESCORT);
    if (id !== e.vip) return;
    e.vip = 0;
    if (game.world.res(MISSION).kind === "escort") loseMission(game, "The VIP is down");
  },
};

const CAR: UnitDef = {
  name: "Motorcade",
  hw: 26,
  h: 15,
  hp: 9999,
  team: TEAM_SQUAD,
  score: 0,
  art: "mission.car",
  layer: LAYER.VEHICLES,
  move: STILL,
  tags: TAG_STRUCTURE,
  corpse: 0.05,
};

/** The objective line: how far the motorcade still is. */
function lineFor(game: BattleGame, m: Mission, e: Escort): void {
  if (!e.vip) return;
  const x = game.core.pos.x[indexOf(e.vip)];
  const to = e.car ? game.core.pos.x[indexOf(e.car)] : (m.places[0] ?? x);
  m.line = `Escort the VIP · ${Math.max(0, Math.round((to - x) / 8))} m to the motorcade`;
}

/** An escort level: the VIP by the squad, the car far ahead, and the squad into suits. */
export function placeEscort(game: BattleGame, m: Mission): void {
  const sq = game.world.res(SQUAD);
  const e = game.world.res(ESCORT);
  e.car = 0;
  e.away = -1;
  m.places.push(sq.advance + DISTANCE);
  m.left = 1;
  // Once the squad is down on the ground
  game.at(1.2, (g) => {
    if (g.world.res(MISSION).kind !== "escort") return;
    const x = g.world.res(SQUAD).advance - BEHIND;
    e.vip = g.spawn("mission.vip", x, g.terrain.surfaceY(x, 0), { facing: 1, team: TEAM_SQUAD, force: true });
    if (dress(g, g.world.res(SQUAD).players, true)) g.banner("SUIT UP", "formal dress for the VIP", 0xe8e8f0ff);
  });
}

export function installEscort(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "mission.vip", { w: 9, h: 19, ox: 3, oy: 18, poses: WALKS + 1, paint: paintVip });
  registerShapeArt(c, "mission.car", { w: 54, h: 17, ox: 27, oy: 16, poses: 1, paint: paintCar });
  c.units.register("mission.vip", VIP);
  c.units.register("mission.car", CAR);
  game.world.setRes(ESCORT, new Escort());
  game.world.events.on("levelStart", () => {
    const e = game.world.res(ESCORT);
    // The last level's VIP and car go with it (they're the squad's side, so nothing else would clear them)
    for (const id of [e.vip, e.car]) if (id && game.world.alive(id)) game.world.destroy(id);
    e.vip = 0;
    e.car = 0;
    e.away = -1;
    // Back into combat kit unless this level is an escort too (the mission picks after this)
    game.at(0.1, (g) => {
      const sq = g.world.tryRes(SQUAD);
      if (sq && g.world.res(MISSION).kind !== "escort") dress(g, sq.players, false);
    });
  });
  game.world.addSystem({
    name: "flow.escort",
    phase: "spawn",
    run(w, dt) {
      const m = w.res(MISSION);
      const e = w.res(ESCORT);
      if (e.car && !w.alive(e.car)) e.car = 0;
      // A car wrecked while it waits is brought back to the same spot
      if (e.car && e.away < 0 && game.c.unit.flags[indexOf(e.car)] & UNIT_DEAD) {
        if (m.kind === "escort" && !m.done && !m.failed) m.places.unshift(game.core.pos.x[indexOf(e.car)]);
        e.car = 0;
      }
      if (e.car && e.away >= 0) {
        // Driving off with the VIP inside
        const i = indexOf(e.car);
        e.away += dt;
        game.core.pos.x[i] += DRIVE * Math.min(1, e.away) * dt;
        if (game.core.pos.x[i] > game.camera.right + 80) {
          w.destroy(e.car);
          e.car = 0;
        }
        return;
      }
      if (m.kind !== "escort" || m.done || m.failed) return;
      while (m.places.length && m.places[0] < game.camera.right + LEAD) {
        const x = m.places.shift()!;
        e.car = game.spawn("mission.car", x, game.terrain.surfaceY(x, 0), { facing: 1, force: true, team: TEAM_SQUAD });
      }
      if (e.vip && !w.alive(e.vip)) e.vip = 0;
      if (!e.vip) return;
      lineFor(game, m, e);
      if (!e.car) return;
      const vi = indexOf(e.vip);
      if (game.c.unit.flags[vi] & UNIT_DEAD) return;
      const vx = game.core.pos.x[vi],
        cx = game.core.pos.x[indexOf(e.car)];
      if (Math.abs(vx - cx) > 10) return;
      // In: the door shuts and the car pulls away
      game.c.unit.flags[vi] |= UNIT_HIDDEN;
      w.destroy(e.vip);
      e.vip = 0;
      e.away = 0;
      game.popup("VIP SECURE", cx, game.core.pos.y[indexOf(e.car)] - 24, 0xe8e8f0ff);
      m.left = 0;
      completeMission(game);
    },
  });
}
