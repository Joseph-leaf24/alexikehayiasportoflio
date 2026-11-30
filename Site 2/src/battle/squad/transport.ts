/**
 * Allied transport jet that flies across when squad members are queued for respawn, drops them one by one under
 * parachutes via the existing `release()`, then departs. After the old game's transport jet.
 *
 * System: squad.transport (spawn). UnitDef with fly movement so it glides over terrain without collisions.
 */
import { indexOf, PARTICLE_ADDITIVE, PARTICLE_EMISSIVE, type System } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_DEAD, UNIT_HIDDEN } from "../game/components";
import { TAG_FLYING, TAG_PROP, type EffectDef, type UnitDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { LAYER } from "../render/layers";
import { OFFSETS, release, SQUAD } from "./squad";

/* ---------------------------------------------------------------- jet unit */

/** Seconds between drops (the old `0.12`). */
const DROP_INTERVAL = 0.12;
/** Jet speed: px/s across the scene. */
const JET_SPEED = 380;
/** Seconds a jet waits after last drop before flying off. */
const DEPART_DELAY = 1.5;
/** How far ahead of the squad the jet starts dropping (px). */
const DROP_LEAD = 40;

export const TRANSPORT: UnitDef = {
  name: "Transport jet",
  hw: 12,
  h: 8,
  // It only ferries the squad: enemy fire mustn't bring it down mid-drop
  hp: 100000,
  team: TEAM_SQUAD,
  art: "squad.jet",
  pose: () => 0,
  layer: LAYER.VEHICLES,
  tags: TAG_FLYING | TAG_PROP,
  move: { fly: true }, // no gravity, 2D movement — glides over terrain
  onSpawn: (game, id) => {
    game.world.add(id, game.core.life);
    game.core.life.t[indexOf(id)] = DEPART_DELAY + 3; // generous expiry; system destroys it first
  },
};

/* ---------------------------------------------------------------- engine flame effect */

/** Engine exhaust puff trailing behind the jet (the old FLAME particles on jets). */
const JET_EXHAUST: EffectDef = {
  count: 1,
  speed: [30, 60],
  angle: Math.PI / 2, // rightward from engines
  spread: 0.4,
  life: [0.15, 0.25],
  size: [1, 2],
  colors: [0xfff3b0ff, 0xffa820ff, 0x666666ff],
  flags: PARTICLE_EMISSIVE | PARTICLE_ADDITIVE,
};

/* ---------------------------------------------------------------- pixel art */

/** Transport plane: dark grey hull, a high wing with two engines, a tall tail. */
const JET_ART = "squad.jet";
/** Its sprite: 24 × 16, pivoted at the middle of the hull's underside (the unit's feet). */
const JET_SHAPE = { w: 24, h: 16, ox: 12, oy: 12 };

/** Paints the jet on the shape's canvas (`paintShape` has moved the origin to the pivot; drawn in canvas px). */
function paintJet(ctx: CanvasRenderingContext2D): void {
  ctx.translate(-JET_SHAPE.ox, -JET_SHAPE.oy);
  const D = "#3a4050"; // hull dark grey
  const L = "#606878"; // light accent
  const W = "#505860"; // wing main
  const w2 = "#404850"; // wing lower
  const P = "#5a6068"; // propeller dark

  // Hull: top edge y=3 to bottom y=11, nose at right (x=19)
  ctx.fillStyle = D;
  ctx.fillRect(2, 4, 17, 8); // main hull body
  ctx.fillRect(19, 6, 4, 4); // nose cone
  ctx.fillRect(3, 10, 16, 2); // belly
  ctx.fillStyle = L;
  ctx.fillRect(5, 3, 14, 1); // top highlight strip

  // Belly shading (lighter bottom edge)
  ctx.fillStyle = "#4a5060";
  ctx.fillRect(4, 10, 17, 2);

  // High wing: upper wing spans wide across the hull
  ctx.fillStyle = W;
  ctx.fillRect(3, 0, 18, 2); // main upper wing

  // Wing ribs (structural struts under wing)
  ctx.fillStyle = D;
  ctx.fillRect(7, 2, 1, 2);
  ctx.fillRect(14, 2, 1, 2);

  // Lower wing (shorter, behind)
  ctx.fillStyle = w2;
  ctx.fillRect(5, 3, 10, 1);

  // Tail fin: tall vertical stabilizer at left rear
  ctx.fillStyle = W;
  ctx.fillRect(0, 0, 2, 6); // vertical tail
  ctx.fillStyle = D;
  ctx.fillRect(0, 5, 3, 1); // horizontal stabilizer (small)

  // Engine nacelles under wing (two visible blocks)
  ctx.fillStyle = "#4a5058";
  ctx.fillRect(8, 2, 2, 2); // engine 1
  ctx.fillRect(13, 2, 2, 2); // engine 2

  // Propeller mounts on engines
  ctx.fillStyle = P;
  ctx.fillRect(10, 2, 1, 2); // mount 1
  ctx.fillRect(15, 2, 1, 2); // mount 2

  // Canopy window (front)
  ctx.fillStyle = "#2a3040";
  ctx.fillRect(17, 4, 2, 2);
}

/* ---------------------------------------------------------------- jet lifecycle */

/** Spawn the transport jet from the left edge of view. */
function spawnJet(game: BattleGame): number | undefined {
  const sq = game.world.res(SQUAD);
  const cam = game.camera;
  // Set flag so respawnSystem knows a jet is active (prevents duplicate spawns)
  sq.jetId = game.spawn("squad.jet", cam.left - 60, cam.top + cam.viewH * 0.25, { force: true });
  if (!sq.jetId) return;
  const i = indexOf(sq.jetId);
  const vel = game.core.vel;
  vel.vx[i] = JET_SPEED; // fly right at fixed speed
  sq.dropT = DROP_INTERVAL; // first drop ready immediately on arrival
}

/** Whether the jet is over a good spot to start dropping players. */
function canDrop(game: BattleGame): boolean {
  const sq = game.world.res(SQUAD);
  const cam = game.camera;
  return sq.jetX >= sq.advance - DROP_LEAD && sq.jetX <= cam.right + 20;
}

/** Drop one queued player from the jet. Returns true if a player was dropped. */
function dropOne(game: BattleGame): boolean {
  const sq = game.world.res(SQUAD);
  if (sq.queue.length === 0) return false;
  const p = sq.queue.shift()!;
  sq.dropT = DROP_INTERVAL;
  const x = Math.max(sq.advance + OFFSETS[p] * 0.5 - 2, sq.jetX - 30);
  release(game, sq.players[p], x, game.camera.top - 24);
  // Exhaust burst at the drop point
  const { pos } = game.core;
  const i = indexOf(sq.jetId!);
  game.effect("squad.spark", pos.x[i] + 10, pos.y[i], { count: 3, colors: [sq.colors[p], 0xffffffff] });
  return true;
}

/** Fly the jet off-screen and destroy it. */
function depart(game: BattleGame): void {
  const sq = game.world.res(SQUAD);
  if (!sq.jetId) return;
  game.c.unit.flags[indexOf(sq.jetId)] |= UNIT_DEAD | UNIT_HIDDEN;
  game.world.destroy(sq.jetId);
  sq.jetId = 0;
}

/* ---------------------------------------------------------------- system */

/** Spawn and fly the transport jet while squad members are queued (spawn phase). */
export function transportSystem(game: BattleGame): System {
  return {
    name: "squad.transport",
    phase: "spawn",
    run(w, dt) {
      const sq = w.res(SQUAD);
      if (sq.jetId && !w.has(sq.jetId, game.c.unit)) {
        // Jet was cleaned up externally; clear flag
        sq.jetId = 0;
      }

      // Spawn when there are queued players and no jet is active
      if (!sq.jetId && sq.queue.length > 0) {
        spawnJet(game);
      }

      // Nothing to update without a jet
      if (!sq.jetId) return;

      const i = indexOf(sq.jetId);
      const vel = game.core.vel;
      const pos = game.core.pos;

      // Move the jet (fly: no gravity, moves where velocity points)
      vel.vx[i] = JET_SPEED;
      if (game.terrain.overlapsSolid(pos.x[i], pos.y[i] - 8, 12, 8)) {
        // Hit terrain — climb over it (the old engine's "climb to avoid ground")
        vel.vy[i] = -120;
      } else if (vel.vy[i] < 0) {
        // Damping on ascent once clear of terrain
        vel.vy[i] *= 0.95;
      }

      sq.jetX = pos.x[i];

      // Drop queued players while over the squad
      if ((sq.dropT -= dt) <= 0 && canDrop(game)) dropOne(game);

      // Depart when queue is empty and jet has passed
      if (sq.queue.length === 0 && sq.jetX > game.camera.right + 60) {
        depart(game);
      } else if (sq.jetX > game.camera.right + 240) {
        // Safety: force remove if something went wrong
        depart(game);
      }

      // Engine exhaust particles every tick while flying
      game.effect("squad.transport", pos.x[i] - 6, pos.y[i], {});
    },
  };
}

/* ---------------------------------------------------------------- install */

export function installTransport(game: BattleGame): void {
  const c = game.content;
  c.units.register("squad.jet", TRANSPORT);
  c.effects.register("squad.transport", JET_EXHAUST);
  registerShapeArt(c, JET_ART, { ...JET_SHAPE, paint: paintJet });
  game.world.addSystem(transportSystem(game));
}
