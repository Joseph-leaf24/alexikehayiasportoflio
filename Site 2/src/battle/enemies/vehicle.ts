/**
 * What the army's vehicles share: where the squad's advance is, a scan for a target, the burning wreck a destroyed
 * vehicle leaves (a prop drawn in the vehicle's charred pose that smokes for 6 s, then goes), and aircraft shot
 * down: they fall spinning and smoking and explode where they hit the ground.
 *
 * System: enemies.crashes (death).
 */
import { BODY_GROUNDED, indexOf, type ObjectComponent, resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_DEAD, UNIT_HIDDEN } from "../game/components";
import { TAG_PROP, type UnitDef } from "../game/defs";
import { hostileTo, TEAM_NEUTRAL } from "../game/teams";
import { LAYER } from "../render/layers";
import { SQUAD } from "../squad/squad";

/** The squad's advance point, or the view's left edge without a squad. */
export function advanceX(game: BattleGame): number {
  return game.world.tryRes(SQUAD)?.advance ?? game.camera.left;
}

const near: number[] = [];

/** The nearest live squad member within `range` px across and `reach` up or down, in sight if `sight`; or 0. */
export function scanFor(game: BattleGame, i: number, range: number, reach: number, sight: boolean, eyeY = 12): number {
  const { pos, body } = game.core;
  const x = pos.x[i],
    ey = pos.y[i] - eyeY;
  const n = game.world.spatial.inRadius(x, ey, range, hostileTo(game.core.team.id[i]), near);
  let best = 0,
    bestD = range;
  for (let k = 0; k < n; k++) {
    const j = indexOf(near[k]);
    if (game.c.unit.$.sparse[j] < 0 || game.c.unit.flags[j] & UNIT_DEAD) continue;
    const d = Math.abs(pos.x[j] - x);
    if (d >= bestD || Math.abs(pos.y[j] - pos.y[i]) > reach) continue;
    if (sight && !game.terrain.lineOfSight(x, ey, pos.x[j], pos.y[j] - body.h[j] * 0.6)) continue;
    best = near[k];
    bestD = d;
  }
  return best;
}

/** A wreck burns this long, smoking, then is cleared away. */
const WRECK_LIFE = 18;
/** For the first part of it, it is still on fire. */
const BURN = 0.6;
const STILL = { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false };

/** A wreck's look: the art set and charred pose it shows, by entity. */
const LOOKS = resource<ObjectComponent<{ art: number; pose: number }>>("enemies.wreck.look");

export const WRECK: UnitDef = {
  name: "Wreck",
  hw: 10,
  h: 10,
  hp: 999,
  team: TEAM_NEUTRAL,
  art: "vehicle.tank",
  layer: LAYER.VEHICLES,
  pose: (game, i) => game.world.res(LOOKS).at(i)?.pose ?? 0,
  tags: TAG_PROP,
  move: STILL,
  ai: {
    // Burning and sending up a tall column of smoke at first, its fire flickering on the ground round it; then
    // smouldering, and gone
    think(game, id, i, dt) {
      const { pos } = game.core;
      const r = game.rng.fx;
      const x = pos.x[i],
        y = pos.y[i];
      const t = (game.c.ai.t[i] += dt);
      game.effect("enemies.puff", x + (r.next() - 0.5) * 12, y - 10, { count: 0.5 });
      if (t < WRECK_LIFE * BURN && game.camera.inViewX(x, 80)) {
        game.effect("level.flame", x + (r.next() - 0.5) * 14, y - 6, { count: 2 * game.detail });
        if (r.chance(0.6 * game.detail)) game.effect("enemies.column", x + (r.next() - 0.5) * 6, y - 14);
        game.flash(x, y - 8, 40, 0xff8a30, 0.5 + r.next() * 0.5, 0.2);
      }
      if (t >= WRECK_LIFE) game.world.destroy(id);
    },
    every: 9,
  },
};

/** Aircraft on their way down: entity → the blast radius when they hit. */
const CRASHES = resource<Map<number, number>>("enemies.crashes");

export function installVehicles(game: BattleGame): void {
  game.world.setRes(LOOKS, game.world.defineObject<{ art: number; pose: number }>("enemies.wreck.look"));
  game.content.units.register("regime.wreck", WRECK);
  game.world.setRes(CRASHES, new Map());
  game.world.events.on("levelStart", () => game.world.res(CRASHES).clear());
  game.world.addSystem({
    name: "enemies.crashes",
    phase: "death",
    run(w) {
      const { pos, vel, body } = game.core;
      const { unit } = game.c;
      for (const [id, r] of w.res(CRASHES)) {
        if (!w.alive(id)) {
          w.res(CRASHES).delete(id);
          continue;
        }
        const i = indexOf(id);
        // Spinning: the facing flips every 0.1 s
        unit.facing[i] = Math.floor(game.now * 10) & 1 ? 1 : -1;
        if (game.rng.fx.chance(0.5)) game.effect("enemies.puff", pos.x[i], pos.y[i] - 6, { count: 0.5 });
        const down = body.flags[i] & BODY_GROUNDED || (vel.vx[i] === 0 && vel.vy[i] === 0);
        if (!down && game.camera.bottom + 40 > pos.y[i]) continue;
        w.res(CRASHES).delete(id);
        unit.flags[i] |= UNIT_HIDDEN;
        game.explode(pos.x[i], pos.y[i] - 4, { r }, id, TEAM_NEUTRAL);
        game.shake(Math.max(3, r / 7));
        w.destroy(id);
      }
    },
  });
}

/** A downed aircraft (from its `onDeath`): it keeps falling with its speed, spinning and smoking, until it hits. */
export function crash(game: BattleGame, id: number, r: number, vx: number): void {
  game.core.vel.vx[indexOf(id)] = vx;
  game.world.res(CRASHES).set(id, r);
}

/**
 * A destroyed vehicle: an explosion, the body hidden, and a smoking wreck in its place drawn as `pose` of its art set,
 * for `life` seconds (no blast when `r` is 0). Returns the wreck, or 0.
 */
export function leaveWreck(game: BattleGame, id: number, pose: number, r: number, life = WRECK_LIFE): number {
  const i = indexOf(id);
  const { pos } = game.core;
  const x = pos.x[i],
    y = pos.y[i];
  game.c.unit.flags[i] |= UNIT_HIDDEN;
  if (r > 0) game.explode(x, y - 8, { r }, id, TEAM_NEUTRAL);
  const art = game.c.unit.art[i] || game.links.unitArt[game.core.kind.def[i]];
  const facing = game.c.unit.facing[i];
  const w = game.spawn("regime.wreck", x, y, { facing, force: true });
  if (!w) return 0;
  game.c.unit.art[indexOf(w)] = art;
  game.world.set(w, game.world.res(LOOKS), { art, pose });
  // ai.t counts up to the wreck's life: start it short of that for a longer one
  game.c.ai.t[indexOf(w)] = WRECK_LIFE - life;
  return w;
}

/** Change the pose a wreck shows (a walker buckling). */
export function wreckPose(game: BattleGame, wreck: number, pose: number): void {
  const look = game.world.res(LOOKS).get(wreck);
  if (look) look.pose = pose;
}
