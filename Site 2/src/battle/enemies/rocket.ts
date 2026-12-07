/**
 * The rocket trooper (`enemyFire`'s rocket branches, game.ts:4040-4070; `updateMissiles`, game.ts:6532): a slow
 * rocket every 3 s or so that speeds up and explodes, and two shots in five a homing missile that curves onto the
 * ground under its target. Both trail smoke, and each launch kicks a back-blast out behind the trooper.
 */
import { indexOf, resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type ProjectileDef, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { infantryAi } from "./infantry";

const LAUNCH = 110;
const MISSILE = 150;
const MISSILE_MAX = 420;
/** Missile steering, rad/s. */
const TURN = 3;

export const REGIME_ROCKET: ProjectileDef = {
  speed: LAUNCH,
  life: 2.2,
  damage: 0,
  accel: 2.2,
  explode: { r: 18 },
  trail: "enemies.smoke",
  trailRate: 30,
  look: { colors: [0x9aa08aff, 0x9aa08aff, 0x9aa08aff, 0xff9a2aff], spacing: 1 },
  glow: { color: 0xff9a2a, radius: 14, intensity: 0.9 },
};

/** Where each missile in flight is headed, by projectile id. */
const AIMS = resource<Map<number, { x: number; y: number }>>("enemies.missiles");

export const REGIME_MISSILE: ProjectileDef = {
  speed: MISSILE,
  life: 3,
  damage: 0,
  accel: 1.6,
  explode: { r: 22 },
  trail: "enemies.smoke",
  trailRate: 30,
  look: { colors: [0xe8e4d8ff, 0xe8e4d8ff, 0xff3b3bff, 0xffd27aff], spacing: 1 },
  glow: { color: 0xff5a3a, radius: 16, intensity: 1 },
  update(game, id, i, dt) {
    const aim = game.world.res(AIMS).get(id);
    const { pos, vel } = game.core;
    let vx = vel.vx[i],
      vy = vel.vy[i];
    const speed = Math.min(MISSILE_MAX, Math.hypot(vx, vy));
    if (aim) {
      // Turn toward the target point by up to TURN rad/s, keeping the speed
      const want = Math.atan2(aim.y - pos.y[i], aim.x - pos.x[i]);
      const now = Math.atan2(vy, vx);
      let d = want - now;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      const a = now + Math.max(-TURN * dt, Math.min(TURN * dt, d));
      vx = Math.cos(a) * speed;
      vy = Math.sin(a) * speed;
    } else {
      const k = speed / Math.max(1, Math.hypot(vx, vy));
      vx *= k;
      vy *= k;
    }
    vel.vx[i] = vx;
    vel.vy[i] = vy;
  },
  onExpire(game, id) {
    game.world.res(AIMS).delete(id);
  },
};

/** Steer a missile in flight (`regime.missile`) at a point. */
export function homeMissile(game: BattleGame, id: number, x: number, y: number): void {
  const aims = game.world.res(AIMS);
  // Missiles that struck something are gone without expiring: forget them here
  for (const k of aims.keys()) if (!game.world.alive(k)) aims.delete(k);
  aims.set(id, { x, y });
}

/** The launcher: a rocket straight at the target, or two times in five a missile at the ground under it. */
export const ROCKET_LAUNCHER: WeaponDef = {
  name: "Rocket launcher",
  range: 210,
  cadence: 3,
  pauseJitter: 0.33,
  muzzleY: -11,
  projectile: "regime.rocket",
  flash: { color: 0xff9a2a, radius: 18 },
  fire(game, shooter, gx, gy, ax, ay) {
    const r = game.rng.combat;
    const i = indexOf(shooter);
    const facing = ax >= game.core.pos.x[i] ? 1 : -1;
    game.effect("enemies.puff", gx - facing * 10, gy, { vx: -facing * 30 });
    if (r.chance(0.4)) {
      const ty = game.terrain.surfaceY(ax, ay - 20);
      const a = Math.atan2(ty - gy, ax - gx) - 0.5 * facing;
      const id = game.shoot("regime.missile", gx, gy, Math.cos(a) * MISSILE, Math.sin(a) * MISSILE, { owner: shooter });
      if (id) homeMissile(game, id, ax, ty);
      return;
    }
    const a = Math.atan2(ay - gy, ax - gx) + (r.next() - 0.5) * 0.08;
    game.shoot("regime.rocket", gx, gy, Math.cos(a) * LAUNCH, Math.sin(a) * LAUNCH, { owner: shooter });
  },
};

export const ROCKET_TROOPER: UnitDef = {
  name: "Rocket trooper",
  hw: 3,
  h: 15,
  hp: 3 * 1.6,
  team: TEAM_REGIME,
  score: 150,
  art: troopArt("jungle", "rocket"),
  weapon: "regime.launcher",
  ai: { think: machine(infantryAi({ range: 210, push: 24 })), every: 3 },
  move: { speed: 24, jump: 220 },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "death.trooper",
  corpse: 1.4,
};

export function installRocket(game: BattleGame): void {
  const c = game.content;
  c.projectiles.register("regime.rocket", REGIME_ROCKET);
  c.projectiles.register("regime.missile", REGIME_MISSILE);
  c.weapons.register("regime.launcher", ROCKET_LAUNCHER);
  c.units.register("regime.rocket", ROCKET_TROOPER);
  game.world.setRes(AIMS, new Map());
  game.world.events.on("levelStart", () => game.world.res(AIMS).clear());
  game.world.events.on("originShift", (e) => {
    for (const a of game.world.res(AIMS).values()) a.x += e.dx;
  });
}
