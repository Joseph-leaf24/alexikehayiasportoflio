/**
 * Allied support that comes to the squad now and then, each on its own clock and never under a roof of rock:
 * - a gunship flies in over the squad, hovering ahead with its nose down, hosing the enemy with its chin gun and
 *   rippling rockets, then peels off up and away;
 * - the squad's own tank rolls up from behind and leads the push ahead of them, over any hill, its cannon and
 *   coaxial MG firing, then drives on out of the fight;
 * - on water, patrol boats run along the waterline under the squad's guns, raking the far bank.
 * They're on the squad's team: the enemy shoots back, and destroyed, each goes up in a blast. Positions are set
 * here (their motors are off), so none of them ever ends up inside the ground.
 *
 * System: squad.support (late).
 */
import { indexOf, materials as M, resource, TILE } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { TAG_ARMOURED, TAG_FLYING, TAG_PROP, type UnitDef, type WeaponDef } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { FLOW } from "../flow";
import { LEVEL } from "../level";
import { lobAt } from "../physics/weapons";
import { muzzle } from "../render/beams";
import { LAYER } from "../render/layers";
import { groundUnder } from "./apc";
import { SQUAD } from "./squad";

const FLY = { speed: 0, jump: 0, climb: 0, fly: true, gravity: 0, swim: false, autoJump: false, ladders: false };

type Kind = "gunship" | "tank" | "boat";

/** Seconds between visits, first visit, and how long each stays. */
const TIMES: Record<Kind, { first: [number, number]; every: [number, number]; stay: [number, number] }> = {
  gunship: { first: [35, 55], every: [70, 110], stay: [22, 30] },
  tank: { first: [50, 80], every: [80, 120], stay: [30, 40] },
  boat: { first: [4, 8], every: [25, 40], stay: [40, 60] },
};

const MG: WeaponDef = {
  name: "Support MG",
  range: 260,
  cadence: 0.08,
  burst: 10,
  burstPause: 0.5,
  spread: 0.05,
  projectile: "squad.bullet",
  flash: { color: 0xffd27a, radius: 16 },
  muzzleFx: "casing",
};

const GUNSHIP_GUN: WeaponDef = { ...MG, name: "Gunship gun", burst: 16, muzzleX: 15, muzzleY: -3 };
const TANK_MG: WeaponDef = { ...MG, name: "Squad tank MG", burst: 8, muzzleX: 9, muzzleY: -15 };
const BOAT_MG: WeaponDef = { ...MG, name: "Boat MG", burst: 6, muzzleX: 4, muzzleY: -11 };

const near: number[] = [];

/** The nearest enemy in range and in sight of (x, y). */
function scan(game: BattleGame, x: number, y: number, range: number): number {
  const n = game.world.spatial.rect(x - 40, y - range, x + range, y + range, hostileTo(TEAM_SQUAD), near);
  const { pos } = game.core;
  let best = 0,
    bestD = Infinity;
  for (let k = 0; k < n; k++) {
    const id = near[k];
    if (!game.fighting(id) || (game.unitDef(id).tags ?? 0) & TAG_PROP) continue;
    const j = indexOf(id);
    const d = Math.hypot(pos.x[j] - x, pos.y[j] - y);
    if (d >= bestD || d > range || !game.terrain.lineOfSight(x, y, pos.x[j], pos.y[j] - 6)) continue;
    best = id;
    bestD = d;
  }
  return best;
}

/** A support unit's def: flown by this module, aiming at whatever `scan` found. */
function supportDef(
  name: string,
  art: string,
  hw: number,
  h: number,
  hp: number,
  weapon: string,
  tags: number,
  poses: (game: BattleGame, i: number) => number
): UnitDef {
  return {
    name,
    hw,
    h,
    hp,
    team: TEAM_SQUAD,
    score: 0,
    art,
    layer: LAYER.VEHICLES,
    weapon,
    pose: poses,
    ai: {
      think(game, _id, i) {
        const { intent, unit } = game.c;
        const { pos } = game.core;
        const t = scan(game, pos.x[i], pos.y[i] - h / 2, 260);
        intent.target[i] = t;
        intent.fire[i] = t !== 0 ? 1 : 0;
        unit.facing[i] = 1;
      },
      every: 3,
    },
    move: FLY,
    tags,
    deathFx: "impact.dust",
    corpse: 0,
  };
}

const firing = (game: BattleGame, i: number) => (game.c.intent.fire[i] && game.c.weapon.cd[i] > 0.04 ? 1 : 0);

export const GUNSHIP = supportDef(
  "Gunship",
  "squad.gunship",
  12,
  12,
  130,
  "squad.gunship.gun",
  TAG_FLYING | TAG_ARMOURED,
  (game, i) => (Math.floor(game.now * 20) % 2) + 2 * firing(game, i)
);
export const SQUAD_TANK = supportDef(
  "Squad tank",
  "squad.tank",
  6,
  15,
  240,
  "squad.tank.mg",
  TAG_ARMOURED,
  (game, i) => {
    const moving = game.world.tryRes(SUPPORT)?.tank.moving ?? false;
    return (moving ? Math.floor(game.now * 10) % 2 : 0) + 2 * firing(game, i);
  }
);
export const BOAT = supportDef(
  "Patrol boat",
  "squad.boat",
  5,
  9,
  60,
  "squad.boat.mg",
  TAG_ARMOURED,
  (game, i) => (Math.floor(game.now * 2 + i) % 2) + 2 * firing(game, i)
);

class Visit {
  readonly ids: number[] = [];
  state: "none" | "in" | "stay" | "out" = "none";
  t = 0;
  next = 0;
  /** Cannon or rockets: seconds to the next. */
  gun = 0;
  moving = false;
  visits = 0;
}

class Support {
  readonly gunship = new Visit();
  readonly tank = new Visit();
  readonly boat = new Visit();
}

export const SUPPORT = resource<Support>("squad.support");

/** How many times each has come, for tests. */
export const visitsOf = (game: BattleGame, kind: Kind): number => game.world.tryRes(SUPPORT)?.[kind].visits ?? 0;

const between = (game: BattleGame, [a, b]: readonly [number, number]) => a + game.rng.fx.next() * (b - a);

/** Where a boat at x would float: open water under it and either end of its hull, at the same level; else NaN. */
function berth(game: BattleGame, x: number): number {
  const y = waterTop(game, x);
  return y === waterTop(game, x - 12) && y === waterTop(game, x + 12) ? y : NaN;
}

/** The top of open water at x within the view, or NaN. */
export function waterTop(game: BattleGame, x: number): number {
  const t = game.terrain;
  const cam = game.camera;
  for (let r = Math.max(0, Math.floor(cam.top / TILE)); r * TILE < cam.bottom; r++) {
    const y = r * TILE + 1;
    if (t.liquidAt(x, y) === M.WATER) return r * TILE;
    if (t.solidAt(x, y)) return NaN;
  }
  return NaN;
}

const v = { vx: 0, vy: 0 };

/** Fire an arcing cannon shell, or a straight rocket, from (gx, gy) at `tgt`. */
function cannon(game: BattleGame, id: number, gx: number, gy: number, tgt: number, rocket: boolean): void {
  const j = indexOf(tgt);
  const { pos } = game.core;
  if (rocket) {
    const dx = pos.x[j] - gx,
      dy = pos.y[j] - 6 - gy;
    const d = Math.hypot(dx, dy) || 1;
    game.shoot("squad.rocket", gx, gy, (dx / d) * 140, (dy / d) * 140, { owner: id });
  } else {
    lobAt(gx, gy, pos.x[j], pos.y[j], 300, 320, v);
    game.shoot("regime.tank.shell", gx, gy, v.vx, v.vy, { owner: id });
    game.effect("enemies.puff", gx, gy);
  }
  muzzle(game, gx, gy, 0xffd27a);
}

/** Blow up whatever of a visit has been knocked out; true when nothing of it is left. */
function losses(game: BattleGame, s: Visit): boolean {
  const { pos } = game.core;
  for (let k = s.ids.length - 1; k >= 0; k--) {
    const id = s.ids[k];
    if (game.fighting(id)) continue;
    if (game.world.alive(id)) {
      const i = indexOf(id);
      game.explode(pos.x[i], pos.y[i] - 6, { r: 20, damage: 20, ignite: 0.4 }, 0, TEAM_SQUAD);
      game.world.destroy(id);
    }
    s.ids.splice(k, 1);
  }
  return s.ids.length === 0;
}

function done(game: BattleGame, s: Visit, kind: Kind): void {
  for (const id of s.ids) if (game.world.alive(id)) game.world.destroy(id);
  s.ids.length = 0;
  s.state = "none";
  s.next = game.now + between(game, TIMES[kind].every) / game.more(1.6);
}

export function installSupport(game: BattleGame): void {
  const c = game.content;
  c.weapons.register("squad.gunship.gun", GUNSHIP_GUN);
  c.weapons.register("squad.tank.mg", TANK_MG);
  c.weapons.register("squad.boat.mg", BOAT_MG);
  c.units.register("squad.gunship", GUNSHIP);
  c.units.register("squad.tank", SQUAD_TANK);
  c.units.register("squad.boat", BOAT);
  registerShapeArt(c, "squad.gunship", { w: 36, h: 16, ox: 18, oy: 13, poses: 4, paint: paintGunship, detail: true });
  registerShapeArt(c, "squad.tank", { w: 34, h: 18, ox: 17, oy: 17, poses: 4, paint: paintTank, detail: true });
  registerShapeArt(c, "squad.boat", { w: 24, h: 13, ox: 12, oy: 10, poses: 4, paint: paintBoat, detail: true });
  const s = game.world.setRes(SUPPORT, new Support());
  const reset = () => {
    for (const k of ["gunship", "tank", "boat"] as const) {
      const vis = s[k];
      for (const id of vis.ids) if (game.world.alive(id)) game.world.destroy(id);
      vis.ids.length = 0;
      vis.state = "none";
      vis.next = game.now + between(game, TIMES[k].first) / game.more(1.6);
    }
  };
  reset();
  game.world.events.on("levelStart", reset);
  game.world.addSystem({
    name: "squad.support",
    phase: "late",
    run(w, dt) {
      const sq = w.tryRes(SQUAD);
      if (!sq) return;
      const playing = (w.tryRes(FLOW)?.phase ?? "play") === "play";
      const roofed = !!w.tryRes(LEVEL)?.biome.ceiling;
      gunship(game, s.gunship, sq.advance, dt, playing && !roofed);
      tank(game, s.tank, sq.advance, dt, playing && !roofed);
      boats(game, s.boat, sq.advance, dt, playing);
    },
  });
}

function gunship(game: BattleGame, s: Visit, advance: number, dt: number, may: boolean): void {
  const cam = game.camera;
  const { pos, vel } = game.core;
  if (s.state === "none") {
    if (!may || game.now < s.next) return;
    // Not while the camera is down under the land
    if (game.terrain.surfaceY(cam.x, 0) < cam.top + 20) {
      s.next = game.now + 6;
      return;
    }
    let y = cam.top + 30;
    for (let n = 0; n < 40 && game.terrain.overlapsSolid(cam.left - 40, y, GUNSHIP.hw + 6, GUNSHIP.h + 2); n++)
      y -= TILE;
    const id = game.spawn("squad.gunship", cam.left - 40, y, { force: true, facing: 1 });
    if (!id) {
      s.next = game.now + 10;
      return;
    }
    s.ids.push(id);
    s.state = "in";
    s.t = between(game, TIMES.gunship.stay);
    s.visits++;
    game.popup("AIR SUPPORT!", advance, cam.top + 40, 0x9cffa8ff);
    return;
  }
  if (losses(game, s)) return done(game, s, "gunship");
  const id = s.ids[0];
  const i = indexOf(id);
  s.t -= dt;
  const H = cam.bottom - cam.top;
  // On station: ahead of the squad, high over the ground, drifting and bobbing
  const ground = game.terrain.surfaceY(advance + 90, Math.max(0, cam.top));
  let tx = advance + 90 + Math.sin(game.now * 0.4) * 40,
    ty = Math.min(ground - 70, cam.top + H * 0.3) + Math.sin(game.now * 1.3) * 6;
  if (s.state === "in" && Math.abs(pos.x[i] - tx) < 30) s.state = "stay";
  if (s.state === "stay" && s.t <= 0) s.state = "out";
  if (s.state === "out") {
    tx = pos.x[i] + 300;
    ty = cam.top - 60;
    if (pos.x[i] > cam.right + 60 || pos.y[i] < cam.top - 50) return done(game, s, "gunship");
  }
  // Over the view while it works; on the way out it may climb away above it
  if (s.state !== "out") ty = Math.max(cam.top + 14, ty);
  const k = Math.min(1, dt * (s.state === "out" ? 1.2 : 1.6));
  const nx = pos.x[i] + Math.max(-160 * dt, Math.min(220 * dt, (tx - pos.x[i]) * k));
  let ny = pos.y[i] + (ty - pos.y[i]) * k;
  // Never into a hill, a tower or an overhang: climb over it instead
  for (let n = 0; n < 40 && game.terrain.overlapsSolid(nx, ny, GUNSHIP.hw + 6, GUNSHIP.h + 2); n++) ny -= TILE;
  pos.x[i] = nx;
  pos.y[i] = ny;
  vel.vx[i] = vel.vy[i] = 0;
  // Rockets in ripples of two
  const tgt = game.c.intent.target[i];
  if (s.state === "stay" && tgt && game.fighting(tgt) && (s.gun -= dt) <= 0) {
    s.gun = s.gun < -0.5 ? 0.25 : 2.2 + game.rng.combat.next();
    cannon(game, id, pos.x[i] + 8, pos.y[i] - 1, tgt, true);
  }
}

function tank(game: BattleGame, s: Visit, advance: number, dt: number, may: boolean): void {
  const cam = game.camera;
  const { pos, vel } = game.core;
  s.moving = false;
  if (s.state === "none") {
    if (!may || game.now < s.next) return;
    const x = cam.left - 30;
    const y = groundUnder(game, x, game.terrain.surfaceY(x, 0), SQUAD_TANK.hw, SQUAD_TANK.h, 12);
    if (y >= cam.bottom + 40 || y < cam.top + 20 || game.terrain.liquidAt(x, y - 2)) {
      s.next = game.now + 6;
      return;
    }
    const id = game.spawn("squad.tank", x, y, { force: true, facing: 1 });
    if (!id) {
      s.next = game.now + 10;
      return;
    }
    s.ids.push(id);
    s.state = "in";
    s.t = between(game, TIMES.tank.stay);
    s.visits++;
    return;
  }
  if (losses(game, s)) return done(game, s, "tank");
  const id = s.ids[0];
  const i = indexOf(id);
  s.t -= dt;
  let x = pos.x[i];
  // Leading the push a little ahead of the squad, then on out of the fight
  const lead = Math.min(advance + 60, cam.right - 30);
  let speed = 0;
  if (s.state === "in" || s.state === "stay") {
    speed = x < lead - 2 ? (s.state === "in" ? 90 : 60) : 0;
    if (s.state === "in" && x >= lead - 10) s.state = "stay";
    if (s.t <= 0) s.state = "out";
  } else {
    speed = 80;
    if (x > cam.right + 60) return done(game, s, "tank");
  }
  x += speed * dt;
  s.moving = speed > 0;
  plough(game, x, pos.y[i], SQUAD_TANK.hw, SQUAD_TANK.h);
  const gy = groundUnder(game, x, pos.y[i], SQUAD_TANK.hw, SQUAD_TANK.h, 12);
  pos.x[i] = x;
  pos.y[i] = Math.min(gy, pos.y[i] + (gy - pos.y[i]) * Math.min(1, dt * 12));
  vel.vx[i] = vel.vy[i] = 0;
  const tgt = game.c.intent.target[i];
  if (tgt && game.fighting(tgt) && (s.gun -= dt) <= 0) {
    s.gun = 2.6 + game.rng.combat.next() * 1.2;
    cannon(game, id, pos.x[i] + 17, pos.y[i] - 13, tgt, false);
  }
}

/** Light build (beams, tin, planks, fences) the tank's hull runs into gives way: it shoulders through, never into it. */
const LIGHT = 100;
function plough(game: BattleGame, x: number, y: number, hw: number, h: number): void {
  const t = game.terrain;
  // As wide as the wheels reach (they find the ground the hull sits on), never the deck it rolls along
  const r0 = Math.floor((y - h - 16) / TILE),
    r1 = Math.floor((y - 1) / TILE);
  for (let c = Math.floor((x - hw - 12) / TILE); c <= Math.floor((x + hw + 12) / TILE); c++)
    for (let r = r0; r <= r1; r++) {
      const m = t.get(c, r);
      if (m && M.STRUCTURAL[m] && M.STRENGTH[m] <= LIGHT) t.damage(c, r, 255);
    }
}

function boats(game: BattleGame, s: Visit, advance: number, dt: number, may: boolean): void {
  const cam = game.camera;
  const { pos, vel } = game.core;
  if (s.state === "none") {
    if (!may || game.now < s.next) return;
    // Water in the view ahead of the squad, wide enough to sail
    s.next = game.now + 3;
    for (let x = Math.max(cam.left + 20, advance); x < cam.right - 20; x += 40) {
      const y = berth(game, x);
      if (!Number.isFinite(y) || !Number.isFinite(berth(game, x + 30))) continue;
      for (let k = 0; k < 2; k++) {
        const bx = x + k * 26;
        if (!Number.isFinite(berth(game, bx))) continue;
        const id = game.spawn("squad.boat", bx, y, { force: true, facing: 1 });
        if (id) s.ids.push(id);
      }
      if (s.ids.length) {
        s.state = "stay";
        s.t = between(game, TIMES.boat.stay);
        s.visits++;
      }
      return;
    }
    return;
  }
  if (losses(game, s)) return done(game, s, "boat");
  s.t -= dt;
  for (let k = s.ids.length - 1; k >= 0; k--) {
    const id = s.ids[k];
    const i = indexOf(id);
    // Run along under the squad, but only where there's water; off the view, they're done
    const want = advance + 30 + k * 34 + Math.sin(game.now * 0.5 + k) * 20;
    const step = Math.max(-50 * dt, Math.min(50 * dt, want - pos.x[i]));
    const nx = pos.x[i] + step;
    if (Number.isFinite(berth(game, nx))) pos.x[i] = nx;
    const y = berth(game, pos.x[i]);
    if (!Number.isFinite(y) || pos.x[i] < cam.left - 40 || s.t <= 0) {
      if (game.world.alive(id)) game.world.destroy(id);
      s.ids.splice(k, 1);
      continue;
    }
    // Riding the swell
    pos.y[i] = y + 1 + Math.round(Math.sin(game.now * 2 + k * 2) * 0.8);
    vel.vx[i] = vel.vy[i] = 0;
  }
  if (s.ids.length === 0) done(game, s, "boat");
}

/* ---------------------------------------------------------------- art (all facing right) */

type Ctx = CanvasRenderingContext2D;
const OLIVE = "#56664a",
  OLIVE_D = "#3c4834",
  OLIVE_L = "#76886a",
  GLASS = "#9cd0e8",
  DARK = "#24262a",
  STAR = "#e8e4d0";

/** The gunship: a slim fuselage, a stub wing with a rocket pod, the tail boom; pose 1 the other rotor blur, 2–3 firing. */
function paintGunship(c: Ctx, pose: number): void {
  const fire = pose >= 2;
  c.fillStyle = OLIVE_D;
  c.fillRect(-17, -7, 15, 2); // tail boom
  c.fillRect(-18, -10, 3, 5); // fin
  c.fillStyle = OLIVE;
  c.fillRect(-4, -9, 16, 7);
  c.fillRect(-6, -8, 2, 5);
  c.fillRect(12, -7, 3, 4);
  c.fillStyle = OLIVE_L;
  c.fillRect(-4, -9, 16, 1);
  c.fillStyle = GLASS;
  c.fillRect(8, -8, 5, 3);
  c.fillStyle = DARK;
  c.fillRect(-1, -3, 9, 1); // wing
  c.fillRect(0, -2, 5, 2); // pod
  c.fillRect(12, -3, 3, 2); // chin gun
  c.fillRect(-2, -12, 3, 3); // mast
  c.fillRect(-1, 0, 10, 1); // skids
  c.fillStyle = STAR;
  c.fillRect(2, -6, 2, 2);
  // Rotor blur over the top, and the tail rotor
  c.fillStyle = "rgba(200,206,214,0.55)";
  if (pose % 2 === 0) c.fillRect(-15, -13, 30, 1);
  else c.fillRect(-11, -13, 22, 1);
  c.fillRect(-19, pose % 2 ? -11 : -9, 1, 3);
  if (fire) {
    c.fillStyle = "#ffd27a";
    c.fillRect(15, -3, 2, 1);
  }
}

/** The squad's tank: a long hull on its tracks, a turret with a star, the gun forward; 1 the tracks on, 2–3 firing. */
function paintTank(c: Ctx, pose: number): void {
  c.fillStyle = DARK;
  c.fillRect(-15, -5, 30, 5);
  c.fillStyle = "#4a4e52";
  for (let k = 0; k < 6; k++) c.fillRect(-13 + k * 5 + (pose % 2), -4, 3, 3);
  c.fillStyle = OLIVE;
  c.fillRect(-16, -9, 32, 4);
  c.fillRect(-14, -10, 28, 1);
  c.fillStyle = OLIVE_L;
  c.fillRect(-14, -10, 28, 1);
  c.fillStyle = OLIVE;
  c.fillRect(-7, -15, 13, 5);
  c.fillStyle = OLIVE_D;
  c.fillRect(-7, -11, 13, 1);
  c.fillRect(-4, -17, 4, 2); // hatch
  c.fillStyle = DARK;
  c.fillRect(6, -14, 11, 2); // gun
  c.fillRect(15, -15, 2, 4);
  c.fillStyle = STAR;
  c.fillRect(-3, -13, 3, 2);
  c.fillRect(-2, -14, 1, 4);
  if (pose >= 2) {
    c.fillStyle = "#ffd27a";
    c.fillRect(17, -14, 1, 2);
  }
}

/** A patrol boat: a grey hull with a pale bow wave, a wheelhouse and a gunner aft at his MG; 1 the wave lifts, 2–3 firing. */
function paintBoat(c: Ctx, pose: number): void {
  c.fillStyle = "#5a6470";
  c.fillRect(-11, -3, 22, 3);
  c.fillRect(-9, 0, 18, 1);
  c.fillRect(11, -4, 1, 2);
  c.fillStyle = "#7a8490";
  c.fillRect(-11, -3, 22, 1);
  c.fillStyle = "#3a424c";
  c.fillRect(-2, -8, 7, 5); // wheelhouse
  c.fillStyle = GLASS;
  c.fillRect(2, -7, 3, 2);
  c.fillStyle = OLIVE_D;
  c.fillRect(-8, -7, 3, 4); // gunner
  c.fillStyle = OLIVE;
  c.fillRect(-8, -9, 3, 2);
  c.fillStyle = DARK;
  c.fillRect(-6, -7, 6, 1); // MG
  c.fillStyle = "rgba(232,244,255,0.8)";
  c.fillRect(8, pose % 2 ? -1 : 0, 4, 1);
  c.fillRect(-12, 1, 3, 1);
  if (pose >= 2) {
    c.fillStyle = "#ffd27a";
    c.fillRect(0, -7, 1, 1);
  }
}
