/**
 * The squad's APC: every minute or so an eight-wheeled armoured carrier rolls up from behind and stops; the whole
 * squad runs for it and climbs in ("MOUNT UP!"), and only once they're all aboard (or after a long wait, picking up
 * any stragglers) does it drive on ahead over anything in its way (hills, mountains, rubble:
 * it rides the ground wherever it goes), its roof gun raking the enemy and its hull running down foot soldiers in
 * its path. Its ride over, or badly shot up, it stops and they pile out ("DISMOUNT!"), and it drives off ahead. If
 * the enemy knocks it out, it blows up and they bail out of the wreck. Anyone who drops back into the fight on the
 * way gets in too. Never under a roof of rock, nor while the squad is down under the land.
 *
 * System: squad.apc (late). The riders sit out of every query and think nothing (`riding`).
 */
import { BODY_SOLID_TO_SHOTS, BODY_UNINDEXED, indexOf, place, resource, TILE } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { MODE_CHUTE, MODE_WALK, UNIT_HIDDEN } from "../game/components";
import { TAG_ARMOURED, TAG_BOSS, TAG_FLYING, TAG_PROP, type UnitDef, type WeaponDef } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { FLOW } from "../flow";
import { LEVEL } from "../level";
import { LAYER } from "../render/layers";
import { SQUAD } from "./squad";

const RANGE = 300;
/** Seconds to the first APC in a level, and between them after. */
const FIRST: readonly [number, number] = [30, 50];
const EVERY: readonly [number, number] = [55, 85];
/** How long a ride lasts, s; the whole squad rides; and the longest it waits for the last of them to get in. */
const RIDE: readonly [number, number] = [20, 30];
const SEATS = 8;
const BOARD_WAIT = 20;
/** How close to the hull a soldier gets in, px. */
const REACH_X = 26,
  REACH_Y = 40;
/** Speeds: rolling up, on the push, and driving off, px/s; and how far ahead of the advance point it pushes. */
const ARRIVE = 95;
const PUSH = 72;
const LEAVE = 110;
const LEAD = 110;
const W = 44,
  H = 24;

const APC_GUN: WeaponDef = {
  name: "APC gun",
  range: RANGE,
  cadence: 0.09,
  burst: 8,
  burstPause: 0.4,
  spread: 0.06,
  projectile: "squad.bullet",
  flash: { color: 0xffd27a, radius: 16 },
  muzzleX: 16,
  muzzleY: -19,
  muzzleFx: "casing",
};

const near: number[] = [];

/** The nearest enemy in range and in sight of the roof gun. */
function scan(game: BattleGame, i: number): number {
  const { pos } = game.core;
  const x = pos.x[i],
    y = pos.y[i] - 18;
  const n = game.world.spatial.inRadius(x + RANGE * 0.4, y, RANGE, hostileTo(TEAM_SQUAD), near);
  let best = 0,
    bestD = Infinity;
  for (let k = 0; k < n; k++) {
    const id = near[k];
    if (!game.fighting(id) || (game.unitDef(id).tags ?? 0) & TAG_PROP) continue;
    const j = indexOf(id);
    const d = Math.hypot(pos.x[j] - x, pos.y[j] - y);
    if (d >= bestD || d > RANGE || !game.terrain.lineOfSight(x, y, pos.x[j], pos.y[j] - 6)) continue;
    best = id;
    bestD = d;
  }
  return best;
}

const APC: UnitDef = {
  name: "APC",
  // A narrow box over the hull's middle, so it never cuts into a slope under its ends
  hw: 5,
  h: 16,
  hp: 140,
  team: TEAM_SQUAD,
  art: "squad.apc",
  layer: LAYER.VEHICLES,
  weapon: "squad.apc.gun",
  pose(game, i) {
    const moving = game.world.tryRes(APCS)?.moving ?? false;
    const wheel = moving ? Math.floor(game.now * 10) % 2 : 0;
    const { intent, weapon } = game.c;
    return wheel + (intent.fire[i] && weapon.cd[i] > 0.05 ? 2 : 0);
  },
  ai: {
    think(game, _id, i) {
      const { intent, unit } = game.c;
      const t = scan(game, i);
      intent.target[i] = t;
      intent.fire[i] = t !== 0 ? 1 : 0;
      unit.facing[i] = 1;
    },
    every: 3,
  },
  move: { speed: 0, jump: 0, climb: 0, fly: true, gravity: 0, swim: false, autoJump: false, ladders: false },
  tags: TAG_ARMOURED,
  deathFx: "impact.dust",
  corpse: 0,
};

class Apcs {
  id = 0;
  state: "none" | "arrive" | "board" | "ride" | "leave" = "none";
  readonly riders: number[] = [];
  /** Seconds left in its state, and when the next one comes. */
  t = 0;
  next = 0;
  moving = false;
}
const APCS = resource<Apcs>("squad.apc");

const between = (game: BattleGame, [a, b]: readonly [number, number]) => a + game.rng.fx.next() * (b - a);

/** Whether player `id` is riding in the APC: out of sight, out of every query, thinking nothing. */
export function riding(game: BattleGame, id: number): boolean {
  const a = game.world.tryRes(APCS);
  return a !== undefined && a.riders.includes(id);
}

/** How many of the squad are aboard now, for tests. */
export function ridersOf(game: BattleGame): number {
  return game.world.tryRes(APCS)?.riders.length ?? 0;
}

/**
 * The ground under the hull at x, from about `y` (the highest of its wheels'): the APC rides it wherever it goes, up
 * any slope. It climbs out of any rock it would be in (the side of a mountain ahead), and never ends inside it.
 */
export function groundUnder(game: BattleGame, x: number, y: number, hw: number, h: number, wheel = 14): number {
  const t = game.terrain;
  // Up out of whatever the wheels have run into (a step, a slope), from the feet: never from a point that may be
  // inside a low roof overhead, which would lift the hull onto the roof
  let from = y - 2;
  for (let k = 0; k < 80 && from > 0 && t.overlapsSolid(x, from, hw, 2); k++) from -= TILE;
  let g = Math.min(t.surfaceY(x - wheel, from), t.surfaceY(x, from), t.surfaceY(x + wheel, from));
  for (let k = 0; k < 80 && g > h && t.overlapsSolid(x, g, hw, h); k++) g -= TILE;
  return g;
}

const groundAt = (game: BattleGame, x: number, y: number) => groundUnder(game, x, y, APC.hw, APC.h);

/** Where the APC waits for the squad to get in (world x), or NaN when it isn't taking anyone aboard. */
export function boardingAt(game: BattleGame): number {
  const a = game.world.tryRes(APCS);
  return a && a.state === "board" && a.id && game.world.alive(a.id) ? game.core.pos.x[indexOf(a.id)] : NaN;
}

/** Who of the squad has yet to get in: everyone alive and in the fight, or on the way back in. */
function waiting(game: BattleGame, a: Apcs): number {
  const sq = game.world.res(SQUAD);
  let n = 0;
  for (const id of sq.players)
    if (!a.riders.includes(id) && (game.fighting(id) || game.c.player.queued[indexOf(id)])) n++;
  return n;
}

/** Take aboard whoever of the squad is at the hull (anyone, with `anywhere`). */
function board(game: BattleGame, a: Apcs, anywhere = false): void {
  const sq = game.world.res(SQUAD);
  const { pos, body } = game.core;
  const { motor, unit, intent, player } = game.c;
  const ax = pos.x[indexOf(a.id)],
    ay = pos.y[indexOf(a.id)];
  const ready = sq.players
    .filter(
      (id) =>
        !a.riders.includes(id) &&
        game.fighting(id) &&
        motor.mode[indexOf(id)] !== MODE_CHUTE &&
        !player.queued[indexOf(id)] &&
        (anywhere || (Math.abs(pos.y[indexOf(id)] - ay) < REACH_Y && Math.abs(pos.x[indexOf(id)] - ax) < REACH_X))
    )
    .sort((p, q) => Math.abs(pos.x[indexOf(p)] - ax) - Math.abs(pos.x[indexOf(q)] - ax))
    .slice(0, SEATS - a.riders.length);
  for (const id of ready) {
    const i = indexOf(id);
    body.flags[i] = (body.flags[i] | BODY_UNINDEXED) & ~BODY_SOLID_TO_SHOTS;
    unit.flags[i] |= UNIT_HIDDEN;
    intent.fire[i] = intent.move[i] = intent.target[i] = 0;
    player.jet[i] = 0;
    a.riders.push(id);
  }
  if (ready.length && a.riders.length === ready.length)
    game.popup("MOUNT UP!", ax, pos.y[indexOf(a.id)] - 30, 0x9cffa8ff);
}

function dismount(game: BattleGame, a: Apcs, x: number, y: number): void {
  const { body, vel } = game.core;
  const { unit, motor, player } = game.c;
  a.riders.forEach((id, k) => {
    if (!game.world.alive(id)) return;
    const i = indexOf(id);
    unit.flags[i] &= ~UNIT_HIDDEN;
    body.flags[i] = (body.flags[i] & ~BODY_UNINDEXED) | BODY_SOLID_TO_SHOTS;
    const px = x - 14 + k * 9;
    // On the ground at their spot, up the slope if the hull is climbing one
    place(game.world, id, px, groundUnder(game, px, y, 3, body.h[i], 0));
    motor.mode[i] = MODE_WALK;
    vel.vx[i] = -30 + k * 20;
    vel.vy[i] = -120;
    player.inv[i] = Math.max(player.inv[i], 1);
  });
  if (a.riders.length) game.popup("DISMOUNT!", x, y - 30, 0x9cffa8ff);
  a.riders.length = 0;
}

/** Run down the foot soldiers in the hull's way. */
function runDown(game: BattleGame, a: Apcs, x: number, y: number): void {
  const n = game.world.spatial.rect(x + 8, y - 14, x + W / 2 + 4, y, hostileTo(TEAM_SQUAD), near);
  for (let k = 0; k < n; k++) {
    const id = near[k];
    const tags = game.unitDef(id).tags ?? 0;
    if (!game.fighting(id) || tags & (TAG_ARMOURED | TAG_BOSS | TAG_FLYING | TAG_PROP)) continue;
    if (game.unitDef(id).hp > 12) continue;
    game.kill(id, a.id, 180, -200);
  }
}

export function installApc(game: BattleGame): void {
  const c = game.content;
  c.weapons.register("squad.apc.gun", APC_GUN);
  c.units.register("squad.apc", APC);
  registerShapeArt(c, "squad.apc", { w: W + 8, h: H, ox: (W + 8) / 2, oy: H, poses: 4, paint: paintApc, detail: true });
  const a = game.world.setRes(APCS, new Apcs());
  const reset = () => {
    if (a.id && game.world.alive(a.id)) game.world.destroy(a.id);
    a.id = 0;
    a.state = "none";
    a.riders.length = 0;
    a.next = game.now + between(game, FIRST) / game.more(1.6);
  };
  game.world.events.on("levelStart", () => {
    // Anyone still aboard is dropped back in with the rest of the squad
    for (const id of a.riders) {
      if (!game.world.alive(id)) continue;
      const i = indexOf(id);
      game.c.unit.flags[i] &= ~UNIT_HIDDEN;
      game.core.body.flags[i] = (game.core.body.flags[i] & ~BODY_UNINDEXED) | BODY_SOLID_TO_SHOTS;
    }
    reset();
  });
  game.world.addSystem({
    name: "squad.apc",
    phase: "late",
    // Last of the tick, after anything that builds or drops cells, so it's never left standing inside them
    order: 900,
    run(w, dt) {
      const sq = w.res(SQUAD);
      const cam = game.camera;
      const { pos, vel } = game.core;
      a.moving = false;
      if (a.state === "none") {
        if (game.now < a.next || (w.tryRes(FLOW)?.phase ?? "play") !== "play") return;
        if (w.tryRes(LEVEL)?.biome.ceiling || sq.jetId !== 0) {
          a.next = game.now + 10;
          return;
        }
        const x = cam.left - 30;
        const y = groundAt(game, x, game.terrain.surfaceY(x, 0));
        // Not while the squad is down a mine or a tunnel under the land it would drive on
        if (y >= cam.bottom + 40 || y < cam.top + 20) {
          a.next = game.now + 6;
          return;
        }
        a.id = game.spawn("squad.apc", x, y, { force: true, facing: 1 });
        if (!a.id) {
          a.next = game.now + 10;
          return;
        }
        a.state = "arrive";
        a.t = 12;
        return;
      }
      // Knocked out: it blows, and whoever is aboard bails out of the wreck
      if (!game.fighting(a.id)) {
        const i = indexOf(a.id);
        const x = pos.x[i],
          y = pos.y[i];
        game.explode(x, y - 8, { r: 22, damage: 30, ignite: 0.4 }, 0, TEAM_SQUAD);
        dismount(game, a, x, y);
        if (game.world.alive(a.id)) game.world.destroy(a.id);
        a.id = 0;
        a.state = "none";
        a.next = game.now + between(game, EVERY) / game.more(1.6);
        return;
      }
      const i = indexOf(a.id);
      let x = pos.x[i];
      let speed = 0;
      a.t -= dt;
      if (a.state === "arrive") {
        speed = ARRIVE;
        if (x >= sq.advance - 30) {
          // It stops and waits there with its ramp down until the whole squad is in
          a.state = "board";
          a.t = BOARD_WAIT;
        } else if (a.t <= 0) a.state = "leave";
      } else if (a.state === "board") {
        board(game, a);
        if (waiting(game, a) === 0 || a.t <= 0) {
          // Whoever still couldn't make it (stuck up a cliff) is picked up on the way
          if (a.t <= 0) board(game, a, true);
          a.state = "ride";
          a.t = between(game, RIDE);
        }
      } else if (a.state === "ride") {
        const target = Math.min(sq.advance + LEAD, cam.right - W);
        speed = x < target ? PUSH : 0;
        const hp = game.core.health.hp[i] / game.core.health.max[i];
        // Anyone back in the fight (respawned, landed) gets in too
        if (game.world.time.tick % 15 === 0 && waiting(game, a) > 0) board(game, a, true);
        if (a.t <= 0 || hp < 0.3) {
          dismount(game, a, x, pos.y[i]);
          a.state = "leave";
          a.t = 10;
        }
      } else {
        speed = LEAVE;
        if (x > cam.right + 80 || a.t <= 0) {
          game.world.destroy(a.id);
          a.id = 0;
          a.state = "none";
          a.next = game.now + between(game, EVERY) / game.more(1.6);
          return;
        }
      }
      // Drive on, riding the ground wherever it goes
      x += speed * dt;
      const gy = groundAt(game, x, pos.y[i]);
      const y = pos.y[i] + (gy - pos.y[i]) * Math.min(1, dt * 12);
      pos.x[i] = x;
      pos.y[i] = Math.min(gy, y);
      vel.vx[i] = vel.vy[i] = 0;
      a.moving = speed > 0;
      if (a.moving) {
        runDown(game, a, x, pos.y[i]);
        if (game.rng.fx.chance(0.3 * game.detail)) game.effect("impact.dust", x - W / 2, pos.y[i] - 2);
      }
      // The riders go where it goes
      for (const id of a.riders)
        if (game.world.alive(id)) {
          place(w, id, x, pos.y[i]);
          vel.vx[indexOf(id)] = vel.vy[indexOf(id)] = 0;
        }
    },
  });
}

/** The APC, nose to the right: eight wheels (two poses turning), a sloped glacis, roof gun (a flash on poses 2–3). */
function paintApc(c: CanvasRenderingContext2D, pose: number): void {
  const R = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = col;
    c.fillRect(x - (W + 8) / 2, y - H, w, h);
  };
  const BODY = "#5a6a48",
    LIGHT = "#7a8a5a",
    DARK = "#3a4630",
    WHEEL = "#1e1e24";
  // Hull: a long box with a raked glacis at the front and a sloped rear
  R(3, 10, 38, 8, BODY);
  R(3, 10, 38, 1, LIGHT);
  for (let k = 0; k < 5; k++) R(41 + k, 11 + k, 1, 7 - k, BODY);
  R(1, 12, 2, 6, DARK);
  R(3, 17, 40, 1, DARK);
  // Vision blocks, hatches, the squad's blue recognition panel, a stowed spare wheel
  for (const x of [8, 14, 20, 26]) R(x, 12, 3, 2, "#2a3040");
  R(30, 12, 8, 3, "#3a6ab0");
  R(31, 13, 6, 1, "#7ab0e8");
  R(4, 8, 6, 2, DARK);
  // Turret and its gun
  R(24, 5, 10, 5, BODY);
  R(24, 5, 10, 1, LIGHT);
  R(34, 6, 12, 2, "#2a2a30");
  R(26, 3, 4, 2, DARK);
  if (pose >= 2) {
    R(46, 5, 3, 4, "#ffd27a");
    R(48, 6, 3, 2, "#fff6c8");
  }
  // Eight wheels on two bogies' worth of axles, turning
  for (const wx of [7, 15, 27, 35]) {
    for (const [dy, half] of [
      [-3, 2],
      [-2, 3],
      [-1, 3],
      [0, 3],
      [1, 3],
      [2, 3],
      [3, 2],
    ] as const)
      R(wx - half, 20 + dy, half * 2 + 1, 1, WHEEL);
    R(wx - 1, 19, 2, 2, "#5a5a62");
    if (pose % 2) R(wx - 2, 20, 1, 1, "#8a8a92");
    else R(wx + 1, 19, 1, 1, "#8a8a92");
  }
  // A headlight
  R(43, 12, 2, 1, "#fff6c8");
}
