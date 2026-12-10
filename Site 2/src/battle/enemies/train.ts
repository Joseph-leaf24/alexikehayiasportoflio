/**
 * The Regime's trains: an armoured diesel hauling a string of cars along the ground, from a railyard's siding or
 * brought up the line now and then where the land is flat. It rolls on through the battle, its roof MG raking the
 * squad. Fuel tankers go up in huge fireballs that set off the cars beside them; troops pile out of the passenger
 * coaches once they're hit or the train stops; boxcars of ammunition cook off; the flak car throws up airbursts at
 * anything flying; the gun wagon's twin MGs rake the squad, and the rocket car looses salvos of rockets at them. Lose the engine and the cars run on a little and stop. In chaos mode the trains are longer.
 */
import { indexOf, resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_ARMOURED, type AiMachine, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_NEUTRAL, TEAM_REGIME } from "../game/teams";
import { lobAt } from "../physics/weapons";
import { carArt, CARS, carWreck, TRAIN_FRAMES, type CarKind } from "../art/trains";
import { LAYER } from "../render/layers";
import type { ScheduleEntry } from "./schedule";
import { scratch } from "./state";
import { TANK_MG } from "./tank";
import { dropRider } from "./truck";
import { leaveWreck, scanFor } from "./vehicle";

const SPEED = 24;
/** px between cars. */
const GAP = 3;
/** Troops in a coach. */
const LOAD = 4;
const FLAK_SPEED = 360;
/** The rocket car: a salvo of this many, so far apart, every so often, and the rockets' fall. */
const SALVO = 8;
const SALVO_GAP = 0.13;
const SALVO_RELOAD: readonly [number, number] = [6, 9];
const ROCKET_GRAVITY = 160;
const lob = { vx: 0, vy: 0 };

const TRAIN_MG: WeaponDef = {
  ...TANK_MG,
  name: "Train MG",
  range: 280,
  muzzleX: 12,
  muzzleY: -27,
};

const CARGO: readonly (readonly [CarKind, number])[] = [
  ["tanker", 0.3],
  ["coach", 0.2],
  ["boxcar", 0.15],
  ["flak", 0.1],
  ["rocket", 0.15],
  ["mg", 0.1],
];

const SPEC: Readonly<Record<CarKind, { name: string; hp: number; score: number; armour: number; h: number }>> = {
  loco: { name: "Armoured engine", hp: 70, score: 2500, armour: 0.6, h: 30 },
  tanker: { name: "Fuel tanker", hp: 16, score: 600, armour: 0.3, h: 26 },
  coach: { name: "Troop coach", hp: 24, score: 700, armour: 0.3, h: 30 },
  boxcar: { name: "Ammunition car", hp: 26, score: 500, armour: 0.35, h: 29 },
  flak: { name: "Flak car", hp: 22, score: 800, armour: 0.35, h: 22 },
  rocket: { name: "Rocket car", hp: 22, score: 900, armour: 0.35, h: 24 },
  mg: { name: "Gun wagon", hp: 30, score: 800, armour: 0.5, h: 31 },
};

/** A salvo off the rocket car's rack at a target, one rocket at a time, each with its back blast. */
function salvo(game: BattleGame, id: number, tgt: number): void {
  for (let k = 0; k < SALVO; k++)
    game.at(k * SALVO_GAP, (g) => {
      if (!g.fighting(id) || !g.world.alive(tgt)) return;
      const i = indexOf(id),
        j = indexOf(tgt);
      const { pos } = g.core;
      const f = g.c.unit.facing[i];
      const row = k % 4;
      const gx = pos.x[i] + f * (-10 + row * 2 + Math.cos(0.5) * 28),
        gy = pos.y[i] - 20 - row * 2 - Math.sin(0.5) * 28;
      lobAt(gx, gy, pos.x[j] + (g.rng.combat.next() - 0.5) * 80, pos.y[j], ROCKET_GRAVITY, 220, lob);
      g.shoot("regime.gun.rocket", gx, gy, lob.vx, lob.vy, { owner: id });
      g.flash(gx, gy, 20, 0xff9a2a, 1.2, 0.06);
      g.effect("enemies.puff", gx - f * 24, gy + 8, { vx: -f * 40 });
    });
}

/** The engine a car is hauled by, and the car ahead of it, by entity (the engine maps to itself). */
interface Coupling {
  engine: number;
  ahead: number;
}
const COUPLINGS = resource<Map<number, Coupling>>("enemies.trains");
const coupling = (game: BattleGame) => game.world.res(COUPLINGS);

/** One flak round at a target, bursting near it. */
function flakAt(game: BattleGame, id: number, gx: number, gy: number, tgt: number): void {
  const j = indexOf(tgt);
  const { pos, body } = game.core;
  const tx = pos.x[j] + (game.rng.combat.next() - 0.5) * 24,
    ty = pos.y[j] - body.h[j] / 2 + (game.rng.combat.next() - 0.5) * 24;
  const d = Math.hypot(tx - gx, ty - gy);
  const p = game.shoot("regime.gun.flak", gx, gy, ((tx - gx) / d) * FLAK_SPEED, ((ty - gy) / d) * FLAK_SPEED, {
    owner: id,
  });
  if (p) game.c.projectile.life[indexOf(p)] = d / FLAK_SPEED;
  game.flash(gx, gy, 18, 0xffe27a, 1.2, 0.06);
}

function carAi(kind: CarKind): AiMachine {
  return {
    initial: "roll",
    states: {
      roll: {
        run(game, id, i, dt) {
          const { intent, motor, ai, unit } = game.c;
          const { pos, vel, health } = game.core;
          const r = game.rng.ai;
          // a: the flak car's clock, or the next trooper out; b: when a car lost its pull and starts to brake; n: troops out
          const s = scratch(game, id);
          const link = coupling(game).get(id);
          let move = -1;
          if (kind === "loco") {
            if (motor.stuckT[i] > 1.5) move = 0;
            if (game.rng.fx.chance(0.5)) game.effect("enemies.smoke", pos.x[i] + unit.facing[i] * -22, pos.y[i] - 30);
          } else {
            const engine = link?.engine ?? 0;
            const pulled = engine !== 0 && game.fighting(engine) && Math.abs(vel.vx[indexOf(engine)]) > 2;
            if (!pulled) {
              if (s.b === 0) s.b = game.now + 1.2;
              if (game.now >= s.b) move = 0;
            } else s.b = 0;
            // Keep its place behind the car ahead
            const ahead = link?.ahead ?? 0;
            if (move !== 0 && ahead !== 0 && game.world.alive(ahead)) {
              const want = CARS[kindOf(game, ahead)].half + CARS[kind].half + GAP;
              if (pos.x[i] - pos.x[indexOf(ahead)] < want - 2) move = -0.6;
            }
          }
          intent.move[i] = move;
          // The engine's MG and the flak car's guns
          if ((ai.scanT[i] -= dt) <= 0) {
            ai.scanT[i] = 0.4;
            const inView = game.camera.inViewX(pos.x[i], 20);
            intent.target[i] = inView
              ? kind === "rocket"
                ? scanFor(game, i, 440, 220, false, 20)
                : scanFor(game, i, kind === "flak" ? 380 : 280, kind === "flak" ? 420 : 160, false, 20)
              : 0;
          }
          let tgt = intent.target[i];
          if (tgt !== 0 && !game.fighting(tgt)) tgt = intent.target[i] = 0;
          intent.fire[i] = (kind === "loco" || kind === "mg") && tgt !== 0 ? 1 : 0;
          if (kind === "rocket" && tgt !== 0 && (s.a -= dt * game.more(2)) <= 0) {
            s.a = SALVO_RELOAD[0] + r.next() * (SALVO_RELOAD[1] - SALVO_RELOAD[0]);
            salvo(game, id, tgt);
          }
          if (kind === "flak" && tgt !== 0 && (s.a -= dt * game.more(2)) <= 0) {
            s.a = 0.45 + r.next() * 0.35;
            const f = unit.facing[i];
            flakAt(game, id, pos.x[i] + f * (1 + Math.cos(-0.95) * 18), pos.y[i] - 21 + Math.sin(-0.95) * 18, tgt);
          }
          // Troops out of a coach once it's hit, or once the train has stopped
          if (kind === "coach" && s.n < LOAD && game.now >= s.a) {
            const hit = health.hp[i] < health.max[i] * 0.8;
            if ((hit || move === 0) && game.stats.enemies < game.enemyCap) {
              s.a = game.now + 0.4;
              const side = r.chance(0.5) ? 1 : -1;
              if (dropRider(game, pos.x[i] + side * 20, pos.y[i] - 8, side * 30)) s.n++;
            }
          }
        },
      },
    },
  };
}

function kindOf(game: BattleGame, id: number): CarKind {
  const key = game.content.units.id(game.core.kind.def[indexOf(id)]);
  return key.slice("regime.train.".length) as CarKind;
}

function blasts(game: BattleGame, x: number, y: number, n: number, every: number, spread: number, r0: number): void {
  for (let k = 1; k <= n; k++)
    game.at(k * every, (g) => {
      const r = g.rng.fx;
      g.explode(x + (r.next() - 0.5) * spread, y - 8 - r.next() * 14, { r: r0 + r.next() * 8 }, 0, TEAM_NEUTRAL);
    });
}

function carDeath(kind: CarKind) {
  return (game: BattleGame, id: number): void => {
    const i = indexOf(id);
    const x = game.core.pos.x[i],
      y = game.core.pos.y[i];
    coupling(game).delete(id);
    switch (kind) {
      case "tanker":
        // A fireball, and blasts at both ends that set off the cars either side
        game.explode(x, y - 14, { r: 44, damage: 40, ignite: 0.5 }, 0, TEAM_NEUTRAL);
        for (const side of [-1, 1])
          game.at(0.2, (g) => g.explode(x + side * 24, y - 12, { r: 26, damage: 30, ignite: 0.4 }, 0, TEAM_NEUTRAL));
        game.flash(x, y - 20, 160, 0xffa040, 2.4, 0.5);
        game.shake(6);
        for (let k = 0; k < 6; k++) game.effect("enemies.fire", x + (k - 2.5) * 8, y - 18);
        leaveWreck(game, id, carWreck(kind), 0);
        return;
      case "boxcar":
        blasts(game, x, y, 4, 0.22, 40, 10);
        leaveWreck(game, id, carWreck(kind), 18);
        return;
      case "loco":
        blasts(game, x, y, 2, 0.3, 40, 14);
        game.shake(4);
        leaveWreck(game, id, carWreck(kind), 30);
        return;
      default:
        leaveWreck(game, id, carWreck(kind), kind === "flak" ? 20 : 16);
    }
  };
}

function carDef(kind: CarKind): UnitDef {
  const spec = SPEC[kind];
  const { half, liveries } = CARS[kind];
  return {
    name: spec.name,
    hw: half - 2,
    h: spec.h,
    hp: spec.hp * 1.6,
    team: TEAM_REGIME,
    score: spec.score,
    art: carArt(kind),
    // Its wheels' frame, in a livery fixed for the car
    pose: (game, i) =>
      (game.world.idOf(i) % liveries) * TRAIN_FRAMES + (Math.floor(game.c.unit.anim[i] * 0.5) % TRAIN_FRAMES),
    layer: LAYER.VEHICLES,
    ...(kind === "loco" || kind === "mg" ? { weapon: "regime.train.mg" } : {}),
    ai: { think: machine(carAi(kind)), every: 2 },
    move: { speed: SPEED, jump: 0, climb: 0, stepUp: 1, swim: false, autoJump: false, ladders: false },
    tags: TAG_ARMOURED,
    fixed: true,
    armour: spec.armour,
    corpse: 0.05,
    onDeath: carDeath(kind),
  };
}

const TRAIN_CARS: Readonly<Record<CarKind, UnitDef>> = Object.fromEntries(
  (Object.keys(SPEC) as CarKind[]).map((k) => [k, carDef(k)])
) as Record<CarKind, UnitDef>;

export const carUnit = (kind: CarKind) => `regime.train.${kind}`;

function pickCargo(game: BattleGame): CarKind {
  let r = game.rng.spawn.next();
  for (const [kind, w] of CARGO) if ((r -= w) < 0) return kind;
  return "tanker";
}

/**
 * A train with its engine at x, its cars behind it to the right, each on the ground under it; returns how many
 * came (0 when the engine couldn't).
 */
export function spawnTrain(game: BattleGame, x: number): number {
  const r = game.rng.spawn;
  const links = coupling(game);
  // Cars culled off-screen never die, so their couplings are dropped here, before a new train adds its own
  for (const id of links.keys()) if (!game.world.alive(id)) links.delete(id);
  const ground = (cx: number) => game.terrain.surfaceY(cx, 0);
  const engine = game.spawn(carUnit("loco"), x, ground(x), { facing: -1 });
  if (!engine) return 0;
  links.set(engine, { engine, ahead: 0 });
  let n = 1;
  let ahead = engine;
  let cx = x + CARS.loco.half;
  const count = (3 + r.int(4)) * (game.chaos ? 2 : 1);
  for (let k = 0; k < count; k++) {
    // Every armoured train has a gun wagon behind the engine and a rocket car a little further back
    const kind = k === 0 ? "mg" : k === 2 ? "rocket" : pickCargo(game);
    cx += GAP + CARS[kind].half;
    const car = game.spawn(carUnit(kind), cx, ground(cx), { facing: -1, force: true });
    cx += CARS[kind].half;
    if (!car) continue;
    links.set(car, { engine, ahead });
    ahead = car;
    n++;
  }
  return n;
}

/** Whether the ground from x on is flat enough for a train, `len` px of it. */
export function flatRun(game: BattleGame, x: number, len: number): boolean {
  const y0 = game.terrain.surfaceY(x, 0);
  for (let d = 16; d <= len; d += 16) if (Math.abs(game.terrain.surfaceY(x + d, 0) - y0) > 9) return false;
  return true;
}

export const TRAIN_ENTRY: ScheduleEntry = {
  id: carUnit("loco"),
  every: [55, 100],
  max: 1,
  air: false,
  spawn: (game, x) => (flatRun(game, x, 320) ? spawnTrain(game, x + 20) : 0),
};

export function installTrains(game: BattleGame): void {
  const c = game.content;
  c.weapons.register("regime.train.mg", TRAIN_MG);
  for (const kind of Object.keys(SPEC) as CarKind[]) c.units.register(carUnit(kind), TRAIN_CARS[kind]);
  game.world.setRes(COUPLINGS, new Map());
  game.world.events.on("levelStart", () => coupling(game).clear());
}
