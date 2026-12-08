/**
 * City traffic on the generator's roads (its "road" and "motorway" spawns): cars, taxis, vans, pickups, delivery
 * trucks and buses driving both ways, keeping their distance, stopping at red lights, and buses pulling in at each bus
 * stop. At night they drive with headlights and tail lights. A blast that reaches one wrecks it: it burns, and a
 * moment later goes up itself, so a jam can go up in a chain. The cars are scenery, drawn from the props' own art,
 * and nobody shoots at them.
 *
 * System: level.traffic (late). Pass: traffic 160.
 */
import { TILE } from "@/engine";
import { asset, type AssetId } from "../art/assets";
import { assetArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import { lightState } from "./drawn";
import type { LevelSource } from "./generator";

interface Road {
  /** Its ends and its surface, in true-column px. */
  x0: number;
  x1: number;
  y: number;
  lights: number[];
  stops: number[];
  motorway: boolean;
}

interface Car {
  road: Road;
  /** Its middle, in true-column px. */
  x: number;
  dir: 1 | -1;
  speed: number;
  cruise: number;
  id: AssetId;
  half: number;
  /** Seconds left at a bus stop; the stop it last pulled in at. */
  wait: number;
  stopped: number;
  /** Seconds since it was wrecked; -1 while it's whole. */
  wreck: number;
  /** Hidden while it waits to come on at a road end in view. */
  away: number;
}

const CARS: AssetId[] = ["sedan", "sedanblue", "hatchback", "taxi", "van", "pickup", "sedan", "taxi", "hatchback"];
const BIG: AssetId[] = ["bus", "deliverytruck", "icecreamvan", "van"];
/** Cars per px of road in each lane. */
const DENSITY = 1 / 90;
const GAP = 7;
/** How long a wreck burns before it blows, and before it's towed away. */
const COOK = 1.2;
const TOWED = 14;

export class Traffic {
  readonly roads: Road[] = [];
  readonly cars: Car[] = [];
  /** The level's road spawns already turned into roads. */
  readonly seen = new WeakSet<object>();
}

function pick(game: BattleGame, road: Road): AssetId {
  const r = game.rng.fx;
  // Buses mostly where there are bus stops to serve
  const big = road.stops.length > 0 ? 0.3 : 0.18;
  return r.chance(big) ? BIG[r.int(BIG.length)] : CARS[r.int(CARS.length)];
}

function makeCar(game: BattleGame, road: Road, x: number, dir: 1 | -1): Car {
  const id = pick(game, road);
  const cruise = (road.motorway ? 58 : 30) + game.rng.fx.next() * (road.motorway ? 26 : 14) - (id === "bus" ? 6 : 0);
  return { road, x, dir, speed: cruise, cruise, id, half: asset(id).w / 2, wait: 0, stopped: NaN, wreck: -1, away: 0 };
}

/** Wreck a car: it stops dead and catches fire, then blows up. */
function wreck(game: BattleGame, car: Car, off: number): void {
  if (car.wreck >= 0) return;
  car.wreck = 0;
  car.speed = 0;
  game.effect("enemies.fire", car.x - off, car.road.y - 6);
}

export function installTraffic(game: BattleGame, level: LevelSource): void {
  const traffic = new Traffic();
  game.world.events.on("levelStart", () => {
    traffic.roads.length = 0;
    traffic.cars.length = 0;
  });
  game.world.events.on("blast", (e) => {
    const off = game.origin.cols * TILE;
    for (const car of traffic.cars) {
      if (car.wreck >= 0 || car.away > 0) continue;
      const dx = car.x - off - e.x,
        dy = car.road.y - 6 - e.y;
      if (dx * dx + dy * dy < (e.r + car.half) ** 2) wreck(game, car, off);
    }
  });

  game.world.addSystem({
    name: "level.traffic",
    phase: "late",
    run(_w, dt) {
      const off = game.origin.cols * TILE;
      const cam = game.camera;
      const left = cam.left + off,
        right = cam.right + off;
      // New roads coming up
      for (const s of level.spawns) {
        if ((s.kind !== "road" && s.kind !== "motorway") || traffic.seen.has(s)) continue;
        if (s.x > right + 500) continue;
        traffic.seen.add(s);
        const ex = s.extra ?? [];
        const x0 = ex[0] ?? s.x,
          x1 = ex[1] ?? s.x + 200;
        const n = ex[2] ?? 0;
        const road: Road = {
          x0,
          x1,
          y: s.y,
          lights: ex.slice(3, 3 + n),
          stops: ex.slice(3 + n),
          motorway: s.kind === "motorway",
        };
        traffic.roads.push(road);
        for (const dir of [1, -1] as const)
          for (let x = x0 + 20 + game.rng.fx.next() * 60; x < x1 - 20; x += 1 / DENSITY + game.rng.fx.next() * 60)
            traffic.cars.push(makeCar(game, road, x, dir));
      }
      // Roads far behind: gone, with their cars
      for (let k = traffic.roads.length - 1; k >= 0; k--)
        if (traffic.roads[k].x1 < left - 400) traffic.roads.splice(k, 1);
      const now = game.now;
      let n = 0;
      for (const car of traffic.cars) {
        if (!traffic.roads.includes(car.road)) continue;
        traffic.cars[n++] = car;
        step(game, traffic, car, dt, now, off, left, right);
      }
      traffic.cars.length = n;
    },
  });

  game.frames.add(trafficPass(game, traffic));
}

function step(
  game: BattleGame,
  traffic: Traffic,
  car: Car,
  dt: number,
  now: number,
  off: number,
  left: number,
  right: number
): void {
  const road = car.road;
  if (car.wreck >= 0) {
    const t0 = car.wreck;
    car.wreck += dt;
    const r = game.rng.fx;
    if (r.chance(0.5)) game.effect("enemies.fire", car.x - off + (r.next() - 0.5) * car.half, road.y - 5);
    if (r.chance(0.25)) game.effect("enemies.smoke", car.x - off, road.y - 12);
    if (t0 < COOK && car.wreck >= COOK) game.explode(car.x - off, road.y - 6, { r: 16, dig: 0.3 }, 0, 0);
    if (car.wreck >= TOWED) car.away = 1;
    if (car.away > 0) respawn(game, car, left, right);
    return;
  }
  if (car.away > 0) {
    car.away -= dt;
    if (car.away <= 0) respawn(game, car, left, right);
    return;
  }
  // How fast it wants to go: its cruise, less for the car ahead, a red light, or a bus stop
  let want = car.cruise;
  const front = car.x + car.dir * car.half;
  for (const o of traffic.cars) {
    if (o === car || o.road !== road || o.dir !== car.dir || o.away > 0) continue;
    const gap = (o.x - car.x) * car.dir - o.half - car.half;
    if (gap < 0 || gap > 40) continue;
    want = Math.min(want, Math.max(0, (gap - GAP) * 2.2));
  }
  if (!road.motorway)
    for (const lx of road.lights) {
      const ahead = (lx - front) * car.dir;
      if (ahead > 0 && ahead < 18 && lightState(now, lx) !== 0) want = Math.min(want, Math.max(0, (ahead - 3) * 3));
    }
  if (car.id === "bus" && car.wait <= 0)
    for (const sx of road.stops) {
      const ahead = (sx - car.x) * car.dir;
      if (sx === car.stopped) continue;
      if (ahead > -1 && ahead < 2) {
        car.wait = 3 + game.rng.fx.next() * 2;
        car.stopped = sx;
      } else if (ahead > 0 && ahead < 30) want = Math.min(want, 6 + ahead);
    }
  if (car.wait > 0) {
    car.wait -= dt;
    want = 0;
  }
  // Ease toward it: brisk braking, gentler pulling away, a puff of exhaust as it does
  const accel = want - car.speed;
  car.speed += Math.max(-90 * dt, Math.min(30 * dt, accel));
  if (car.x > left - 20 && car.x < right + 20 && game.rng.fx.chance(accel > 4 ? 0.12 : 0.02))
    emitEffect(game, "level.exhaust", car.x - off - car.dir * (car.half + 1), road.y - 3, { vx: -car.dir * 6 });
  car.x += car.dir * car.speed * dt;
  // Off the end of its road: it comes on again at the far end, once that's out of view
  if (car.x > road.x1 + 10 || car.x < road.x0 - 10) {
    car.away = 0.5 + game.rng.fx.next() * 3;
    car.x = car.dir > 0 ? road.x0 - car.half : road.x1 + car.half;
    if (car.x > left - 40 && car.x < right + 40) car.away += 4;
  }
}

/** A car back on its road as a new one, unless its entry end is in view (then it waits a little longer). */
function respawn(game: BattleGame, car: Car, left: number, right: number): void {
  const at = car.dir > 0 ? car.road.x0 - car.half : car.road.x1 + car.half;
  if (at > left - 40 && at < right + 40) {
    car.away = 1;
    return;
  }
  const fresh = makeCar(game, car.road, at, car.dir);
  Object.assign(car, fresh);
}

function trafficPass(game: BattleGame, traffic: Traffic): RenderPass {
  const art = artLookup(game);
  const wreckK = () => art(assetArt("carwreck"));
  return {
    name: "traffic",
    order: 160,
    draw(g, f, v) {
      const off = g.origin.cols * TILE;
      const night = g.sky.night;
      // The far lane first, a shade darker, so the near lane drives in front of it
      for (const lane of [-1, 1] as const)
        for (const car of traffic.cars) {
          if (car.dir !== lane || car.away > 0) continue;
          const x = car.x - off;
          if (x + car.half < v.left - 20 || x - car.half > v.right + 20) continue;
          const y = car.road.y - (lane < 0 ? 1 : 0);
          const k = car.wreck >= COOK ? wreckK() : art(assetArt(car.id));
          const frame = g.art.frame(k, 0, car.dir);
          if (frame < 0) continue;
          // A little bounce on the move
          const bob = car.speed > 4 && Math.floor(v.time * 8 + car.x) % 4 === 0 ? -1 : 0;
          const tint = car.wreck >= 0 && car.wreck < COOK ? 0x8a7a70ff : lane < 0 ? 0xc8ccd8ff : 0xffffffff;
          f.sprites.push(frame, x, y + bob, LAYER.PROPS, 0, tint, 1, 0);
          if (night > 0.3 && car.wreck < 0 && f.lights.count < g.budgets.maxLights >> 1) {
            const a = Math.min(1, (night - 0.3) * 2);
            f.lights.push(x + car.dir * (car.half + 6), y - 4, 22, 0xfff0c0, 0.9 * a);
            f.lights.push(x - car.dir * (car.half - 1), y - 4, 8, 0xff3b3b, 0.7 * a);
          }
        }
    },
  };
}
