/**
 * Air traffic at an airport (the generator's "runway" spawns): an airliner comes in on a long glide, touches down
 * with a puff of tyre smoke, brakes along the runway and stops at the far end. After a turnaround it takes off back
 * the other way: rolling, faster and faster, the nose coming up, and away into the sky. A while later the next one
 * comes in. At night it shows a landing light, nav lights and a beacon. A blast that catches it on the ground
 * wrecks it in a string of explosions, and the next airliner is a long while coming. Scenery, like the traffic.
 *
 * System: level.airport (late). Pass: airport 158.
 */
import { TILE } from "@/engine";
import { assetArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import type { Spawn } from "./blocks";
import type { LevelSource } from "./generator";

type Phase = "away" | "land" | "roll" | "stand" | "takeoff";

interface Plane {
  /** The runway's ends and surface, in true-column px. */
  x0: number;
  x1: number;
  y: number;
  phase: Phase;
  /** Seconds into its phase. */
  t: number;
  /** How long it stays in this phase, for the timed ones. */
  hold: number;
  x: number;
  /** Height above the runway, px. */
  alt: number;
  speed: number;
  dir: 1 | -1;
  pitch: number;
}

/** Approach: how far out it starts, how high, and its speed. */
const APPROACH = 520;
const HIGH = 150;
const LAND_SPEED = 90;
const LIFT_SPEED = 95;

export class AirTraffic {
  readonly planes: Plane[] = [];
  /** Runways placed but not yet near the camera. */
  readonly pending: Spawn[] = [];
}

function begin(p: Plane, phase: Phase, hold = 0): void {
  p.phase = phase;
  p.t = 0;
  p.hold = hold;
}

export function installAirport(game: BattleGame, level: LevelSource): void {
  const air = new AirTraffic();
  level.onSpawn((s) => {
    if (s.kind === "runway") air.pending.push(s);
  });
  game.world.events.on("levelStart", () => {
    air.planes.length = 0;
  });
  game.world.events.on("blast", (e) => {
    const off = game.origin.cols * TILE;
    for (const p of air.planes) {
      if (p.phase === "away" || p.alt > 30) continue;
      const dx = p.x - off - e.x,
        dy = p.y - p.alt - 10 - e.y;
      if (dx * dx + dy * dy > (e.r + 34) ** 2) continue;
      // Wrecked on the ground: a chain of explosions along the fuselage
      for (let k = 0; k < 4; k++)
        game.at(0.15 + k * 0.25, () =>
          game.explode(p.x - off + (k - 1.5) * 16, p.y - p.alt - 8, { r: 22, dig: 0.4 }, 0, 0)
        );
      begin(p, "away", 50 + game.rng.fx.next() * 30);
    }
  });

  game.world.addSystem({
    name: "level.airport",
    phase: "late",
    run(_w, dt) {
      const off = game.origin.cols * TILE;
      const right = game.camera.right + off;
      for (let k = air.pending.length - 1; k >= 0; k--) {
        const s = air.pending[k];
        if (s.x > right + 600) continue;
        air.pending.splice(k, 1);
        const x0 = s.extra?.[0] ?? s.x,
          x1 = s.extra?.[1] ?? s.x + 500;
        const p: Plane = { x0, x1, y: s.y, phase: "away", t: 0, hold: 0, x: x0, alt: 0, speed: 0, dir: 1, pitch: 0 };
        // The first one is already on the stand or coming in
        if (game.rng.fx.chance(0.5)) {
          begin(p, "stand", 4 + game.rng.fx.next() * 6);
          p.x = x1 - 50;
          p.dir = -1;
        } else begin(p, "away", 1 + game.rng.fx.next() * 4);
        air.planes.push(p);
      }
      const left = game.camera.left + off;
      for (let k = air.planes.length - 1; k >= 0; k--) {
        const p = air.planes[k];
        if (p.x1 < left - 1200) {
          air.planes.splice(k, 1);
          continue;
        }
        fly(game, p, dt, off);
      }
    },
  });
  game.frames.add(airportPass(game, air));
}

function fly(game: BattleGame, p: Plane, dt: number, off: number): void {
  p.t += dt;
  switch (p.phase) {
    case "away":
      if (p.t >= p.hold) {
        // In over the near end, heading down the runway
        begin(p, "land");
        p.dir = 1;
        p.x = p.x0 - APPROACH;
        p.alt = HIGH;
        p.speed = LAND_SPEED;
        p.pitch = 0.06;
      }
      break;
    case "land": {
      p.x += p.speed * dt;
      // A straight glide down to the threshold, 40 px in
      const left = p.x0 + 40 - p.x;
      p.alt = Math.max(0, (HIGH * left) / APPROACH);
      if (p.alt <= 0) {
        begin(p, "roll");
        for (let k = 0; k < 4; k++)
          emitEffect(game, "level.exhaust", p.x - off - 6 + k * 3, p.y - 1, { count: 2, vx: -20 });
      }
      break;
    }
    case "roll":
      // Braking hard along the runway to a stop near the far end
      p.speed = Math.max(0, p.speed - 34 * dt);
      p.x += p.speed * dt;
      p.pitch = Math.max(0, p.pitch - dt * 0.2);
      if (p.speed < 6 || p.x > p.x1 - 50) begin(p, "stand", 6 + game.rng.fx.next() * 8);
      break;
    case "stand":
      p.speed = 0;
      if (p.t >= p.hold) {
        // Turned round for the take-off back the way it came
        begin(p, "takeoff");
        p.dir = -1;
      }
      break;
    case "takeoff":
      p.speed += 26 * dt;
      p.x += p.dir * p.speed * dt;
      if (p.speed > LIFT_SPEED) {
        p.pitch = Math.min(0.24, p.pitch + dt * 0.3);
        p.alt += (p.speed - LIFT_SPEED + 8) * p.pitch * dt * 4;
      } else if (game.rng.fx.chance(0.3)) emitEffect(game, "level.exhaust", p.x - off + 30, p.y - 6, { vx: 16 });
      if (p.alt > 400 || p.t > 30) begin(p, "away", 18 + game.rng.fx.next() * 20);
      break;
  }
}

function airportPass(game: BattleGame, air: AirTraffic): RenderPass {
  const art = artLookup(game);
  return {
    name: "airport",
    order: 158,
    draw(g, f, v) {
      const off = g.origin.cols * TILE;
      const night = g.sky.night;
      const k = art(assetArt("cargoplane"));
      for (const p of air.planes) {
        if (p.phase === "away") continue;
        const x = p.x - off;
        if (x < v.left - 80 || x > v.right + 80) continue;
        // The airliner's art faces left: flip it for the landing run
        const frame = g.art.frame(k, 0, -p.dir as 1 | -1);
        if (frame < 0) continue;
        const y = p.y - p.alt;
        // Nose up is a turn against the way it faces
        f.sprites.push(frame, x, y, p.alt > 4 ? LAYER.VEHICLES : LAYER.PROPS, 0, 0xffffffff, 1, -p.dir * p.pitch);
        if (f.lights.count >= g.budgets.maxLights >> 1) continue;
        const beacon = Math.floor(v.time * 1.5) % 2 === 0;
        if (beacon) f.lights.push(x, y - 18, 10, 0xff3b3b, 0.7);
        if (night > 0.3) {
          const a = Math.min(1, (night - 0.3) * 2);
          f.lights.push(x + p.dir * 38, y - 8, 34, 0xfff0c8, 0.9 * a);
          f.lights.push(x - p.dir * 6, y - 14, 8, p.dir > 0 ? 0x5aff7a : 0xff5a5a, 0.6 * a);
        }
      }
    },
  };
}
