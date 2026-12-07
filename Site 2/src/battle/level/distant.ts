/**
 * Life in the backdrop. Many lands have a railway across the middle distance (`RAIL_BACKDROPS`: a stone viaduct, or
 * a steel trestle in the cities and works), and trains run on it both ways: freight, passenger, and long strings of
 * fuel tankers, a new train each time round. Behind it the war goes on (the theme's `distant`, 0 to 1, heavier in
 * chaos mode): aircraft crossing high up, flak bursting in barrages, tracers arcing up off the horizon, fires glowing
 * on it, and searchlights sweeping at night. All of it is worked out from the clock each frame, like the clouds, at
 * the depth of the layer it belongs to, so it costs no entities.
 */
import { SPRITE_FLIP_X } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { FAR_CARS, FAR_COACHES, registerTrainArt, railArt, type RailStyle } from "../art/trains";
import { FAR_PLANES, FLAK_FRAMES, registerDistantArt } from "../art/distant";
import type { RenderPass } from "../render/extract";
import { LAYER } from "../render/layers";
import type { BackdropLayer } from "../render/sky";
import type { Backdrop } from "./themes/types";

/** Which lands have the railway, in which build. */
export const RAIL_BACKDROPS: Partial<Record<Backdrop, RailStyle>> = {
  desert: "stone",
  canyon: "stone",
  snow: "stone",
  fort: "stone",
  monsoon: "stone",
  savanna: "stone",
  autumn: "stone",
  sakura: "stone",
  tundra: "stone",
  badlands: "stone",
  farmland: "stone",
  factory: "steel",
  city: "steel",
  megacity: "steel",
  airbase: "steel",
  silo: "steel",
};

/** The railway band's depth: in front of the near hills, behind the ground. */
export const RAIL_FACTOR = 0.55;
const RAIL_LIFT = -26;

/** The railway layer a backdrop adds, if it has one. */
export function railLayer(kind: Backdrop): BackdropLayer | null {
  const style = RAIL_BACKDROPS[kind];
  return style ? { art: railArt(style), factor: RAIL_FACTOR, lift: RAIL_LIFT } : null;
}

const hash01 = (a: number, b: number) => {
  let h = Math.imul(a | 0, 374761393) ^ Math.imul(b | 0, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
const mod = (a: number, n: number) => ((a % n) + n) % n;

/** How far a train runs before it comes round again (more than any view and train together). */
const SPAN = 2600;
const LEAD = 460;
const TRACKS = [
  { dir: -1, speed: 46, dy: -2, tint: 0xd8dce4ff, seed: 11 },
  { dir: 1, speed: 58, dy: 0, tint: 0xffffffff, seed: 29 },
] as const;

/** A train's cars, front first, for its time round: freight, passenger, or all fuel tankers. */
function consist(cycle: number, seed: number, out: number[]): number[] {
  out.length = 0;
  out.push(0);
  const kind = hash01(cycle, seed);
  const n = 6 + Math.floor(hash01(cycle, seed + 1) * 10);
  for (let c = 0; c < n; c++) {
    const h = hash01(cycle * 31 + c, seed + 2);
    if (kind < 0.35) out.push(1 + Math.floor(h * 3));
    else if (kind < 0.65) out.push(FAR_COACHES[Math.floor(hash01(cycle, seed + 3) * 4)]);
    else out.push(8 + Math.floor(h * 6));
  }
  return out;
}

const cars: number[] = [];

/** The pass; `distant` gives the war's intensity where the camera is (the biome's `distant`). */
export function distantPass(game: BattleGame, distant: () => number): RenderPass {
  const ids = { train: 0, plane: 0, flak: 0, beam: 0, glow: 0, dot: 0 };
  const art = (k: keyof typeof ids, id: string) => (ids[k] ||= game.art.index(id));
  return {
    name: "distant",
    order: 50,
    draw(g, f, v) {
      const sky = g.sky;
      const H = v.h / v.zoom;
      const W = v.w / v.zoom;
      const hz = sky.horizon;
      const B = sky.horizonY;
      const camX = f.camera.x,
        camY = f.camera.y;
      const t = v.time;
      const night = sky.night;
      /** World y of a point `lift` below the horizon at parallax depth `k`. */
      const yAt = (k: number, lift: number) => H * hz - H / 2 + (H / 2 + B - H * hz) * k + lift + camY * (1 - k);
      const rgb = night > 0.5 ? 0xc0c8e8 : 0xffffff;

      // Trains on the railway, in the layer that has one (fading with it at a biome border)
      for (const [list, alpha] of [
        [sky.backdrop, sky.fade],
        [sky.previous, 1 - sky.fade],
      ] as const) {
        const rail = list.find((b) => b.art.startsWith("backdrop.rail."));
        const frame0 = rail && alpha > 0.05 ? art("train", "sky.train") : 0;
        if (!rail || frame0 === 0) continue;
        const k = rail.factor;
        const ry = yAt(k, rail.lift);
        for (const tr of TRACKS) {
          const u = 80 + tr.seed * 97 + tr.dir * tr.speed * t + W / 2 - camX * k;
          const cycle = Math.floor(u / SPAN);
          let x = v.left + mod(u, SPAN) - LEAD;
          const a = Math.round(alpha * 255);
          const tint = ((((tr.tint >>> 8) & rgb) << 8) | a) >>> 0;
          for (const pose of consist(cycle, tr.seed, cars)) {
            const len = FAR_CARS[pose].len;
            const cx = x - tr.dir * (len / 2);
            if (cx > v.left - 40 && cx < v.left + W + 40) {
              const frame = g.art.frame(frame0, pose, tr.dir);
              const flip = tr.dir < 0 && g.art.mirrors(frame0) ? SPRITE_FLIP_X : 0;
              if (frame >= 0)
                f.sprites.push(frame, Math.round(cx), Math.round(ry + tr.dy), LAYER.SKY, flip, tint, 1, 0);
              if (pose === 0 && night > 0.3) f.lights.push(cx + tr.dir * (len / 2), ry + tr.dy - 4, 18, 0xfff0c0, 0.8);
            }
            x -= tr.dir * (len + 1);
          }
        }
      }

      // The war in the distance, in the open only
      const intensity = Math.min(1, distant() * g.more(1.8));
      if (intensity <= 0 || !sky.clouds) return;
      const far = 0.1;
      const sy = yAt(far, 0);
      const sx = (k: number, x: number, span: number) => v.left + mod(x - camX * k, span) - 60;

      // Fires glowing on the horizon
      const glow = art("glow", "sky.glow");
      for (let k = 0, n = Math.round(3 * intensity); k < n && glow; k++) {
        const flick = 0.6 + 0.25 * Math.sin(t * 3 + k * 2) + 0.15 * Math.sin(t * 7.3 + k);
        const frame = g.art.frame(glow, 0, 1);
        if (frame >= 0)
          f.sprites.push(
            frame,
            sx(far, hash01(k, 41) * 1800, W + 120),
            sy + 6,
            LAYER.SKY,
            0,
            (0xffffff00 | Math.round(flick * 200)) >>> 0,
            1.4,
            0
          );
      }

      // Searchlights at night
      const beam = night > 0.35 ? art("beam", "sky.beam") : 0;
      for (let k = 0, n = 2 + Math.round(2 * intensity); k < n && beam; k++) {
        const frame = g.art.frame(beam, 0, 1);
        const rot = -Math.PI / 2 + 0.55 * Math.sin(t * (0.25 + hash01(k, 43) * 0.2) + k * 2.1);
        if (frame >= 0)
          f.sprites.push(
            frame,
            sx(0.15, hash01(k, 47) * 1600, W + 120),
            yAt(0.15, 20),
            LAYER.SKY,
            0,
            0xffffffff,
            1,
            rot
          );
      }

      // Flak barrages: three bursts at a time, here and there
      const flak = art("flak", "sky.flak");
      for (let k = 0, n = Math.round(7 * intensity); k < n && flak; k++) {
        const period = 2.2 + hash01(k, 51) * 1.6;
        const c = Math.floor((t + hash01(k, 53) * period) / period);
        const into = mod(t + hash01(k, 53) * period, period);
        const bx = sx(far, hash01(c, k + 55) * 1600, W + 120);
        const by = sy - 60 - hash01(c, k + 57) * 110;
        for (let b = 0; b < 3; b++) {
          const p = Math.floor((into - b * 0.14) / 0.16);
          if (p < 0 || p >= FLAK_FRAMES) continue;
          const frame = g.art.frame(flak, p, 1);
          if (frame >= 0)
            f.sprites.push(frame, bx + (b - 1) * 9, by + ((b * 5) % 7) - 3, LAYER.SKY, 0, 0xffffffff, 1, 0);
          if (p === 0) f.lights.push(bx + (b - 1) * 9, by, 22, 0xffc860, 0.5);
        }
      }

      // Tracers arcing up off the horizon in streams
      for (let k = 0, n = Math.round(5 * intensity); k < n && flak; k++) {
        const period = 2.6 + hash01(k, 61) * 2;
        const into = mod(t + hash01(k, 63) * period, period);
        if (into > 1.4) continue;
        const ox = sx(far, hash01(k, 65) * 1700 + Math.floor(t / period) * 137, W + 120);
        const a = -Math.PI / 2 + (hash01(k, 67) - 0.5) * 1.1;
        for (let d = 0; d < 6; d++) {
          const q = into - d * 0.07;
          if (q < 0) continue;
          const frame = g.art.frame(flak, 0, 1);
          const r = q * 190;
          if (frame >= 0)
            f.sprites.push(
              frame,
              ox + Math.cos(a) * r,
              sy - 16 + Math.sin(a) * r + q * q * 40,
              LAYER.SKY,
              0,
              0xffe0a0c0,
              0.5,
              0
            );
        }
      }

      // Aircraft crossing high up, in ones, twos and threes
      const plane = art("plane", "sky.plane");
      for (let k = 0, n = 1 + Math.round(2 * intensity); k < n && plane; k++) {
        const dir = hash01(k, 71) < 0.5 ? -1 : 1;
        const speed = 55 + hash01(k, 73) * 45;
        const span = W + 900;
        const u = hash01(k, 75) * span + dir * speed * t;
        const c = Math.floor(u / span);
        const px = v.left + mod(u - camX * 0.06, span) - 300;
        const py = sy - 120 - hash01(c, k + 77) * 70;
        const pose = Math.floor(hash01(c, k + 79) * FAR_PLANES);
        const count = 1 + Math.floor(hash01(c, k + 81) * 3);
        for (let m = 0; m < count; m++) {
          const frame = g.art.frame(plane, pose, dir);
          const flip = dir < 0 && g.art.mirrors(plane) ? SPRITE_FLIP_X : 0;
          if (frame >= 0)
            f.sprites.push(frame, px - dir * m * 16, py + m * 5, LAYER.SKY, flip, (rgb * 256 + 255) >>> 0, 1, 0);
        }
      }
    },
  };
}

export function installDistant(game: BattleGame, distant: () => number): void {
  registerTrainArt(game.content);
  registerDistantArt(game.content);
  game.frames.add(distantPass(game, distant));
}
