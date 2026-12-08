/**
 * Life in the backdrop. Many lands have a railway across the middle distance (`RAIL_BACKDROPS`: a stone viaduct, or
 * a steel trestle in the cities and works), and trains run on it both ways: freight, passenger, and long strings of
 * fuel tankers, a new train each time round. Behind it the war goes on (the theme's `distant`, 0 to 1, heavier in
 * chaos mode): aircraft crossing high up, flak bursting in barrages, tracers arcing up off the horizon, fires glowing
 * on it, and searchlights sweeping at night. Along the horizon a battle rages: smoke columns rising off it, shells
 * and bombs bursting, bombers laying carpets of blasts, fighters dogfighting (and now and then one going down in
 * flames), paratroopers drifting down from transports and helicopters prowling low, loosing rockets. Every land in
 * the open has some of it, so the sky is never empty. All of it is worked out from the clock each frame, like the
 * clouds, at the depth of the layer it belongs to, so it costs no entities.
 */
import { SPRITE_FLIP_X } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { FAR_CARS, FAR_COACHES, registerTrainArt, railArt, type RailStyle } from "../art/trains";
import { BOOM_FRAMES, FAR_PLANES, FLAK_FRAMES, PUFFS, registerDistantArt } from "../art/distant";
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
  const ids = { train: 0, plane: 0, flak: 0, beam: 0, glow: 0, dot: 0, puff: 0, boom: 0, chute: 0, dash: 0 };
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

      // The war in the distance, in the open only; every land has some of it
      // Thinner when the frame governor has turned the detail down
      const intensity = Math.min(1, Math.max(0.5, distant()) * g.more(1.8)) * (0.4 + 0.6 * g.detail);
      if (!sky.clouds) return;
      const far = 0.1;
      const sy = yAt(far, 0);
      const sx = (k: number, x: number, span: number) => v.left + mod(x - camX * k, span) - 60;
      const light = (x: number, y: number, r: number, c: number, i: number) => {
        if (f.lights.count < g.budgets.maxLights >> 1) f.lights.push(x, y, r, c, i);
      };
      horizonBattle(g, f, v, intensity, { far, sy, W, t, night, sx, light, art });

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

type Frame = Parameters<RenderPass["draw"]>[1];
type View = Parameters<RenderPass["draw"]>[2];
interface Horizon {
  far: number;
  sy: number;
  W: number;
  t: number;
  night: number;
  sx: (k: number, x: number, span: number) => number;
  light: (x: number, y: number, r: number, c: number, i: number) => void;
  art: (k: "puff" | "boom" | "chute" | "dash" | "plane", id: string) => number;
}

/** Smoke tinted grey (bluer and darker at night), at alpha a. */
const smoke = (night: number, a: number) =>
  ((night > 0.5 ? 0x30343e00 : 0x56545a00) | Math.max(0, Math.min(255, Math.round(a * 255)))) >>> 0;

/** The battle along the horizon: smoke columns, blasts, carpet bombing, dogfights, paratroopers and helicopters. */
function horizonBattle(g: BattleGame, f: Frame, v: View, intensity: number, h: Horizon): void {
  const { far, sy, W, t, night, sx, light } = h;
  const push = (frame: number, x: number, y: number, tint: number, scale = 1, rot = 0, flip = 0) => {
    if (frame >= 0) f.sprites.push(frame, Math.round(x), Math.round(y), LAYER.SKY, flip, tint, scale, rot);
  };
  const puff = h.art("puff", "sky.puff");
  const boom = h.art("boom", "sky.boom");
  const chute = h.art("chute", "sky.chute");
  const dash = h.art("dash", "sky.dash");
  const plane = h.art("plane", "sky.plane");
  if (!puff || !boom || !chute || !dash || !plane) return;
  const span = W + 120;
  /** A blast on the horizon at x, `into` seconds after it went off. */
  const blast = (x: number, into: number, y = sy + 4) => {
    const p = Math.floor(into / 0.13);
    if (p < 0 || p >= BOOM_FRAMES) return;
    push(g.art.frame(boom, p, 1), x, y, 0xffffffff);
    if (p < 2) light(x, y - 8, 44, 0xffa040, 0.8);
  };

  // Smoke columns rising off the horizon, leaning with the wind, each burning for half a minute or so
  for (let k = 0, n = Math.round(2 + 5 * intensity); k < n; k++) {
    const life = 30 + hash01(k, 91) * 24;
    const c = Math.floor((t + hash01(k, 93) * life) / life);
    const into = mod(t + hash01(k, 93) * life, life);
    const bx = sx(far, hash01(c, k + 95) * 1800, span);
    const fade = Math.min(1, into / 4, (life - into) / 6);
    const tall = 110 + hash01(k, 97) * 90;
    for (let m = 0; m < 18; m++) {
      const rise = mod(t * 0.05 + m / 18 + hash01(k, 99), 1);
      const x = bx + rise * rise * 46 + Math.sin(t * 0.6 + m * 1.7) * 2;
      const y = sy + 6 - rise * tall;
      push(
        g.art.frame(puff, Math.min(PUFFS - 1, Math.floor(rise * PUFFS)), 1),
        x,
        y,
        smoke(night, fade * (1 - rise) * 0.85)
      );
    }
    // The fire at its foot
    if (night > 0.3 && fade > 0.5) light(bx, sy + 2, 26, 0xff7a30, 0.6 * fade);
  }

  // Shells bursting along the horizon
  for (let k = 0, n = Math.round(3 + 7 * intensity); k < n; k++) {
    const period = 1.4 + hash01(k, 101) * 2.6;
    const c = Math.floor((t + hash01(k, 103) * period) / period);
    blast(sx(0.12, hash01(c, k + 105) * 1700, span), mod(t + hash01(k, 103) * period, period));
  }

  // Bombers laying a carpet: a string of bombs falling behind each, then a row of blasts walking along the ground
  for (let k = 0, n = Math.round(1 + intensity); k < n; k++) {
    const period = 16 + hash01(k, 111) * 8;
    const c = Math.floor((t + hash01(k, 113) * period) / period);
    const into = mod(t + hash01(k, 113) * period, period);
    const dir = hash01(c, k + 115) < 0.5 ? -1 : 1;
    const speed = 60;
    const x0 = sx(0.05, hash01(c, k + 117) * 1400, W) - dir * 250;
    const by = sy - 120 - hash01(c, k + 119) * 30;
    const bx = (s: number) => x0 + dir * speed * s;
    for (let m = 0; m < 3; m++)
      push(
        g.art.frame(plane, 1, dir),
        bx(into) - dir * m * 22,
        by + m * 4,
        0x9aa2b0ff,
        1,
        0,
        dir < 0 && g.art.mirrors(plane) ? SPRITE_FLIP_X : 0
      );
    for (let b = 0; b < 8; b++) {
      const ti = 3 + b * 0.35;
      const fall = into - ti;
      if (fall < 0) continue;
      const drop = 1.6;
      const rx = bx(ti) + dir * 30 * Math.min(fall, drop);
      if (fall < drop)
        push(
          g.art.frame(dash, 0, 1),
          rx,
          by + 3 + fall * fall * ((sy - by) / (drop * drop)),
          0x404048ff,
          1,
          Math.PI / 2
        );
      else blast(rx, fall - drop);
    }
  }

  // Dogfights: two fighters looping round each other, the chaser's tracers spitting at the leader, who sometimes goes
  // down trailing smoke
  for (let k = 0, n = Math.round(1 + 2 * intensity); k < n; k++) {
    const period = 26 + hash01(k, 121) * 10;
    const c = Math.floor((t + hash01(k, 123) * period) / period);
    const into = mod(t + hash01(k, 123) * period, period);
    const cx = sx(0.06, hash01(c, k + 125) * 1600 + into * 14, W + 200);
    const cy = sy - 150 - hash01(c, k + 127) * 40;
    const w = 0.7 + hash01(k, 129) * 0.3;
    const at = (s: number) => [cx + Math.cos(s * w) * 70, cy + Math.sin(s * w * 2) * 22] as const;
    const downed = hash01(c, k + 131) < 0.5 && into > period - 7;
    for (let m = 0; m < 2; m++) {
      let s = into - m * 0.45;
      let [x, y] = at(s);
      const [nx] = at(s + 0.05);
      const dir = nx >= x ? 1 : -1;
      if (m === 0 && downed) {
        // Going down: the loop breaks off into a smoking dive
        const d = into - (period - 7);
        s = period - 7;
        [x, y] = at(s);
        x += dir * d * 30;
        y += d * d * 6;
        for (let p = 1; p < 6; p++)
          push(g.art.frame(puff, 0, 1), x - dir * p * 5, y - p * 3, smoke(night, 0.6 - p * 0.1));
        if (Math.floor(t * 10) % 2 === 0) light(x, y, 14, 0xff8030, 0.5);
      }
      push(g.art.frame(plane, 0, dir), x, y, 0xb8c0ccff, 1, 0, dir < 0 && g.art.mirrors(plane) ? SPRITE_FLIP_X : 0);
      // The chaser fires in short bursts
      if (m === 1 && !downed && mod(into, 2.2) < 0.5) {
        const [lx, ly] = at(into);
        const a = Math.atan2(ly - y, lx - x);
        for (let d = 0; d < 3; d++) {
          const q = mod(into * 8 + d / 3, 1);
          push(g.art.frame(dash, 0, 1), x + (lx - x) * q, y + (ly - y) * q, 0xffffffff, 1, a);
        }
      }
    }
  }

  // Paratroopers: a transport goes over, and a stick of canopies drifts down behind it
  for (let k = 0, n = Math.round(intensity * 1.5); k < n; k++) {
    const period = 24 + hash01(k, 141) * 10;
    const c = Math.floor((t + hash01(k, 143) * period) / period);
    const into = mod(t + hash01(k, 143) * period, period);
    const dir = hash01(c, k + 145) < 0.5 ? -1 : 1;
    const x0 = sx(0.08, hash01(c, k + 147) * 1500, W + 300) - dir * 200;
    const py = sy - 140;
    push(
      g.art.frame(plane, 3, dir),
      x0 + dir * 45 * into,
      py,
      0xa8b0bcff,
      1,
      0,
      dir < 0 && g.art.mirrors(plane) ? SPRITE_FLIP_X : 0
    );
    for (let m = 0; m < 7; m++) {
      const ti = 4 + m * 0.5;
      const fall = into - ti;
      if (fall < 0) continue;
      const y = py + 6 + fall * 9;
      if (y > sy + 2) continue;
      const x = x0 + dir * 45 * ti + Math.sin(fall * 1.3 + m) * 4 + fall * 2;
      push(g.art.frame(chute, 0, 1), x, y, night > 0.5 ? 0xa0a8c0ff : 0xffffffff);
    }
  }

  // Helicopters prowling low over the horizon, now and then loosing a pair of rockets at the ground
  for (let k = 0, n = Math.round(1 + 2 * intensity); k < n; k++) {
    const period = 9 + hash01(k, 151) * 5;
    const c = Math.floor((t + hash01(k, 153) * period) / period);
    const into = mod(t + hash01(k, 153) * period, period);
    const dir = hash01(k, 155) < 0.5 ? -1 : 1;
    const hx = sx(0.12, hash01(k, 157) * 1700 + dir * t * 12, span);
    const hy = sy - 26 - hash01(k, 159) * 20 + Math.sin(t * 1.3 + k) * 3;
    push(g.art.frame(plane, 2, dir), hx, hy, 0x9aa2b0ff, 1, 0, dir < 0 && g.art.mirrors(plane) ? SPRITE_FLIP_X : 0);
    if (night > 0.3 && Math.floor(t * 2 + k) % 2 === 0) light(hx, hy + 2, 8, 0xff3b3b, 0.6);
    if (into > 1.2 && hash01(c, k + 161) < 0.7) continue;
    for (let m = 0; m < 2; m++) {
      const q = into - m * 0.2;
      if (q < 0) continue;
      const rx = hx + dir * q * 60,
        ry = hy + 3 + (q * (sy + 2 - hy)) / 0.6;
      if (q < 0.6) push(g.art.frame(dash, 0, 1), rx, ry, 0xffffffff, 1, Math.atan2((sy + 2 - hy) / 0.6, dir * 60));
      else blast(hx + dir * 36, q - 0.6);
    }
  }
}

export function installDistant(game: BattleGame, distant: () => number): void {
  registerTrainArt(game.content);
  registerDistantArt(game.content);
  game.frames.add(distantPass(game, distant));
}
