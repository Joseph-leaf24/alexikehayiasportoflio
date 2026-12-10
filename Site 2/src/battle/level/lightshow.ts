/**
 * Light and weather on the scene, drawing only:
 * - after dusk the city's windows come on one by one (a few cold with a TV's flicker), some throwing light out;
 * - in rain the ground shines: puddles on the flat take the sky's colour, and lights near the ground streak down
 *   into the wet like reflections, rippling;
 * - snow settles on roofs and ledges while it snows (`sky.snow`), and melts after;
 * - the wind (`sky.wind`) bends leaves and vines, which the terrain shader does from `effects.wind`;
 * - `headBeam` throws a headlight's beam with dust drifting in it, and `motes` the dust in any beam.
 * Each is thinned out at low quality (`game.detail`): fewer windows, streaks and puddles.
 *
 * System: level.lightshow (effects, every 6 ticks: what is in view). Pass: lightshow 515.
 */
import {
  LightList,
  PARTICLE_ADDITIVE,
  PARTICLE_EMISSIVE,
  SPRITE_ADDITIVE,
  SPRITE_EMISSIVE,
  type RenderFrame,
} from "@/engine";
import { AIR, GLASS, WINDOW } from "@/engine/terrain/materials";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, LAYER, type RenderPass } from "../render";
import { TILE } from "./blocks";

const GLOW = SPRITE_EMISSIVE | SPRITE_ADDITIVE;
const DUST = PARTICLE_EMISSIVE | PARTICLE_ADDITIVE;
const MAX_WINDOWS = 700;
const BEAM_LEN = 56;

/** A stable 0..1 hash of two integers. */
export function hashOf(a: number, b: number): number {
  let h = Math.imul(a | 0, 0x27d4eb2d) ^ Math.imul(b | 0, 0x165667b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h ^= h >>> 13;
  return (h >>> 0) / 4294967296;
}

/** How much of the city has its lights on at `night` (0 day .. 1 midnight): none by day, most by full dark. */
export const litShare = (night: number): number => Math.max(0, Math.min(0.72, (night - 0.12) * 1.8));

/** Whether the window at true column `col`, `row` is lit at `night`. */
export const windowLit = (col: number, row: number, night: number): boolean => hashOf(col, row) < litShare(night);

function registerArt(game: BattleGame): void {
  const c = game.content;
  // A headlight's beam along +x from its lamp, spreading and fading
  registerShapeArt(c, "fx.headbeam", {
    w: BEAM_LEN,
    h: 17,
    ox: 0,
    oy: 8,
    paint(g) {
      for (let k = 0; k < BEAM_LEN; k++) {
        const half = Math.min(8, Math.round(1 + k * 0.13));
        g.fillStyle = `rgba(255,246,216,${(1 - k / BEAM_LEN).toFixed(3)})`;
        g.fillRect(k, -half, 1, half * 2 + 1);
      }
    },
  });
  // A lit window over its cell: warm lamp light, or a TV's cold blue
  registerShapeArt(c, "fx.window", {
    w: 8,
    h: 8,
    ox: 0,
    oy: 0,
    poses: 2,
    paint(g, pose) {
      g.fillStyle = pose === 0 ? "#ffd27a" : "#9cc8ff";
      g.fillRect(1, 1, 6, 6);
      g.fillStyle = pose === 0 ? "#fff0c0" : "#e0f0ff";
      g.fillRect(2, 2, 2, 3);
    },
  });
  // A reflection streaking down into the wet, brightest at the top
  registerShapeArt(c, "fx.streak", {
    w: 3,
    h: 14,
    ox: 1,
    oy: 0,
    paint(g) {
      for (let k = 0; k < 14; k++) {
        g.fillStyle = `rgba(255,255,255,${(1 - k / 14).toFixed(3)})`;
        g.fillRect(0, k, 3, 1);
        if (k < 8) g.fillRect(-1, k, 1, 1);
      }
    },
  });
  // A puddle's surface, lens-shaped, by width (pose 0: 10 px, 1: 16 px, 2: 24 px)
  registerShapeArt(c, "fx.puddle", {
    w: 24,
    h: 2,
    ox: 12,
    oy: 1,
    poses: 3,
    paint(g, pose) {
      const w = [10, 16, 24][pose];
      g.fillStyle = "#ffffff";
      g.fillRect(-w / 2, -1, w, 1);
      g.fillRect(-w / 2 + 2, 0, w - 4, 1);
    },
  });
  // Snow lying on a cell's top, by depth (1, 2, 3 px), with a lumpy top
  registerShapeArt(c, "fx.snowcap", {
    w: 8,
    h: 3,
    ox: 0,
    oy: 3,
    poses: 3,
    paint(g, pose) {
      g.fillStyle = "#f4f8ff";
      g.fillRect(0, -1 - pose, 8, 1 + pose);
      g.fillStyle = "#dfe8f4";
      g.fillRect(0, -1, 8, 1);
      if (pose > 0) {
        g.fillStyle = "#f4f8ff";
        g.fillRect(2, -2 - pose, 3, 1);
      }
    },
  });
}

/** Dust drifting in a beam: `n` motes within the box (x, y, w, h), drawn only, moving on the clock. */
export function motes(
  f: RenderFrame,
  x: number,
  y: number,
  w: number,
  h: number,
  n: number,
  seed: number,
  time: number
) {
  for (let k = 0; k < n; k++) {
    const u = (hashOf(seed, k) + time * (0.03 + 0.05 * hashOf(k, seed + 7))) % 1;
    const v = (hashOf(k + 3, seed) + Math.sin(time * 0.9 + k) * 0.08 + 1) % 1;
    const tw = 0.5 + 0.5 * Math.sin(time * 3 + k * 1.7 + seed);
    const a = Math.round(40 + tw * 110);
    f.particles.push(x + u * w, y + v * h, 1, (0xfff4d800 | a) >>> 0, DUST);
  }
}

const BEAM = new WeakMap<BattleGame, number>();

/** A headlight's beam from (x, y) along `dir`, at `alpha`, with dust in it. */
export function headBeam(
  g: BattleGame,
  f: RenderFrame,
  x: number,
  y: number,
  dir: number,
  alpha: number,
  time: number
) {
  let k = BEAM.get(g);
  if (k === undefined) BEAM.set(g, (k = g.art.index("fx.headbeam")));
  const fr = k > 0 ? g.art.frame(k, 0, 1) : -1;
  if (fr < 0 || alpha <= 0) return;
  const a = Math.round(Math.min(1, alpha) * 0.22 * 255);
  f.sprites.push(fr, x, y, LAYER.FX, GLOW, (0xffffff00 | a) >>> 0, 1, dir < 0 ? Math.PI : 0);
  if (g.detail >= 0.5) {
    const x0 = dir > 0 ? x + 4 : x - BEAM_LEN + 4;
    motes(f, x0, y - 5, BEAM_LEN - 8, 10, 5, Math.round(x0 / 64), time);
  }
}

class Lightshow {
  /** Window cells in view, local column and row pairs. */
  readonly windows = new Int32Array(MAX_WINDOWS * 2);
  nWindows = 0;
  /** The surface across the view, a y per 8 px column from `surfX`. */
  readonly surface = new Float32Array(512);
  surfX = 0;
  nSurf = 0;
}

export function installLightshow(game: BattleGame, roofed: () => boolean): Lightshow {
  const ls = new Lightshow();
  registerArt(game);
  game.world.addSystem({
    name: "level.lightshow",
    phase: "effects",
    every: 6,
    run() {
      const cam = game.camera;
      const t = game.terrain;
      const c0 = Math.floor(cam.left / TILE) - 1,
        c1 = Math.ceil(cam.right / TILE) + 1;
      // The surface, once per column, for the snow and the puddles
      ls.surfX = c0;
      ls.nSurf = 0;
      if (!roofed())
        for (let c = c0; c < c1 && ls.nSurf < ls.surface.length; c++)
          // From the sky down: the open surface, never a tunnel floor when the view is underground
          ls.surface[ls.nSurf++] = t.surfaceY(c * TILE + 4, 0);
      // Windows, after dusk
      ls.nWindows = 0;
      if (game.sky.night < 0.1) return;
      const r0 = Math.max(0, Math.floor(cam.top / TILE)),
        r1 = Math.ceil(cam.bottom / TILE);
      const cap = Math.round(MAX_WINDOWS * Math.max(0.3, game.detail));
      for (let c = c0; c < c1; c++)
        for (let r = r0; r < r1 && ls.nWindows < cap; r++) {
          const b = t.getBg(c, r);
          if ((b !== WINDOW && b !== GLASS) || t.get(c, r) !== AIR) continue;
          ls.windows[ls.nWindows * 2] = c;
          ls.windows[ls.nWindows * 2 + 1] = r;
          ls.nWindows++;
        }
    },
  });
  game.world.events.on("originShift", (e) => {
    for (let k = 0; k < ls.nWindows; k++) ls.windows[k * 2] += e.cols;
    ls.surfX += e.cols;
  });
  game.frames.add(lightshowPass(ls, roofed));
  return ls;
}

function lightshowPass(ls: Lightshow, roofed: () => boolean): RenderPass {
  let art: ((id: string) => number) | null = null;
  return {
    name: "lightshow",
    order: 515,
    draw(g, f, v) {
      art ??= artLookup(g);
      const sky = g.sky;
      const fx = f.effects;
      const lite = g.detail < 0.5 || g.budgets.maxLights <= 32;
      // No swaying at low quality: it costs every terrain pixel
      fx.wind = roofed() || lite ? 0 : sky.wind * Math.sin(v.time * 0.21) * (0.7 + 0.3 * Math.sin(v.time * 1.3));
      const cols = g.origin.cols;
      // Windows coming on, one by one
      const night = sky.night;
      const win = art("fx.window");
      if (night > 0.1 && win > 0 && ls.nWindows > 0) {
        const warm = g.art.frame(win, 0, 1),
          cold = g.art.frame(win, 1, 1);
        const lightBudget = g.budgets.maxLights >> 2;
        let lit = 0;
        for (let k = 0; k < ls.nWindows; k++) {
          const c = ls.windows[k * 2],
            r = ls.windows[k * 2 + 1];
          const tc = c + cols;
          if (!windowLit(tc, r, night)) continue;
          const h = hashOf(r, tc);
          const tv = h < 0.14;
          let a = tv ? 0.35 + 0.25 * Math.sin(v.time * 9 + tc) * Math.sin(v.time * 4.1 + r) : 0.5;
          // A few flicker as the bulb goes
          if (h > 0.97 && hashOf(Math.floor(v.time * 6), tc) < 0.4) a *= 0.2;
          f.sprites.push(
            tv ? cold : warm,
            c * TILE,
            r * TILE,
            LAYER.CHUNKS,
            GLOW,
            (0xffffff00 | Math.round(a * 255)) >>> 0,
            1,
            0
          );
          if (!lite && h > 0.8 && lit < 10 && f.lights.count < lightBudget) {
            f.lights.push(c * TILE + 4, r * TILE + 4, 16, tv ? 0x9cc8ff : 0xffc870, 0.45);
            lit++;
          }
        }
      }
      if (ls.nSurf === 0) return;
      const at = (x: number) => {
        const i = Math.floor(x / TILE) - ls.surfX;
        return i >= 0 && i < ls.nSurf ? ls.surface[i] : NaN;
      };
      // Snow on roofs and ledges
      if (sky.snow > 0.04) {
        const cap = art("fx.snowcap");
        const pose = sky.snow > 0.66 ? 2 : sky.snow > 0.33 ? 1 : 0;
        const fr = cap > 0 ? g.art.frame(cap, pose, 1) : -1;
        const a = Math.round(Math.min(1, sky.snow * 3) * 255);
        if (fr >= 0)
          for (let i = 0; i < ls.nSurf; i++) {
            const y = ls.surface[i];
            if (y > v.bottom || y < v.top) continue;
            f.sprites.push(fr, (ls.surfX + i) * TILE, y, LAYER.PROPS, 0, (0xffffff00 | a) >>> 0, 1, 0);
          }
      }
      // Wet ground: puddles on the flat, and lights streaking down into the wet
      const wet = sky.wet;
      if (wet < 0.15) return;
      const pud = art("fx.puddle");
      const top = f.sky.top;
      const mid = (c: number) => Math.round(c * 0.5 + 128);
      const sheen = ((mid((top >> 16) & 255) << 24) | (mid((top >> 8) & 255) << 16) | (mid(top & 255) << 8)) >>> 0;
      const step = lite ? 96 : 48;
      if (pud > 0)
        for (let x = Math.floor(v.left / step) * step; x < v.right; x += step) {
          const tx = Math.floor(x / step) + Math.floor((cols * TILE) / step);
          if (hashOf(tx, 91) > 0.5) continue;
          const y = at(x);
          if (!(y === at(x - 8) && y === at(x + 8)) || y > v.bottom) continue;
          const pose = Math.floor(hashOf(tx, 17) * 3);
          const fr = g.art.frame(pud, pose, 1);
          const a = Math.round(Math.min(1, wet) * (0.45 + 0.15 * Math.sin(v.time * 2 + tx)) * 255);
          if (fr >= 0) f.sprites.push(fr, x, y, LAYER.PROPS, SPRITE_EMISSIVE, (sheen | a) >>> 0, 1, 0);
          // A drop's ring now and then
          if (hashOf(tx, Math.floor(v.time * 4)) < 0.3)
            f.particles.push(x + (hashOf(tx, Math.floor(v.time * 8)) - 0.5) * 10, y - 1, 1, 0xdce8ffa0, DUST);
        }
      // Drops splashing all over the wet ground: a little crown that leaps up and falls back
      if (wet > 0.35)
        for (let x = Math.floor(v.left / 12) * 12; x < v.right; x += lite ? 24 : 12) {
          const tx = Math.floor(x / 12) + Math.floor((cols * TILE) / 12);
          const beat = v.time * 5 + hashOf(tx, 5);
          if (hashOf(tx, Math.floor(beat)) > 0.18 * wet) continue;
          const y = at(x);
          if (y > v.bottom || y < v.top) continue;
          const p = beat - Math.floor(beat);
          const sx = x + Math.floor(hashOf(tx, 7) * 12);
          const up = Math.sin(p * Math.PI) * 3;
          const a = Math.round((1 - p) * 200);
          f.particles.push(sx - 1 - p * 3, y - 1 - up, 1, (0xdce8ff00 | a) >>> 0, DUST);
          f.particles.push(sx + 1 + p * 3, y - 1 - up, 1, (0xdce8ff00 | a) >>> 0, DUST);
          if (p < 0.4) f.particles.push(sx, y - 1 - p * 8, 1, (0xf0f6ff00 | a) >>> 0, DUST);
        }
      const streak = art("fx.streak");
      const lights = f.lights instanceof LightList ? f.lights : null;
      const sf = streak > 0 ? g.art.frame(streak, 0, 1) : -1;
      if (!lights || sf < 0) return;
      let n = 0;
      const cap = lite ? 8 : 24;
      for (let i = 0; i < lights.count && n < cap; i++) {
        if (lights.intensity[i] < 0.4) continue;
        const x = lights.x[i],
          y = lights.y[i];
        const gy = at(x);
        if (!(gy >= y) || gy - y > 48 || gy > v.bottom) continue;
        const ripple = 0.75 + 0.25 * Math.sin(v.time * 11 + x * 0.7);
        const a = Math.round(Math.min(1, wet * lights.intensity[i] * 0.55 * ripple) * 255);
        const col = lights.color[i] & 0xffffff;
        f.sprites.push(sf, x, gy, LAYER.FRONT, GLOW, ((col << 8) | a) >>> 0, 1, 0);
        n++;
      }
    },
  };
}
