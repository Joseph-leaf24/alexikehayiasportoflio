/**
 * The sky over the map: clouds drifting with the wind (their shadows sliding over the ground
 * beneath), sunlight glinting on the water, flocks of birds crossing in V formation, gulls wheeling
 * over harbours, smoke rising from industry, power stations and volcanoes (a glowing crater by
 * night), and the
 * northern lights over the far north at night.
 * Everything is anchored to the map, so it pans and zooms with it, and drawn as pixel art.
 */
import type { Volcano } from "./extras";
import type { Layer } from "./geometry";
import { wrapDx, type View } from "./mercator";
import type { OsmTile } from "./osm";
import { LAND } from "./osmCodes";

export interface SkyHost {
  readonly view: View;
  /** 0 by day – 1 at night, at a Mercator point. */
  darkAt(x: number, y: number): number;
  /** Whether the map shows open water at a point (null when not drawn yet). */
  waterAt(x: number, y: number): boolean | null;
  /** The streamed tiles in view (for smoke over industry). */
  osmTiles(): OsmTile[];
  /** The volcanoes active lately, once loaded (asking loads them). */
  volcanoes?(): Volcano[] | null;
  /** The power stations' chimneys and cooling towers in view: smoke (kind 2) or steam (1). */
  plumes?(): readonly Plume[];
}

/** A power station's chimney or cooling tower: smoke (kind 2) or steam (1). */
export interface Plume {
  x: number;
  y: number;
  kind: number;
  big: boolean;
}

/** Projection for one frame: Mercator to device pixels. */
export interface Frame {
  W: number;
  dpr: number;
  ox: number;
  oy: number;
  width: number;
  height: number;
  t: number;
}

const hash = (x: number, y: number, s = 0) => {
  let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(s | 0, 2147483647)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};

/** Smooth value noise in [0, 1] (bilinear between hashed corners). */
function noise(x: number, y: number, s: number) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const u = fx * fx * (3 - 2 * fx);
  const v = fy * fy * (3 - 2 * fy);
  const a = hash(ix, iy, s);
  const b = hash(ix + 1, iy, s);
  const c = hash(ix, iy + 1, s);
  const d = hash(ix + 1, iy + 1, s);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

// ---------------------------------------------------------------------------------------------
// Clouds
// ---------------------------------------------------------------------------------------------

const SPRITE_W = 128;
const SPRITE_H = 80;

interface CloudSprite {
  body: HTMLCanvasElement;
  night: HTMLCanvasElement;
  shadow: HTMLCanvasElement;
}

/**
 * A pixel-art cumulus: puffs heaped together, lit from the north-west, shaded grey underneath,
 * its edge dithered so it thins out rather than ending in a line.
 */
function makeCloud(seed: number): CloudSprite | null {
  if (typeof document === "undefined") return null;
  const mask = new Float32Array(SPRITE_W * SPRITE_H);
  const puffs = 6 + Math.floor(hash(seed, 1) * 6);
  for (let k = 0; k < puffs; k++) {
    const cx = SPRITE_W * (0.22 + 0.56 * hash(seed, k * 3 + 2));
    const cy = SPRITE_H * (0.35 + 0.3 * hash(seed, k * 3 + 3));
    const r = SPRITE_H * (0.16 + 0.2 * hash(seed, k * 3 + 4));
    for (let y = Math.max(0, Math.floor(cy - r)); y < Math.min(SPRITE_H, cy + r); y++)
      for (let x = Math.max(0, Math.floor(cx - r * 1.3)); x < Math.min(SPRITE_W, cx + r * 1.3); x++) {
        const d = Math.hypot((x + 0.5 - cx) / 1.3, y + 0.5 - cy) / r;
        if (d < 1) mask[y * SPRITE_W + x] = Math.max(mask[y * SPRITE_W + x], 1 - d);
      }
  }
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  const paint = (tone: (m: number, lit: number) => [number, number, number, number] | null) => {
    const c = document.createElement("canvas");
    c.width = SPRITE_W;
    c.height = SPRITE_H;
    const ctx = c.getContext("2d");
    if (!ctx) return c;
    const img = ctx.createImageData(SPRITE_W, SPRITE_H);
    for (let y = 0; y < SPRITE_H; y++)
      for (let x = 0; x < SPRITE_W; x++) {
        const m = mask[y * SPRITE_W + x];
        const b = BAYER[(y & 3) * 4 + (x & 3)] / 16;
        // Thin edges dither out
        if (m <= 0 || m < 0.12 * b + 0.03) continue;
        // Light: how much more cloud lies to the south-east than the north-west
        const nw = mask[Math.max(0, y - 3) * SPRITE_W + Math.max(0, x - 3)];
        const se = mask[Math.min(SPRITE_H - 1, y + 3) * SPRITE_W + Math.min(SPRITE_W - 1, x + 3)];
        const col = tone(m, se - nw + (b - 0.5) * 0.08);
        if (!col) continue;
        img.data.set(col, (y * SPRITE_W + x) * 4);
      }
    ctx.putImageData(img, 0, 0);
    return c;
  };
  const step = (lit: number) => (lit > 0.06 ? 0 : lit > -0.04 ? 1 : 2);
  const DAY: [number, number, number][] = [
    [255, 255, 255],
    [232, 238, 246],
    [196, 207, 222],
  ];
  const NIGHT: [number, number, number][] = [
    [96, 108, 140],
    [74, 84, 112],
    [52, 60, 84],
  ];
  return {
    body: paint((m, lit) => [...DAY[step(lit)], m < 0.12 ? 210 : 235]),
    night: paint((m, lit) => [...NIGHT[step(lit)], m < 0.12 ? 150 : 190]),
    shadow: paint(() => [12, 18, 34, 58]),
  };
}

/**
 * Cloud sizes, largest first: each size is drawn while it is 70 – 1400 px across, so there are
 * weather systems over the continent and single clouds over a town. Sizes in Mercator units
 * (0.016 ≈ 400 km at 50°N).
 */
const OCTAVES = [0.016, 0.0055, 0.0019, 0.00065, 0.00022, 0.000075];

// ---------------------------------------------------------------------------------------------
// Particles: glints, smoke, birds, gulls
// ---------------------------------------------------------------------------------------------

interface Glint {
  x: number;
  y: number;
  born: number;
  life: number;
  size: number;
}

interface Puff {
  x: number;
  y: number;
  born: number;
  life: number;
  r: number;
  /** From a volcano or a power station: ash or smoke (2), or steam (1). */
  plume?: number;
  /** The zoom a plume's puff shows at its natural size (they shrink less than the map further out). */
  grow?: number;
}

interface Flock {
  x: number;
  y: number;
  hx: number;
  hy: number;
  /** Screen pixels a second, and the number of birds. */
  speed: number;
  n: number;
  phase: number;
}

interface Gull {
  cx: number;
  cy: number;
  r: number;
  w: number;
  phase: number;
}

export class Atmosphere {
  clouds = true;
  private sprites: CloudSprite[] = [];
  private glints: Glint[] = [];
  private puffs: Puff[] = [];
  private flocks: Flock[] = [];
  private gulls: Gull[] = [];
  private emitters: { x: number; y: number; next: number; level?: number }[] = [];
  private craters: { x: number; y: number; next: number; level: number }[] = [];
  private emitKey = "";
  private plumesFrom: readonly Plume[] | null = null;
  private stacks: { x: number; y: number; kind: number; big: boolean; next: number }[] = [];
  private gullKey = "";

  constructor(private host: SkyHost) {}

  private cloudSprites() {
    if (!this.sprites.length)
      for (let k = 0; k < 12; k++) {
        const s = makeCloud(k * 977 + 13);
        if (s) this.sprites.push(s);
      }
    return this.sprites;
  }

  /** Spawn and retire particles for the frame. */
  update(f: Frame, dt: number) {
    const v = this.host.view;
    const area = (f.width * f.height) / (f.dpr * f.dpr);
    const x0 = v.cx - v.width / 2 / f.W;
    const y0 = v.cy - v.height / 2 / f.W;
    const inView = (x: number, y: number, m = 0) =>
      x > x0 - m && x < x0 + v.width / f.W + m && y > y0 - m && y < y0 + v.height / f.W + m;

    // Glints: sunlight (or moonlight) catching the waves, a few at a time all over the water
    this.glints = this.glints.filter((g) => f.t - g.born < g.life && inView(g.x, g.y));
    const wantGlints = v.zoom >= 3 ? Math.round(area / 18000) : 0;
    for (let k = 0; k < 8 && this.glints.length < wantGlints; k++) {
      const x = x0 + Math.random() * (v.width / f.W);
      const y = y0 + Math.random() * (v.height / f.W);
      if (this.host.waterAt(x, y) === true)
        this.glints.push({ x, y, born: f.t, life: 500 + Math.random() * 1100, size: Math.random() < 0.25 ? 2 : 1 });
    }

    // Smoke: from the bigger industrial sites in view, close up
    // and from the volcanoes active lately: ash from those erupting, a wisp of steam from the rest
    const volcanoes = v.zoom >= 4 ? (this.host.volcanoes?.() ?? null) : null;
    const key = `${Math.round(v.zoom)}/${Math.round(v.cx * 2 ** v.zoom)}/${Math.round(v.cy * 2 ** v.zoom)}/${!!volcanoes}`;
    if (key !== this.emitKey) {
      this.emitKey = key;
      this.emitters =
        v.zoom >= 11 && v.zoom < 19 ? this.findIndustry(x0, y0, x0 + v.width / f.W, y0 + v.height / f.W) : [];
      this.craters = [];
      // Kept next to the view (not wrapped back into [0, 1)), so the plumes show across 180°
      for (const c of volcanoes ?? []) {
        const x = v.cx + wrapDx(c.x - v.cx);
        if (inView(x, c.y, 40 / f.W)) this.craters.push({ x, y: c.y, next: 0, level: c.level });
      }
      this.craters.sort((a, b) => b.level - a.level).splice(12);
    }
    for (const e of this.emitters)
      if (f.t >= e.next) {
        e.next = f.t + 260 + Math.random() * 380;
        this.puffs.push({ x: e.x, y: e.y, born: f.t, life: 5000 + Math.random() * 3000, r: 0.6 + Math.random() * 0.6 });
      }
    for (const c of this.craters)
      if (f.t >= c.next) {
        const ash = c.level === 2;
        c.next = f.t + (ash ? 280 + Math.random() * 300 : 900 + Math.random() * 900);
        this.puffs.push({
          x: c.x,
          y: c.y,
          born: f.t,
          life: ash ? 8000 + Math.random() * 4000 : 4000 + Math.random() * 2000,
          r: ash ? 0.8 + Math.random() * 0.7 : 0.5 + Math.random() * 0.4,
          plume: c.level,
          grow: 8,
        });
      }
    // Power stations: coal and oil smoke, steam from the cooling towers and the gas turbines
    const plumes = v.zoom >= 5 ? (this.host.plumes?.() ?? null) : null;
    if (plumes !== this.plumesFrom) {
      this.plumesFrom = plumes;
      this.stacks = (plumes ?? []).map((p) => ({ ...p, next: 0 }));
    }
    for (const s of this.stacks)
      if (f.t >= s.next) {
        s.next = f.t + (s.big ? 220 : 420) + Math.random() * 400;
        this.puffs.push({
          x: s.x,
          y: s.y,
          born: f.t,
          life: 5000 + Math.random() * 3000,
          r: (s.big ? 0.7 : 0.45) + Math.random() * 0.4,
          plume: s.kind,
          grow: 11,
        });
      }
    this.puffs = this.puffs.filter((p) => f.t - p.born < p.life);
    if (this.puffs.length > 600) this.puffs.splice(0, this.puffs.length - 600);

    // Flocks of birds cross the view now and then, in V formation
    this.flocks = this.flocks.filter((b) => inView(b.x, b.y, 200 / f.W));
    if (v.zoom >= 6 && v.zoom < 17 && this.flocks.length < 2 && Math.random() < dt / 9000) {
      const a = Math.random() * Math.PI * 2;
      const hx = Math.cos(a);
      const hy = Math.sin(a);
      // Enter from the side they fly away from
      const cx = v.cx - (hx * (v.width / 2 + 80)) / f.W;
      const cy = v.cy - (hy * (v.height / 2 + 80)) / f.W + (Math.random() - 0.5) * (v.height / f.W) * 0.6;
      this.flocks.push({
        x: cx,
        y: cy,
        hx,
        hy,
        speed: 22 + Math.random() * 14,
        n: 5 + Math.floor(Math.random() * 9),
        phase: Math.random() * 6,
      });
    }
    for (const b of this.flocks) {
      b.x += (b.hx * b.speed * dt) / 1000 / f.W;
      b.y += (b.hy * b.speed * dt) / 1000 / f.W;
    }

    // Gulls wheel over the shore in harbours and along beaches, close up
    const gkey = `${Math.round(v.zoom * 2)}/${Math.round((v.cx * 2 ** v.zoom) / 3)}/${Math.round((v.cy * 2 ** v.zoom) / 3)}`;
    if (gkey !== this.gullKey) {
      this.gullKey = gkey;
      this.gulls = [];
      if (v.zoom >= 13)
        for (let k = 0; k < 40 && this.gulls.length < 10; k++) {
          const x = x0 + Math.random() * (v.width / f.W);
          const y = y0 + Math.random() * (v.height / f.W);
          // Over water, with land within reach
          if (this.host.waterAt(x, y) !== true) continue;
          const reach = 60 / f.W;
          const near = [
            [reach, 0],
            [-reach, 0],
            [0, reach],
            [0, -reach],
          ].some(([dx, dy]) => this.host.waterAt(x + dx, y + dy) === false);
          if (near)
            this.gulls.push({
              cx: x,
              cy: y,
              r: (18 + Math.random() * 40) / f.W,
              w: 0.4 + Math.random() * 0.5,
              phase: Math.random() * 6.3,
            });
        }
    }
  }

  /** Centres of the larger industrial areas in view (chimneys stand somewhere in them). */
  private findIndustry(x0: number, y0: number, x1: number, y1: number) {
    const out: { x: number; y: number; next: number; a: number }[] = [];
    const visit = (l: Layer) => {
      for (let f = 0; f < l.attrs.length; f++) {
        if ((l.attrs[f] & 255) !== LAND.Industrial || l.attrs[f] >> 8) continue;
        const b = l.featBox;
        const cx = (b[f * 4] + b[f * 4 + 2]) / 2;
        const cy = (b[f * 4 + 1] + b[f * 4 + 3]) / 2;
        if (cx < x0 || cx > x1 || cy < y0 || cy > y1) continue;
        out.push({ x: cx, y: cy, next: 0, a: (b[f * 4 + 2] - b[f * 4]) * (b[f * 4 + 3] - b[f * 4 + 1]) });
      }
    };
    for (const t of this.host.osmTiles()) visit(t.land);
    out.sort((a, b) => b.a - a.a);
    return out.slice(0, 8);
  }

  /** Below the traffic: glints on the water. */
  drawWater(ctx: CanvasRenderingContext2D, f: Frame) {
    const u = Math.max(1, Math.round(3 * f.dpr));
    for (const g of this.glints) {
      const k = (f.t - g.born) / g.life;
      const a = Math.sin(k * Math.PI);
      const dark = this.host.darkAt(g.x, g.y) > 0.5;
      ctx.fillStyle = dark ? `rgba(150,180,255,${(a * 0.5).toFixed(2)})` : `rgba(255,255,250,${(a * 0.85).toFixed(2)})`;
      const X = Math.round(((g.x * f.W + f.ox) * f.dpr) / u) * u;
      const Y = Math.round(((g.y * f.W + f.oy) * f.dpr) / u) * u;
      ctx.fillRect(X, Y, u * g.size, u);
      // A star at its brightest
      if (a > 0.8 && g.size === 2) {
        ctx.fillRect(X + u * 0.5, Y - u, u, u * 3);
      }
    }
  }

  /** Over the traffic, under the clouds: smoke, cloud shadows, birds and gulls. */
  drawLow(ctx: CanvasRenderingContext2D, f: Frame) {
    const v = this.host.view;
    const u = Math.max(1, Math.round(3 * f.dpr));
    const wind = 9; // px a second, drifting east-north-east
    for (const p of this.puffs) {
      const age = (f.t - p.born) / 1000;
      const k = age / (p.life / 1000);
      const X = (p.x * f.W + f.ox) * f.dpr + age * wind * f.dpr;
      const Y = (p.y * f.W + f.oy) * f.dpr - age * wind * 0.35 * f.dpr;
      const r =
        (2 + age * 2.4) *
        p.r *
        f.dpr *
        (p.plume ? Math.min(3, Math.max(0.5, 2 ** ((v.zoom - (p.grow ?? 8)) / 2))) : Math.min(2.5, 2 ** (v.zoom - 13)));
      const dark = this.host.darkAt(p.x, p.y) > 0.5;
      // A power station's puffs thicken just above the stack, so the chimney or tower shows
      const fade = (1 - k) * (p.grow === 11 ? Math.min(1, k / 0.1) * 0.7 : 1);
      ctx.fillStyle =
        p.plume === 2
          ? dark
            ? `rgba(60,52,52,${(0.5 * fade).toFixed(3)})`
            : `rgba(120,116,112,${(0.6 * fade).toFixed(3)})`
          : dark
            ? `rgba(70,74,90,${(0.35 * fade).toFixed(3)})`
            : `rgba(236,236,232,${(0.55 * fade).toFixed(3)})`;
      // A chunky pixel puff
      const n = Math.max(1, Math.round(r / u));
      for (let j = -n; j <= n; j++) {
        const w = Math.round(Math.sqrt(Math.max(0, n * n - j * j)));
        ctx.fillRect(Math.round(X / u - w) * u, Math.round(Y / u + j) * u, (w * 2 + 1) * u, u);
      }
    }
    // An erupting volcano's crater glows by night, flickering, lighting its plume from below
    for (const c of this.craters) {
      if (c.level !== 2 || this.host.darkAt(c.x, c.y) < 0.5) continue;
      const X = Math.round(((c.x * f.W + f.ox) * f.dpr) / u) * u;
      const Y = Math.round(((c.y * f.W + f.oy) * f.dpr) / u) * u;
      const flicker = 0.75 + 0.25 * Math.sin(f.t / 230 + c.x * 1e4);
      const n = Math.max(3, Math.min(10, Math.round(1.5 * 2 ** (v.zoom - 7))));
      for (let j = -n; j <= n; j++)
        for (let i = -n; i <= n; i++) {
          const d = Math.hypot(i, j) / n;
          if (d > 1) continue;
          ctx.fillStyle =
            d < 0.35
              ? "rgb(255,224,140)"
              : `rgba(255,${Math.round(130 - d * 70)},30,${((1 - d * 0.6) * flicker).toFixed(2)})`;
          ctx.fillRect(X + i * u, Y + j * u, u, u);
        }
    }
    if (this.clouds) this.drawClouds(ctx, f, true);

    // Birds: a V of little flapping wings, their shadows on the ground beneath
    for (const b of this.flocks) {
      const X = (b.x * f.W + f.ox) * f.dpr;
      const Y = (b.y * f.W + f.oy) * f.dpr;
      const dark = this.host.darkAt(b.x, b.y) > 0.5;
      for (let i = 0; i < b.n; i++) {
        const row = Math.ceil(i / 2);
        const side = i % 2 ? 1 : -1;
        const back = row * 9 * f.dpr;
        const across = row * 7 * f.dpr * side;
        const px = X - b.hx * back - b.hy * across;
        const py = Y - b.hy * back + b.hx * across;
        const up = Math.sin(f.t / 120 + b.phase + i * 0.7) > 0;
        this.bird(ctx, px + 14 * f.dpr, py + 18 * f.dpr, u, up, "rgba(10,14,24,0.18)");
        this.bird(ctx, px, py, u, up, dark ? "#c9d0e4" : "#2b2f3a");
      }
    }
    for (const g of this.gulls) {
      const a = (f.t / 1000) * g.w + g.phase;
      const x = g.cx + Math.cos(a) * g.r;
      const y = g.cy + Math.sin(a) * g.r * 0.6;
      const up = Math.sin(f.t / 90 + g.phase * 3) > 0.2;
      this.bird(ctx, (x * f.W + f.ox) * f.dpr, (y * f.W + f.oy) * f.dpr, u, up, "#f4f6f8");
    }
  }

  /** A bird from above: wings up (a "v") or level (a dash). */
  private bird(ctx: CanvasRenderingContext2D, X: number, Y: number, u: number, up: boolean, c: string) {
    const x = Math.round(X / u) * u;
    const y = Math.round(Y / u) * u;
    ctx.fillStyle = c;
    if (up) {
      ctx.fillRect(x - u, y - u, u, u);
      ctx.fillRect(x, y, u, u);
      ctx.fillRect(x + u, y - u, u, u);
    } else ctx.fillRect(x - u, y, u * 3, u);
  }

  /** Over everything but the planes: the clouds themselves. */
  drawHigh(ctx: CanvasRenderingContext2D, f: Frame) {
    if (this.clouds) this.drawClouds(ctx, f, false);
  }

  /**
   * Clouds at every size that suits the zoom. Each lives in a grid cell of its size, drifting with
   * a wind proportional to its size (so it moves at about the same speed on screen whatever the
   * zoom); clear and cloudy regions come from coarse noise. Close up only their shadows pass over.
   */
  private drawClouds(ctx: CanvasRenderingContext2D, f: Frame, shadows: boolean) {
    const sprites = this.cloudSprites();
    if (!sprites.length) return;
    const v = this.host.view;
    // Cloud bodies only while the whole region shows (they would hide the towns' names closer in)
    if (!shadows && v.zoom >= 9) return;
    ctx.imageSmoothingEnabled = false;
    const sec = f.t / 1000;
    const x0 = v.cx - v.width / 2 / f.W;
    const y0 = v.cy - v.height / 2 / f.W;
    const x1 = v.cx + v.width / 2 / f.W;
    const y1 = v.cy + v.height / 2 / f.W;
    OCTAVES.forEach((size, oct) => {
      const px = size * f.W;
      if (px < 50 || px > 1800) return;
      // Fade in and out at either end of the octave's range
      const fade = Math.min(1, (px - 50) / 60, (1800 - px) / 500);
      const cell = size * 1.5;
      const drift = sec * size * 0.0035;
      const ax0 = Math.floor((x0 - drift - size) / cell);
      const ax1 = Math.floor((x1 - drift + size) / cell);
      const ay0 = Math.floor((y0 - drift * 0.3 - size) / cell);
      const ay1 = Math.floor((y1 - drift * 0.3 + size) / cell);
      if ((ax1 - ax0) * (ay1 - ay0) > 400) return;
      for (let cy = ay0; cy <= ay1; cy++)
        for (let cx = ax0; cx <= ax1; cx++) {
          // Weather: cloudy and clear regions on a scale of hundreds of kilometres
          const wx = cx * cell;
          const wy = cy * cell;
          // Sparse: well under a fifth of the sky, so they read as weather, not clutter
          const cover = 0.08 + 0.42 * noise(wx / 0.02, wy / 0.02, 7) ** 1.6;
          if (hash(cx, cy, oct + 11) > cover) continue;
          const sp = sprites[Math.floor(hash(cx, cy, oct + 31) * sprites.length)];
          const scale = 0.7 + 0.6 * hash(cx, cy, oct + 51);
          const mx = wx + cell * hash(cx, cy, oct + 71) + drift;
          const my = wy + cell * hash(cx, cy, oct + 91) + drift * 0.3;
          const w = px * scale * f.dpr;
          const h = (w * SPRITE_H) / SPRITE_W;
          const X = (mx * f.W + f.ox) * f.dpr - w / 2;
          const Y = (my * f.W + f.oy) * f.dpr - h / 2;
          if (X > f.width + w || Y > f.height + h || X < -w * 1.5 || Y < -h * 1.5) continue;
          const dark = this.host.darkAt(mx, my) > 0.5;
          if (shadows) {
            if (dark) continue;
            ctx.globalAlpha = fade;
            ctx.drawImage(sp.shadow, X + w * 0.32, Y + w * 0.38, w, h);
          } else {
            ctx.globalAlpha = fade * (dark ? 0.5 : 0.62);
            ctx.drawImage(dark ? sp.night : sp.body, X, Y, w, h);
          }
        }
    });
    ctx.globalAlpha = 1;
  }

  /**
   * Highest of all: the northern lights at night over the far north, and the southern lights over
   * the Southern Ocean, swaying slowly.
   */
  drawAurora(ctx: CanvasRenderingContext2D, f: Frame, latToY: (lat: number) => number) {
    if (this.host.view.zoom >= 9) return;
    this.curtains(ctx, f, latToY, 73, 64, 66);
    this.curtains(ctx, f, latToY, -60, -68, -66);
  }

  /** Curtains of light from the latitude `foot` up towards `top`, where it is dark at `ref`. */
  private curtains(
    ctx: CanvasRenderingContext2D,
    f: Frame,
    latToY: (lat: number) => number,
    top: number,
    foot: number,
    ref: number
  ) {
    const v = this.host.view;
    const yTop = ((latToY(top) * f.W + f.oy) * f.dpr) | 0;
    const yBase = ((latToY(foot) * f.W + f.oy) * f.dpr) | 0;
    if (yBase < 0 || yTop > f.height) return;
    const midX = v.cx;
    if (this.host.darkAt(midX, latToY(ref)) < 0.6) return;
    const sec = f.t / 1000;
    const u = Math.max(2, Math.round(3 * f.dpr));
    const prev = ctx.globalCompositeOperation;
    ctx.globalCompositeOperation = "lighter";
    for (let X = 0; X < f.width; X += u) {
      // Map-anchored: the curtain's shape follows longitude
      const mx = (X / f.dpr - f.ox) / f.W;
      // A few curtains across Scandinavia: slow changes along the longitude, fine rays within them
      const k = mx * 60;
      const ray = 0.65 + 0.35 * noise(k * 40, sec * 0.8, 9);
      const base =
        yBase + (yTop - yBase) * (0.35 + 0.25 * Math.sin(k * 0.9 + sec * 0.25) + 0.12 * Math.sin(k * 2.3 - sec * 0.4));
      const strength = Math.max(0, Math.sin(k * 0.6 + sec * 0.15) * 0.6 + noise(k * 0.5, sec * 0.2, 3) * 0.7 - 0.25);
      if (strength <= 0 || this.host.darkAt(mx, latToY(ref)) < 0.6) continue;
      const height = (yBase - yTop) * (0.35 + 0.45 * noise(k * 1.3, sec * 0.3, 5));
      for (let d = 0; d < height; d += u) {
        const t = d / height;
        // Green at the foot, fading to violet at the top
        const r = Math.round(40 + 120 * t);
        const g = Math.round(255 * (1 - t * 0.8));
        const b = Math.round(120 + 100 * t);
        const a = strength * ray * (1 - t) * (d < u * 2 ? 0.6 : 0.3);
        ctx.fillStyle = `rgba(${r},${g},${b},${a.toFixed(3)})`;
        ctx.fillRect(X, Math.round((base - d) / u) * u, u, u);
      }
    }
    ctx.globalCompositeOperation = prev;
  }
}
