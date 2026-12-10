/**
 * Art for the sky itself: the sun (white, or a swollen red one low at dusk), a soft glow drawn round it and the
 * moon, the moon in eight phases plus the dark disc that crosses the sun in an eclipse, a mist band that rises off
 * the foot of each backdrop layer, aurora curtains in three frames, a meteor's streak, a far rocket, and the three
 * kinds of cloud besides the middle sky's: small flat ones far off, thin cirrus streaks high up, and tall cumulus.
 */
import type { Content } from "../game/content";
import { rng } from "../level/rng";
import { CLOUD_FAR, CLOUD_TOWER, makeCanvas, makeCloud } from "./sprites";

type Ctx = CanvasRenderingContext2D;

/** Moon phases painted, new to full and back; pose `MOON_DARK` is the eclipse's disc. */
export const MOON_PHASES = 8;
export const MOON_DARK = MOON_PHASES;
export const AURORA_FRAMES = 3;
/** The aurora strip's size; it tiles across the sky. */
export const AURORA_W = 512;
export const AURORA_H = 84;

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
const dither = (x: number, y: number) => (BAYER[(y & 3) * 4 + (x & 3)] + 0.5) / 16;

function px(c: Ctx, x: number, y: number, color: string): void {
  c.fillStyle = color;
  c.fillRect(x, y, 1, 1);
}

/** A disc of radius `r` centred on the canvas, coloured by `paint(dx, dy, d)` (null leaves the pixel clear). */
function discOf(c: Ctx, size: number, r: number, paint: (dx: number, dy: number, d: number) => string | null): void {
  const m = (size - 1) / 2;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const dx = x - m,
        dy = y - m;
      const d = Math.hypot(dx, dy) / r;
      if (d > 1) continue;
      const col = paint(dx, dy, d);
      if (col) px(c, x, y, col);
    }
}

function paintSun(red: boolean): HTMLCanvasElement {
  const size = red ? 23 : 15;
  const r = size / 2;
  const [cv, c] = makeCanvas(size, size);
  discOf(c, size, r, (_dx, dy, d) => {
    if (red) {
      // A swollen dusk sun, banded by the haze it sinks through
      const band = (Math.floor(dy + r) % 5 === 3 && dy > 0) || (Math.floor(dy + r) % 4 === 1 && dy > 4);
      if (band) return null;
      return d > 0.86 ? "#ff7a3a" : dy < -3 ? "#ffd27a" : "#ffa452";
    }
    return d > 0.85 ? "#ffe9a0" : d > 0.6 ? "#fff6d0" : "#ffffff";
  });
  return cv;
}

/** A round glow, white, fading out in stepped rings (tinted per use, drawn additive). */
function paintHalo(): HTMLCanvasElement {
  const size = 96;
  const [cv, c] = makeCanvas(size, size);
  const img = c.createImageData(size, size);
  const m = (size - 1) / 2;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const d = Math.hypot(x - m, y - m) / m;
      if (d >= 1) continue;
      const a = (1 - d) ** 2.2;
      // Stepped rings, with the step between two rings dithered so it reads as pixel art, not a blur
      const q = a * 7;
      const step = (q - Math.floor(q) > dither(x, y) ? Math.ceil(q) : Math.floor(q)) / 7;
      const i = (y * size + x) * 4;
      img.data[i] = img.data[i + 1] = img.data[i + 2] = 255;
      img.data[i + 3] = Math.round(step * 255);
    }
  c.putImageData(img, 0, 0);
  return cv;
}

/** The moon at phase `k` of `MOON_PHASES` (0 new, half full), with a few maria; or the eclipse's dark disc. */
function paintMoon(k: number): HTMLCanvasElement {
  if (k === MOON_DARK) {
    // Just covers the white sun (15 px) but for a ring of corona
    const [big, bc] = makeCanvas(15, 15);
    discOf(bc, 15, 6.6, (_dx, _dy, d) => (d > 0.9 ? "#2a2030" : "#120c18"));
    return big;
  }
  const size = 13;
  const r = size / 2;
  const [cv, c] = makeCanvas(size, size);
  // Light falls from the right while waxing, from the left while waning; the terminator is an ellipse
  const p = k / MOON_PHASES;
  const lit = 0.5 - 0.5 * Math.cos(p * Math.PI * 2);
  const waxing = p <= 0.5;
  discOf(c, size, r, (dx, dy, d) => {
    const half = Math.sqrt(Math.max(0, 1 - (dy / r) ** 2)) * r;
    const t = half > 0 ? dx / half : 0;
    const edge = 1 - 2 * lit;
    const on = waxing ? t > edge : -t > edge;
    if (!on) return lit < 0.05 ? null : "#2c3048";
    const mare =
      (dx + 2) ** 2 + (dy + 1) ** 2 < 4 || (dx - 2) ** 2 + (dy - 2) ** 2 < 2.5 || (dx + 1) ** 2 + (dy - 3) ** 2 < 1;
    return d > 0.85 ? "#c8ccd8" : mare ? "#b8bccc" : "#eef0f6";
  });
  return cv;
}

/** A mist band, white, solid at its foot and thinning upward in steps, with a few wisps; it tiles across. */
function paintMist(): HTMLCanvasElement {
  const w = 64,
    h = 64;
  const [cv, c] = makeCanvas(w, h);
  const img = c.createImageData(w, h);
  const r = rng(77);
  const wisps = Array.from({ length: 5 }, () => ({
    y: 8 + Math.floor(r() * 40),
    x: Math.floor(r() * w),
    len: 10 + Math.floor(r() * 26),
  }));
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let a = Math.max(0, (y - 6) / (h - 6)) ** 1.7;
      for (const s of wisps) if (y === s.y && (x - s.x + w) % w < s.len) a = Math.min(1, a + 0.22);
      const q = a * 6;
      const step = (q - Math.floor(q) > dither(x, y) ? Math.ceil(q) : Math.floor(q)) / 6;
      const i = (y * w + x) * 4;
      img.data[i] = img.data[i + 1] = img.data[i + 2] = 255;
      img.data[i + 3] = Math.round(step * 255);
    }
  c.putImageData(img, 0, 0);
  return cv;
}

/** Aurora curtains: rays hanging from a wavering lower hem, green below to violet above; frame `k` shifts them. */
function paintAurora(k: number): HTMLCanvasElement {
  const w = AURORA_W,
    h = AURORA_H;
  const [cv, c] = makeCanvas(w, h);
  const img = c.createImageData(w, h);
  const ph = k * 1.9;
  const TAU = Math.PI * 2;
  for (let x = 0; x < w; x++) {
    const u = x / w;
    // Whole periods across the strip, so its ends meet
    const hem = h - 10 - 12 * (0.5 + 0.5 * Math.sin(TAU * 2 * u + ph)) - 6 * Math.sin(TAU * 5 * u + ph * 1.7);
    const bright = Math.max(0, 0.55 + 0.45 * Math.sin(TAU * 3 * u - ph) * Math.sin(TAU * 7 * u + ph * 0.6));
    const ray = 0.6 + 0.4 * Math.sin(TAU * 41 * u + ph * 3) * Math.sin(TAU * 13 * u);
    const tall = 34 + 26 * (0.5 + 0.5 * Math.sin(TAU * 4 * u + ph * 1.3));
    for (let y = 0; y < h; y++) {
      const up = hem - y;
      if (up < -2 || up > tall) continue;
      const f = up < 0 ? 1 + up / 2 : 1 - up / tall;
      const a = f * bright * ray;
      const q = a * 5;
      const step = (q - Math.floor(q) > dither(x, y) ? Math.ceil(q) : Math.floor(q)) / 5;
      if (step <= 0) continue;
      const v = Math.min(1, up / tall);
      const i = (y * w + x) * 4;
      // Green at the hem, teal then violet higher up
      img.data[i] = Math.round(60 + 120 * v * v);
      img.data[i + 1] = Math.round(255 - 150 * v);
      img.data[i + 2] = Math.round(150 + 105 * v);
      img.data[i + 3] = Math.round(step * 255);
    }
  }
  c.putImageData(img, 0, 0);
  return cv;
}

/** A meteor: a white head and a tail fading behind it, pivoted at the head. */
function paintMeteor(): HTMLCanvasElement {
  const [cv, c] = makeCanvas(22, 3);
  for (let x = 0; x < 22; x++) {
    const a = (x / 21) ** 1.5;
    c.fillStyle = `rgba(255,${Math.round(220 + 35 * a)},${Math.round(170 + 85 * a)},${a.toFixed(2)})`;
    c.fillRect(x, 1, 1, 1);
    if (x > 16) {
      c.fillRect(x, 0, 1, 1);
      c.fillRect(x, 2, 1, 1);
    }
  }
  return cv;
}

/** A far rocket climbing: a white stack with a dark band and fins, pivoted at its nozzle. */
function paintRocket(): HTMLCanvasElement {
  const [cv, c] = makeCanvas(5, 13);
  c.fillStyle = "#e8ecf2";
  c.fillRect(1, 2, 3, 9);
  c.fillRect(2, 0, 1, 2);
  c.fillStyle = "#3a4250";
  c.fillRect(1, 5, 3, 1);
  c.fillRect(0, 9, 1, 3);
  c.fillRect(4, 9, 1, 3);
  c.fillStyle = "#b8c0cc";
  c.fillRect(3, 2, 1, 9);
  return cv;
}

/** A light shaft: a soft wedge, narrow at its top and widening down, fading toward its foot and its edges. */
export const SHAFT_W = 28;
export const SHAFT_H = 240;
function paintShaft(): HTMLCanvasElement {
  const [cv, c] = makeCanvas(SHAFT_W, SHAFT_H);
  const img = c.createImageData(SHAFT_W, SHAFT_H);
  const m = (SHAFT_W - 1) / 2;
  for (let y = 0; y < SHAFT_H; y++) {
    const v = y / SHAFT_H;
    const half = 1.5 + v * (m - 1.5);
    for (let x = 0; x < SHAFT_W; x++) {
      const e = Math.abs(x - m) / half;
      if (e >= 1) continue;
      const a = (1 - e * e) * Math.min(1, v * 8) * (1 - v) ** 1.3;
      const q = a * 5;
      const step = (q - Math.floor(q) > dither(x, y) ? Math.ceil(q) : Math.floor(q)) / 5;
      const i = (y * SHAFT_W + x) * 4;
      img.data[i] = img.data[i + 1] = img.data[i + 2] = 255;
      img.data[i + 3] = Math.round(step * 255);
    }
  }
  c.putImageData(img, 0, 0);
  return cv;
}

/** Points of light, white (tinted per use): a pixel, a small cross, a soft spark of five. */
const PIPS = [["1"], ["010", "121", "010"], ["00100", "02120", "11111", "02120", "00100"]] as const;
export const PIP_DOT = 0;
export const PIP_CROSS = 1;
export const PIP_SPARK = 2;

function paintPip(rows: readonly string[]): HTMLCanvasElement {
  const [cv, c] = makeCanvas(rows[0].length, rows.length);
  rows.forEach((row, y) =>
    [...row].forEach((ch, x) => {
      if (ch !== "0") px(c, x, y, ch === "1" ? "rgba(255,255,255,0.75)" : "#ffffff");
    })
  );
  // The single pixel is all core
  if (rows.length === 1) px(c, 0, 0, "#ffffff");
  return cv;
}

/** Cirrus: a few long, thin, broken strokes with hooked tails, high-sky white. */
function paintCirrus(seed: number): HTMLCanvasElement {
  const r = rng(seed * 53 + 9);
  const w = 70 + Math.floor(r() * 60);
  const h = 10;
  const [cv, c] = makeCanvas(w, h);
  for (let s = 0; s < 3 + Math.floor(r() * 3); s++) {
    const y0 = 2 + Math.floor(r() * (h - 4));
    const x0 = Math.floor(r() * w * 0.4);
    const len = Math.floor(w * (0.35 + r() * 0.55));
    for (let x = x0; x < Math.min(w, x0 + len); x++) {
      if (r() < 0.12) continue;
      const t = (x - x0) / len;
      const y = y0 + Math.round(Math.sin(t * Math.PI) * -1.5 + (t > 0.85 ? (t - 0.85) * 14 : 0));
      const a = 0.35 + 0.45 * Math.sin(t * Math.PI);
      c.fillStyle = `rgba(255,255,255,${a.toFixed(2)})`;
      if (y >= 0 && y < h) c.fillRect(x, y, 1, 1);
    }
  }
  return cv;
}

export function registerHeavensArt(content: Content, clouds: number): void {
  const art = content.art;
  const centred = (canvas: HTMLCanvasElement) => ({ canvas, ox: canvas.width >> 1, oy: canvas.height >> 1 });
  art.register("sky.sun", { paint: () => [centred(paintSun(false)), centred(paintSun(true))], eager: true });
  art.register("sky.halo", { paint: () => [centred(paintHalo())], eager: true });
  art.register("sky.moon", {
    paint: () => Array.from({ length: MOON_PHASES + 1 }, (_, k) => centred(paintMoon(k))),
    eager: true,
  });
  art.register("sky.mist", { paint: () => [{ canvas: paintMist(), ox: 0, oy: 64 }], eager: true });
  art.register("sky.aurora", {
    paint: () => Array.from({ length: AURORA_FRAMES }, (_, k) => ({ canvas: paintAurora(k), ox: 0, oy: AURORA_H })),
  });
  art.register("sky.meteor", { paint: () => [{ canvas: paintMeteor(), ox: 21, oy: 1 }] });
  art.register("sky.rocket", { paint: () => [{ canvas: paintRocket(), ox: 2, oy: 12 }] });
  art.register("sky.shaft", { paint: () => [{ canvas: paintShaft(), ox: SHAFT_W >> 1, oy: 0 }] });
  art.register("sky.pip", { paint: () => PIPS.map((p) => centred(paintPip(p))) });
  const n = Math.max(1, clouds);
  art.register("sky.cloud.far", {
    paint: () => Array.from({ length: n }, (_, i) => ({ canvas: makeCloud(i + 40, CLOUD_FAR), ox: 0, oy: 0 })),
    eager: true,
  });
  art.register("sky.cloud.tower", {
    paint: () =>
      Array.from({ length: Math.ceil(n / 3) }, (_, i) => ({ canvas: makeCloud(i + 80, CLOUD_TOWER), ox: 0, oy: 0 })),
    eager: true,
  });
  art.register("sky.cirrus", {
    paint: () => Array.from({ length: Math.ceil(n / 2) }, (_, i) => ({ canvas: paintCirrus(i + 1), ox: 0, oy: 0 })),
    eager: true,
  });
}
