/**
 * Landmarks on the backdrop skylines: what people built in each land and what the war left there, wind turbines and
 * silos in farm country, derricks in the desert, watchtowers and crashed planes in the jungle, cranes and chimneys in
 * the works, radar domes at the bases, burnt-out tanks and ruins all over. Each sits on the skyline where it's level
 * enough, a shade darker than the ground under it, so the backdrop's rim light (`backdropDetail`) catches it too.
 */
import type { Backdrop } from "../level/themes";

type Ctx = CanvasRenderingContext2D;

type Mark =
  | "turbine"
  | "pylon"
  | "tower"
  | "silo"
  | "derrick"
  | "mast"
  | "crane"
  | "chimney"
  | "radar"
  | "wreck"
  | "ruin"
  | "watch"
  | "tail"
  | "windmill";

/** What stands on the mid and near skylines, by backdrop. */
const MARKS: Partial<Record<Backdrop, readonly Mark[]>> = {
  savanna: ["watch", "wreck", "mast", "tower"],
  farmland: ["turbine", "silo", "windmill", "pylon", "tower"],
  autumn: ["windmill", "pylon", "ruin", "silo"],
  tundra: ["radar", "mast", "pylon", "wreck"],
  snow: ["radar", "mast", "pylon", "watch"],
  sakura: ["pylon", "ruin", "turbine"],
  desert: ["derrick", "mast", "wreck", "ruin"],
  canyon: ["derrick", "wreck", "mast", "pylon"],
  badlands: ["derrick", "pylon", "wreck"],
  jungle: ["watch", "tail", "mast"],
  deepjungle: ["watch", "tail"],
  temple: ["ruin", "watch"],
  monsoon: ["watch", "pylon", "tail"],
  swamp: ["watch", "tail", "wreck"],
  mangrove: ["watch", "tail"],
  archipelago: ["mast", "watch", "radar"],
  fort: ["radar", "mast", "watch", "wreck"],
  silo: ["radar", "silo", "mast", "pylon"],
  airbase: ["radar", "mast", "tower", "wreck"],
  factory: ["crane", "chimney", "pylon", "tower"],
  city: ["crane", "mast", "tower"],
  megacity: ["crane", "mast"],
};

/** The skyline of a layer: the first solid row in each column (h where there's none). */
function skyline(img: Uint8ClampedArray | undefined, w: number, h: number): Int16Array {
  const out = new Int16Array(w).fill(h);
  if (!img) return out;
  for (let x = 0; x < w; x++)
    for (let y = 0; y < h; y++)
      if (img[(y * w + x) * 4 + 3] > 140) {
        out[x] = y;
        break;
      }
  return out;
}

/** A plain pixel line. */
function line(c: Ctx, x0: number, y0: number, x1: number, y1: number): void {
  const n = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0), 1);
  for (let k = 0; k <= n; k++)
    c.fillRect(Math.round(x0 + ((x1 - x0) * k) / n), Math.round(y0 + ((y1 - y0) * k) / n), 1, 1);
}

/** Paint one landmark standing at (x, y), scaled by s, in the fill style already set. */
function mark(c: Ctx, what: Mark, x: number, y: number, s: number, r: () => number): void {
  const S = (v: number) => Math.max(1, Math.round(v * s));
  const f = (a: number, b: number, w: number, h: number) => c.fillRect(Math.round(a), Math.round(b), S(w), S(h));
  /** A little pitched roof w px wide with its eaves at y. */
  const roof = (cx: number, top: number, w: number) => {
    for (let k = 0; k < S(3); k++) c.fillRect(cx - (w >> 1) + k, top - k, w - 2 * k, 1);
  };
  switch (what) {
    case "turbine": {
      const h = S(26 + r() * 8);
      for (let k = 0; k < h; k++) c.fillRect(x, y - k, k < h / 3 ? 2 : 1, 1);
      f(x - 1, y - h - 1, 4, 2);
      const a0 = r() * Math.PI * 2;
      for (let b = 0; b < 3; b++) {
        const a = a0 + (b * Math.PI * 2) / 3;
        line(c, x + 1, y - h, x + 1 + Math.cos(a) * S(11), y - h + Math.sin(a) * S(11));
      }
      break;
    }
    case "windmill": {
      const h = S(14);
      for (let k = 0; k < h; k++) c.fillRect(x - Math.round((h - k) / 4), y - k, Math.round((h - k) / 2) + 2, 1);
      f(x - 1, y - h - 2, 4, 3);
      const a0 = r() * Math.PI;
      for (let b = 0; b < 4; b++) {
        const a = a0 + (b * Math.PI) / 2;
        line(c, x + 1, y - h - 1, x + 1 + Math.cos(a) * S(9), y - h - 1 + Math.sin(a) * S(9));
      }
      break;
    }
    case "pylon": {
      const h = S(22);
      line(c, x - S(4), y, x, y - h);
      line(c, x + S(4), y, x, y - h);
      for (let k = S(4); k < h; k += S(5)) line(c, x - S(4) * (1 - k / h), y - k, x + S(4) * (1 - k / h), y - k + S(3));
      f(x - 6 * s, y - h + S(3), 13, 1);
      f(x - 4 * s, y - h + S(7), 9, 1);
      break;
    }
    case "tower": {
      // A water tower on splayed legs
      const h = S(14);
      for (const dx of [-4, 4]) line(c, x + dx * s, y, x + dx * s * 0.6, y - h);
      line(c, x - 4 * s, y, x + 3 * s, y - h * 0.6);
      line(c, x + 4 * s, y, x - 3 * s, y - h * 0.6);
      f(x - 5 * s, y - h - S(7), 11, 7);
      roof(x, y - h - S(7) - 1, S(11));
      break;
    }
    case "silo": {
      const n = 1 + Math.floor(r() * 2);
      for (let k = 0; k <= n; k++) {
        const sx = x + k * S(8);
        const h = S(18 + r() * 8);
        f(sx - 3 * s, y - h, 7, h / s);
        roof(sx, y - h - 1, S(7));
      }
      break;
    }
    case "derrick": {
      const h = S(22);
      line(c, x - S(5), y, x, y - h);
      line(c, x + S(5), y, x, y - h);
      for (let k = S(5); k < h; k += S(5)) f(x - S(5) * (1 - k / h), y - k, 10 * (1 - k / h) + 1, 1);
      // A pumpjack beside it
      const px = x + S(12);
      f(px - 1, y - S(6), 2, 6);
      line(c, px - S(7), y - S(8), px + S(5), y - S(5));
      f(px + 4 * s, y - S(7), 2, 4);
      f(px - 8 * s, y - S(9), 3, 3);
      break;
    }
    case "mast": {
      const h = S(34 + r() * 10);
      f(x, y - h, 1, h / s);
      for (let k = S(6); k < h; k += S(8)) f(x - 2 * s, y - h + k, 5, 1);
      line(c, x, y - h + S(4), x - S(10), y);
      line(c, x, y - h + S(4), x + S(10), y);
      const fill = c.fillStyle;
      c.fillStyle = "#ff4a3a";
      c.fillRect(x, y - h - 1, 1, 1);
      c.fillStyle = fill;
      break;
    }
    case "crane": {
      const h = S(30 + r() * 10);
      f(x - 1, y - h, 3, h / s);
      const jib = S(28);
      f(x - S(9), y - h - 1, (jib + S(9)) / s, 2);
      f(x - S(9), y - h + 1, 4, 3);
      line(c, x, y - h - S(5), x + jib, y - h);
      line(c, x, y - h - S(5), x - S(9), y - h);
      const hook = x + Math.round(jib * (0.4 + r() * 0.5));
      f(hook, y - h + 1, 1, 10 + r() * 8);
      break;
    }
    case "chimney": {
      for (let k = 0; k < 2; k++) {
        const cx = x + k * S(9);
        const h = S(30 + r() * 14);
        for (let d = 0; d < h; d++) {
          const w = Math.round(S(6) * (1 - (d / h) * 0.4));
          c.fillRect(cx - (w >> 1), y - d, w + 1, 1);
        }
        f(cx - 3 * s, y - h, 7, 2);
      }
      break;
    }
    case "radar": {
      f(x - 5 * s, y - S(6), 11, 6);
      const R = S(8);
      for (let d = -R; d <= 0; d++) {
        const w = Math.round(Math.sqrt(R * R - d * d));
        c.fillRect(x - w, y - S(6) + d, w * 2 + 1, 1);
      }
      f(x + 7 * s, y - S(16), 1, 10);
      break;
    }
    case "wreck": {
      // A burnt-out tank, its gun drooping
      for (let k = 0; k < S(5); k++) c.fillRect(x - S(9) + k, y - k, S(18) - k, 1);
      f(x - 4 * s, y - S(8), 8, 3);
      line(c, x + S(4), y - S(7), x + S(14), y - S(4));
      break;
    }
    case "ruin": {
      // A broken wall, its windows blown through
      const w = S(16 + r() * 10);
      const ph = r() * 6;
      for (let k = 0; k < w; k++) {
        const h = S(6) + Math.round(Math.abs(Math.sin(k * 0.45 + ph)) * S(10) * (1 - Math.abs(k / w - 0.4)));
        if (k % S(6) === S(3) && h > S(9)) c.fillRect(x + k, y - h, 1, h - S(7));
        else c.fillRect(x + k, y - h, 1, h);
      }
      break;
    }
    case "watch": {
      const h = S(14);
      line(c, x - S(4), y, x - S(2), y - h);
      line(c, x + S(4), y, x + S(2), y - h);
      line(c, x - S(4), y, x + S(2), y - h / 2);
      f(x - 5 * s, y - h - S(5), 11, 5);
      roof(x, y - h - S(5), S(13));
      break;
    }
    case "tail": {
      // A crashed plane: its fuselage in the ground, the tail fin up
      for (let k = 0; k < S(16); k++) c.fillRect(x + k, y - Math.round(k * 0.35), 1, S(3));
      f(x + 13 * s, y - S(13), 3, 8);
      f(x + 10 * s, y - S(7), 8, 2);
      break;
    }
  }
}

/** Landmarks along a layer's skyline: picked by the land, set where there's ground, toned to it. */
export function landmarks(kind: Backdrop, c: Ctx, w: number, h: number, s: number, r: () => number): void {
  const marks = MARKS[kind];
  if (!marks) return;
  const img = c.getImageData?.(0, 0, w, h)?.data;
  if (!img) return;
  const top = skyline(img, w, h);
  const count = Math.round((w / 110) * (s > 1 ? 0.8 : 1));
  for (let k = 0; k < count; k++) {
    const x = Math.round(((k + 0.25 + r() * 0.5) / count) * w);
    if (x < 12 || x > w - 30) continue;
    // On the lowest point under its foot, so it never floats
    let y = 0;
    for (let d = -3; d <= 3; d++) y = Math.max(y, top[x + d]);
    if (y >= h - 6 || y < 30 * s) continue;
    const o = (Math.min(h - 1, y + 2) * w + x) * 4;
    const d = (v: number) => Math.round(v * 0.72);
    c.fillStyle = `rgb(${d(img[o])},${d(img[o + 1])},${d(img[o + 2])})`;
    mark(c, marks[Math.floor(r() * marks.length)], x, y + 1, s, r);
  }
}
