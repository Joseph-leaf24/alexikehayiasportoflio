/**
 * The world's power stations (WRI Global Power Plant Database, packed by scripts/build-extras.mjs):
 * the biggest from far out, every one close up, each drawn by its fuel. Coal, gas and oil stations
 * with their chimneys, nuclear ones with cooling towers, dams across their reservoirs, wind farms
 * of turning turbines, fields of solar panels. Their smoke and steam rise in the sky layer
 * (atmosphere.ts); by night their windows are lit and red lights blink on chimneys and turbines.
 */
import { latToY, lonToX, wrapDx } from "./mercator";

/** Fuel codes, in the order build-extras.mjs writes them. */
export const FUEL = {
  Coal: 0,
  Gas: 1,
  Oil: 2,
  Nuclear: 3,
  Hydro: 4,
  Wind: 5,
  Solar: 6,
  Geothermal: 7,
  Biomass: 8,
  Other: 9,
} as const;

export interface Plants {
  n: number;
  /** Mercator position of each plant, biggest plant first. */
  x: Float64Array;
  y: Float64Array;
  fuel: Uint8Array;
  /** Capacity in megawatts. */
  mw: Uint16Array;
}

export function parsePlants(buf: Uint8Array): Plants {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const n = dv.getUint32(0, true);
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    x[k] = lonToX(dv.getFloat32(4 + k * 8, true));
    y[k] = latToY(Math.max(-85, Math.min(85, dv.getFloat32(8 + k * 8, true))));
  }
  const fuel = buf.slice(4 + n * 8, 4 + n * 9);
  const at = 4 + n * 9 + ((4 + n * 9) & 1);
  const mw = new Uint16Array(buf.slice(at, at + n * 2).buffer);
  return { n, x, y, fuel, mw };
}

/** The smallest plant (MW) shown at a zoom: the giants from zoom 4, every one from 10. */
export const minMw = (zoom: number) =>
  zoom < 4
    ? Infinity
    : zoom < 5
      ? 2000
      : zoom < 6
        ? 1000
        : zoom < 7
          ? 400
          : zoom < 8
            ? 150
            : zoom < 9
              ? 50
              : zoom < 10
                ? 10
                : 0;

/**
 * The plants in a view (Mercator box, round the world east and west), biggest first, at most
 * `max`: their indices, and each one's x kept next to the view's centre `cx`.
 */
export function plantsIn(
  p: Plants,
  zoom: number,
  cx: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  max = 400
) {
  const least = minMw(zoom);
  const out: { i: number; x: number }[] = [];
  // Biggest first: past the smallest shown, none of the rest qualify
  for (let i = 0; i < p.n && out.length < max && p.mw[i] >= least; i++) {
    const y = p.y[i];
    if (y < y0 || y > y1) continue;
    const x = cx + wrapDx(p.x[i] - cx);
    if (x >= x0 && x <= x1) out.push({ i, x });
  }
  return out;
}

/**
 * How far (metres) from its point a plant's drawing reaches: a wind farm's turbines stand
 * kilometres apart close up, so the farm must not be dropped while only its middle is off screen.
 */
export function plantReachM(fuel: number, mw: number, zoom: number) {
  if (fuel === FUEL.Wind && zoom >= 10) {
    const n = Math.max(1, Math.min(40, Math.round(mw / 3)));
    const cols = Math.ceil(Math.sqrt(n * 1.6));
    return (cols / 2 + 1) * 450 * 1.2 + 60;
  }
  if (fuel === FUEL.Solar) return Math.min(160 * 40, Math.sqrt(mw * 15000)) / 2 + 50;
  return 300;
}

/** The furthest any plant's drawing reaches from its point (the biggest wind farm), in metres. */
export const PLANT_REACH_M = plantReachM(FUEL.Wind, 120, 10);

/** Whether a plant sends up smoke (2), steam (1) or nothing (0) from its chimneys or towers. */
export const plumeOf = (fuel: number) =>
  fuel === FUEL.Coal || fuel === FUEL.Oil
    ? 2
    : fuel === FUEL.Nuclear || fuel === FUEL.Gas || fuel === FUEL.Geothermal || fuel === FUEL.Biomass
      ? 1
      : 0;

/**
 * Where the smoke leaves a plant's icon, in sprite pixels from its anchor (right, down): the top of
 * its chimney, or the middle of its cooling tower.
 */
export const stackOf = (fuel: number, big: boolean): [number, number] =>
  fuel === FUEL.Nuclear ? (big ? [-2, 0] : [0, 0]) : fuel === FUEL.Geothermal ? [0, -1] : [2, -4];

/** Puts one sprite pixel at sprite offset (a, b) from the plant's anchor. */
type Put = (a: number, b: number, c: string) => void;

const hash = (a: number, b: number) => {
  let h = Math.imul(a | 0, 374761393) + Math.imul(b | 0, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};

const LIT = "#ffd36a";
const WARN = "#ff3a2a";
const BLADE = "#f4f6f8";

/** A block of building, its windows lit here and there by night. */
function block(
  P: Put,
  a0: number,
  b0: number,
  a1: number,
  b1: number,
  roof: string,
  wall: string,
  dark: boolean,
  seed: number
) {
  for (let b = b0; b <= b1; b++)
    for (let a = a0; a <= a1; a++) {
      const edge = b === b1;
      P(a, b, dark && !edge && hash(a + seed, b) < 0.35 ? LIT : edge ? wall : roof);
    }
}

/** A chimney from `top` down to `foot`, red and white bands at the top, a red light by night. */
function chimney(P: Put, a: number, top: number, foot: number, dark: boolean, blink: boolean) {
  for (let b = top; b <= foot; b++) P(a, b, b === top ? "#c8281e" : b === top + 1 ? "#e6e1d6" : "#9a958c");
  if (dark && blink) P(a, top, WARN);
}

/** A cooling tower from above: a pale concrete ring round its dark, steaming mouth. */
function tower(P: Put, a: number, b: number) {
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) P(a + i, b + j, i || j ? "#d4d6d8" : "#6d7278");
  P(a, b - 2, "#c4c7ca");
  P(a, b + 2, "#b4b7ba");
  P(a - 2, b, "#c4c7ca");
  P(a + 2, b, "#b4b7ba");
}

/** One turbine from above: the white tower and hub, three blades turning. */
function turbine(P: Put, a: number, b: number, len: number, angle: number, dark: boolean, blink: boolean) {
  for (let k = 0; k < 3; k++) {
    const t = angle + (k * Math.PI * 2) / 3;
    const ca = Math.cos(t);
    const sa = Math.sin(t);
    for (let r = 1; r <= len; r++) P(a + Math.round(ca * r), b + Math.round(sa * r), BLADE);
  }
  P(a, b, dark && blink ? WARN : "#c9ccd2");
}

export interface PlantDraw {
  /** Device pixels to a sprite pixel. */
  u: number;
  /** Metres to a sprite pixel. */
  mPerSprite: number;
  zoom: number;
  t: number;
}

/** Draws one plant with its anchor at sprite-pixel origin, through `P`. */
export function drawPlant(P: Put, fuel: number, mw: number, seed: number, o: PlantDraw, dark: boolean) {
  const big = mw >= 1000;
  const blink = (o.t + seed * 997) % 1500 < 600;
  const near = o.zoom >= 15;
  switch (fuel) {
    case FUEL.Coal:
    case FUEL.Oil:
    case FUEL.Gas:
    case FUEL.Biomass: {
      // Close up the map's own buildings show the station: only its chimney stands over them
      const roof =
        fuel === FUEL.Coal ? "#6b5a4a" : fuel === FUEL.Gas ? "#c9ccd2" : fuel === FUEL.Oil ? "#8a7a66" : "#7a8a5a";
      if (!near) block(P, -2, -1, 1, 1, roof, "#4a4c52", dark, seed);
      chimney(P, 2, -4, 1, dark, blink);
      if (big) chimney(P, 3, -3, 1, dark, !blink);
      if (fuel === FUEL.Coal && !near) for (let a = -2; a <= -1; a++) P(a, 2, "#2a2c33");
      if (fuel === FUEL.Oil && !near) {
        // Tanks beside the hall
        P(-4, 0, "#e6e1d6");
        P(-4, 1, "#c9c4b8");
        P(-5, 0, "#c9c4b8");
      }
      return;
    }
    case FUEL.Nuclear:
      if (big) {
        tower(P, -2, 0);
        tower(P, 3, 0);
      } else tower(P, 0, 0);
      if (!near) {
        // The reactor's dome and its hall
        P(0, 3, "#e6e1d6");
        P(1, 3, "#e6e1d6");
        P(0, 4, "#c9c4b8");
        P(1, 4, dark ? LIT : "#c9c4b8");
      }
      return;
    case FUEL.Hydro: {
      if (near) return;
      // The dam's curve across the valley, the reservoir behind it, the river let out below
      const w = big ? 4 : 2;
      for (let a = -w; a <= w; a++) {
        P(a, 0, "#b8b4aa");
        P(a, -1, "#3f6f9a");
        if (Math.abs(a) < w) P(a, -2, "#3f6f9a");
      }
      P(0, 1, "#9fc4e0");
      P(0, 2, "#9fc4e0");
      if (dark) P(w, 0, LIT);
      return;
    }
    case FUEL.Wind: {
      // A farm of turbines: far out a few, close up as many as the farm has (about 3 MW each), at
      // their real spacing and size
      const real = o.zoom >= 10;
      const n = real ? Math.max(1, Math.min(40, Math.round(mw / 3))) : Math.min(3, 1 + Math.floor(mw / 100));
      const len = real ? Math.max(2, Math.round(60 / o.mPerSprite)) : 2;
      const gap = real ? Math.max(len * 2 + 2, Math.round(450 / o.mPerSprite)) : 5;
      const cols = Math.ceil(Math.sqrt(n * 1.6));
      const angle = o.t / 700 + seed;
      for (let k = 0; k < n; k++) {
        const c = k % cols;
        const r = Math.floor(k / cols);
        // Rows a little staggered and uneven, as farms follow the land
        const a = Math.round((c - (cols - 1) / 2) * gap + (r & 1) * gap * 0.5 + (hash(seed, k) - 0.5) * gap * 0.3);
        const b = Math.round((r - (Math.ceil(n / cols) - 1) / 2) * gap * 0.8 + (hash(k, seed) - 0.5) * gap * 0.3);
        turbine(P, a, b, len, angle + k * 0.9, dark, blink);
      }
      return;
    }
    case FUEL.Solar: {
      // Rows of panels: an icon far out, the field at its real size close up (about 1.5 ha a MW)
      const side = Math.max(3, Math.min(160, Math.round(Math.sqrt(mw * 15000) / o.mPerSprite)));
      const w = Math.max(4, side);
      const h = Math.max(3, Math.round(side * 0.7));
      // The pattern keeps to the plant's point, so the phases of one park (often listed on the
      // same spot) merge into one field
      for (let b = -(h >> 1); b < h - (h >> 1); b++) {
        if (h > 6 && ((b % 3) + 3) % 3 === 2) continue;
        for (let a = -(w >> 1); a < w - (w >> 1); a++) P(a, b, ((a + b) & 3) === 0 ? "#5a7bb0" : "#2b3f66");
      }
      return;
    }
    case FUEL.Geothermal:
      if (!near) {
        block(P, -1, 0, 1, 1, "#c9ccd2", "#4a4c52", dark, seed);
        // Pipes running off to the wells
        for (let a = 2; a <= 5; a++) P(a, 1, "#b0a48a");
        for (let a = -5; a <= -2; a++) P(a, 0, "#b0a48a");
      }
      return;
    default:
      if (!near) block(P, 0, 0, 1, 1, "#8a8f96", "#5a5e66", dark, seed);
  }
}
