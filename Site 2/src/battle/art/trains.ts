/**
 * Trains, all new art. On the battlefield: the Regime's armoured diesel with its roof MG, fuel tankers (black or
 * silver, a hazard diamond on the side), passenger coaches (green or red, troops at the windows), boxcars and a flak
 * car, each on its own stretch of rail, facing right, pivoted at the rail under its middle; per car two wheel frames
 * (per livery), then a charred wreck. Far off: small hazy trains for the backdrop's railway (`FAR_CARS`), and the
 * railway itself as a parallax band that tiles: a stone viaduct with arches and telegraph poles, or a steel trestle
 * with catenary masts.
 */
import type { Content } from "../game/content";
import { registerDetailedArt, registerShapeArt } from "./index";
import { disc, INK } from "./sprites";
import { barrel, char, hull } from "./vehicles";

type Ctx = CanvasRenderingContext2D;

export type CarKind = "loco" | "tanker" | "coach" | "boxcar" | "flak" | "rocket" | "mg";

/** Each car's half length, px, and how many liveries it comes in. */
export const CARS: Readonly<Record<CarKind, { half: number; liveries: number }>> = {
  loco: { half: 31, liveries: 1 },
  tanker: { half: 27, liveries: 2 },
  coach: { half: 30, liveries: 2 },
  boxcar: { half: 26, liveries: 1 },
  flak: { half: 26, liveries: 1 },
  rocket: { half: 26, liveries: 1 },
  mg: { half: 26, liveries: 1 },
};
export const TRAIN_FRAMES = 2;
export const carArt = (kind: CarKind) => `vehicle.train.${kind}`;
export const carWreck = (kind: CarKind) => CARS[kind].liveries * TRAIN_FRAMES;

const STEEL = "#3a3f4f";

function rail(c: Ctx, half: number): void {
  c.fillStyle = INK;
  c.fillRect(-half - 4, -1, half * 2 + 8, 2);
  c.fillStyle = "#8a8a92";
  c.fillRect(-half - 4, -1, half * 2 + 8, 1);
}

function wheel(c: Ctx, x: number, y: number, frame: number): void {
  c.fillStyle = INK;
  disc(c, x, y, 4);
  c.fillStyle = "#2a2a30";
  disc(c, x, y, 3);
  c.fillStyle = "#7a7a84";
  const a = (frame * Math.PI) / 4;
  c.fillRect(Math.round(x + Math.cos(a) * 2), Math.round(y + Math.sin(a) * 2), 1, 1);
  c.fillRect(Math.round(x - Math.cos(a) * 2), Math.round(y - Math.sin(a) * 2), 1, 1);
  c.fillRect(x, y, 1, 1);
}

/** A two-axle bogie centred at x. */
function bogie(c: Ctx, x: number, frame: number): void {
  c.fillStyle = INK;
  c.fillRect(x - 9, -9, 18, 3);
  c.fillStyle = "#3a3a42";
  c.fillRect(x - 8, -8, 16, 1);
  wheel(c, x - 4, -4, frame);
  wheel(c, x + 4, -4, frame);
}

function underframe(c: Ctx, half: number, frame: number): void {
  rail(c, half);
  bogie(c, -half + 12, frame);
  bogie(c, half - 12, frame);
  hull(c, -half, -11, half * 2, 3, "#26262c", "#3e3e46");
  c.fillStyle = INK;
  c.fillRect(-half - 3, -10, 3, 2);
  c.fillRect(half, -10, 3, 2);
}

function loco(c: Ctx, frame: number): void {
  underframe(c, 31, frame);
  const body = "#4e5a44",
    hi = "#6a7a5a",
    dark = "#3e4836";
  // The long hood, then the cab at the front and its nose
  hull(c, -30, -24, 44, 13, body, hi);
  hull(c, 14, -31, 15, 20, body, hi);
  hull(c, 29, -21, 3, 10, dark);
  for (let k = 0; k < 5; k++) {
    c.fillStyle = k % 2 ? INK : "#e8c830";
    c.fillRect(29, -21 + k * 2, 3, 2);
  }
  c.fillStyle = "#8fd3ff";
  c.fillRect(17, -28, 4, 4);
  c.fillRect(23, -28, 5, 4);
  c.fillStyle = "#c8302a";
  c.fillRect(-30, -15, 59, 2);
  // Grilles and the access doors along the hood
  c.fillStyle = "#2e3428";
  for (let k = -27; k < 10; k += 3) c.fillRect(k, -22, 1, 5);
  for (const dx of [-24, -10, 4]) {
    c.fillStyle = dark;
    c.fillRect(dx, -16, 6, 1);
  }
  // Roof: the exhaust stack, the horn, and the MG cupola
  hull(c, -22, -27, 4, 3, "#2a2a30");
  hull(c, 18, -33, 4, 2, "#8a8a92");
  hull(c, -6, -29, 10, 5, dark, "#5a6a4a");
  barrel(c, 3, -27, -0.12, 9, STEEL, 1);
  c.fillStyle = "#ffe27a";
  c.fillRect(31, -19, 2, 2);
}

function tanker(c: Ctx, frame: number, livery: number): void {
  underframe(c, 27, frame);
  const body = livery ? "#b8bec8" : "#2e2e36",
    hi = livery ? "#e4e8ee" : "#54545e",
    lo = livery ? "#8a909a" : "#1c1c22";
  c.fillStyle = INK;
  c.fillRect(-27, -25, 54, 15);
  c.fillStyle = body;
  c.fillRect(-26, -24, 52, 13);
  c.fillStyle = lo;
  c.fillRect(-26, -24, 2, 13);
  c.fillRect(24, -24, 2, 13);
  c.fillRect(-24, -14, 48, 2);
  c.fillStyle = hi;
  c.fillRect(-24, -22, 48, 2);
  // Round the tank's ends
  for (const [x, y] of [
    [-27, -25],
    [25, -25],
    [-27, -11],
    [25, -11],
  ])
    c.clearRect(x, y, 2, 1);
  hull(c, -3, -28, 6, 3, body, hi);
  c.fillStyle = INK;
  c.fillRect(-25, -11, 50, 1);
  for (let k = -24; k < -14; k += 2) c.fillRect(21, k, 3, 1);
  // The hazard diamond and a stencil
  for (let k = -4; k <= 4; k++) {
    const w = 4 - Math.abs(k);
    c.fillStyle = INK;
    c.fillRect(-13 - w - 1, -18 + k, 2 * w + 3, 1);
  }
  for (let k = -3; k <= 3; k++) {
    const w = 3 - Math.abs(k);
    c.fillStyle = "#ff8a2a";
    c.fillRect(-13 - w, -18 + k, 2 * w + 1, 1);
  }
  c.fillStyle = livery ? "#3a3a42" : "#e8e4dc";
  c.fillRect(2, -19, 12, 1);
  c.fillRect(2, -17, 8, 1);
}

function coach(c: Ctx, frame: number, livery: number): void {
  underframe(c, 30, frame);
  const body = livery ? "#7a2a24" : "#2f5a3a",
    hi = livery ? "#a43a30" : "#3f7a4e";
  hull(c, -30, -27, 60, 16, body, hi);
  // A rounded roof with vents
  c.fillStyle = INK;
  c.fillRect(-29, -31, 58, 4);
  c.fillStyle = "#4a4a52";
  c.fillRect(-28, -30, 56, 3);
  c.fillStyle = "#5e5e68";
  c.fillRect(-28, -30, 56, 1);
  for (const vx of [-18, 0, 18]) hull(c, vx - 2, -33, 4, 2, "#3a3a42");
  c.fillStyle = "#e8dcb8";
  c.fillRect(-30, -15, 60, 2);
  // Windows, troops at most of them; the doors at the ends
  for (let k = 0; k < 7; k++) {
    const x = -23 + k * 7;
    c.fillStyle = INK;
    c.fillRect(x - 1, -25, 7, 7);
    c.fillStyle = "#8fd3ff";
    c.fillRect(x, -24, 5, 5);
    c.fillStyle = "#c8ecff";
    c.fillRect(x, -24, 5, 1);
    if ((k * 3 + livery) % 4 !== 0) {
      c.fillStyle = "#3a3f2a";
      c.fillRect(x + 1, -22, 3, 2);
      c.fillStyle = "#c89870";
      c.fillRect(x + 1, -20, 3, 1);
    }
  }
  c.fillStyle = livery ? "#5e201c" : "#24462e";
  c.fillRect(-29, -26, 3, 13);
  c.fillRect(26, -26, 3, 13);
}

function boxcar(c: Ctx, frame: number): void {
  underframe(c, 26, frame);
  hull(c, -26, -29, 52, 18, "#7a3a2a", "#9a4a34");
  c.fillStyle = "#5e2c20";
  for (let x = -24; x < 26; x += 4) c.fillRect(x, -28, 1, 16);
  hull(c, -7, -27, 14, 15, "#6a3224", "#844030");
  c.fillStyle = INK;
  c.fillRect(-9, -28, 18, 1);
  c.fillRect(0, -26, 1, 13);
  c.fillStyle = "#e8dcb8";
  c.fillRect(-23, -25, 9, 1);
  c.fillRect(-23, -23, 6, 1);
  c.fillRect(13, -25, 9, 1);
  c.fillStyle = INK;
  c.fillRect(-24, -30, 48, 1);
}

function flakCar(c: Ctx, frame: number): void {
  underframe(c, 26, frame);
  hull(c, -26, -13, 52, 3, "#4a4a40", "#6a6a58");
  for (const x0 of [-25, 15])
    for (let r = 0; r < 2; r++)
      for (let k = 0; k < 2; k++) hull(c, x0 + k * 5 + (r & 1) * 2, -17 - r * 4, 5, 4, "#b8a26c", "#d8c890");
  hull(c, -6, -19, 12, 6, "#5a6248", "#7a8462");
  hull(c, -10, -23, 4, 5, "#6a4a2a", "#8a6a40");
  barrel(c, -1, -21, -0.95, 18, STEEL, 2);
  barrel(c, 2, -19, -0.95, 18, STEEL, 2);
  hull(c, -3, -23, 8, 6, "#5a6248", "#7a8462");
}

/** A rocket car: a flatbed with an armoured cab at the back and a launcher rack of rockets raised toward the front. */
function rocketCar(c: Ctx, frame: number): void {
  underframe(c, 26, frame);
  hull(c, -26, -13, 52, 3, "#4a4a40", "#6a6a58");
  hull(c, -26, -24, 10, 11, "#4e5a44", "#6a7a5a");
  c.fillStyle = INK;
  c.fillRect(-24, -21, 6, 1);
  // The turntable and the rack's frame
  hull(c, -12, -17, 22, 4, "#3e4836", "#5a6a4a");
  hull(c, -6, -21, 6, 4, "#3e4836");
  // Four rails of rockets, stacked, each nose painted red
  for (let k = 0; k < 4; k++) {
    barrel(c, -10 + k * 2, -20 - k * 2, -0.5, 28, "#5a6248", 2);
    const nx = -10 + k * 2 + Math.cos(-0.5) * 28,
      ny = -20 - k * 2 + Math.sin(-0.5) * 28;
    c.fillStyle = "#c8302a";
    c.fillRect(Math.round(nx) - 1, Math.round(ny), 2, 2);
  }
  c.fillStyle = "#e8c830";
  c.fillRect(-25, -15, 8, 1);
}

/** A gun wagon: an armoured casemate with firing slits, two MG turrets on its roof. */
function mgCar(c: Ctx, frame: number): void {
  underframe(c, 26, frame);
  const body = "#4e5a44",
    hi = "#6a7a5a",
    dark = "#3e4836";
  hull(c, -25, -26, 50, 15, body, hi);
  // Sloped armour at the ends, the slits along the side, a band of hazard paint
  hull(c, -27, -22, 2, 9, dark);
  hull(c, 25, -22, 2, 9, dark);
  c.fillStyle = INK;
  for (let x = -20; x < 22; x += 8) c.fillRect(x, -20, 4, 1);
  c.fillStyle = "#c8302a";
  c.fillRect(-25, -14, 50, 1);
  c.fillStyle = dark;
  for (let x = -22; x < 24; x += 6) c.fillRect(x, -25, 1, 1);
  for (const tx of [-14, 8]) {
    hull(c, tx, -31, 9, 5, dark, "#5a6a4a");
    barrel(c, tx + 8, -29, -0.1, 9, STEEL, 1);
  }
}

const PAINT: Record<CarKind, (c: Ctx, frame: number, livery: number) => void> = {
  rocket: rocketCar,
  mg: mgCar,
  loco,
  tanker,
  coach,
  boxcar,
  flak: flakCar,
};

/* ---------------------------------------------------------------- far off */

/** The far trains' cars: their art pose and length. Pose 0 is the engine. */
export const FAR_CARS = [
  { len: 30 },
  { len: 24 },
  { len: 24 },
  { len: 24 },
  { len: 26 },
  { len: 26 },
  { len: 26 },
  { len: 26 },
  { len: 22 },
  { len: 22 },
  { len: 22 },
  { len: 20 },
  { len: 24 },
  { len: 24 },
] as const;
/** Far coaches (lit windows at night). */
export const FAR_COACHES = [4, 5, 6, 7] as const;

function farWheels(c: Ctx, half: number): void {
  c.fillStyle = "#2e323a";
  c.fillRect(-half + 1, -2, half * 2 - 2, 1);
  for (const x of [-half + 3, -half + 6, half - 6, half - 3]) c.fillRect(x - 1, -2, 2, 2);
}

function farBox(c: Ctx, half: number, top: number, col: string, hi: string): void {
  c.fillStyle = "#30343c";
  c.fillRect(-half, -top - 1, half * 2, top - 1);
  c.fillStyle = col;
  c.fillRect(-half + 1, -top, half * 2 - 2, top - 3);
  c.fillStyle = hi;
  c.fillRect(-half + 1, -top, half * 2 - 2, 1);
}

function farCar(c: Ctx, pose: number): void {
  const half = FAR_CARS[pose].len >> 1;
  farWheels(c, half);
  switch (pose) {
    case 0:
      // The engine, cab at the front (right), its headlamp
      farBox(c, half, 10, "#5a6470", "#7a8692");
      c.fillStyle = "#30343c";
      c.fillRect(half - 9, -13, 8, 3);
      c.fillStyle = "#5a6470";
      c.fillRect(half - 8, -12, 6, 2);
      c.fillStyle = "#cfe6ff";
      c.fillRect(half - 6, -9, 3, 2);
      c.fillStyle = "#c8302a";
      c.fillRect(-half + 1, -5, half * 2 - 2, 1);
      c.fillStyle = "#fff4c0";
      c.fillRect(half - 1, -6, 1, 1);
      break;
    case 1:
    case 2:
    case 3: {
      // Tankers: black, silver, white
      const col = ["#2e2e36", "#aab0ba", "#d8dce2"][pose - 1];
      const hi = ["#4a4a54", "#d0d6de", "#f4f6f8"][pose - 1];
      c.fillStyle = "#30343c";
      c.fillRect(-half + 1, -9, half * 2 - 2, 7);
      c.fillStyle = col;
      c.fillRect(-half + 2, -8, half * 2 - 4, 5);
      c.fillStyle = hi;
      c.fillRect(-half + 3, -8, half * 2 - 6, 1);
      c.fillStyle = "#30343c";
      c.fillRect(-1, -10, 3, 1);
      c.fillStyle = "#ff8a2a";
      c.fillRect(-half + 5, -6, 2, 2);
      break;
    }
    case 4:
    case 5:
    case 6:
    case 7: {
      // Coaches in four liveries, a row of windows
      const col = ["#8a2a24", "#2a4a8a", "#2f6a3e", "#d8c8a0"][pose - 4];
      const hi = ["#b04034", "#3e66b0", "#428a54", "#f0e4c4"][pose - 4];
      farBox(c, half, 11, col, hi);
      c.fillStyle = "#cfe6ff";
      for (let x = -half + 3; x < half - 3; x += 4) c.fillRect(x, -9, 2, 2);
      break;
    }
    case 8:
      farBox(c, half, 11, "#7a3a2a", "#9a4a34");
      c.fillStyle = "#5e2c20";
      c.fillRect(-2, -10, 4, 7);
      break;
    case 9:
    case 10: {
      // Containers: blue, orange
      const col = pose === 9 ? "#2a5a9a" : "#d0702a";
      farBox(c, half, 11, col, pose === 9 ? "#3e76c0" : "#f08a3a");
      c.fillStyle = "#30343c";
      for (let x = -half + 3; x < half - 2; x += 3) c.fillRect(x, -10, 1, 7);
      break;
    }
    case 11:
      // A hopper, coal heaped on top
      c.fillStyle = "#30343c";
      c.fillRect(-half + 1, -9, half * 2 - 2, 6);
      c.fillStyle = "#6a6e74";
      c.fillRect(-half + 2, -8, half * 2 - 4, 4);
      c.fillStyle = "#1e1e22";
      c.fillRect(-half + 3, -10, half * 2 - 6, 2);
      break;
    default: {
      // A flatcar with a container stack, or an army truck
      c.fillStyle = "#30343c";
      c.fillRect(-half + 1, -4, half * 2 - 2, 2);
      if (pose === 12) {
        c.fillStyle = "#30343c";
        c.fillRect(-half + 2, -12, half * 2 - 4, 8);
        c.fillStyle = "#3a8a5a";
        c.fillRect(-half + 3, -11, half - 4, 6);
        c.fillStyle = "#c8a030";
        c.fillRect(1, -11, half - 4, 6);
      } else {
        c.fillStyle = "#30343c";
        c.fillRect(-half + 3, -10, half * 2 - 6, 6);
        c.fillStyle = "#5a6248";
        c.fillRect(-half + 4, -9, half * 2 - 8, 4);
        c.fillStyle = "#7a8462";
        c.fillRect(-half + 4, -9, half * 2 - 8, 1);
      }
    }
  }
}

/* ---------------------------------------------------------------- the railway band */

export type RailStyle = "stone" | "steel";
export const railArt = (style: RailStyle) => `backdrop.rail.${style}`;
/** The band's width (it tiles), its rail's height from the top, and how far its piers reach down. */
const BAND_W = 256;
export const RAIL_Y = 24;
const BAND_H = RAIL_Y + 260;

/** A pixel's worth of noise, the same every time. */
const speck = (x: number, y: number) => ((x * 73856093) ^ (y * 19349663)) & 15;

function stoneViaduct(c: Ctx): void {
  const stone = "#8c8274",
    hi = "#a89e8e",
    lo = "#6e665a";
  // Telegraph poles and their sagging wires
  for (let x = 16; x < BAND_W; x += 64) {
    c.fillStyle = "#4a4038";
    c.fillRect(x, 6, 1, RAIL_Y - 6);
    c.fillRect(x - 3, 8, 7, 1);
  }
  c.fillStyle = "#3a3632";
  for (let x = 0; x < BAND_W; x++) {
    const p = ((x - 16 + BAND_W) % 64) / 64;
    c.fillRect(x, 8 + Math.round(Math.sin(p * Math.PI) * 4), 1, 1);
  }
  // The rails, the parapet, the deck
  c.fillStyle = "#4a4a50";
  c.fillRect(0, RAIL_Y, BAND_W, 1);
  c.fillStyle = "#2e2a26";
  c.fillRect(0, RAIL_Y + 1, BAND_W, 1);
  c.fillStyle = hi;
  c.fillRect(0, RAIL_Y + 2, BAND_W, 1);
  c.fillStyle = stone;
  c.fillRect(0, RAIL_Y + 3, BAND_W, 6);
  c.fillStyle = lo;
  c.fillRect(0, RAIL_Y + 8, BAND_W, 1);
  // Piers every 32 px, the arches between them
  for (let p = 0; p < BAND_W; p += 32) {
    for (let y = RAIL_Y + 9; y < BAND_H; y++)
      for (let x = p; x < p + 32; x++) {
        const dx = x - (p + 16);
        const top = RAIL_Y + 22 - Math.sqrt(Math.max(0, 144 - dx * dx));
        const inPier = x < p + 4 || x >= p + 28;
        if (!inPier && y > top) continue;
        const s = speck(x, y);
        c.fillStyle = s < 2 ? lo : s > 13 ? hi : stone;
        if (!inPier && y > top - 1.5) c.fillStyle = lo;
        else if (y > RAIL_Y + 40) c.fillStyle = s < 3 ? "#5e574d" : "#766d60";
        c.fillRect(x, y, 1, 1);
      }
    // Mortar courses
    c.fillStyle = lo;
    for (let y = RAIL_Y + 14; y < BAND_H; y += 6) {
      c.fillRect(p, y, 4, 1);
      c.fillRect(p + 28, y, 4, 1);
    }
  }
}

function steelTrestle(c: Ctx): void {
  const steel = "#4a5058",
    hi = "#6a727c",
    lo = "#30343a";
  // Catenary masts and the wire
  for (let x = 8; x < BAND_W; x += 64) {
    c.fillStyle = lo;
    c.fillRect(x, 2, 2, RAIL_Y - 2);
    c.fillRect(x, 4, 10, 1);
  }
  c.fillStyle = "#26282c";
  c.fillRect(0, 6, BAND_W, 1);
  // The rails on a girder deck, rivets along it
  c.fillStyle = "#3a3a40";
  c.fillRect(0, RAIL_Y, BAND_W, 2);
  c.fillStyle = hi;
  c.fillRect(0, RAIL_Y + 2, BAND_W, 1);
  c.fillStyle = steel;
  c.fillRect(0, RAIL_Y + 3, BAND_W, 5);
  c.fillStyle = lo;
  c.fillRect(0, RAIL_Y + 8, BAND_W, 1);
  c.fillStyle = "#7a828c";
  for (let x = 2; x < BAND_W; x += 4) c.fillRect(x, RAIL_Y + 5, 1, 1);
  // The truss: verticals every 16 px, diagonals between, a bottom chord
  const t0 = RAIL_Y + 9,
    t1 = RAIL_Y + 22;
  c.fillStyle = steel;
  c.fillRect(0, t1, BAND_W, 2);
  for (let x = 0; x < BAND_W; x += 16) {
    c.fillRect(x, t0, 2, t1 - t0);
    for (let k = 0; k < 16; k++) {
      const y = t0 + Math.round((k / 16) * (t1 - t0));
      c.fillRect(x + k, (x / 16) % 2 ? y : t1 - (y - t0), 1, 1);
    }
  }
  // Concrete piers every 128 px
  for (const x of [56, 184]) {
    c.fillStyle = "#6a6e74";
    c.fillRect(x, t1 + 2, 12, BAND_H - t1);
    c.fillStyle = "#80848a";
    c.fillRect(x, t1 + 2, 2, BAND_H - t1);
    c.fillStyle = "#54585e";
    for (let y = t1 + 10; y < BAND_H; y += 12) c.fillRect(x, y, 12, 1);
  }
}

export function registerTrainArt(content: Content): void {
  for (const kind of Object.keys(CARS) as CarKind[]) {
    const wreck = carWreck(kind);
    registerDetailedArt(content, carArt(kind), {
      w: 76,
      h: 38,
      ox: 38,
      oy: 35,
      poses: wreck + 1,
      paint: (c, pose) => {
        if (pose === wreck) {
          PAINT[kind](c, 0, 0);
          char(c, 76, 38);
          return;
        }
        PAINT[kind](c, pose % TRAIN_FRAMES, Math.floor(pose / TRAIN_FRAMES));
      },
    });
  }
  registerShapeArt(content, "sky.train", {
    w: 34,
    h: 16,
    ox: 17,
    oy: 14,
    poses: FAR_CARS.length,
    paint: farCar,
  });
  // The bands are painted from their top-left, not their pivot (the rail)
  for (const [style, paint] of [
    ["stone", stoneViaduct],
    ["steel", steelTrestle],
  ] as const)
    registerShapeArt(content, railArt(style), {
      w: BAND_W,
      h: BAND_H,
      ox: 0,
      oy: RAIL_Y,
      paint: (c) => {
        c.translate(0, -RAIL_Y);
        paint(c);
      },
    });
}
