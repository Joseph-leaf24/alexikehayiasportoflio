/**
 * Art for the biggest enemies, all new, facing right, drawn about their pivot at the bottom:
 *
 * - The Behemoth, a super-heavy tank: eleven road wheels under riveted skirt armour, a long hull with a sloped glacis,
 *   an engine deck with exhaust stacks, a rear turret, and a big main turret with twin long guns, a commander's cupola
 *   and a whip aerial. Poses: the main guns at each of `BEHEMOTH_AIMS`, × two track frames, then the burnt-out wreck.
 * - The airship, a bomber zeppelin: a ribbed silver envelope with a Regime band and cross fins, a gondola with lit
 *   windows, two engine pods with spinning propellers, a bomb bay and a ventral gun. Poses: two propeller frames,
 *   then the wreck, burnt through and sagging.
 */
import type { Content } from "../game/content";
import { registerDetailedArt } from "./index";
import { INK } from "./sprites";
import { barrel, char, hull } from "./vehicles";

type Ctx = CanvasRenderingContext2D;

export const BEHEMOTH_AIMS = [-0.05, -0.35, -0.7] as const;
export const BEHEMOTH_WRECK = BEHEMOTH_AIMS.length * 2;
/** Where the main guns start, about the pivot, and how long they are. */
export const BEHEMOTH_GUN = { x: 36, y: -50, len: 60 } as const;
/** The rear turret's gun. */
export const BEHEMOTH_REAR = { x: -30, y: -44, len: 24, aim: -0.18 } as const;
export const AIRSHIP_WRECK = 2;

const B = {
  base: "#56603a",
  dark: "#3a4226",
  light: "#76824e",
  tread: "#232529",
  treadHi: "#3d4046",
  wheel: "#474b52",
  hub: "#8d939a",
  metal: "#6a7077",
  stripe: "#c8a028",
};

function disc(c: Ctx, cx: number, cy: number, r: number, col: string): void {
  c.fillStyle = col;
  for (let y = -r; y <= r; y++) {
    const w = Math.round(Math.sqrt(r * r - y * y + 0.5));
    c.fillRect(cx - w, cy + y, w * 2 + 1, 1);
  }
}

function wheel(c: Ctx, x: number, y: number, r: number, frame: number): void {
  disc(c, x, y, r + 1, INK);
  disc(c, x, y, r, B.wheel);
  c.fillStyle = B.hub;
  c.fillRect(x - 1, y - 1, 3, 3);
  // A spoke that turns with the frame
  c.fillStyle = B.treadHi;
  if (frame) c.fillRect(x - r + 1, y, r * 2 - 1, 1);
  else c.fillRect(x, y - r + 1, 1, r * 2 - 1);
}

function behemoth(c: Ctx, aim: number, frame: number): void {
  // Tracks: a long band of links over eleven road wheels, the sprocket and idler at the ends
  hull(c, -80, -16, 160, 16, B.tread);
  c.fillStyle = B.treadHi;
  for (let x = -78 + frame * 3; x < 78; x += 6) {
    c.fillRect(x, -16, 3, 1);
    c.fillRect(x, -1, 3, 1);
  }
  for (let k = 0; k < 11; k++) wheel(c, -65 + k * 13, -7, 5, frame);
  wheel(c, -75, -9, 4, frame);
  wheel(c, 75, -9, 4, frame);
  // Riveted skirt armour over the upper run, a hazard band along it
  hull(c, -78, -25, 156, 9, B.base, B.light);
  c.fillStyle = B.dark;
  for (let x = -74; x < 76; x += 8) c.fillRect(x, -21, 1, 1);
  c.fillRect(-78, -17, 156, 1);
  c.fillStyle = B.stripe;
  for (let x = -70; x < -46; x += 4) c.fillRect(x, -24, 2, 2);
  // The hull, its glacis sloping down to the front
  hull(c, -72, -37, 128, 12, B.base, B.light);
  for (let r = 0; r < 12; r++) {
    const w = Math.round(r * 1.4) + 1;
    c.fillStyle = INK;
    c.fillRect(56, -37 + r, w + 1, 1);
    c.fillStyle = r === 0 ? B.light : B.base;
    c.fillRect(56, -37 + r, w, 1);
  }
  // Camouflage: dark patches over hull and skirt
  c.fillStyle = B.dark;
  for (const [x, y, w, h] of [
    [-60, -34, 14, 4],
    [-20, -30, 18, 3],
    [24, -35, 12, 4],
    [-40, -24, 10, 3],
    [30, -24, 16, 3],
  ])
    c.fillRect(x, y, w, h);
  // The engine deck at the back: grilles and two exhaust stacks
  hull(c, -72, -41, 30, 4, B.metal);
  c.fillStyle = INK;
  for (let x = -70; x < -44; x += 3) c.fillRect(x, -40, 1, 3);
  for (const x of [-66, -58]) {
    hull(c, x, -54, 4, 13, B.metal);
    c.fillStyle = INK;
    c.fillRect(x, -54, 4, 1);
  }
  // The rear turret and its gun
  hull(c, -54, -47, 24, 10, B.base, B.light);
  c.fillStyle = B.dark;
  c.fillRect(-50, -44, 6, 1);
  barrel(c, BEHEMOTH_REAR.x, BEHEMOTH_REAR.y, BEHEMOTH_REAR.aim, BEHEMOTH_REAR.len, B.metal, 2);
  // The main turret: a big sloped casting, the twin guns from its mantlet
  hull(c, -20, -58, 50, 21, B.base, B.light);
  for (let r = 0; r < 8; r++) {
    c.fillStyle = INK;
    c.fillRect(30, -58 + r, 8 - r + 1, 1);
    c.fillStyle = B.base;
    c.fillRect(30, -58 + r, 8 - r, 1);
  }
  c.fillStyle = B.dark;
  c.fillRect(-16, -50, 40, 1);
  c.fillRect(-8, -46, 12, 4);
  hull(c, 30, -54, 7, 10, B.metal);
  const { x, y, len } = BEHEMOTH_GUN;
  barrel(c, x, y, aim, len, B.metal, 2);
  barrel(c, x, y + 5, aim, len - 4, B.metal, 2);
  // Muzzle brakes at the tips
  for (const [dy, l] of [
    [0, len],
    [5, len - 4],
  ]) {
    const tx = Math.round(x + Math.cos(aim) * l),
      ty = Math.round(y + dy + Math.sin(aim) * l);
    c.fillStyle = INK;
    c.fillRect(tx - 2, ty - 2, 5, 5);
    c.fillStyle = B.hub;
    c.fillRect(tx - 1, ty - 1, 3, 3);
  }
  // The commander's cupola with its MG, a periscope and the whip aerial
  hull(c, -6, -63, 12, 5, B.base, B.light);
  barrel(c, 4, -62, -0.1, 9, INK, 1);
  c.fillStyle = B.hub;
  c.fillRect(-14, -61, 3, 3);
  c.fillStyle = INK;
  for (let k = 0; k < 16; k++) c.fillRect(-16 - Math.floor(k / 5), -58 - k, 1, 1);
}

const A = {
  env: "#8b9199",
  hi: "#b7bdc5",
  lo: "#5f656d",
  rib: "#757b83",
  band: "#8a2a22",
  gondola: "#3c4048",
  win: "#ffd27a",
  fin: "#6b7179",
  prop: "#c9cdd2",
};

/** The envelope's half-height at a column, a cigar fuller toward the nose. */
function girth(x: number): number {
  const t = (x + 96) / 190;
  if (t <= 0 || t >= 1) return 0;
  return Math.round(21 * Math.sqrt(1 - (2 * t - 1) ** 2) * (0.9 + 0.1 * t));
}

function airship(c: Ctx, frame: number): void {
  const cy = -44;
  // The tail fins first, behind the envelope's end: up, down and a side fin
  for (const dir of [-1, 1]) {
    for (let k = 0; k < 16; k++) {
      const h = Math.round(16 - k * 0.6);
      c.fillStyle = INK;
      c.fillRect(-98 + k, dir < 0 ? cy - 10 - h - 1 : cy + 10, 1, h + 1);
      c.fillStyle = A.fin;
      c.fillRect(-98 + k, dir < 0 ? cy - 10 - h : cy + 10, 1, h);
    }
  }
  hull(c, -100, cy - 2, 22, 4, A.fin);
  c.fillStyle = A.band;
  c.fillRect(-96, cy - 24, 4, 8);
  // The envelope: outline, then a shaded row at a time, the ribs and the Regime band
  for (let x = -97; x <= 95; x++) {
    const g = girth(x);
    if (!g) continue;
    c.fillStyle = INK;
    c.fillRect(x, cy - g - 1, 1, g * 2 + 3);
  }
  for (let x = -96; x <= 94; x++) {
    const g = girth(x);
    if (!g) continue;
    for (let y = -g; y <= g; y++) {
      const v = y / g;
      c.fillStyle = v < -0.6 ? A.hi : v > 0.5 ? A.lo : A.env;
      if ((x + 96) % 14 === 0 && Math.abs(v) < 0.95) c.fillStyle = A.rib;
      c.fillRect(x, cy + y, 1, 1);
    }
  }
  c.fillStyle = A.band;
  for (let x = 38; x < 46; x++) {
    const g = girth(x);
    c.fillRect(x, cy - g, 1, g * 2 + 1);
  }
  c.fillStyle = A.hi;
  c.fillRect(-60, cy - 17, 90, 1);
  // The gondola under it, its windows lit, the bomb bay and the ventral gun
  hull(c, -32, -21, 62, 13, A.gondola);
  c.fillStyle = INK;
  c.fillRect(-30, -23, 2, 2);
  c.fillRect(26, -23, 2, 2);
  c.fillStyle = A.win;
  for (let x = -26; x < 26; x += 6) c.fillRect(x, -18, 3, 3);
  c.fillStyle = "#1a1c20";
  c.fillRect(-10, -9, 20, 2);
  hull(c, 18, -8, 6, 4, A.gondola);
  barrel(c, 22, -5, 0.7, 7, INK, 1);
  // Engine pods on struts, the propellers at their backs
  for (const px of [-62, 50]) {
    c.fillStyle = INK;
    c.fillRect(px + 6, -24, 1, 5);
    hull(c, px, -19, 14, 6, A.gondola);
    c.fillStyle = A.lo;
    c.fillRect(px + 2, -18, 10, 1);
    c.fillStyle = A.prop;
    if (frame) {
      c.fillRect(px - 2, -24, 1, 16);
      c.fillRect(px - 3, -17, 3, 2);
    } else {
      c.fillRect(px - 2, -22, 2, 4);
      c.fillRect(px - 2, -12, 2, 4);
    }
  }
  // A dorsal MG on top
  hull(c, 8, cy - 25, 6, 3, A.gondola);
  barrel(c, 12, cy - 25, -0.3, 7, INK, 1);
}

/** The airship burnt through: the envelope's skin gone in holes, the frame showing, flames along it. */
function airshipWreck(c: Ctx): void {
  airship(c, 0);
  char(c, 212, 78);
  const cy = -44;
  c.globalCompositeOperation = "destination-out";
  for (const [x, w] of [
    [-70, 18],
    [-30, 26],
    [20, 14],
    [60, 16],
  ]) {
    c.fillRect(x, cy - 14, w, 18);
  }
  c.globalCompositeOperation = "source-over";
  // The frame through the holes, and the flames
  c.fillStyle = "#2a2628";
  for (let x = -96; x <= 94; x += 7) {
    const g = girth(x);
    if (g) c.fillRect(x, cy - g, 1, g * 2);
  }
  c.fillRect(-96, cy, 190, 1);
  for (let k = 0; k < 40; k++) {
    const x = -90 + ((k * 37) % 180);
    const g = girth(x);
    c.fillStyle = k % 3 ? "#ff8a2a" : "#ffd25a";
    c.fillRect(x, cy - g - 1 - (k % 4), 2, 2 + (k % 3));
  }
}

export function registerGiantArt(content: Content): void {
  registerDetailedArt(content, "vehicle.behemoth", {
    w: 196,
    h: 98,
    ox: 92,
    oy: 94,
    poses: BEHEMOTH_WRECK + 1,
    paint: (c, pose) => {
      if (pose === BEHEMOTH_WRECK) {
        behemoth(c, 0.35, 0);
        char(c, 196, 98);
        return;
      }
      behemoth(c, BEHEMOTH_AIMS[pose >> 1], pose & 1);
    },
  });
  registerDetailedArt(content, "vehicle.airship", {
    w: 212,
    h: 78,
    ox: 106,
    oy: 74,
    poses: AIRSHIP_WRECK + 1,
    paint: (c, pose) => (pose === AIRSHIP_WRECK ? airshipWreck(c) : airship(c, pose)),
  });
}
