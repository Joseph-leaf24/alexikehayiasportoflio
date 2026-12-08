/**
 * The warships' art. The battleship is the old one (`battleshipFacingLeft`, art.ts:2532), painted facing right: a
 * stepped bridge, a funnel, a lattice mast with a sweeping radar, lifeboats, three main turrets and the quad flak
 * mounts, a bow wave and a wake. The aircraft carrier is new: a long grey hull with hangar bays and a red boot
 * topping, a flight deck with its markings, jets parked aft and a helicopter forward, the island with its bridge,
 * stack and radar, and flak mounts at the deck edges. Both pivot at the waterline; their poses run through the
 * radar's sweep (× the turrets' aims for the battleship), then a charred wreck, listing.
 */
import type { Content } from "../game/content";
import { registerDetailedArt } from "./index";
import { INK } from "./sprites";
import { char } from "./vehicles";

type Ctx = CanvasRenderingContext2D;

/** Frames of the radar's sweep and the wake. */
export const SHIP_FRAMES = 4;
/** The battleship's turret angles, facing right (negative is up). */
export const SHIP_AIMS = [-0.15, -0.45, -0.8] as const;
export const BATTLESHIP_WRECK = SHIP_FRAMES * SHIP_AIMS.length;
export const CARRIER_WRECK = SHIP_FRAMES;
/** The submarine: its propeller's turn, hatches shut then open, then the wreck. */
export const SUB_OPEN = SHIP_FRAMES;
export const SUB_WRECK = SHIP_FRAMES * 2;

/** The old battleship, facing left, its waterline at `y`: its turrets trained at `aim` (a world angle, facing left). */
function battleshipFacingLeft(c: Ctx, x: number, y: number, t: number, aim: number) {
  const by = Math.round(y + Math.sin(t * 1.2) * 0.6);
  const hullC = "#6a7280";
  const deck = "#8a92a0";
  const dark = "#4a525e";
  const box2 = (bx: number, bw: number, top: number, h: number, col: string) => {
    c.fillStyle = INK;
    c.fillRect(x + bx - 1, by - top - 1, bw + 2, h + 2);
    c.fillStyle = col;
    c.fillRect(x + bx, by - top, bw, h);
  };
  // Hull
  c.fillStyle = INK;
  for (let k = 0; k < 10; k++) c.fillRect(x - 54 + k, by - 10 + Math.floor(k / 3), 110 - k, 1);
  c.fillRect(x - 50, by - 7, 104, 11);
  c.fillStyle = hullC;
  for (let k = 0; k < 9; k++) c.fillRect(x - 53 + k, by - 9 + Math.floor(k / 3), 107 - k, 1);
  c.fillRect(x - 49, by - 6, 101, 9);
  c.fillStyle = dark;
  c.fillRect(x - 49, by - 1, 101, 1);
  c.fillStyle = "#a02a24";
  c.fillRect(x - 49, by + 1, 101, 2);
  c.fillStyle = deck;
  c.fillRect(x - 52, by - 10, 106, 1);
  // Hull plating seams, portholes with a lit rim, the deck rail on its posts
  c.fillStyle = "#5a626e";
  for (let k = -42; k < 50; k += 14) c.fillRect(x + k, by - 7, 1, 5);
  for (let k = -44; k < 50; k += 6) {
    c.fillStyle = "#1e2230";
    c.fillRect(x + k, by - 4, 2, 1);
    c.fillStyle = "#9aa4b4";
    c.fillRect(x + k, by - 5, 2, 1);
  }
  c.fillStyle = "#3a3f4a";
  c.fillRect(x - 50, by - 12, 103, 1);
  for (let k = -50; k < 53; k += 4) c.fillRect(x + k, by - 11, 1, 1);
  // The anchor in its hawse at the bow
  c.fillStyle = "#2a2e3a";
  c.fillRect(x - 46, by - 8, 1, 4);
  c.fillRect(x - 47, by - 8, 3, 1);
  c.fillRect(x - 48, by - 5, 5, 1);
  c.fillRect(x - 48, by - 6, 1, 1);
  c.fillRect(x - 44, by - 6, 1, 1);
  // The ensign at the stern, flying in the wind
  c.fillStyle = INK;
  c.fillRect(x + 52, by - 21, 1, 11);
  const flap = Math.round(Math.sin(t * 3));
  c.fillStyle = "#c8302a";
  c.fillRect(x + 53, by - 21, 6, 2);
  c.fillRect(x + 53, by - 19 + (flap > 0 ? 1 : 0), 5 + flap, 1);
  c.fillStyle = "#e8e4dc";
  c.fillRect(x + 53, by - 20, 6, 1);
  // Superstructure: a stepped bridge, the funnel, a lattice mast with a radar
  box2(-10, 22, 19, 9, hullC);
  box2(-7, 16, 26, 7, deck);
  box2(-4, 10, 31, 5, deck);
  // Bridge wings and a searchlight platform
  box2(-12, 3, 21, 1, dark);
  box2(11, 3, 21, 1, dark);
  c.fillStyle = "#e8e4dc";
  c.fillRect(x - 8, by - 20, 1, 1);
  c.fillRect(x + 8, by - 20, 1, 1);
  c.fillStyle = "#8fd3ff";
  for (let k = -6; k < 8; k += 3) c.fillRect(x + k, by - 24, 2, 2);
  c.fillRect(x - 3, by - 29, 8, 1);
  box2(10, 8, 38, 19, dark);
  c.fillStyle = "#1e1e24";
  c.fillRect(x + 10, by - 38, 8, 2);
  c.fillStyle = "#c8302a";
  c.fillRect(x + 10, by - 34, 8, 1);
  c.fillStyle = INK;
  c.fillRect(x, by - 52, 1, 21);
  for (let k = 0; k < 20; k += 4) c.fillRect(x - 2 + (k % 8 ? 1 : 0), by - 50 + k, 5, 1);
  c.fillStyle = "#c8ced9";
  const sweep = Math.round(Math.cos(t * 2) * 4);
  c.fillRect(x - Math.abs(sweep), by - 53, Math.abs(sweep) * 2 + 1, 2);
  c.fillStyle = "#c8302a";
  c.fillRect(x + 1, by - 52, 5, 3);
  // Lifeboats on their davits
  for (const lx of [-20, 22]) {
    box2(lx, 7, 13, 3, "#e8e4dc");
    c.fillStyle = "#c8302a";
    c.fillRect(x + lx, by - 11, 7, 1);
  }
  // Main turrets, guns trained on the target: two forward, one aft
  const ux = Math.cos(aim);
  const uy = Math.sin(aim);
  for (const tx of [-36, -24, 38]) {
    box2(tx - 5, 11, 15, 5, deck);
    for (const dy of [-1, 1]) {
      c.fillStyle = INK;
      for (let k = 0; k < 14; k++)
        c.fillRect(Math.round(x + tx + ux * k) - 1, Math.round(by - 13 + dy + uy * k) - 1, 3, 2);
      c.fillStyle = dark;
      for (let k = 0; k < 14; k++) c.fillRect(Math.round(x + tx + ux * k), Math.round(by - 13 + dy + uy * k), 1, 1);
    }
  }
  // Quad anti-aircraft mounts, barrels raised
  for (const ax of [-14, 14, 28]) {
    box2(ax - 2, 5, 13, 3, dark);
    c.fillStyle = INK;
    for (let k = 0; k < 4; k++) c.fillRect(x + ax - 2 + k, by - 17 - k, 1, 4);
  }
  // The bow wave, and the wake churning out behind the stern
  c.fillStyle = "#e8f8ff";
  for (let k = 0; k < 10; k++) if (Math.sin(t * 6 + k) > 0) c.fillRect(x - 56 - k, by + 1 - (k % 2), 1, 1);
  for (let k = 0; k < 18; k++)
    if (Math.sin(t * 5 - k * 0.9) > 0.1) c.fillRect(x + 54 + k * 2, by + 1 - (k % 3 === 0 ? 1 : 0), k < 8 ? 2 : 1, 1);
}

/** Facing right: the old painter mirrored, its turrets at `aim` (facing right, negative up). */
function battleship(c: Ctx, t: number, aim: number): void {
  c.save();
  c.scale(-1, 1);
  battleshipFacingLeft(c, 0, 0, t, Math.PI - aim);
  c.restore();
}

/** A small jet parked on the deck, nose right, wings folded. */
function parkedJet(c: Ctx, x: number, y: number): void {
  c.fillStyle = INK;
  c.fillRect(x - 7, y - 3, 15, 4);
  c.fillRect(x - 6, y - 6, 3, 3);
  c.fillStyle = "#7a8494";
  c.fillRect(x - 6, y - 2, 13, 2);
  c.fillRect(x - 5, y - 5, 1, 3);
  c.fillStyle = "#9aa4b4";
  c.fillRect(x - 2, y - 3, 6, 1);
  c.fillStyle = "#8fd3ff";
  c.fillRect(x + 3, y - 3, 2, 1);
}

/** The aircraft carrier, facing right, its waterline at 0. */
function carrier(c: Ctx, t: number): void {
  const hullC = "#5e6672";
  const hullHi = "#7a8290";
  const deck = "#3a3e46";
  const dark = "#454c58";
  const box = (x: number, y: number, w: number, h: number, col: string, hi?: string) => {
    c.fillStyle = INK;
    c.fillRect(x - 1, y - 1, w + 2, h + 2);
    c.fillStyle = col;
    c.fillRect(x, y, w, h);
    if (hi) {
      c.fillStyle = hi;
      c.fillRect(x, y, w, 1);
    }
  };
  // Hull: a raked bow at the right, a square stern at the left
  c.fillStyle = INK;
  for (let k = 0; k < 15; k++) c.fillRect(-82, -15 + k, 160 + Math.round((14 - k) * 0.6), 1);
  c.fillRect(-82, -1, 152, 5);
  c.fillStyle = hullC;
  for (let k = 0; k < 13; k++) c.fillRect(-81, -14 + k, 158 + Math.round((13 - k) * 0.6), 1);
  c.fillRect(-81, -1, 150, 3);
  c.fillStyle = hullHi;
  c.fillRect(-81, -14, 166, 1);
  c.fillStyle = "#a02a24";
  c.fillRect(-81, 1, 148, 2);
  c.fillStyle = dark;
  c.fillRect(-81, -2, 150, 1);
  // Hull plating seams, and the anchor at the bow
  c.fillStyle = "#545b66";
  for (let k = -74; k < 72; k += 18) c.fillRect(k, -13, 1, 10);
  c.fillStyle = "#2a2e3a";
  c.fillRect(70, -11, 1, 4);
  c.fillRect(69, -11, 3, 1);
  c.fillRect(68, -8, 5, 1);
  c.fillRect(68, -9, 1, 1);
  c.fillRect(72, -9, 1, 1);
  // Hangar bays and their lights, portholes between
  for (const hx of [-66, -30, 30]) {
    box(hx, -11, 16, 6, "#1e2128");
    c.fillStyle = "#ffd27a";
    c.fillRect(hx + 2, -8, 2, 1);
    c.fillRect(hx + 11, -8, 2, 1);
  }
  c.fillStyle = "#2a2e3a";
  for (let k = -76; k < 70; k += 5)
    if (k < -66 || (k > -50 && k < -30) || (k > -14 && k < 30) || k > 46) c.fillRect(k, -4, 1, 1);
  // The flight deck, overhanging both ends, with its markings
  box(-88, -18, 180, 3, deck);
  c.fillStyle = "#e8e4dc";
  for (let k = -84; k < 86; k += 10) c.fillRect(k, -17, 5, 1);
  c.fillStyle = "#e8c830";
  c.fillRect(-88, -18, 180, 1);
  c.fillStyle = "#c8302a";
  c.fillRect(88, -18, 4, 1);
  // Arrestor wires across the landing area aft, and tie-down points along the deck
  c.fillStyle = "#9a9aa2";
  for (const wx of [-70, -64, -58, -52]) c.fillRect(wx, -18, 1, 3);
  c.fillStyle = "#262a32";
  for (let k = -86; k < 90; k += 6) c.fillRect(k, -16, 1, 1);
  // The deck-edge catwalk under the overhang, on its brackets
  c.fillStyle = "#2e323c";
  c.fillRect(-86, -15, 176, 1);
  for (let k = -86; k < 90; k += 8) c.fillRect(k, -14, 1, 1);
  // The ensign on the stern
  c.fillStyle = INK;
  c.fillRect(-87, -27, 1, 9);
  const flap = Math.round(Math.sin(t * 3));
  c.fillStyle = "#c8302a";
  c.fillRect(-93 - flap, -27, 6 + flap, 2);
  c.fillStyle = "#e8e4dc";
  c.fillRect(-93, -25, 6, 1);
  // Parked jets aft, a helicopter forward
  for (const jx of [-74, -58, -42]) parkedJet(c, jx, -19);
  box(62, -23, 12, 4, "#5a6a4a", "#7a8a62");
  c.fillStyle = INK;
  c.fillRect(56, -25, 24, 1);
  c.fillRect(67, -25, 1, 2);
  // The island: a tall block with the bridge, the stack, a mast and a radar dish that turns
  box(14, -34, 26, 15, dark, "#5d6578");
  box(18, -42, 18, 8, hullC, hullHi);
  c.fillStyle = "#8fd3ff";
  for (let k = 19; k < 35; k += 3) c.fillRect(k, -40, 2, 2);
  box(32, -48, 6, 6, "#2a2e3a");
  c.fillStyle = "#1e1e24";
  c.fillRect(32, -48, 6, 1);
  c.fillStyle = INK;
  c.fillRect(25, -60, 1, 18);
  for (let k = 0; k < 16; k += 4) c.fillRect(23 + (k % 8 ? 1 : 0), -58 + k, 5, 1);
  const sweep = Math.round(Math.cos(t * 2) * 5);
  c.fillStyle = "#c8ced9";
  c.fillRect(25 - Math.abs(sweep), -61, Math.abs(sweep) * 2 + 1, 2);
  c.fillStyle = "#c8302a";
  c.fillRect(26, -55, 3, 2);
  c.fillStyle = "#e8e4dc";
  c.fillRect(20, -30, 14, 1);
  // The hull number on the island, "07"
  c.fillRect(22, -28, 3, 1);
  c.fillRect(22, -24, 3, 1);
  c.fillRect(22, -27, 1, 3);
  c.fillRect(24, -27, 1, 3);
  c.fillRect(27, -28, 3, 1);
  c.fillRect(29, -27, 1, 2);
  c.fillRect(28, -25, 1, 2);
  // Flak mounts at the deck edges, barrels raised
  for (const ax of [-84, 4, 84]) {
    box(ax - 3, -22, 6, 3, dark);
    c.fillStyle = INK;
    for (let k = 0; k < 5; k++) c.fillRect(ax - 1 + k, -24 - k, 1, 3);
  }
  // The bow wave and the wake
  c.fillStyle = "#e8f8ff";
  for (let k = 0; k < 12; k++) if (Math.sin(t * 6 + k) > 0) c.fillRect(78 + k, 1 - (k % 2), 1, 1);
  for (let k = 0; k < 22; k++)
    if (Math.sin(t * 5 - k * 0.9) > 0.1) c.fillRect(-84 - k * 2, 1 - (k % 3 === 0 ? 1 : 0), k < 8 ? 2 : 1, 1);
}

/**
 * The missile submarine, facing right, its waterline at 0 when surfaced: a long black hull with a red boot topping,
 * the sail (conning tower) with its dive planes, periscope and radio mast, a row of missile hatches behind it (`open`:
 * doors raised, the tubes glowing), and a turning propeller in a churn of foam at the stern.
 */
function submarine(c: Ctx, t: number, open: boolean): void {
  const hullC = "#3a4250";
  const hullHi = "#5a6474";
  const hullLo = "#262c36";
  const fill = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = col;
    c.fillRect(x, y, w, h);
  };
  // The hull: a long cigar, blunt at the bow (right), tapering to the stern
  for (let x = -44; x <= 42; x++) {
    const u = x < 0 ? (x + 44) / 44 : 1 - Math.max(0, x - 30) / 12;
    const half = Math.max(1, Math.round(Math.sqrt(Math.max(0, u)) * 6));
    fill(x, 3 - half - 1, 1, half * 2 + 2, INK);
  }
  for (let x = -43; x <= 41; x++) {
    const u = x < 0 ? (x + 44) / 44 : 1 - Math.max(0, x - 30) / 12;
    const half = Math.max(0, Math.round(Math.sqrt(Math.max(0, u)) * 6) - 1);
    if (half <= 0) continue;
    fill(x, 3 - half, 1, half * 2, hullC);
    fill(x, 3 - half, 1, 1, hullHi);
    fill(x, 3 + half - 2, 1, 2, hullLo);
    if (half > 3) fill(x, 3 + half - 3, 1, 1, "#7a1a16");
  }
  // Limber holes along the casing and a flat deck
  for (let x = -30; x < 34; x += 5) fill(x, 1, 2, 1, "#1a1e26");
  fill(-28, -3, 62, 1, "#4a5260");
  // The missile hatches behind the sail
  for (let k = 0; k < 4; k++) {
    const hx = -24 + k * 6;
    if (open) {
      fill(hx, -4, 4, 1, "#ffb020");
      fill(hx + 1, -4, 2, 1, "#fff0a0");
      fill(hx - 1, -9, 1, 5, INK);
      fill(hx - 1, -9, 1, 1, hullHi);
    } else {
      fill(hx, -4, 4, 1, "#1a1e26");
      fill(hx, -5, 4, 1, hullHi);
    }
  }
  // The sail: a tall fin with dive planes, a window band, the periscope and the radio mast
  fill(2, -16, 14, 13, INK);
  fill(3, -15, 12, 12, hullC);
  fill(3, -15, 12, 1, hullHi);
  fill(14, -15, 1, 12, hullLo);
  fill(-1, -10, 20, 2, INK);
  fill(0, -10, 18, 1, hullHi);
  fill(5, -13, 8, 1, "#8fd3ff");
  fill(9, -13, 1, 1, "#1a1e26");
  fill(5, -7, 2, 2, "#e8e4dc");
  fill(8, -7, 1, 2, "#e8e4dc");
  fill(10, -7, 2, 1, "#e8e4dc");
  fill(10, -6, 1, 1, "#e8e4dc");
  fill(12, -24, 1, 9, INK);
  fill(12, -25, 3, 2, INK);
  fill(14, -25, 1, 1, "#8fd3ff");
  fill(6, -21, 1, 6, INK);
  fill(5, -21, 3, 1, INK);
  c.fillStyle = Math.sin(t * 2) > 0 ? "#ff3b3b" : "#7a1a16";
  c.fillRect(6, -22, 1, 1);
  // The propeller, turning, and the foam it churns
  const blade = Math.round(Math.cos(t) * 3);
  fill(-47, 3 - Math.abs(blade), 2, Math.abs(blade) * 2 + 1, INK);
  fill(-46, 2, 1, 3, "#c8a040");
  c.fillStyle = "#e8f8ff";
  for (let k = 0; k < 12; k++)
    if (Math.sin(t * 5 - k * 0.9) > 0.2) c.fillRect(-50 - k * 2, -1 + (k % 2), k < 5 ? 2 : 1, 1);
  for (let k = 0; k < 6; k++) if (Math.sin(t * 6 + k) > 0) c.fillRect(44 + k, -1 + (k % 2), 1, 1);
}

/** A wreck: what the painter draws, listing, charred. */
function listing(c: Ctx, w: number, h: number, paint: () => void): void {
  c.save();
  c.rotate(0.07);
  c.translate(0, 6);
  paint();
  c.restore();
  char(c, w, h);
}

export function registerShipArt(content: Content): void {
  const t = (k: number) => (k * Math.PI) / 2;
  registerDetailedArt(content, "vehicle.battleship", {
    w: 160,
    h: 70,
    ox: 96,
    oy: 60,
    poses: BATTLESHIP_WRECK + 1,
    paint: (c, pose) => {
      if (pose === BATTLESHIP_WRECK) return listing(c, 160, 70, () => battleship(c, 0, 0.2));
      battleship(c, t(pose % SHIP_FRAMES), SHIP_AIMS[Math.floor(pose / SHIP_FRAMES)]);
    },
  });
  registerDetailedArt(content, "vehicle.submarine", {
    w: 110,
    h: 40,
    ox: 56,
    oy: 26,
    poses: SUB_WRECK + 1,
    paint: (c, pose) => {
      if (pose === SUB_WRECK) return listing(c, 110, 40, () => submarine(c, 0, false));
      submarine(c, t(pose % SHIP_FRAMES), pose >= SUB_OPEN);
    },
  });
  registerDetailedArt(content, "vehicle.carrier", {
    w: 232,
    h: 76,
    ox: 136,
    oy: 66,
    poses: CARRIER_WRECK + 1,
    paint: (c, pose) => {
      if (pose === CARRIER_WRECK) return listing(c, 232, 76, () => carrier(c, 0));
      carrier(c, t(pose));
    },
  });
}
