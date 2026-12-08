/**
 * The old vehicle and boss painters, restored from the old engine for the army's units, and their art sets. The old
 * painters draw up from the vehicle's feet, centred; most face left, so their sets are painted mirrored to face right
 * (the art book mirrors a single-facing set for units facing left). Every set ends with its charred poses, for the
 * burning wreck.
 */
import type { Backdrop } from "@/battle/level/themes";
import type { Content } from "../game/content";
import { registerDetailedArt } from "./index";
import { disc, INK, LOOKS, mix, painter } from "./sprites";

type Ctx = CanvasRenderingContext2D;

/* ---------------------------------------------------------------- the old painters (art.ts), unchanged */

/** A jeep with a gunner on a mounted machine gun. Faces left. */
export function drawJeep(c: Ctx, x: number, y: number, anim: number, look: Backdrop, _t: number) {
  const L = LOOKS[look];
  const p = painter(c, x, y, true);
  const body = mix(L.uniform, "#3a3a30", 0.5);
  p(-15, -12, 30, 8, INK);
  p(-14, -11, 28, 6, body);
  p(-14, -11, 28, 1, mix(body, "#ffffff", 0.2));
  p(4, -15, 2, 4, INK);
  p(6, -14, 6, 3, "#8fd3ff");
  // Door seam, a headlight, a spare wheel on the back and a whip aerial
  p(-2, -10, 1, 4, mix(body, "#000000", 0.35));
  p(0, -9, 2, 1, mix(body, "#000000", 0.35));
  p(13, -10, 1, 2, "#ffe27a");
  p(-17, -12, 3, 6, INK);
  p(-16, -11, 1, 4, "#2a2a30");
  p(-12, -21, 1, 9, INK);
  // Gunner and gun
  p(-6, -22, 6, 10, INK);
  p(-5, -21, 4, 4, L.helmet);
  p(-5, -17, 4, 5, L.uniform);
  p(-2, -18, 14, 2, INK);
  p(-2, -18, 12, 1, "#4e5464");
  for (const wx of [-10, 9]) {
    p(wx - 3, -6, 7, 7, INK);
    p(wx - 2, -5, 5, 5, "#2a2a30");
    const a = anim * 2;
    p(wx + Math.round(Math.cos(a) * 1.5), -3 + Math.round(Math.sin(a) * 1.5), 1, 1, "#8a8a90");
  }
}

/** A troop truck with a canvas-covered back, its flap open once the troops pile out. Faces left. */
export function drawTruck(c: Ctx, x: number, y: number, anim: number, look: Backdrop, open: boolean) {
  const L = LOOKS[look];
  const p = painter(c, x, y, true);
  const body = mix(L.uniform, "#3a3a30", 0.45);
  const cover = mix(L.uniform, "#5a5a40", 0.3);
  // The covered bed at the back, on the right
  p(-22, -27, 30, 19, INK);
  p(-21, -26, 28, 17, cover);
  p(-21, -26, 28, 2, mix(cover, "#ffffff", 0.18));
  for (let k = -16; k < 6; k += 6) p(k, -26, 1, 17, mix(cover, "#000000", 0.25));
  if (open) p(-22, -23, 3, 14, "#14121a");
  // Chassis and cab
  p(-23, -9, 46, 4, INK);
  p(-22, -8, 44, 2, body);
  p(8, -21, 14, 13, INK);
  p(9, -20, 12, 11, body);
  p(9, -20, 12, 1, mix(body, "#ffffff", 0.2));
  p(14, -18, 6, 4, "#8fd3ff");
  p(20, -11, 3, 3, "#ffe27a");
  // Door handle, grille, the exhaust stack behind the cab, and the cover's tie-downs
  p(11, -14, 2, 1, "#1a1a1e");
  p(21, -15, 1, 3, "#1a1a1e");
  p(6, -25, 2, 16, INK);
  p(6, -26, 2, 1, "#5a5a60");
  for (let k = -19; k < 6; k += 5) p(k, -10, 1, 1, mix(cover, "#000000", 0.45));
  p(-4, -8, 6, 2, mix(body, "#000000", 0.3));
  for (const wx of [-16, -8, 14]) {
    p(wx - 4, -6, 8, 7, INK);
    p(wx - 3, -5, 6, 5, "#2a2a30");
    const a = anim * 2;
    p(wx + Math.round(Math.cos(a) * 1.5), -3 + Math.round(Math.sin(a) * 1.5), 1, 1, "#8a8a90");
  }
}

/** A box with a 1 px ink outline and an optional lit top edge. */
export function hull(c: Ctx, x: number, y: number, w: number, h: number, col: string, hi?: string) {
  c.fillStyle = INK;
  c.fillRect(x - 1, y - 1, w + 2, h + 2);
  c.fillStyle = col;
  c.fillRect(x, y, w, h);
  if (hi) {
    c.fillStyle = hi;
    c.fillRect(x, y, w, 1);
  }
}
/** A gun barrel from (x, y) along `aim`, `len` long, `t` thick. */
export function barrel(c: Ctx, x: number, y: number, aim: number, len: number, col: string, t = 1) {
  const ux = Math.cos(aim);
  const uy = Math.sin(aim);
  c.fillStyle = INK;
  for (let k = 0; k < len; k++) c.fillRect(Math.round(x + ux * k) - 1, Math.round(y + uy * k) - 1, t + 2, t + 2);
  c.fillStyle = col;
  for (let k = 0; k < len; k++) c.fillRect(Math.round(x + ux * k), Math.round(y + uy * k), t, t);
}
export const wheels = (c: Ctx, x: number, y: number, n: number, gap: number, r: number, anim: number) => {
  for (let k = 0; k < n; k++) {
    c.fillStyle = INK;
    disc(c, x + k * gap, y, r + 1);
    c.fillStyle = "#26262e";
    disc(c, x + k * gap, y, r);
    if (r >= 2) {
      c.fillStyle = "#44444e";
      c.fillRect(x + k * gap, y, 1, 1);
    }
    c.fillStyle = "#6a6a74";
    const a = anim + k;
    c.fillRect(Math.round(x + k * gap + Math.cos(a) * (r - 1)), Math.round(y + Math.sin(a) * (r - 1)), 1, 1);
  }
};

/** A light tank: tracks, a hull, a turret whose gun trains on the target. */
export function drawLightTank(c: Ctx, x: number, y: number, anim: number, aim: number, hit: boolean) {
  const body = hit ? "#c8ced9" : "#6a5a3a";
  const hi = hit ? "#ffffff" : "#8a7a4a";
  hull(c, x - 20, y - 7, 40, 7, "#2a2a30");
  wheels(c, x - 16, y - 3, 5, 8, 2, anim);
  hull(c, x - 18, y - 12, 36, 5, body, hi);
  hull(c, x - 8, y - 18, 16, 6, body, hi);
  barrel(c, x - 4, y - 15, aim, 18, "#3a3f4f", 2);
  c.fillStyle = "#c8302a";
  c.fillRect(x + 4, y - 17, 2, 2);
  // The track's top run, bolts along the hull, a hatch and an aerial on the turret
  c.fillStyle = "#3a3a42";
  c.fillRect(x - 20, y - 7, 40, 1);
  c.fillStyle = mix(body, "#000000", 0.35);
  for (let k = -15; k < 18; k += 6) c.fillRect(x + k, y - 10, 1, 1);
  hull(c, x - 3, y - 20, 5, 1, body, hi);
  c.fillStyle = INK;
  c.fillRect(x + 6, y - 27, 1, 9);
}

/* ---------------------------------------------------------------- aircraft (art.ts), unchanged */

/** A helicopter centred on (x, y): `enemy` ones are dark with a red stripe, the squad's is olive. */
export function drawHeli(c: Ctx, x: number, y: number, t: number, enemy: boolean, flip = false) {
  const body = enemy ? "#3a4050" : "#5a6b3a";
  const dark = enemy ? "#262a36" : "#3f4a29";
  const p = painter(c, x, y, flip);
  p(-21, -7, 3, 6, dark);
  p(-20, -2, 13, 2, dark);
  p(-9, -4, 16, 8, INK);
  p(-8, -3, 14, 6, body);
  p(-8, -3, 14, 1, enemy ? "#525a6e" : "#6f8247");
  p(-8, 2, 14, 1, dark);
  if (enemy) p(-8, 0, 14, 1, "#c8302a");
  p(2, -2, 4, 3, enemy ? "#ff8a6a" : "#8fd3ff");
  // The cabin door and its window, the exhaust, the rotor mast
  p(-5, -2, 1, 4, dark);
  p(-4, -2, 3, 2, "#1e222c");
  p(-8, -4, 3, 1, "#1e1e24");
  p(-1, -7, 2, 1, dark);
  p(-6, 5, 1, 1, INK);
  p(3, 5, 1, 1, INK);
  p(-8, 6, 13, 1, INK);
  p(-1, -6, 2, 2, INK);
  if (enemy) p(5, 3, 4, 1, INK);
  const blade = Math.round(18 * Math.abs(Math.cos(t * 30))) + 2;
  c.globalAlpha = 0.35;
  p(-20, -7, 41, 1, INK);
  c.globalAlpha = 1;
  p(-blade, -7, blade * 2 + 1, 1, INK);
  if (Math.sin(t * 40) > 0) p(-20, -10, 1, 7, INK);
  else p(-23, -7, 7, 1, INK);
}

/** A small attack drone, its rotors blurring and a red light blinking. */
export function drawDrone(c: Ctx, x: number, y: number, t: number, hit: boolean) {
  const p = (a: number, b: number, w: number, h: number, color: string) => {
    c.fillStyle = color;
    c.fillRect(x + a, y + b, w, h);
  };
  p(-5, -2, 10, 4, INK);
  p(-4, -1, 8, 2, hit ? "#c8ccd8" : "#4a5064");
  p(-4, -1, 8, 1, hit ? "#ffffff" : "#6a7288");
  p(-1, 2, 3, 2, INK);
  p(0, 3, 1, 1, "#ff3b3b");
  p(-8, -2, 3, 1, INK);
  p(5, -2, 3, 1, INK);
  const blur = Math.round(3 * Math.abs(Math.cos(t * 40))) + 1;
  c.globalAlpha = 0.6;
  p(-7 - blur, -4, blur * 2 + 1, 1, INK);
  p(6 - blur, -4, blur * 2 + 1, 1, INK);
  c.globalAlpha = 1;
  p(-7, -3, 1, 1, INK);
  p(6, -3, 1, 1, INK);
  if (Math.floor(t * 3) % 2) p(3, -1, 1, 1, "#ff3b3b");
}

const SIDE = {
  enemy: { body: "#5a6248", hi: "#7a8462", dark: "#3a4030", track: "#24242a" },
  ally: { body: "#5a7a9a", hi: "#8aaac8", dark: "#3a5068", track: "#20242c" },
};
const star = (c: Ctx, x: number, y: number) => {
  c.fillStyle = "#f4f0e8";
  c.fillRect(x - 1, y, 3, 1);
  c.fillRect(x, y - 1, 1, 3);
};
/** Draw in a vehicle's own frame, facing left like the enemy's; `flip` faces it right. */
function framed(c: Ctx, x: number, flip: boolean, fn: () => void) {
  c.save();
  c.translate(x, 0);
  if (flip) c.scale(-1, 1);
  fn();
  c.restore();
}

export type PlaneType = "bomber" | "fighter" | "attacker" | "transport" | "heavy" | "stealth" | "dive" | "rocketjet";
/** Aircraft of every type; enemy ones fly left, allied ones right. */
export function drawPlane(c: Ctx, x: number, y: number, type: PlaneType, ally: boolean, t: number) {
  const P = SIDE[ally ? "ally" : "enemy"];
  const body = ally ? P.body : "#4a5060";
  const hi = ally ? P.hi : "#6a7080";
  framed(c, x, ally, () => {
    if (type === "heavy") {
      // Glazed nose, four engines under a long wing, twin tail
      hull(c, -38, y - 4, 76, 8, body, hi);
      hull(c, -40, y - 2, 3, 5, body);
      c.fillStyle = "#8fd3ff";
      c.fillRect(-39, y - 2, 3, 2);
      c.fillRect(-34, y - 4, 4, 1);
      hull(c, -16, y - 1, 36, 2, P.dark);
      for (const ex of [-12, -3, 8, 17]) {
        hull(c, ex, y + 2, 5, 3, "#3a3f4f");
        const k = Math.abs(Math.round(Math.sin(t * 46 + ex) * 3));
        c.fillStyle = INK;
        c.fillRect(ex - 1, y + 3 - k, 1, k * 2 + 1);
      }
      for (const tx of [32, 36]) hull(c, tx, y - 14, 3, 10, body);
      hull(c, 28, y - 6, 14, 2, P.dark);
      c.fillStyle = INK;
      for (const gx of [-22, 4]) c.fillRect(gx, y + 4, 1, 3);
      if (ally) star(c, -4, y - 1);
      return;
    }
    if (type === "stealth") {
      // A flying wing with a low cockpit hump and a sawtooth trailing edge
      const skin = ally ? "#2e3c52" : "#22242c";
      const edge = ally ? "#4a5c78" : "#3a3e4a";
      hull(c, -26, y - 1, 52, 3, skin, edge);
      hull(c, -12, y - 4, 16, 3, skin, edge);
      c.fillStyle = "#4a6a8a";
      c.fillRect(-9, y - 3, 5, 1);
      c.fillStyle = skin;
      for (let k = 0; k < 6; k++) c.fillRect(6 + k * 4, y + 2, 2, k % 2 ? 2 : 1);
      // No afterburner, just a shimmer at the exhausts
      if (Math.floor(t * 12) % 2) {
        c.fillStyle = "#6a7080";
        c.fillRect(20, y - 2, 2, 1);
      }
      return;
    }
    if (type === "dive") {
      // Propeller, long canopy, gull wings, fixed wheels
      hull(c, -15, y - 2, 30, 5, body, hi);
      hull(c, -17, y - 1, 2, 3, "#3a3f4f");
      const k = Math.abs(Math.round(Math.sin(t * 60) * 4));
      c.fillStyle = INK;
      c.fillRect(-19, y + 1 - k, 1, k * 2 + 1);
      c.fillStyle = "#8fd3ff";
      c.fillRect(-9, y - 4, 10, 2);
      c.fillStyle = INK;
      c.fillRect(-10, y - 5, 12, 1);
      for (let n = 0; n < 4; n++) c.fillRect(-6 + n * 3, y + 3 + Math.min(n, 3 - n), 3, 1);
      hull(c, -6, y + 5, 3, 3, P.dark);
      hull(c, 4, y + 5, 3, 3, P.dark);
      hull(c, 12, y - 7, 3, 5, body);
      hull(c, 10, y - 2, 8, 2, P.dark);
      if (ally) star(c, 2, y);
      return;
    }
    if (type === "rocketjet") {
      // A rocket pod under each wing, twin tails
      hull(c, -16, y - 2, 32, 5, body, hi);
      c.fillStyle = INK;
      for (let k = 0; k < 4; k++) c.fillRect(-1 + k, y + 2 + k, 9, 1);
      c.fillStyle = P.dark;
      for (let k = 0; k < 3; k++) c.fillRect(k, y + 2 + k, 7, 1);
      for (const px of [-8, 3]) {
        hull(c, px, y + 5, 7, 2, "#3a3f4f");
        c.fillStyle = "#c8302a";
        c.fillRect(px - 1, y + 5, 1, 2);
      }
      hull(c, 10, y - 8, 3, 6, body);
      hull(c, 13, y - 6, 2, 4, body);
      c.fillStyle = "#8fd3ff";
      c.fillRect(-12, y - 3, 4, 1);
      c.fillStyle = Math.floor(t * 30) % 2 ? "#ffe27a" : "#ff8a1a";
      c.fillRect(16, y - 1, 2, 2);
      if (ally) star(c, 0, y);
      return;
    }
    if (type === "transport") {
      // High wing with four props under it, tall tail
      hull(c, -32, y - 4, 62, 9, body, hi);
      hull(c, -34, y - 2, 4, 5, body);
      hull(c, -10, y - 8, 26, 3, P.dark);
      for (const ex of [-6, 2, 8, 14]) {
        hull(c, ex, y - 6, 3, 3, "#3a3f4f");
        const k = Math.abs(Math.round(Math.sin(t * 50 + ex) * 3));
        c.fillStyle = INK;
        c.fillRect(ex, y - 6 - k, 1, k * 2 + 1);
      }
      hull(c, 24, y - 15, 5, 11, body);
      hull(c, 20, y - 5, 12, 2, P.dark);
      c.fillStyle = "#8fd3ff";
      c.fillRect(-31, y - 3, 4, 2);
      c.fillStyle = INK;
      c.fillRect(-20, y + 6, 1, 2);
      c.fillRect(10, y + 6, 1, 2);
    } else if (type === "bomber") {
      hull(c, -26, y - 3, 52, 6, body, hi);
      c.fillStyle = INK;
      for (let k = 0; k < 7; k++) c.fillRect(-6 + k, y - 3 - k, 18, 1);
      for (let k = 0; k < 4; k++) c.fillRect(-4 + k, y + 3 + k, 14, 1);
      c.fillStyle = body;
      for (let k = 0; k < 6; k++) c.fillRect(-5 + k, y - 3 - k, 16, 1);
      for (const ex of [0, 6]) hull(c, ex, y + 2, 4, 2, P.dark);
      hull(c, 22, y - 9, 4, 6, body);
      c.fillStyle = "#8fd3ff";
      c.fillRect(-25, y - 2, 3, 2);
    } else if (type === "fighter") {
      hull(c, -14, y - 2, 28, 4, body, hi);
      c.fillStyle = INK;
      for (let k = 0; k < 6; k++) c.fillRect(-2 + k, y + 1 + k, 8, 1);
      c.fillStyle = body;
      for (let k = 0; k < 5; k++) c.fillRect(-1 + k, y + 1 + k, 6, 1);
      hull(c, 10, y - 7, 3, 5, body);
      c.fillStyle = "#8fd3ff";
      c.fillRect(-10, y - 3, 4, 1);
      c.fillStyle = INK;
      c.fillRect(-16, y, 3, 1);
    } else {
      hull(c, -16, y - 2, 30, 5, body, hi);
      hull(c, -6, y - 1, 12, 2, P.dark);
      c.fillStyle = INK;
      c.fillRect(-4, y + 3, 1, 3);
      c.fillRect(3, y + 3, 1, 3);
      hull(c, 6, y - 5, 6, 3, P.dark);
      hull(c, 12, y - 8, 3, 6, body);
      c.fillStyle = "#8fd3ff";
      c.fillRect(-12, y - 3, 3, 1);
    }
    // Afterburner
    c.fillStyle = Math.floor(t * 30) % 2 ? "#ffe27a" : "#ff8a1a";
    c.fillRect(type === "bomber" ? 26 : type === "fighter" ? 14 : 15, y - 1, 2, 2);
    if (ally) star(c, 0, y);
  });
}

/* ---------------------------------------------------------------- bosses and allies (art.ts), unchanged */

/** The boss gunship: twice the size, twin rotors, rocket pods and a chin gun. Faces left. */
export function drawGunship(c: Ctx, x: number, y: number, t: number, hit: boolean) {
  const p = painter(c, x, y, true);
  const body = hit ? "#8a8a9a" : "#2e3442";
  p(-44, -10, 4, 10, "#1e222c");
  p(-42, -3, 26, 4, "#1e222c");
  p(-18, -9, 40, 18, INK);
  p(-17, -8, 38, 16, body);
  p(-17, -8, 38, 2, "#4a5264");
  p(-17, 4, 38, 2, "#1a1e28");
  p(-12, -2, 30, 2, "#c8302a");
  p(12, -6, 8, 6, "#ff8a6a");
  p(13, -6, 3, 2, "#ffd0c0");
  p(-6, 8, 22, 3, INK);
  for (const k of [-2, 10]) {
    p(k, 9, 6, 4, "#3a4050");
    p(k + 6, 10, 2, 2, "#c8302a");
  }
  p(18, 8, 6, 2, INK);
  p(0, -13, 3, 4, INK);
  const blade = Math.round(34 * Math.abs(Math.cos(t * 24))) + 4;
  c.globalAlpha = 0.3;
  p(-36, -14, 76, 1, INK);
  c.globalAlpha = 1;
  p(1 - blade, -14, blade * 2, 2, INK);
  if (Math.sin(t * 40) > 0) p(-43, -18, 2, 12, INK);
  else p(-48, -13, 12, 2, INK);
}

export function drawTank(c: Ctx, x: number, y: number, anim: number, aim: number, hit: boolean) {
  const hull = hit ? "#9a9a8a" : "#4a5230";
  const dark = "#2e3420";
  const p = (a: number, b: number, w: number, h: number, color: string) => {
    c.fillStyle = color;
    c.fillRect(x + a, y + b, w, h);
  };
  // Treads
  p(-30, -12, 60, 12, INK);
  p(-29, -11, 58, 10, "#2a2a28");
  for (let k = 0; k < 9; k++) {
    const wx = -25 + k * 6 + (Math.floor(anim * 4) % 2 ? 1 : 0);
    p(wx, -9, 4, 6, "#4a4a44");
  }
  // Hull
  p(-28, -22, 56, 11, INK);
  p(-27, -21, 54, 9, hull);
  p(-27, -21, 54, 2, mix(hull, "#ffffff", 0.2));
  p(-20, -16, 6, 3, dark);
  p(10, -16, 6, 3, dark);
  // Turret and cannon; the cannon follows `aim` but stays in the left half
  p(-14, -31, 26, 10, INK);
  p(-13, -30, 24, 8, hull);
  p(-13, -30, 24, 2, mix(hull, "#ffffff", 0.25));
  p(4, -34, 6, 4, dark);
  const a = Math.max(Math.PI * 0.75, Math.min(Math.PI * 1.15, aim < 0 ? aim + Math.PI * 2 : aim));
  for (let k = 0; k < 28; k++) {
    const bx = Math.round(-10 + Math.cos(a) * k);
    const by = Math.round(-26 + Math.sin(a) * k);
    p(bx, by - 1, 1, 3, INK);
    p(bx, by, 1, 1, "#3a3a34");
  }
  p(-26, -22, 8, 2, "#c8302a");
  // Drive sprockets, hull bolts, a jerrycan, the commander's hatch and MG, smoke dischargers, an aerial
  p(-28, -9, 3, 5, "#5a5a52");
  p(25, -9, 3, 5, "#5a5a52");
  for (let k = -24; k < 26; k += 7) p(k, -13, 1, 1, dark);
  p(18, -20, 5, 6, INK);
  p(19, -19, 3, 4, "#5a6a3a");
  p(-5, -34, 7, 3, INK);
  p(-4, -33, 5, 2, hull);
  p(-9, -34, 5, 1, INK);
  p(8, -31, 3, 2, dark);
  p(8, -45, 1, 11, INK);
}

/** The walker boss: two big stomping legs, a cockpit with a red visor, a gun arm and a rocket pod. Faces left. */
export function drawMech(c: Ctx, x: number, y: number, anim: number, aim: number, hit: boolean, t: number) {
  const metal = hit ? "#a0a4b0" : "#5a6070";
  const dark = "#2e323e";
  const p = (a: number, b: number, w: number, h: number, color: string) => {
    c.fillStyle = color;
    c.fillRect(x + a, y + b, w, h);
  };
  // Legs: each lifts in turn
  for (const side of [0, 1]) {
    const phase = anim * Math.PI + side * Math.PI;
    const lift = Math.max(0, Math.sin(phase)) * 6;
    const fx = -6 + side * 12 + Math.round(Math.cos(phase) * 6);
    const hip = { x: -4 + side * 8, y: -34 };
    const foot = { x: fx, y: -lift };
    const knee = { x: Math.round((hip.x + foot.x) / 2) - 6, y: -18 - Math.round(lift / 2) };
    for (const [a, b] of [
      [hip, knee],
      [knee, foot],
    ] as const) {
      const steps = Math.max(Math.abs(b.x - a.x), Math.abs(b.y - a.y));
      for (let k = 0; k <= steps; k++) {
        const u = k / steps;
        p(Math.round(a.x + (b.x - a.x) * u) - 2, Math.round(a.y + (b.y - a.y) * u) - 2, 5, 5, INK);
      }
      for (let k = 0; k <= steps; k++) {
        const u = k / steps;
        p(Math.round(a.x + (b.x - a.x) * u) - 1, Math.round(a.y + (b.y - a.y) * u) - 1, 3, 3, side ? metal : dark);
      }
    }
    p(foot.x - 6, foot.y - 3, 12, 3, INK);
    p(foot.x - 5, foot.y - 2, 10, 2, metal);
  }
  // Body
  p(-17, -58, 34, 26, INK);
  p(-16, -57, 32, 24, metal);
  p(-16, -57, 32, 3, mix(metal, "#ffffff", 0.25));
  p(-16, -38, 32, 2, dark);
  p(-14, -52, 12, 5, INK);
  p(-13, -51, 10, 3, Math.sin(t * 6) > 0 ? "#ff3b3b" : "#c82a2a");
  p(4, -50, 10, 8, dark);
  p(6, -48, 2, 2, "#ffcc33");
  p(10, -48, 2, 2, "#ffcc33");
  // Rocket pod on top, the aiming gun arm in front
  p(-8, -64, 18, 7, INK);
  p(-7, -63, 16, 5, dark);
  for (let k = 0; k < 4; k++) p(-6 + k * 4, -62, 2, 2, "#c8302a");
  const a = Math.max(Math.PI * 0.7, Math.min(Math.PI * 1.2, aim < 0 ? aim + Math.PI * 2 : aim));
  for (let k = 0; k < 22; k++) {
    const bx = Math.round(-16 + Math.cos(a) * k);
    const by = Math.round(-40 + Math.sin(a) * k);
    p(bx, by - 1, 2, 4, INK);
    p(bx, by, 2, 2, "#3a3e4a");
  }
}

/** The allied scout car and main battle tank (the old `drawArmor`, art.ts:3538-3696, only those two kinds). Faces
 * right; `aim` is the gun's angle in the world. */
export function drawAllyArmor(c: Ctx, x: number, y: number, type: "scoutcar" | "mbt", anim: number, aim: number) {
  const P = SIDE.ally;
  const body = "#7a8aa0";
  const hi = "#a4b2c4";
  // An ally's frame is mirrored, so its aim in the world is mirrored into the frame too
  const a = Math.PI - aim;
  framed(c, x, true, () => {
    const small = type === "scoutcar";
    const len = small ? 32 : 40;
    const half = len >> 1;
    if (small) {
      hull(c, -half, y - 11, len, 7, body, hi);
      hull(c, -half + 4, y - 15, len - 12, 4, body, hi);
      c.fillStyle = "#8fd3ff";
      c.fillRect(-half + 6, y - 14, 4, 2);
      wheels(c, -half + 6, y - 3, 3, 10, 3, anim);
    } else {
      hull(c, -half, y - 7, len, 7, P.track);
      wheels(c, -half + 4, y - 3, 5, 8, 2, anim);
      hull(c, -half + 2, y - 12, len - 4, 5, body, hi);
    }
    const top = small ? y - 15 : y - 12;
    if (small) {
      hull(c, -3, top - 4, 8, 4, body, hi);
      barrel(c, -2, top - 2, a, 12, P.dark, 1);
    } else {
      hull(c, -8, top - 6, 18, 6, body, hi);
      barrel(c, -6, top - 3, a, 20, P.dark, 2);
    }
    star(c, 4, y - 9);
    // The blue marker on the back
    c.fillStyle = "#3b8bff";
    c.fillRect(half - 3, top + 1, 2, 2);
  });
}

/* ---------------------------------------------------------------- art sets */

/** Darken what's painted so far, keeping its outline: the charred pose of a wreck. */
export function char(c: Ctx, w: number, h: number): void {
  c.save();
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.globalCompositeOperation = "source-atop";
  c.fillStyle = "rgba(18, 14, 18, 0.7)";
  c.fillRect(0, 0, w, h);
  c.restore();
}

/** Wheel or track frames per set. */
export const WHEEL_FRAMES = 4;
/** The light tank's turret angles (facing right: level, then raised). */
export const TANK_AIMS = [0, -0.3, -0.6] as const;
/** Pose counts: the live poses, then one charred pose at the end. */
export const JEEP_POSES = WHEEL_FRAMES;
export const TRUCK_POSES = WHEEL_FRAMES * 2;
export const TANK_POSES = WHEEL_FRAMES * TANK_AIMS.length * 2;

/** Rotor frames: the helicopter's blades and tail rotor, and the drone's blur. */
export const ROTOR_FRAMES = 4;
export const DRONE_FRAMES = 2;
/** The jets of the bombing runs, and their canvases: width, height. */
export const JETS = [
  "bomber",
  "fighter",
  "attacker",
  "heavy",
  "dive",
  "rocketjet",
] as const satisfies readonly PlaneType[];
export type JetType = (typeof JETS)[number];
const JET_SIZE: Record<JetType, [number, number]> = {
  bomber: [60, 22],
  fighter: [44, 22],
  attacker: [44, 22],
  heavy: [90, 28],
  dive: [44, 22],
  rocketjet: [44, 22],
};
export const jetArt = (type: JetType) => `vehicle.jet.${type}`;
/** Boss and ally poses: tread or walk frames × gun angles (raised above level, facing right), then extras. */
export const SIEGE_TREADS = 2;
export const SIEGE_AIMS = [0, 0.2, 0.4] as const;
export const SIEGE_WRECK = SIEGE_TREADS * SIEGE_AIMS.length;
export const MECH_STEPS = 6;
export const MECH_AIMS = [0, 0.25, 0.5] as const;
/** After the walk × aim poses: two buckling, then the wreck. */
export const MECH_BUCKLE = MECH_STEPS * MECH_AIMS.length;
export const MECH_WRECK = MECH_BUCKLE + 2;
export const GUNSHIP_WRECK = ROTOR_FRAMES;
export const ALLY_AIMS = [0, 0.3] as const;
export const ALLY_WRECK = WHEEL_FRAMES * ALLY_AIMS.length;

export const jeepArt = (look: Backdrop) => `vehicle.jeep.${look}`;
export const truckArt = (look: Backdrop) => `vehicle.truck.${look}`;

/** The jeep and the truck in a theme's colours (painted on first use), and the tank. */
export function registerVehicleArt(content: Content, looks: readonly Backdrop[]): void {
  for (const look of looks) {
    registerDetailedArt(content, jeepArt(look), {
      w: 36,
      h: 25,
      ox: 18,
      oy: 23,
      poses: JEEP_POSES + 1,
      paint: (c, pose) => {
        c.scale(-1, 1);
        drawJeep(c, 0, 0, ((pose % WHEEL_FRAMES) * Math.PI) / 4, look, 0);
        if (pose === JEEP_POSES) char(c, 36, 25);
      },
    });
    registerDetailedArt(content, truckArt(look), {
      w: 50,
      h: 30,
      ox: 25,
      oy: 28,
      poses: TRUCK_POSES + 1,
      paint: (c, pose) => {
        c.scale(-1, 1);
        const open = pose >= WHEEL_FRAMES && pose < TRUCK_POSES;
        drawTruck(c, 0, 0, ((pose % WHEEL_FRAMES) * Math.PI) / 4, look, open);
        if (pose === TRUCK_POSES) char(c, 50, 30);
      },
    });
  }
  // Pose = wheel frame + aim × frames, the second half the darker medium tank; then the wreck
  registerDetailedArt(content, "vehicle.tank", {
    w: 46,
    h: 30,
    ox: 23,
    oy: 28,
    poses: TANK_POSES + 1,
    paint: (c, pose) => {
      const k = pose % (WHEEL_FRAMES * TANK_AIMS.length);
      const aim = TANK_AIMS[Math.floor(k / WHEEL_FRAMES)];
      drawLightTank(c, 0, 0, ((k % WHEEL_FRAMES) * Math.PI) / 2, pose === TANK_POSES ? 0 : aim, false);
      if (pose >= WHEEL_FRAMES * TANK_AIMS.length && pose < TANK_POSES) {
        c.save();
        c.setTransform(1, 0, 0, 1, 0, 0);
        c.globalCompositeOperation = "source-atop";
        c.fillStyle = "rgba(30, 34, 40, 0.45)";
        c.fillRect(0, 0, 46, 30);
        c.restore();
      }
      if (pose === TANK_POSES) char(c, 46, 30);
    },
  });
  // The helicopter faces right as painted; its frames turn the rotors, a charred one last
  registerDetailedArt(content, "vehicle.heli", {
    w: 48,
    h: 20,
    ox: 24,
    oy: 19,
    poses: ROTOR_FRAMES + 1,
    paint: (c, pose) => {
      drawHeli(c, 0, -8, ((pose % ROTOR_FRAMES) * Math.PI) / 4 / 30, true);
      if (pose === ROTOR_FRAMES) char(c, 48, 20);
    },
  });
  registerDetailedArt(content, "vehicle.drone", {
    w: 24,
    h: 10,
    ox: 12,
    oy: 9,
    poses: DRONE_FRAMES,
    paint: (c, pose) => drawDrone(c, 0, -5, (pose * Math.PI) / 80, false),
  });
  // Jets face left as painted: mirrored to face right; two afterburner frames, a charred one last
  for (const type of JETS) {
    const [w, h] = JET_SIZE[type];
    registerDetailedArt(content, jetArt(type), {
      w,
      h,
      ox: w / 2,
      oy: h - 1,
      poses: 3,
      paint: (c, pose) => {
        c.scale(-1, 1);
        drawPlane(c, 0, -10, type, false, pose === 1 ? 1 / 30 : 0);
        if (pose === 2) char(c, w, h);
      },
    });
  }
  // The bosses, all painted facing left: mirrored to face right
  registerDetailedArt(content, "boss.tank", {
    w: 64,
    h: 40,
    ox: 32,
    oy: 39,
    poses: SIEGE_WRECK + 1,
    paint: (c, pose) => {
      c.scale(-1, 1);
      const k = pose % SIEGE_WRECK;
      drawTank(c, 0, 0, (k % SIEGE_TREADS) * 0.25, Math.PI + SIEGE_AIMS[Math.floor(k / SIEGE_TREADS)], false);
      if (pose === SIEGE_WRECK) char(c, 64, 40);
    },
  });
  registerDetailedArt(content, "boss.mech", {
    w: 84,
    h: 68,
    ox: 42,
    oy: 66,
    poses: MECH_WRECK + 1,
    paint: (c, pose) => {
      c.scale(-1, 1);
      if (pose >= MECH_BUCKLE) {
        // Buckling: it sinks into its knees, 6 px then 12
        drawMech(c, 0, pose === MECH_WRECK ? 12 : (pose - MECH_BUCKLE + 1) * 6, 0, Math.PI, false, 0.3);
        if (pose === MECH_WRECK) char(c, 84, 68);
        return;
      }
      const k = pose % MECH_STEPS;
      drawMech(c, 0, 0, (k * 2) / MECH_STEPS, Math.PI + MECH_AIMS[Math.floor(pose / MECH_STEPS)], false, 0.3);
    },
  });
  registerDetailedArt(content, "boss.gunship", {
    w: 100,
    h: 34,
    ox: 50,
    oy: 33,
    poses: GUNSHIP_WRECK + 1,
    paint: (c, pose) => {
      c.scale(-1, 1);
      drawGunship(c, 0, -13, ((pose % ROTOR_FRAMES) * Math.PI) / 4 / 24, false);
      if (pose === GUNSHIP_WRECK) char(c, 100, 34);
    },
  });
  // The allies face right as painted
  for (const [type, w, h] of [
    ["scoutcar", 40, 24],
    ["mbt", 50, 26],
  ] as const)
    registerDetailedArt(content, `ally.${type}`, {
      w,
      h,
      ox: w / 2,
      oy: h - 2,
      poses: ALLY_WRECK + 1,
      paint: (c, pose) => {
        const k = pose % ALLY_WRECK;
        drawAllyArmor(c, 0, 0, type, ((k % WHEEL_FRAMES) * Math.PI) / 2, -ALLY_AIMS[Math.floor(k / WHEEL_FRAMES)]);
        if (pose === ALLY_WRECK) char(c, w, h);
      },
    });
}
