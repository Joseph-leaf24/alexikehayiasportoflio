/**
 * The artillery's art: the old gun emplacements (`drawEmplacement`, art.ts:4362), drawn larger and in more detail.
 * Four pieces dug in behind sandbags: a field howitzer on its wheeled carriage, a rocket pod's tilting launch box,
 * a twin flak gun and a SAM site's missile rail. Each set faces right, pivoted at the gun's feet: per barrel angle a
 * resting pose and a recoiled one, then a charred wreck.
 */
import type { Content } from "../game/content";
import { registerDetailedArt } from "./index";
import { disc, INK } from "./sprites";
import { barrel, char, hull } from "./vehicles";

type Ctx = CanvasRenderingContext2D;

export const GUN_KINDS = ["howitzer", "rocketpod", "flakgun", "samsite"] as const;
export type GunKind = (typeof GUN_KINDS)[number];
/** The barrel angles each set is painted at, facing right (negative is up). */
export const GUN_AIMS = [-0.3, -0.6, -0.95] as const;
/** Poses per set: each aim resting and recoiled, then the wreck. */
export const GUN_WRECK = GUN_AIMS.length * 2;
export const gunArt = (kind: GunKind) => `vehicle.gun.${kind}`;

const W = 60;
const H = 40;
const OX = 28;
const OY = 37;

const METAL = "#5a6248";
const METAL_HI = "#7a8462";
const STEEL = "#3a3f4f";

/** Two rows of sandbags round the front of the pit. */
function sandbags(c: Ctx): void {
  for (let k = 4; k <= 22; k += 6) hull(c, k, -5, 6, 4, "#b8a26c", "#d8c890");
  for (let k = 7; k <= 19; k += 6) hull(c, k, -9, 6, 4, "#c4ae78", "#e0d29c");
  for (let k = -24; k <= -12; k += 6) hull(c, k, -5, 6, 4, "#b8a26c", "#d8c890");
}

/** A spoked wheel. */
function wheel(c: Ctx, x: number, y: number, r: number): void {
  c.fillStyle = INK;
  disc(c, x, y, r + 1);
  c.fillStyle = "#26262e";
  disc(c, x, y, r);
  c.fillStyle = "#4a4a54";
  for (let k = 0; k < 4; k++) {
    const a = (k * Math.PI) / 4;
    for (let d = 1; d < r; d++) {
      c.fillRect(Math.round(x + Math.cos(a) * d), Math.round(y + Math.sin(a) * d), 1, 1);
      c.fillRect(Math.round(x - Math.cos(a) * d), Math.round(y - Math.sin(a) * d), 1, 1);
    }
  }
  c.fillStyle = "#8a8a94";
  c.fillRect(x - 1, y - 1, 2, 2);
}

/** A field howitzer: split trail legs, a big wheel, a gun shield, and a long barrel with a muzzle brake. */
function howitzer(c: Ctx, aim: number, recoil: number): void {
  barrel(c, 0, -7, Math.PI - 0.22, 24, "#4a5040", 2);
  barrel(c, -2, -6, Math.PI - 0.12, 22, "#3e4436", 2);
  hull(c, -27, -3, 5, 3, STEEL);
  const back = recoil * 7;
  const bx = -Math.cos(aim) * back,
    by = -Math.sin(aim) * back;
  // Recoil cylinder under the barrel, then the barrel and its muzzle brake
  barrel(c, bx - 4, by - 12, aim, 18, "#4a5040", 3);
  barrel(c, bx - 6, by - 15, aim, 34, STEEL, 3);
  const tx = bx - 6 + Math.cos(aim) * 33,
    ty = by - 15 + Math.sin(aim) * 33;
  hull(c, Math.round(tx) - 2, Math.round(ty) - 2, 5, 6, "#2a2e3a", "#5d6578");
  hull(c, -9, -18, 12, 7, METAL, METAL_HI);
  // The shield, with a sight slit
  hull(c, 4, -24, 4, 16, METAL, METAL_HI);
  c.fillStyle = INK;
  c.fillRect(5, -21, 2, 2);
  wheel(c, 0, -6, 6);
  sandbags(c);
  if (recoil > 0) {
    c.fillStyle = "#ffe27a";
    c.fillRect(Math.round(tx) + 2, Math.round(ty) - 2, 3, 3);
  }
}

/** A rocket pod: a wheeled base under a launch box of twelve tubes that tilts to its aim. */
function rocketPod(c: Ctx, aim: number, recoil: number): void {
  hull(c, -20, -9, 36, 5, "#3a3a2e", "#5a5a48");
  wheel(c, -14, -4, 4);
  wheel(c, 8, -4, 4);
  hull(c, -6, -15, 8, 6, METAL, METAL_HI);
  c.save();
  c.translate(-2, -16);
  c.rotate(aim * 0.85);
  const back = recoil * 2;
  hull(c, -16 - back, -9, 32, 11, METAL, METAL_HI);
  c.fillStyle = "#454c38";
  c.fillRect(-15 - back, -4, 30, 1);
  for (let r = 0; r < 3; r++)
    for (let k = 0; k < 4; k++) {
      c.fillStyle = INK;
      c.fillRect(15 - back, -8 + r * 3 + (k & 1), 2, 2);
    }
  c.fillStyle = "#c8302a";
  for (let k = 0; k < 4; k++) c.fillRect(-12 - back + k * 6, -8, 2, 1);
  if (recoil > 0) {
    c.fillStyle = "#ffcc33";
    c.fillRect(17, -7, 3, 3);
    c.fillStyle = "#c8ced9";
    c.globalAlpha = 0.7;
    c.fillRect(-22, -6, 5, 4);
    c.globalAlpha = 1;
  }
  c.restore();
  sandbags(c);
}

/** A twin flak gun on a turning mount, with the gunner's seat and ready rounds. */
function flakGun(c: Ctx, aim: number, recoil: number): void {
  const a = Math.max(-1.35, aim * 1.45);
  hull(c, -12, -8, 24, 4, "#3a3a2e", "#5a5a48");
  hull(c, -6, -14, 12, 6, METAL, METAL_HI);
  hull(c, -10, -18, 4, 6, "#6a4a2a", "#8a6a40");
  const back = recoil * 4;
  for (const [dx, dy] of [
    [0, -18],
    [3, -15],
  ] as const)
    barrel(c, dx - Math.cos(a) * back, dy - Math.sin(a) * back, a, 26, STEEL, 2);
  hull(c, -3, -20, 8, 7, METAL, METAL_HI);
  // Ready rounds on the mount
  c.fillStyle = "#d8b048";
  for (let k = 0; k < 3; k++) c.fillRect(-8 + k * 2, -12, 1, 3);
  if (recoil > 0) {
    c.fillStyle = "#ffe27a";
    const tx = Math.cos(a) * 26,
      ty = -16 + Math.sin(a) * 26;
    c.fillRect(Math.round(tx) - 1, Math.round(ty) - 1, 3, 3);
  }
  sandbags(c);
}

/** A SAM site: a radar dish beside a rail of two missiles that tilts to its aim. */
function samSite(c: Ctx, aim: number, recoil: number): void {
  hull(c, -14, -8, 28, 4, "#3a3a2e", "#5a5a48");
  hull(c, -5, -14, 10, 6, METAL, METAL_HI);
  // The radar on its mast
  hull(c, -19, -22, 2, 14, STEEL);
  c.fillStyle = INK;
  c.fillRect(-25, -27, 12, 6);
  c.fillStyle = "#c8ced9";
  c.fillRect(-24, -26, 10, 4);
  c.fillStyle = "#8a92a0";
  c.fillRect(-24, -23, 10, 1);
  c.save();
  c.translate(0, -16);
  c.rotate(Math.max(-1.2, aim * 1.2));
  hull(c, -14, -1, 28, 3, STEEL, "#5d6578");
  // Recoiled: the top missile has gone
  for (const dy of recoil > 0 ? [-3] : [-7, -3]) {
    hull(c, -12, dy, 22, 3, "#d8dce4", "#f4f6fa");
    c.fillStyle = "#c8302a";
    c.fillRect(10, dy, 3, 3);
    c.fillStyle = "#3a3f4f";
    c.fillRect(-12, dy - 1, 2, 5);
  }
  c.restore();
  sandbags(c);
}

const PAINT: Record<GunKind, (c: Ctx, aim: number, recoil: number) => void> = {
  howitzer,
  rocketpod: rocketPod,
  flakgun: flakGun,
  samsite: samSite,
};

export function registerArtilleryArt(content: Content): void {
  for (const kind of GUN_KINDS)
    registerDetailedArt(content, gunArt(kind), {
      w: W,
      h: H,
      ox: OX,
      oy: OY,
      poses: GUN_WRECK + 1,
      paint: (c, pose) => {
        const wreck = pose === GUN_WRECK;
        const aim = wreck ? 0.15 : GUN_AIMS[pose >> 1];
        PAINT[kind](c, aim, wreck ? 0 : pose & 1);
        if (wreck) char(c, W, H);
      },
    });
}
