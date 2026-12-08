/**
 * The war in the distance, all new art: far aircraft as silhouettes (a fighter, a bomber, a helicopter, a transport),
 * a flak burst in four frames from flash to fading puff, a searchlight's beam, and a fire's glow on the horizon. For
 * the battle along the horizon: a smoke puff in four sizes (tinted per use), a ground blast in six frames from flash
 * to drifting smoke, a paratrooper under his canopy, and a tracer dash.
 */
import type { Content } from "../game/content";
import { registerShapeArt } from "./index";

type Ctx = CanvasRenderingContext2D;

export const FAR_PLANES = 4;
export const FLAK_FRAMES = 4;
export const PUFFS = 4;
export const BOOM_FRAMES = 6;

const SIL = "#343c4a";

function farPlane(c: Ctx, pose: number): void {
  c.fillStyle = SIL;
  switch (pose) {
    case 0:
      // A fighter: swept wings, a tall fin
      c.fillRect(-6, 0, 12, 1);
      c.fillRect(-1, 1, 4, 1);
      c.fillRect(-6, -2, 1, 2);
      c.fillRect(5, 0, 2, 1);
      break;
    case 1:
      // A bomber: long, broad wings, four engines
      c.fillRect(-9, 0, 18, 2);
      c.fillRect(-3, -1, 6, 1);
      c.fillRect(-3, 2, 7, 1);
      c.fillRect(-9, -2, 2, 2);
      c.fillStyle = "#4a5262";
      c.fillRect(-1, 2, 1, 1);
      c.fillRect(2, 2, 1, 1);
      break;
    case 2:
      // A helicopter: body, tail boom, the rotor's blur
      c.fillRect(-2, 0, 5, 3);
      c.fillRect(-7, 1, 5, 1);
      c.fillRect(-8, 0, 1, 2);
      c.fillStyle = "#56606e";
      c.fillRect(-6, -1, 12, 1);
      break;
    default:
      // A transport: a fat body, straight wings, a high tail
      c.fillRect(-8, 0, 16, 2);
      c.fillRect(-2, -1, 7, 1);
      c.fillRect(-8, -3, 2, 3);
      c.fillRect(7, 1, 2, 1);
  }
}

function flak(c: Ctx, frame: number): void {
  if (frame === 0) {
    c.fillStyle = "#fff4c0";
    c.fillRect(-1, -1, 3, 3);
    c.fillStyle = "#ffb020";
    c.fillRect(-2, 0, 5, 1);
    c.fillRect(0, -2, 1, 5);
    return;
  }
  const r = frame + 1;
  c.globalAlpha = 1 - frame * 0.22;
  c.fillStyle = "#2a2a30";
  for (let y = -r; y <= r; y++)
    for (let x = -r; x <= r; x++)
      if (x * x + y * y <= r * r + 0.5 && ((x + y + frame) & 3) !== 0) c.fillRect(x, y, 1, 1);
  c.fillStyle = "#4a4a52";
  c.fillRect(-1, -r, 2, 1);
  c.globalAlpha = 1;
}

/** A searchlight's beam, pointing right from its pivot, widening and fading. */
function beam(c: Ctx): void {
  for (let x = 0; x < 240; x++) {
    const w = 1 + Math.floor(x / 14);
    c.fillStyle = `rgba(255, 246, 200, ${(0.32 * (1 - x / 240)).toFixed(3)})`;
    c.fillRect(x, -w, 1, w * 2 + 1);
  }
}

/** A fire's glow over the horizon: a soft orange dome. */
function glow(c: Ctx): void {
  for (let y = -24; y <= 0; y++)
    for (let x = -48; x <= 48; x++) {
      const d = (x * x) / (48 * 48) + (y * y) / (24 * 24);
      if (d > 1) continue;
      c.fillStyle = `rgba(255, 120, 40, ${((1 - d) * 0.35).toFixed(3)})`;
      c.fillRect(x, y, 1, 1);
    }
}

/** A soft puff of smoke, dithered at the edge: white, so a tint gives it its colour and fade. */
function puff(c: Ctx, pose: number): void {
  const r = 3 + pose * 2;
  for (let y = -r; y <= r; y++)
    for (let x = -r; x <= r; x++) {
      const d = (x * x + y * y) / (r * r);
      if (d > 1 || (d > 0.6 && ((x ^ y) & 1) === 1)) continue;
      // Lit from above: the top of the puff a little paler
      const v = y < -r / 3 ? 255 : y > r / 3 ? 196 : 228;
      c.fillStyle = `rgb(${v}, ${v}, ${v})`;
      c.fillRect(x, y, 1, 1);
    }
}

/** A ground blast on the horizon: a white flash, a fireball climbing on its stem, then dark smoke spreading. */
function boom(c: Ctx, frame: number): void {
  const fire = ["#fff4c0", "#ffd060", "#ff8a20", "#d0501a", "#5a4038", "#3a3438"][frame];
  const r = [3, 5, 6, 7, 8, 9][frame];
  const lift = [0, 2, 5, 8, 11, 14][frame];
  // The stem, until the smoke has spread and drifted off it
  if (frame > 0 && frame < 4) {
    c.fillStyle = frame < 4 ? "#a04a1a" : "#3a3438";
    c.fillRect(-1, -lift, 3, lift);
  }
  for (let y = -r; y <= r; y++)
    for (let x = -r - 2; x <= r + 2; x++) {
      // The smoke spreads flat and lumpy as it cools
      const flat = frame > 3 ? 1.6 : 1;
      const d =
        (x * x) / ((r + 2) * (r + 2)) + (y * y * flat * flat) / (r * r) - (frame > 3 ? 0.25 * Math.sin(x * 0.9) : 0);
      if (d > 1 || (frame > 3 && d > 0.55 && ((x + y + frame) & 1) === 1)) continue;
      c.fillStyle = d < 0.25 && frame < 4 ? "#fff0a0" : fire;
      c.fillRect(x, y - lift - Math.floor(r / 2), 1, 1);
    }
  // Debris thrown out on the first frames
  if (frame < 3) {
    c.fillStyle = "#2a2428";
    for (const [dx, dy] of [
      [-6, -6],
      [5, -8],
      [-3, -11],
      [7, -3],
    ])
      c.fillRect(dx * (frame + 1) * 0.5, dy * (frame + 1) * 0.5 - 2, 1, 1);
  }
}

/** A paratrooper drifting down under a domed canopy. */
function chute(c: Ctx): void {
  c.fillStyle = "#c8c4b0";
  c.fillRect(-3, -9, 7, 1);
  c.fillRect(-4, -8, 9, 2);
  c.fillStyle = "#8a8670";
  c.fillRect(-4, -6, 9, 1);
  c.fillStyle = "#5a5a56";
  c.fillRect(-4, -5, 1, 1);
  c.fillRect(4, -5, 1, 1);
  c.fillRect(-3, -4, 1, 1);
  c.fillRect(3, -4, 1, 1);
  c.fillStyle = SIL;
  c.fillRect(0, -3, 1, 3);
  c.fillRect(-1, -2, 3, 1);
}

/** A tracer round: a bright dash pointing right, rotated to its heading. */
function dash(c: Ctx): void {
  c.fillStyle = "#ffe8a0";
  c.fillRect(-2, 0, 4, 1);
  c.fillStyle = "#ffffff";
  c.fillRect(1, 0, 1, 1);
}

export function registerDistantArt(content: Content): void {
  registerShapeArt(content, "sky.puff", { w: 19, h: 19, ox: 9, oy: 9, poses: PUFFS, paint: puff });
  registerShapeArt(content, "sky.boom", { w: 23, h: 34, ox: 11, oy: 30, poses: BOOM_FRAMES, paint: boom });
  registerShapeArt(content, "sky.chute", { w: 11, h: 10, ox: 5, oy: 9, paint: chute });
  registerShapeArt(content, "sky.dash", { w: 5, h: 1, ox: 2, oy: 0, paint: dash });
  registerShapeArt(content, "sky.plane", { w: 22, h: 8, ox: 11, oy: 4, poses: FAR_PLANES, paint: farPlane });
  registerShapeArt(content, "sky.flak", { w: 12, h: 12, ox: 6, oy: 6, poses: FLAK_FRAMES, paint: flak });
  registerShapeArt(content, "sky.beam", { w: 240, h: 36, ox: 0, oy: 18, paint: beam });
  registerShapeArt(content, "sky.glow", { w: 98, h: 26, ox: 49, oy: 25, paint: glow });
}
