/**
 * The war in the distance, all new art: far aircraft as silhouettes (a fighter, a bomber, a helicopter, a transport),
 * a flak burst in four frames from flash to fading puff, a searchlight's beam, and a fire's glow on the horizon.
 */
import type { Content } from "../game/content";
import { registerShapeArt } from "./index";

type Ctx = CanvasRenderingContext2D;

export const FAR_PLANES = 4;
export const FLAK_FRAMES = 4;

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

export function registerDistantArt(content: Content): void {
  registerShapeArt(content, "sky.plane", { w: 22, h: 8, ox: 11, oy: 4, poses: FAR_PLANES, paint: farPlane });
  registerShapeArt(content, "sky.flak", { w: 12, h: 12, ox: 6, oy: 6, poses: FLAK_FRAMES, paint: flak });
  registerShapeArt(content, "sky.beam", { w: 240, h: 36, ox: 0, oy: 18, paint: beam });
  registerShapeArt(content, "sky.glow", { w: 98, h: 26, ox: 49, oy: 25, paint: glow });
}
