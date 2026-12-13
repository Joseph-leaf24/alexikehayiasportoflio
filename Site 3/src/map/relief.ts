/**
 * Hill shading for the top-down map: light from the north-west falling on the real terrain, so
 * mountains, valleys and plateaus read at every zoom while the map stays flat.
 */

/** Sun direction (east, south, up): from the north-west, 45° above the horizon. */
const LX = -0.5;
const LY = -0.5;
const LZ = Math.SQRT1_2;

/**
 * How much steeper slopes are drawn than they are: a lot for the whole continent (where a pixel
 * spans kilometres and slopes look flat), nothing at street level.
 */
export function reliefExaggeration(z: number) {
  return Math.min(14, Math.max(1, 2 ** ((11 - z) * 0.5)));
}

/**
 * Light at a cell of a height grid of (N + 2)² values (a one-cell ring around N × N), relative to
 * flat ground: 1 on the flat, more on slopes facing the sun, less on those turned away.
 */
export function shadeAt(h: Float32Array, N: number, i: number, j: number, mPerPx: number, ex: number) {
  const W = N + 2;
  const p = (j + 1) * W + i + 1;
  const k = ex / (2 * mPerPx);
  // Sea level is a floor: the coast should not cast a cliff into the water
  const dx = (Math.max(0, h[p + 1]) - Math.max(0, h[p - 1])) * k;
  const dy = (Math.max(0, h[p + W]) - Math.max(0, h[p - W])) * k;
  const len = Math.sqrt(dx * dx + dy * dy + 1);
  return (-dx * LX - dy * LY + LZ) / (len * LZ);
}

/**
 * Light quantised to pixel-art steps (`b`, 0 – 1, offsets the steps), at `strength` of the full
 * effect: lowlands get less, so the plains stay quiet and the mountains stand out.
 */
export function shadeStep(light: number, b: number, strength = 0.85) {
  const STEP = 0.07;
  const v = Math.max(0.55, Math.min(1.4, 1 + (light - 1) * strength));
  return 1 + Math.floor((v - 1) / STEP + b) * STEP;
}
