/**
 * The painted sea of the terrain style: flat depth bands with a pale contour where the sea floor
 * steps down, turquoise shallows in warm seas (grey-green in the north), surf on the shore, and
 * wave crests and the odd glint of sun out at sea.
 */
import { hash } from "./hash";
import { mix, rgba, type Style } from "./palette";
import { shallowsAt } from "./regional";

/** Surf on the shore, and the crests of waves out at sea. */
export const FOAM = rgba("#eef7f2");

/**
 * Wave crests: a short arc of lighter water in some cells of a staggered grid. 0 for none, 1 for
 * the arc's foot, 2 for its top.
 */
export function crest(gx: number, gy: number) {
  const cy = Math.floor(gy / 7);
  const cx = Math.floor((gx + (cy & 1) * 6) / 12);
  const wh = hash(cx + 501, cy + 907);
  if ((wh >>> 5) % 3 !== 0) return 0;
  const wx = (gx + (cy & 1) * 6) % 12;
  const wy = gy % 7;
  const ox = 2 + (wh & 7);
  const oy = 2 + ((wh >> 3) & 3);
  return wy === oy && wx >= ox && wx <= ox + 2 ? 1 : wy === oy - 1 && wx === ox + 1 ? 2 : 0;
}

/** Set by seaColour: whether the pixel is a glint of light (it shines at night too). */
export let seaGlint = false;

/**
 * Colour of an open-sea pixel: depth band `d`, `stepDown` where a shallower band touches it, `near`
 * the distance to land in pixels (1 – 3, 4 for further), at global art pixel (gx, gy) and latitude.
 * `offMap` is the sea drawn over other continents (no shelf tint there).
 */
export function seaColour(
  st: Style,
  d: number,
  stepDown: boolean,
  near: number,
  z: number,
  gx: number,
  gy: number,
  lat: number,
  offMap: boolean
) {
  seaGlint = false;
  const base = stepDown ? mix(st.depth[d], st.depth[d - 1], 0.55) : st.depth[d];
  const sh = shallowsAt(lat);
  const h = hash(gx, gy);
  let c: number;
  // The shallows are a few pixels wide close up and one when the whole continent shows
  if (near === 1) c = z >= 8 && (gx * 3 + gy * 5 + (h & 7)) % 6 === 0 ? FOAM : z >= 6 ? sh[2] : sh[1];
  else if (near === 2 && z >= 6) c = (h & 7) === 0 ? sh[2] : sh[1];
  else if (near === 3 && z >= 6) c = mix(sh[0], base, 0.5);
  else if (d === 0 && !offMap) c = mix(base, sh[0], 0.16);
  else c = base;
  if (near > 3 && z >= 8) {
    const cr = crest(gx, gy);
    if (cr) c = mix(c, FOAM, cr === 1 ? 0.1 : 0.18);
    else if ((h & 2047) === 0) {
      c = st.glint;
      seaGlint = true;
    }
  }
  return c;
}
