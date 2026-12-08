/**
 * A detail pass over a finished machine sprite (vehicles, ships, trains, guns): it runs once per frame when the art
 * is painted, on the canvas's own pixels.
 *
 * - Top edges catch the light and undersides fall into shadow; faces next to an outline get a slight bevel.
 * - Broad flat grey plates get rows of rivets, each with its shadow under it, and a little weathering (scuffs and worn
 *   patches).
 * - Glass gets diagonal glints.
 * - Ink outlines, lamps, muzzle flashes and other bright or vivid colours are left exactly as painted.
 *
 * - Light is warm and shade is cool: highlights lean to a sunlit cream, shadows to a dusky blue, and colour is pushed
 *   a little richer, so the sprites read less grey. Some of the worn patches on metal are rust.
 *
 * The rivets and scuffs are laid out from the top of each surface, not the canvas, so a hull that bobs a pixel
 * between frames carries its rivets with it instead of shimmering.
 */

/** Luma below which a pixel is outline ink, and above which it's a lamp or flash. */
const INK_LUMA = 24;
const BRIGHT_LUMA = 228;
/** Rivet grid: every RIVET_X columns, every RIVET_Y rows below a surface's top edge. */
const RIVET_X = 7;
const RIVET_Y = 6;

/** Where highlights and shadows lean: a sunlit cream and a dusky blue. */
const WARM = [255, 240, 200];
const COOL = [26, 24, 56];
const RUST = [150, 72, 30];
/** How much richer colour gets. */
const VIBRANCE = 1.14;

/**
 * Recolour pixel i of d from (r, g, b): f > 0 toward the warm light, f < 0 toward the cool shade, then a touch
 * richer; `rust` > 0 first tints it toward rust.
 */
function tone(d: Uint8ClampedArray, i: number, r: number, g: number, b: number, f: number, rust = 0): void {
  if (rust > 0) {
    r += (RUST[0] - r) * rust;
    g += (RUST[1] - g) * rust;
    b += (RUST[2] - b) * rust;
  }
  const to = f > 0 ? WARM : COOL;
  const a = Math.abs(f);
  r += (to[0] - r) * a;
  g += (to[1] - g) * a;
  b += (to[2] - b) * a;
  const m = (r + g + b) / 3;
  d[i] = m + (r - m) * VIBRANCE;
  d[i + 1] = m + (g - m) * VIBRANCE;
  d[i + 2] = m + (b - m) * VIBRANCE;
}

const hash = (a: number, b: number) => {
  let h = Math.imul(a | 0, 374761393) ^ Math.imul(b | 0, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};

export function addDetail(ctx: CanvasRenderingContext2D, w: number, h: number): void {
  if (typeof ctx.getImageData !== "function" || w <= 2 || h <= 2) return;
  let img: ImageData;
  try {
    img = ctx.getImageData(0, 0, w, h);
  } catch {
    return;
  }
  const d = img.data;
  const src = new Uint8ClampedArray(d);
  const lumaAt = (i: number) => 0.3 * src[i] + 0.59 * src[i + 1] + 0.11 * src[i + 2];
  /** Empty or outline: what a face's edge is measured against. */
  const edge = (x: number, y: number) => {
    if (x < 0 || y < 0 || x >= w || y >= h) return true;
    const i = (y * w + x) * 4;
    return src[i + 3] < 128 || lumaAt(i) < INK_LUMA;
  };
  const sameAs = (i: number, x: number, y: number) => {
    if (x < 0 || y < 0 || x >= w || y >= h) return false;
    const j = (y * w + x) * 4;
    return (
      src[j + 3] >= 128 &&
      Math.abs(src[i] - src[j]) < 6 &&
      Math.abs(src[i + 1] - src[j + 1]) < 6 &&
      Math.abs(src[i + 2] - src[j + 2]) < 6
    );
  };
  /** A flat plate around (x, y): its whole 3×3 neighbourhood the same colour. */
  const flat = (x: number, y: number) => {
    const i = (y * w + x) * 4;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if (!sameAs(i, x + dx, y + dy)) return false;
    return true;
  };
  // Each pixel's row below the top of the surface it's on
  const below = new Int16Array(w * h);
  for (let x = 0; x < w; x++) {
    let top = -1;
    for (let y = 0; y < h; y++) {
      if (edge(x, y)) top = -1;
      else {
        if (top < 0) top = y;
        below[y * w + x] = y - top;
      }
    }
  }
  const rivet = (x: number, y: number) =>
    x % RIVET_X === 3 && below[y * w + x] % RIVET_Y === 3 && below[y * w + x] > 0 && flat(x, y);

  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      if (src[i + 3] < 128) continue;
      const r = src[i],
        g = src[i + 1],
        b = src[i + 2];
      const L = lumaAt(i);
      if (L < INK_LUMA || L > BRIGHT_LUMA) continue;
      // Lamps, flames, tail lights and the like: vivid and bright
      if (Math.max(r, g, b) - Math.min(r, g, b) > 110 && L > 120) continue;
      // Rivets only on greyish plate (steel, armour, painted metal), not on wood, canvas or foliage
      const metal = L > 40 && Math.max(r, g, b) - Math.min(r, g, b) < 40;
      let f = 0,
        rust = 0;
      if (b > r + 50 && b > g + 8 && L > 110) {
        // Glass: a glint along the diagonals
        if ((x + y) % 7 === 0 || (x + y) % 7 === 1) f = 0.38;
      } else if (edge(x, y - 1)) f = 0.2;
      else if (edge(x, y + 1)) f = -0.22;
      else if (edge(x - 1, y) || edge(x + 1, y)) f = -0.08;
      else if (metal && rivet(x, y)) f = 0.32;
      else if (metal && y > 0 && rivet(x, y - 1)) f = -0.2;
      else {
        const n = hash(x, below[y * w + x] * 31 + 7);
        if (n < 0.045) f = -0.11;
        else if (n < 0.075) f = 0.07;
        // Rust streaks on metal, running down a few rows from a scuff
        if (metal && (n < 0.02 || hash(x, below[y * w + x] - 1) < 0.02 || hash(x, below[y * w + x] - 2) < 0.012))
          rust = 0.28;
      }
      tone(d, i, r, g, b, f, rust);
    }
  ctx.putImageData(img, 0, 0);
}

/** Ordered 4×4 dither thresholds, so the depth fade stays crisp pixel art instead of a smooth blend. */
const DITHER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

/**
 * A detail pass over a backdrop layer, at `rim` strength (less for the hazy far peaks). Each ridgeline gets a sunlit
 * edge and a softer band under it. Further down each slope it fades darker in dithered steps, as the light falls off.
 * The surface gets a sparse texture of light and dark flecks. Lit windows, lava and lights are left alone.
 */
export function backdropDetail(cv: HTMLCanvasElement, rim: number): void {
  const w = cv.width,
    h = cv.height;
  const ctx = cv.getContext("2d");
  if (!ctx || typeof ctx.getImageData !== "function" || w < 2 || h < 2) return;
  let img: ImageData;
  try {
    img = ctx.getImageData(0, 0, w, h);
  } catch {
    return;
  }
  const d = img.data;
  for (let x = 0; x < w; x++) {
    let top = -1;
    for (let y = 0; y < h; y++) {
      const i = (y * w + x) * 4;
      if (d[i + 3] < 128) {
        top = -1;
        continue;
      }
      if (top < 0) top = y;
      const r = d[i],
        g = d[i + 1],
        b = d[i + 2];
      const L = 0.3 * r + 0.59 * g + 0.11 * b;
      if (L > 205 || (Math.max(r, g, b) - Math.min(r, g, b) > 110 && L > 110)) continue;
      const depth = y - top;
      let f = 0;
      if (depth === 0) f = 0.24 * rim;
      else if (depth === 1) f = 0.09 * rim;
      else {
        const fall = Math.min(1, depth / 120);
        if (DITHER[(y & 3) * 4 + (x & 3)] / 16 < fall * 0.4) f = -0.06 * rim;
        const n = hash(x, y);
        if (n < 0.025) f += 0.07;
        else if (n < 0.05) f -= 0.07;
      }
      tone(d, i, r, g, b, f);
    }
  }
  ctx.putImageData(img, 0, 0);
}
