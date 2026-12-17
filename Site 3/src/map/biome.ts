/**
 * The painted land of the terrain style. The satellite colour no longer shows as such: it only
 * says what grows where. Each art pixel is classed into one of twelve biomes from its colour, its
 * latitude and longitude and its height, then painted in that biome's own flat colours, with
 * stepped terraces for the hills, as on a hand-drawn overworld map.
 *
 * Zoomed out, a majority filter merges the classes into broad areas; close up, the edges of the
 * satellite's pixels (a kilometre or so) are warped by smooth noise, so woods and fields have
 * organic outlines instead of square blocks.
 */
import { memo, mix, rgba, shade } from "./palette";

export const BIOME = {
  Farmland: 0,
  Pasture: 1,
  Broadleaf: 2,
  Conifer: 3,
  Scrub: 4,
  Steppe: 5,
  Desert: 6,
  Tundra: 7,
  Rock: 8,
  Snow: 9,
  Jungle: 10,
  Savanna: 11,
} as const;
export const BIOME_COUNT = 12;
/** No biome: outside the satellite raster (the terrain classes paint it instead). */
export const NO_BIOME = 255;

export const BIOME_NAMES = [
  "farmland",
  "pasture",
  "broadleaf wood",
  "conifer forest",
  "Mediterranean scrub",
  "steppe",
  "desert",
  "tundra / alpine meadow",
  "bare rock",
  "snow and ice",
  "tropical rainforest",
  "savanna",
];

/** Each biome's colours: shadow, base and light. */
export const BIOME_COLOURS: [number, number, number][] = [
  ["#93a24c", "#aab95c", "#c2cd76"], // farmland
  ["#69943f", "#7fac4d", "#99c263"], // pasture
  ["#3e7130", "#4f873a", "#67a047"], // broadleaf
  ["#2f5835", "#3e6d42", "#518553"], // conifer
  ["#848446", "#9c9c56", "#b5b16e"], // scrub
  ["#ab9a5c", "#c5b46f", "#d9ca8a"], // steppe
  ["#cbad73", "#e2c78f", "#efdba9"], // desert
  ["#78836b", "#8f9a7a", "#a9b292"], // tundra
  ["#7e746c", "#9b9086", "#b7aea4"], // rock
  ["#d3dce8", "#eef3f8", "#ffffff"], // snow
  ["#1d5428", "#276a32", "#378443"], // rainforest
  ["#a59a4c", "#bdb05d", "#d1c478"], // savanna
].map((s) => s.map((h) => rgba(h)) as [number, number, number]);

// Colour classes: what the satellite sees, before climate and height decide the biome
const C_SNOW = 1;
const C_ROCK = 2;
const C_FOREST = 3;
const C_LUSH = 4;
const C_OLIVE = 5;
const C_TAN = 6;
const C_SAND = 7;

/** Colour class of every RGB565 colour (sampled at known places: see the README). */
const CLASS = new Uint8Array(65536);
for (let c = 1; c < 65536; c++) {
  const r = ((c >> 11) & 31) * 8.226;
  const g = ((c >> 5) & 63) * 4.048;
  const b = (c & 31) * 8.226;
  const L = (r + g + b) / 3;
  const spread = Math.max(r, g, b) - Math.min(r, g, b);
  const gr = g - r;
  let k: number;
  if (L >= 185 && spread < 42) k = C_SNOW;
  else if (spread < 36 && L > 95) k = C_ROCK;
  else if (r + g + b < 165 && gr >= 10) k = C_FOREST;
  else if (gr >= 18) k = C_LUSH;
  else if (gr >= -4) k = C_OLIVE;
  else if (L < 165) k = C_TAN;
  else k = C_SAND;
  CLASS[c] = k;
}

/** The palette's packed 0xAABBGGRR back to RGB565 (exact for the colour store's colours). */
const to565 = (c: number) => (((c & 255) >> 3) << 11) | ((((c >> 8) & 255) >> 2) << 5) | (((c >> 16) & 255) >> 3);

/**
 * Height of the tree line in metres: about 3800 m in the tropics (the Andes, Kilimanjaro), 2100 m
 * in the Alps, down to the sea in Lapland and Tierra del Fuego.
 */
export const treeLine = (lat: number) => Math.max(0, 3800 - Math.max(0, Math.abs(lat) - 25) * 85);

/** Europe and the Mediterranean, where the biomes were first tuned (the rules there stay as they were). */
const inEurope = (lat: number, lon: number) => lat >= 25 && lat <= 82 && lon >= -32 && lon <= 66;

/** The biome of a colour class at a place and height. */
function biomeOf(k: number, lat: number, lon: number, hgt: number) {
  if (!inEurope(lat, lon)) return worldBiome(k, lat, lon, hgt);
  const tl = treeLine(lat);
  const arctic = lat > 66.5;
  const south = lat < 43 || (lat < 45 && lon > 26);
  switch (k) {
    case C_SNOW:
      return BIOME.Snow;
    case C_ROCK:
      return arctic && hgt < tl + 400 ? BIOME.Tundra : BIOME.Rock;
    case C_FOREST:
      if (hgt > tl + 250) return arctic ? BIOME.Tundra : BIOME.Rock;
      return lat > 58 || hgt > 900 || (lat > 52 && lon > 28) ? BIOME.Conifer : BIOME.Broadleaf;
    case C_LUSH:
      return arctic || hgt > tl ? BIOME.Tundra : BIOME.Pasture;
    case C_OLIVE:
      if (arctic || hgt > tl) return BIOME.Tundra;
      return south ? BIOME.Scrub : BIOME.Farmland;
    case C_TAN:
      if (arctic || hgt > tl + 200) return BIOME.Rock;
      if (lon > 30 && lat < 43 && hgt > 700) return BIOME.Steppe;
      if (south) return lat < 32 ? BIOME.Desert : BIOME.Scrub;
      return lon > 28 && lat < 53 ? BIOME.Steppe : BIOME.Farmland;
    default: // sand
      if (lat < 35 || (lon > 44 && lat < 48)) return BIOME.Desert;
      return lon > 28 ? BIOME.Steppe : south ? BIOME.Scrub : BIOME.Farmland;
  }
}

/**
 * The rest of the world, by climate belt: rainforest and savanna in the tropics, deserts and dry
 * scrub along the subtropics, broadleaf and farmland in the temperate belts, the boreal forest of
 * Canada and Siberia, tundra and ice at the poles (Antarctica included).
 */
/** The great savannas: Africa's, northern Australia's, Brazil's cerrado and the Llanos. */
const savannaBelt = (lat: number, lon: number) =>
  (lon > -20 && lon < 52 && lat > -30 && lat < 18) ||
  (lon > 112 && lon < 155 && lat > -26 && lat < -10) ||
  (lon > -66 && lon < -34 && lat > -25 && lat < -2) ||
  (lon > -76 && lon < -60 && lat > 2 && lat < 11);

/** Mediterranean climates beyond the Mediterranean: California, central Chile, the Cape, southern Australia. */
const mediterranean = (lat: number, lon: number) =>
  (lat > 30 && lat < 42 && lon > -125 && lon < -114) ||
  (lat > -38 && lat < -28 && lon > -76 && lon < -69) ||
  (lat > -35.5 && lat < -31 && lon > 17 && lon < 24) ||
  (lat > -38 && lat < -28 && lon > 114 && lon < 141);

/** The dry grasslands of the temperate belts: Central Asia and Mongolia, the High Plains, Patagonia. */
const dryInterior = (lat: number, lon: number) =>
  (lon > 45 && lon < 125 && lat > 35 && lat < 55) ||
  (lon > -114 && lon < -98 && lat > 30 && lat < 53) ||
  (lon > -73 && lon < -62 && lat > -56 && lat < -37);

function worldBiome(k: number, lat: number, lon: number, hgt: number) {
  const a = Math.abs(lat);
  const tl = treeLine(lat);
  const polar = a > 66.5 || lat < -60;
  const tropic = a < 23.5;
  // The boreal belt: Canada and Alaska, Siberia and the Russian Far East
  const boreal = lat > 50 && (lon < -50 || lon > 60);
  switch (k) {
    case C_SNOW:
      return BIOME.Snow;
    case C_ROCK:
      return polar && hgt < tl + 400 ? BIOME.Tundra : BIOME.Rock;
    case C_FOREST:
      if (hgt > tl + 250) return polar ? BIOME.Tundra : BIOME.Rock;
      if (a < 20 && hgt < 2200) return BIOME.Jungle;
      return boreal || lat > 58 || hgt > 1600 ? BIOME.Conifer : BIOME.Broadleaf;
    case C_LUSH:
      if (polar || hgt > tl) return BIOME.Tundra;
      return a < 12 && hgt < 1500 ? BIOME.Jungle : BIOME.Pasture;
    case C_OLIVE:
      if (polar || hgt > tl) return BIOME.Tundra;
      if (a < 28 && savannaBelt(lat, lon)) return BIOME.Savanna;
      if (mediterranean(lat, lon)) return BIOME.Scrub;
      return boreal && lat > 60 ? BIOME.Tundra : BIOME.Farmland;
    case C_TAN:
      if (polar || hgt > tl + 200) return BIOME.Rock;
      if (a < 16) return savannaBelt(lat, lon) ? BIOME.Savanna : BIOME.Farmland;
      if (mediterranean(lat, lon)) return BIOME.Scrub;
      if (a < 35) return hgt > 2500 ? BIOME.Steppe : BIOME.Desert;
      if (a >= 55) return BIOME.Tundra;
      return dryInterior(lat, lon) ? BIOME.Steppe : BIOME.Farmland;
    default: // sand
      if (polar) return BIOME.Rock;
      if (tropic && a < 10) return BIOME.Savanna;
      return a < 42 ? BIOME.Desert : BIOME.Steppe;
  }
}

/** The biome of a satellite colour (packed like the palette, 0 for none) at a place and height. */
export function biomeAt(colour: number, lat: number, lon: number, hgt: number) {
  if (!colour) return NO_BIOME;
  return biomeOf(CLASS[to565(colour)], lat, lon, hgt);
}

/** A 256 × 256 table of random values, repeating: the lattice of the noise. */
const LATTICE = new Float32Array(65536);
for (let i = 0; i < 65536; i++) {
  let h = Math.imul(i, 374761393) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  LATTICE[i] = ((h ^ (h >>> 16)) & 1023) / 1023;
}
const lattice = (x: number, y: number, seed: number) =>
  LATTICE[((x + seed * 57) & 255) | (((y + seed * 131) & 255) << 8)];

/** Smooth value noise, −0.5 – 0.5. */
export function vnoise(x: number, y: number, seed: number) {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const fx = x - xi;
  const fy = y - yi;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);
  const a = lattice(xi, yi, seed);
  const b = lattice(xi + 1, yi, seed);
  const c = lattice(xi, yi + 1, seed);
  const d = lattice(xi + 1, yi + 1, seed);
  return a + (b - a) * sx + (c - a + (a - b + d - c) * sx) * sy - 0.5;
}

let ring = new Uint8Array(0);
const counts = new Uint8Array(BIOME_COUNT + 1);

/** How far (art pixels) past its edge a biome blends into the next, at most. */
const BLEND_R = 4;
/** The 5 × 5 binomial kernel (an outer product of 1 4 6 4 1, so it sums to 256): a cheap Gaussian. */
const BINOMIAL = [1, 4, 6, 4, 1];
const weight = new Float32Array(BIOME_COUNT + 1);

/**
 * Ecotones: for each pixel of the tile, the biome around it (other than its own) with the most
 * weight under a Gaussian-like kernel `r` pixels in radius, and that weight's share (0 – 255).
 * The share is the convex weight of the second biome's colour vector in the pixel's blend.
 */
function blendBiomes(art: number, W: number, R: number, r: number, second: Uint8Array, share: Uint8Array) {
  const half = r / 2;
  const offs = [-r, -half, 0, half, r].map((d) => Math.round(d));
  for (let j = 0; j < art; j++)
    for (let i = 0; i < art; i++) {
      const q = (j + R) * W + i + R;
      const own = ring[q];
      const o = j * art + i;
      // Most pixels lie well inside one biome: the kernel's corners and edges all agree
      if (
        ring[q - r] === own &&
        ring[q + r] === own &&
        ring[q - r * W] === own &&
        ring[q + r * W] === own &&
        ring[q - r * W - r] === own &&
        ring[q + r * W + r] === own &&
        ring[q - r * W + r] === own &&
        ring[q + r * W - r] === own
      ) {
        share[o] = 0;
        continue;
      }
      weight.fill(0);
      for (let a = 0; a < 5; a++)
        for (let b = 0; b < 5; b++) {
          const v = ring[q + offs[a] * W + offs[b]];
          weight[v === NO_BIOME ? BIOME_COUNT : v] += BINOMIAL[a] * BINOMIAL[b];
        }
      let best = -1;
      let most = 0;
      for (let k = 0; k < BIOME_COUNT; k++)
        if (k !== own && weight[k] > most) {
          most = weight[k];
          best = k;
        }
      if (best < 0 || own === NO_BIOME) {
        share[o] = 0;
        continue;
      }
      second[o] = best;
      // (at most half: past that the pixel would be the other biome's own)
      share[o] = Math.min(128, Math.round(most));
    }
}

/**
 * The biomes of tile (z, tx, ty) into `out` (art × art, NO_BIOME where there is no colour).
 * `at` gives the satellite colour at a Mercator point, `px` the size of the satellite's pixels in
 * Mercator units; `relief` the heights in metres (art + 2)² as for renderTile, or null.
 */
export function paintBiomes(
  at: (x: number, y: number) => number,
  px: number,
  z: number,
  tx: number,
  ty: number,
  art: number,
  relief: Float32Array | null,
  out: Uint8Array,
  second: Uint8Array | null = null,
  share: Uint8Array | null = null
) {
  const scale = art * 2 ** z;
  /** Satellite pixels in art pixels: warp their edges once they are big enough to show. */
  const rp = px * scale;
  const warp = rp > 1.5;
  // Close up the edges between biomes blend over a band a few pixels wide (an ecotone): the ring
  // reaches that far past the tile
  const R = warp && second && share ? BLEND_R : 1;
  const W = art + 2 * R;
  if (ring.length < W * W) ring = new Uint8Array(W * W);
  const f1 = 0.8 / Math.max(rp, 1);
  // Warped, the pixels are used as they are (no ring needed); zoomed out, the ring feeds the filter
  const from = warp && R === 1 ? 1 : 0;
  const to = warp && R === 1 ? W - 1 : W;
  const rw = art + 2;
  for (let j = from; j < to; j++) {
    const gy = ty * art + j - R + 0.5;
    const yc = gy / scale;
    const lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * yc))) * 180) / Math.PI;
    const rj = Math.min(rw - 1, Math.max(0, j - R + 1));
    for (let i = from; i < to; i++) {
      const gx = tx * art + i - R + 0.5;
      let x = gx / scale;
      let y = yc;
      if (warp) {
        // Smooth noise bends the edges; a pinch of per-pixel jitter keeps them pixel-art ragged. The
        // jitter is at most about half an art pixel: measured in satellite pixels it would scatter
        // pixels of one biome hundreds of art pixels into the next close up (grass like static)
        const jit = (LATTICE[(gx & 255) | ((gy & 255) << 8)] - 0.5) * 0.3 * Math.min(px, 3 / scale);
        x += vnoise(gx * f1, gy * f1, 11) * 1.35 * px + jit;
        y += vnoise(gx * f1, gy * f1, 17) * 1.35 * px - jit;
      }
      const lon = x * 360 - 180;
      const hgt = relief ? relief[rj * rw + Math.min(rw - 1, Math.max(0, i - R + 1))] : 0;
      ring[j * W + i] = biomeAt(at(x, y), lat, lon, hgt);
    }
  }
  if (warp) {
    for (let j = 0; j < art; j++) out.set(ring.subarray((j + R) * W + R, (j + R) * W + R + art), j * art);
    if (R > 1) blendBiomes(art, W, R, Math.max(1, Math.min(R, Math.round(rp * 0.3))), second!, share!);
    else if (share) share.fill(0, 0, art * art);
    return;
  }
  if (share) share.fill(0, 0, art * art);
  // Zoomed out, each pixel takes the commonest biome around it: broad, calm areas
  for (let j = 0; j < art; j++)
    for (let i = 0; i < art; i++) {
      const q = (j + 1) * W + i + 1;
      let best = ring[q];
      // Most pixels agree with their four neighbours: nothing to vote on
      if (ring[q - 1] === best && ring[q + 1] === best && ring[q - W] === best && ring[q + W] === best) {
        out[j * art + i] = best;
        continue;
      }
      counts.fill(0);
      let most = 0;
      for (let dj = -W; dj <= W; dj += W)
        for (let di = -1; di <= 1; di++) {
          const v = ring[q + dj + di];
          const k = v === NO_BIOME ? BIOME_COUNT : v;
          const n = ++counts[k];
          if (n > most || (n === most && v === ring[q])) {
            most = n;
            best = v;
          }
        }
      out[j * art + i] = best;
    }
}

/** Height of one terrace in metres at a zoom, or 0 where the land is drawn without them. */
export function terraceStep(z: number) {
  return z <= 4 ? 500 : z <= 6 ? 350 : z <= 8 ? 250 : z <= 10 ? 200 : z <= 12 ? 100 : 0;
}

/** Terraces climb this many steps of lightening before they stop getting paler. */
const BANDS = 6;
const HIGH = rgba("#ece6da");
/** Biome × band → base colour (higher ground a little paler, as on a hypsometric map). */
const painted = new Uint32Array(BIOME_COUNT * (BANDS + 1));
for (let b = 0; b < BIOME_COUNT; b++)
  for (let k = 0; k <= BANDS; k++) painted[b * (BANDS + 1) + k] = mix(BIOME_COLOURS[b][1], HIGH, k * 0.04);

/** Base colour of a biome on terrace `band`. */
export const biomeColour = (b: number, band: number) => painted[b * (BANDS + 1) + Math.min(BANDS, band)];

/**
 * Light level of a pixel, −2 – 2, from its terrace edge (`rim`: −1 where higher ground lies to
 * the north-west and shades it, 1 on the lit edge of a terrace) and its slope (`light` as
 * relief.ts gives it, relative to flat ground): three flat steps instead of a smooth gradient.
 */
export function lightLevel(light: number, rim: number, hgt: number) {
  const lo = hgt > 400 ? 0.86 : 0.74;
  const hi = hgt > 400 ? 1.12 : 1.26;
  const s = light < lo ? -1 : light > hi ? 1 : 0;
  return Math.max(-2, Math.min(2, s + rim));
}

const LEVEL = [0.72, 0.85, 1, 1.12, 1.24].map((f) => memo((c) => shade(c, f)));
/** A colour lit at `level` (−2 – 2): shadows blue-grey, sunlit edges warm. */
export const lit = (c: number, level: number) => (level === 0 ? c : LEVEL[level + 2](c));

/**
 * The terrace of the pixel at (i, j) of a relief grid ((N + 2)² heights) and its edge: band,
 * and rim (−1 shaded, 0, 1 lit) packed as band * 4 + rim + 1.
 */
export function terraceAt(relief: Float32Array, N: number, i: number, j: number, step: number) {
  const W = N + 2;
  const q = (j + 1) * W + i + 1;
  const band = (h: number) => (h > 0 ? Math.floor(h / step) : 0);
  const b = band(relief[q]);
  const nw = Math.max(band(relief[q - 1]), band(relief[q - W]));
  const low = Math.min(band(relief[q - 1]), band(relief[q - W]));
  const rim = nw > b ? -1 : low < b ? 1 : 0;
  return b * 4 + rim + 1;
}
