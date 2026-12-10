/**
 * The world's climate, after Minecraft's multi-noise world generation, in one dimension. Five smooth fields run along
 * the world: temperature, humidity, continentalness, erosion and weirdness. Each is a fractal sum of gradient noise
 * (Perlin's: a random gradient at each lattice point, dotted with the offset to it, the two eased together) taken over
 * a domain-warped x, so no two stretches of the world have the same weather, ground or mix.
 *
 * - Biomes: every theme stands at a point in that 5-D space (`CLIMATE`), and at a biome border the next biome is
 *   drawn at random, the themes nearer the climate there (by a weighted Euclidean distance, a diagonal metric) the
 *   likelier, as Minecraft places biomes, while lands seen lately and lands seen more often than others are held
 *   back. Neighbouring lands make sense together (desert by savanna and badlands, snow by tundra and the summit), yet
 *   every land comes round: the nearest alone would leave the lands at the climate's far corners (desert, inferno,
 *   the hive) never visited, and the middling ones (the fortress) visited over and over.
 * - Land: continentalness raises plateaus and sinks basins on a scale above the theme's own hills, and erosion
 *   sharpens or flattens the relief (`landform`), with the hills sampled through a domain warp (`warp`).
 * - Districts: each set piece has a slow noise channel of its own scaling its weight (`districts`), so a stretch can
 *   run to ruins, then villages, then caves.
 * - Weather: humidity makes rain and storms likelier (`themes.ts` `variant`).
 */
import { hash } from "./noise";

/** Climate parameters in -1..1: temperature, humidity, continentalness, erosion, weirdness. */
type Climate = [t: number, h: number, c: number, e: number, w: number];

/** Quintic ease, as for the value noise. */
const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);

/** 1D gradient noise in about -1..1: the gradients at the two lattice points either side, dotted with the offsets. */
export function grad1(seed: number, x: number): number {
  const i = Math.floor(x);
  const f = x - i;
  const g0 = hash(seed, i) * 2 - 1;
  const g1 = hash(seed, i + 1) * 2 - 1;
  const a = g0 * f;
  const b = g1 * (f - 1);
  return (a + (b - a) * fade(f)) * 2;
}

/** Fractal gradient noise in -1..1: `octaves` layers, each twice the frequency and half the height. */
function fbm(seed: number, x: number, octaves = 3): number {
  let sum = 0,
    amp = 1,
    norm = 0,
    f = 1;
  for (let o = 0; o < octaves; o++) {
    sum += grad1(seed + o * 7919, x * f) * amp;
    norm += amp;
    amp *= 0.5;
    f *= 2;
  }
  return sum / norm;
}

/** A column moved along by a slow vector field (domain warping), so the noise read at it never lines up. */
export function warp(seed: number, c: number): number {
  return c + 70 * fbm(seed + 5, c / 260, 2);
}

/** Columns per lattice step of each field, and its seed offset. */
const FIELDS: readonly (readonly [number, number])[] = [
  [900, 101],
  [700, 211],
  [1300, 307],
  [480, 401],
  [1100, 503],
];

const clamp1 = (v: number) => Math.max(-1, Math.min(1, v));

/** The climate at world column `c` (written into `out` when given). */
export function climateAt(seed: number, c: number, out: Climate = [0, 0, 0, 0, 0]): Climate {
  const x = warp(seed, c);
  for (let k = 0; k < 5; k++) out[k] = clamp1(fbm(seed + FIELDS[k][1], x / FIELDS[k][0]) * 1.8);
  return out;
}

/**
 * Where each theme stands in climate space. Cold -1 to hot 1; dry -1 to wet 1; sea -1 to deep inland 1; rugged -1 to
 * flat 1; ordinary 0 to strange 1.
 */
export const CLIMATE: Readonly<Record<string, Climate>> = {
  jungle: [0.7, 0.8, -0.1, -0.1, 0],
  deepjungle: [0.75, 0.95, 0.2, -0.2, 0.3],
  temple: [0.6, 0.55, 0.3, -0.3, 0.5],
  monsoon: [0.55, 1, -0.4, 0.1, 0.1],
  nightraid: [0.6, 0.7, 0.1, 0, 0.6],
  village: [0.2, 0.2, 0.3, 0.4, -0.3],
  desert: [0.95, -0.95, 0.5, 0.5, 0],
  canyon: [0.7, -0.7, 0.6, -0.9, 0.2],
  snow: [-0.9, 0.2, 0.5, -0.7, 0],
  fortress: [0, -0.1, 0.4, -0.2, 0.4],
  refinery: [0.4, -0.4, -0.2, 0.7, 0.2],
  industry: [0.1, 0, 0.2, 0.8, 0.3],
  city: [0.2, 0.1, 0, 0.9, 0],
  inferno: [1, -0.6, 0.7, -0.8, 0.9],
  hive: [0.5, 0.6, 0.6, 0.2, 1],
  swamp: [0.45, 0.9, -0.3, 0.7, 0.5],
  silos: [-0.1, -0.5, 0.8, 0.7, 0.5],
  hq: [0, -0.2, 0.6, 0.4, 0.7],
  savanna: [0.7, -0.4, 0.4, 0.6, -0.2],
  autumn: [-0.2, 0.4, 0.3, -0.3, -0.3],
  sakura: [0.1, 0.5, 0.1, -0.4, 0.2],
  tundra: [-0.95, -0.3, 0.6, 0.6, 0.1],
  badlands: [0.65, -0.85, 0.7, -0.6, 0.4],
  farmland: [0.15, 0.3, 0.4, 0.8, -0.5],
  suburbs: [0.2, 0.2, 0.2, 0.85, -0.4],
  megacity: [0.3, 0.1, -0.1, 1, 0.5],
  oldtown: [0.25, 0.3, 0.1, 0.7, -0.1],
  uptown: [0.3, 0.05, -0.05, 0.95, 0.6],
  airbase: [0.3, -0.3, 0.3, 1, 0.2],
  archipelago: [0.6, 0.5, -1, 0.5, 0],
  mangrove: [0.7, 0.9, -0.8, 0.8, 0.2],
  summit: [-0.8, 0, 0.8, -1, 0.2],
  depths: [0.3, -0.2, 0.5, -0.6, 0.8],
  metroline: [0.25, 0, 0, 0.95, 0.75],
};

/** How much each parameter counts in the distance: the diagonal of the metric. */
const METRIC: Climate = [1, 0.9, 0.8, 0.6, 0.5];
/** Added to the distance of a land among the last few seen, so the journey moves on. */
const SEEN = 3;
/** How sharply the draw favours near climates: a land this much further away (squared distance) is e times rarer. */
const NEAR = 0.5;
/** Each time a land has come up more than the least-seen one, its chance is multiplied by this. */
const BALANCE = 0.15;
/** How many of the last lands `recent` should hold (`SEEN`). */
export const RECENT_LANDS = 12;

/** The squared, weighted distance between two points in climate space. */
export function distance(a: Climate, b: Climate): number {
  let d = 0;
  for (let k = 0; k < 5; k++) d += METRIC[k] * (a[k] - b[k]) ** 2;
  return d;
}

const scratch: Climate = [0, 0, 0, 0, 0];

const chances: number[] = [];

/**
 * How near each land's climate usually comes (the mean of its `exp(-d / NEAR)` over a long sample of worlds), worked
 * out once: dividing by it puts every land on an even footing, so one at a far corner of climate space (inferno,
 * desert) comes up as often as one in the middle (the fortress), only where the climate leans its way.
 */
let reach: Record<string, number> | null = null;
function reachOf(key: string): number {
  if (!reach) {
    reach = {};
    const keys = Object.keys(CLIMATE);
    const sum = new Float64Array(keys.length);
    const at: Climate = [0, 0, 0, 0, 0];
    let n = 0;
    for (let seed = 1; seed <= 6; seed++)
      for (let c = 0; c < 48000; c += 120, n++) {
        climateAt(seed * 7919, c, at);
        for (let k = 0; k < keys.length; k++) sum[k] += Math.exp(-distance(at, CLIMATE[keys[k]]) / NEAR);
      }
    keys.forEach((k, i) => (reach![k] = Math.max(1e-6, sum[i] / n)));
  }
  return reach[key] ?? 1;
}

/**
 * The biome after a border at world column `c`, drawn from `keys` (seeded by the column, so a world is the same every
 * time): never `current`, the likelier the nearer its climate, and held back while among the last lands (`recent`,
 * up to `RECENT_LANDS`) or while it has come up more often (`counts`, this world's tally) than the least-seen land.
 */
export function nextBiome(
  seed: number,
  c: number,
  current: string,
  recent: readonly string[],
  keys: readonly string[],
  counts: Readonly<Record<string, number>> = {}
) {
  const here = climateAt(seed, c, scratch);
  let least = Infinity;
  for (const key of keys) if (key !== current) least = Math.min(least, counts[key] ?? 0);
  let total = 0;
  for (let n = 0; n < keys.length; n++) {
    const key = keys[n];
    const at = CLIMATE[key];
    let w = 0;
    if (key !== current && at) {
      const d = distance(here, at) + (recent.includes(key) ? SEEN : 0);
      w = (Math.exp(-d / NEAR) / reachOf(key)) * BALANCE ** ((counts[key] ?? 0) - least);
    }
    chances[n] = w;
    total += w;
  }
  let x = hash(seed + 17, c, 7) * total;
  for (let n = 0; n < keys.length; n++) if (chances[n] > 0 && (x -= chances[n]) < 0) return keys[n];
  return keys.find((k) => k !== current && CLIMATE[k]) ?? current;
}

/**
 * The land's shape above a theme's own hills at world column `c`: `rise`, rows to lift the ground (inland plateaus up
 * to 9, coastal basins down to 3), and `shape`, what the relief is multiplied by (0.55 where it's eroded flat, up to
 * 1.45 where it's rugged).
 */
export function landform(seed: number, c: number): { rise: number; shape: number } {
  const x = warp(seed, c);
  const cont = clamp1(fbm(seed + FIELDS[2][1], x / FIELDS[2][0]) * 1.8);
  const ero = clamp1(fbm(seed + FIELDS[3][1], x / FIELDS[3][0]) * 1.8);
  // A spline through continentalness, as Minecraft's: basins, the coast, then plateaus inland
  const rise = cont < -0.3 ? -3 : cont < 0.3 ? -3 + ((cont + 0.3) / 0.6) * 5 : 2 + ((cont - 0.3) / 0.7) * 7;
  return { rise, shape: 1.45 - 0.45 * (ero + 1) };
}

/**
 * A theme's set-piece weights in the district at world column `c`: each scaled by 2 to the power of its own slow
 * noise channel (×0.3 to ×3), so the mix drifts along the world.
 */
export function districts<K extends string>(
  weights: Partial<Record<K, number>>,
  seed: number,
  c: number
): Partial<Record<K, number>> {
  const out: Partial<Record<K, number>> = {};
  let k = 0;
  for (const f in weights) out[f] = (weights[f] ?? 0) * 2 ** (1.7 * fbm(seed + 1009 + 97 * k++, c / 260, 2));
  return out;
}
