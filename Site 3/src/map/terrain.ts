/**
 * Terrain grid from public/data/terrain.bin: one byte per cell, class · 3 + shade, on an
 * equirectangular grid `res` cells per degree starting at (west, north).
 */
import type { Meta } from "./types";

export interface Terrain {
  cells: Uint8Array;
  west: number;
  north: number;
  res: number;
  w: number;
  h: number;
}

export async function inflate(buf: ArrayBuffer): Promise<Uint8Array> {
  const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export function makeTerrain(meta: Meta["terrain"], cells: Uint8Array): Terrain {
  if (cells.length !== meta.w * meta.h) throw new Error("terrain.bin does not match meta.json");
  return { cells, ...meta };
}

/** The cell at (col, row) in grid units, clamped to the grid. */
export function terrainAt(t: Terrain, col: number, row: number) {
  const c = Math.min(t.w - 1, Math.max(0, Math.floor(col)));
  const r = Math.min(t.h - 1, Math.max(0, Math.floor(row)));
  return t.cells[r * t.w + c];
}

/** Bilinear sample of a byte grid shaped like the terrain grid (night lights), 0–1. */
export function sampleGrid(t: Terrain, cells: Uint8Array, col: number, row: number) {
  const x = Math.min(t.w - 1.001, Math.max(0, col - 0.5));
  const y = Math.min(t.h - 1.001, Math.max(0, row - 0.5));
  const c = Math.floor(x);
  const r = Math.floor(y);
  const fx = x - c;
  const fy = y - r;
  const i = r * t.w + c;
  const top = cells[i] + (cells[i + 1] - cells[i]) * fx;
  const bottom = cells[i + t.w] + (cells[i + t.w + 1] - cells[i + t.w]) * fx;
  return (top + (bottom - top) * fy) / 255;
}

/** People per km² at light byte 0 and 255 (log scale between): the same as scripts/lights.mjs. */
const LIGHT_MIN = 3;
const LIGHT_MAX = 10000;

/** People per km² for a light level (0 – 1, as sampleGrid gives it). */
export const peoplePerKm2 = (v: number) => LIGHT_MIN * (LIGHT_MAX / LIGHT_MIN) ** v;

const lightPyramids = new WeakMap<Uint8Array, Terrain[]>();

/**
 * The night-lights grid and coarser copies of it, each half the size of the one before, averaging
 * the light (people, not bytes) of four cells: what a pixel spanning many cells sees, as a
 * satellite does, rather than the one point at its centre. Built once per grid.
 */
export function lightLevels(t: Terrain, lights: Uint8Array, upTo = 3): Terrain[] {
  let levels = lightPyramids.get(lights);
  if (levels && levels.length > upTo) return levels;
  const lo = Math.log10(LIGHT_MIN);
  const span = Math.log10(LIGHT_MAX) - lo;
  const toPeople = new Float64Array(256);
  for (let b = 1; b < 256; b++) toPeople[b] = 10 ** (lo + (b / 255) * span);
  const toByte = (d: number) => (d <= LIGHT_MIN ? 0 : Math.min(255, Math.round((255 * (Math.log10(d) - lo)) / span)));
  // Only as many levels as asked for: the coarse ones serve the far zooms alone
  levels ??= [{ ...t, cells: lights }];
  for (let k = levels.length; k <= upTo; k++) {
    const src = levels[k - 1];
    const w = Math.ceil(src.w / 2);
    const h = Math.ceil(src.h / 2);
    const cells = new Uint8Array(w * h);
    for (let r = 0; r < h; r++)
      for (let c = 0; c < w; c++) {
        const r0 = r * 2;
        const c0 = c * 2;
        const r1 = Math.min(src.h - 1, r0 + 1);
        const c1 = Math.min(src.w - 1, c0 + 1);
        const s = src.cells;
        cells[r * w + c] = toByte(
          (toPeople[s[r0 * src.w + c0]] +
            toPeople[s[r0 * src.w + c1]] +
            toPeople[s[r1 * src.w + c0]] +
            toPeople[s[r1 * src.w + c1]]) /
            4
        );
      }
    levels.push({ cells, west: t.west, north: t.north, res: src.res / 2, w, h });
  }
  lightPyramids.set(lights, levels);
  return levels;
}
