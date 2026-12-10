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
