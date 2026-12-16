/**
 * Questions about the streamed map tiles for play mode: is a point inside a building, and where is
 * the nearest street. Buildings get a grid index per tile layer (built on first use), so testing a
 * point looks at a handful of footprints, not the tens of thousands in a city tile.
 */
import type { Layer } from "./geometry";
import { OSM_ROAD } from "./osmCodes";

const CELLS = 64;

interface Index {
  x0: number;
  y0: number;
  /** Cells across a Mercator unit. */
  kx: number;
  ky: number;
  /** Features in each cell: start offsets (CELLS² + 1) into `ids`. */
  start: Uint32Array;
  ids: Uint32Array;
}

const indexes = new WeakMap<Layer, Index | null>();

function indexOf(l: Layer): Index | null {
  if (indexes.has(l)) return indexes.get(l)!;
  const n = l.attrs.length;
  if (!n) {
    indexes.set(l, null);
    return null;
  }
  const b = l.featBox;
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (let f = 0; f < n; f++) {
    x0 = Math.min(x0, b[f * 4]);
    y0 = Math.min(y0, b[f * 4 + 1]);
    x1 = Math.max(x1, b[f * 4 + 2]);
    y1 = Math.max(y1, b[f * 4 + 3]);
  }
  const kx = CELLS / Math.max(1e-12, x1 - x0);
  const ky = CELLS / Math.max(1e-12, y1 - y0);
  const cell = (v: number, o: number, k: number) => Math.max(0, Math.min(CELLS - 1, Math.floor((v - o) * k)));
  // Two passes: count the features in each cell, then fill them in
  const count = new Uint32Array(CELLS * CELLS + 1);
  const each = (f: number, fn: (c: number) => void) => {
    const i0 = cell(b[f * 4], x0, kx);
    const i1 = cell(b[f * 4 + 2], x0, kx);
    const j0 = cell(b[f * 4 + 1], y0, ky);
    const j1 = cell(b[f * 4 + 3], y0, ky);
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) fn(j * CELLS + i);
  };
  for (let f = 0; f < n; f++) each(f, (c) => count[c + 1]++);
  for (let c = 1; c <= CELLS * CELLS; c++) count[c] += count[c - 1];
  const ids = new Uint32Array(count[CELLS * CELLS]);
  const fill = count.slice();
  for (let f = 0; f < n; f++) each(f, (c) => (ids[fill[c]++] = f));
  const index = { x0, y0, kx, ky, start: count, ids };
  indexes.set(l, index);
  return index;
}

/** Whether Mercator point (x, y) lies inside feature `f` (its outer ring and not in a courtyard). */
function inside(l: Layer, f: number, x: number, y: number) {
  let odd = false;
  for (let r = l.featRing[f]; r < l.featRing[f] + l.featRings[f]; r++) {
    const n = l.ringPoints[r];
    const o = l.ringOffset[r];
    const c = l.coords;
    // Into the layer's own coordinates
    const px = (x - l.ox) / l.k;
    const py = (y - l.oy) / l.k;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const xi = c[o + i * 2];
      const yi = c[o + i * 2 + 1];
      const xj = c[o + j * 2];
      const yj = c[o + j * 2 + 1];
      if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) odd = !odd;
    }
  }
  return odd;
}

/** Whether a Mercator point is inside any building of a layer. */
export function inBuilding(l: Layer, x: number, y: number) {
  const ix = indexOf(l);
  if (!ix) return false;
  const i = Math.floor((x - ix.x0) * ix.kx);
  const j = Math.floor((y - ix.y0) * ix.ky);
  if (i < 0 || j < 0 || i >= CELLS || j >= CELLS) return false;
  const c = j * CELLS + i;
  const b = l.featBox;
  for (let k = ix.start[c]; k < ix.start[c + 1]; k++) {
    const f = ix.ids[k];
    if (x < b[f * 4] || x > b[f * 4 + 2] || y < b[f * 4 + 1] || y > b[f * 4 + 3]) continue;
    if (inside(l, f, x, y)) return true;
  }
  return false;
}

/** The land use (attr & 255) of the first area of a land layer containing (x, y), or -1. */
export function landAt(l: Layer, x: number, y: number, want?: (code: number) => boolean) {
  const ix = indexOf(l);
  if (!ix) return -1;
  const i = Math.floor((x - ix.x0) * ix.kx);
  const j = Math.floor((y - ix.y0) * ix.ky);
  if (i < 0 || j < 0 || i >= CELLS || j >= CELLS) return -1;
  const c = j * CELLS + i;
  const b = l.featBox;
  for (let k = ix.start[c]; k < ix.start[c + 1]; k++) {
    const f = ix.ids[k];
    if (x < b[f * 4] || x > b[f * 4 + 2] || y < b[f * 4 + 1] || y > b[f * 4 + 3]) continue;
    const code = l.attrs[f] & 255;
    if (want && !want(code)) continue;
    if (inside(l, f, x, y)) return code;
  }
  return -1;
}

/** Streets a car may drive (not footpaths, tracks or ferry lines). */
const drivable = (attr: number) => {
  const cls = attr & 255;
  return cls !== OSM_ROAD.Path && cls !== OSM_ROAD.Track && cls !== OSM_ROAD.Ferry;
};

/**
 * The nearest point on a drivable street of the layers to (x, y), within `max` (Mercator units),
 * with the street's direction there; null if none.
 */
export function nearestRoad(layers: Layer[], x: number, y: number, max: number) {
  let best: { x: number; y: number; dx: number; dy: number } | null = null;
  let bestD = max * max;
  for (const l of layers) {
    const b = l.featBox;
    for (let f = 0; f < l.attrs.length; f++) {
      if (x < b[f * 4] - max || x > b[f * 4 + 2] + max || y < b[f * 4 + 1] - max || y > b[f * 4 + 3] + max) continue;
      if (!drivable(l.attrs[f])) continue;
      for (let r = l.featRing[f]; r < l.featRing[f] + l.featRings[f]; r++) {
        const o = l.ringOffset[r];
        const c = l.coords;
        for (let i = 1; i < l.ringPoints[r]; i++) {
          const ax = l.ox + c[o + (i - 1) * 2] * l.k;
          const ay = l.oy + c[o + (i - 1) * 2 + 1] * l.k;
          const bx = l.ox + c[o + i * 2] * l.k;
          const by = l.oy + c[o + i * 2 + 1] * l.k;
          const ex = bx - ax;
          const ey = by - ay;
          const len2 = ex * ex + ey * ey;
          if (!len2) continue;
          const t = Math.max(0, Math.min(1, ((x - ax) * ex + (y - ay) * ey) / len2));
          const px = ax + ex * t;
          const py = ay + ey * t;
          const d = (px - x) ** 2 + (py - y) ** 2;
          if (d < bestD) {
            bestD = d;
            const len = Math.sqrt(len2);
            best = { x: px, y: py, dx: ex / len, dy: ey / len };
          }
        }
      }
    }
  }
  return best;
}

/** The segments of a line layer in a grid, to find the nearest line to a point quickly. */
interface SegIndex {
  x0: number;
  y0: number;
  kx: number;
  ky: number;
  start: Uint32Array;
  /** Each segment: the offset of its first point in `coords`, and its feature. */
  at: Uint32Array;
  feat: Uint32Array;
}

const segIndexes = new WeakMap<Layer, SegIndex | null>();

function segIndexOf(l: Layer): SegIndex | null {
  if (segIndexes.has(l)) return segIndexes.get(l)!;
  const n = l.attrs.length;
  const at: number[] = [];
  const feat: number[] = [];
  for (let f = 0; f < n; f++)
    for (let r = l.featRing[f]; r < l.featRing[f] + l.featRings[f]; r++)
      for (let i = 1; i < l.ringPoints[r]; i++) {
        at.push(l.ringOffset[r] + (i - 1) * 2);
        feat.push(f);
      }
  if (!at.length) {
    segIndexes.set(l, null);
    return null;
  }
  const b = l.featBox;
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (let f = 0; f < n; f++) {
    x0 = Math.min(x0, b[f * 4]);
    y0 = Math.min(y0, b[f * 4 + 1]);
    x1 = Math.max(x1, b[f * 4 + 2]);
    y1 = Math.max(y1, b[f * 4 + 3]);
  }
  const kx = CELLS / Math.max(1e-12, x1 - x0);
  const ky = CELLS / Math.max(1e-12, y1 - y0);
  const cell = (v: number, o: number, k: number) => Math.max(0, Math.min(CELLS - 1, Math.floor((v - o) * k)));
  const c = l.coords;
  const each = (s: number, fn: (cell: number) => void) => {
    const o = at[s];
    const ax = l.ox + c[o] * l.k;
    const ay = l.oy + c[o + 1] * l.k;
    const bx = l.ox + c[o + 2] * l.k;
    const by = l.oy + c[o + 3] * l.k;
    const i0 = cell(Math.min(ax, bx), x0, kx);
    const i1 = cell(Math.max(ax, bx), x0, kx);
    const j0 = cell(Math.min(ay, by), y0, ky);
    const j1 = cell(Math.max(ay, by), y0, ky);
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) fn(j * CELLS + i);
  };
  const count = new Uint32Array(CELLS * CELLS + 1);
  for (let s = 0; s < at.length; s++) each(s, (k) => count[k + 1]++);
  for (let k = 1; k <= CELLS * CELLS; k++) count[k] += count[k - 1];
  const ids = new Uint32Array(count[CELLS * CELLS]);
  const fill = count.slice();
  for (let s = 0; s < at.length; s++) each(s, (k) => (ids[fill[k]++] = s));
  // Stored by cell: the segment's offset and feature in cell order
  const atOut = new Uint32Array(ids.length);
  const featOut = new Uint32Array(ids.length);
  for (let q = 0; q < ids.length; q++) {
    atOut[q] = at[ids[q]];
    featOut[q] = feat[ids[q]];
  }
  const index = { x0, y0, kx, ky, start: count, at: atOut, feat: featOut };
  segIndexes.set(l, index);
  return index;
}

/** A point on a line and the line's direction there. */
export interface OnLine {
  x: number;
  y: number;
  dx: number;
  dy: number;
}

/**
 * The nearest point to (x, y) on a line of layer `l` whose attribute passes `keep`, within `max`
 * (Mercator units), written into `out`; false if there is none that close.
 */
export function nearestOnLine(
  l: Layer,
  x: number,
  y: number,
  max: number,
  keep: (attr: number) => boolean,
  out: OnLine
) {
  const ix = segIndexOf(l);
  if (!ix) return false;
  const i0 = Math.max(0, Math.floor((x - max - ix.x0) * ix.kx));
  const i1 = Math.min(CELLS - 1, Math.floor((x + max - ix.x0) * ix.kx));
  const j0 = Math.max(0, Math.floor((y - max - ix.y0) * ix.ky));
  const j1 = Math.min(CELLS - 1, Math.floor((y + max - ix.y0) * ix.ky));
  let bestD = max * max;
  let found = false;
  const c = l.coords;
  for (let j = j0; j <= j1; j++)
    for (let i = i0; i <= i1; i++) {
      const cl = j * CELLS + i;
      for (let q = ix.start[cl]; q < ix.start[cl + 1]; q++) {
        if (!keep(l.attrs[ix.feat[q]])) continue;
        const o = ix.at[q];
        const ax = l.ox + c[o] * l.k;
        const ay = l.oy + c[o + 1] * l.k;
        const ex = l.ox + c[o + 2] * l.k - ax;
        const ey = l.oy + c[o + 3] * l.k - ay;
        const len2 = ex * ex + ey * ey;
        if (!len2) continue;
        const t = Math.max(0, Math.min(1, ((x - ax) * ex + (y - ay) * ey) / len2));
        const px = ax + ex * t;
        const py = ay + ey * t;
        const d = (px - x) ** 2 + (py - y) ** 2;
        if (d < bestD) {
          bestD = d;
          found = true;
          const len = Math.sqrt(len2);
          out.x = px;
          out.y = py;
          out.dx = ex / len;
          out.dy = ey / len;
        }
      }
    }
  return found;
}
