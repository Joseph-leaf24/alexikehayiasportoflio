/**
 * Geometry layers from public/data/<layer>-<lod>.bin, and the pixel rasterisers that draw them.
 *
 * File layout (all little-endian, 4-byte words):
 *   u32 [features, rings, floats]
 *   u32 [attr, ringCount] × features
 *   u32 ringPoints × rings
 *   f32 [x, y, ...] Web Mercator coordinates
 * A ring of one point is a "dot": a feature too small to fill at that level of detail.
 */

export interface Layer {
  attrs: Uint32Array;
  /** Index of each feature's first ring, and its ring count. */
  featRing: Uint32Array;
  featRings: Uint32Array;
  /** Offset (in floats) and point count of each ring. */
  ringOffset: Uint32Array;
  ringPoints: Uint32Array;
  coords: Float32Array;
  /** Bounding box of each ring and feature: x0, y0, x1, y1. */
  ringBox: Float64Array;
  featBox: Float64Array;
}

export function parseLayer(buf: ArrayBuffer): Layer {
  const head = new Uint32Array(buf, 0, 3);
  const [nf, nr, nfloat] = head;
  const words = 3 + nf * 2 + nr;
  const u = new Uint32Array(buf, 0, words);
  const coords = new Float32Array(buf, words * 4, nfloat);
  const attrs = new Uint32Array(nf);
  const featRing = new Uint32Array(nf);
  const featRings = new Uint32Array(nf);
  let ring = 0;
  for (let f = 0; f < nf; f++) {
    attrs[f] = u[3 + f * 2];
    featRings[f] = u[4 + f * 2];
    featRing[f] = ring;
    ring += featRings[f];
  }
  const ringOffset = new Uint32Array(nr);
  const ringPoints = new Uint32Array(nr);
  const ringBox = new Float64Array(nr * 4);
  let off = 0;
  for (let r = 0; r < nr; r++) {
    const n = u[3 + nf * 2 + r];
    ringPoints[r] = n;
    ringOffset[r] = off;
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (let i = off; i < off + n * 2; i += 2) {
      const x = coords[i];
      const y = coords[i + 1];
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
    ringBox.set([x0, y0, x1, y1], r * 4);
    off += n * 2;
  }
  const featBox = new Float64Array(nf * 4);
  for (let f = 0; f < nf; f++) {
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (let r = featRing[f]; r < featRing[f] + featRings[f]; r++) {
      x0 = Math.min(x0, ringBox[r * 4]);
      y0 = Math.min(y0, ringBox[r * 4 + 1]);
      x1 = Math.max(x1, ringBox[r * 4 + 2]);
      y1 = Math.max(y1, ringBox[r * 4 + 3]);
    }
    featBox.set([x0, y0, x1, y1], f * 4);
  }
  return { attrs, featRing, featRings, ringOffset, ringPoints, coords, ringBox, featBox };
}

/**
 * Maps Mercator units onto a pixel buffer: pixel (i, j) covers
 * x ∈ [(i + ox) / scale, (i + 1 + ox) / scale), and likewise for y.
 */
export interface Grid {
  size: number;
  scale: number;
  ox: number;
  oy: number;
}

const boxHits = (box: Float64Array, k: number, g: Grid) =>
  box[k * 4 + 2] * g.scale - g.ox >= -1 &&
  box[k * 4] * g.scale - g.ox <= g.size + 1 &&
  box[k * 4 + 3] * g.scale - g.oy >= -1 &&
  box[k * 4 + 1] * g.scale - g.oy <= g.size + 1;

export const featureHits = (layer: Layer, f: number, g: Grid) => boxHits(layer.featBox, f, g);

// Scratch space reused across fills
let edgeBuf = new Float64Array(4096 * 4);
let xs = new Float64Array(256);
let order = new Uint32Array(4096);
const active: number[] = [];

/**
 * Even–odd scanline fill of every ring of feature `f`: sets out[j·size + i] = value for each pixel
 * whose centre lies inside. Dots set the one pixel they fall in.
 */
export function fillFeature(layer: Layer, f: number, g: Grid, out: Uint8Array, value: number) {
  const { size, scale, ox, oy } = g;
  let ne = 0;
  const r0 = layer.featRing[f];
  for (let r = r0; r < r0 + layer.featRings[f]; r++) {
    if (!boxHits(layer.ringBox, r, g)) continue;
    const n = layer.ringPoints[r];
    const o = layer.ringOffset[r];
    const c = layer.coords;
    if (n === 1) {
      const i = Math.floor(c[o] * scale - ox);
      const j = Math.floor(c[o + 1] * scale - oy);
      if (i >= 0 && j >= 0 && i < size && j < size) out[j * size + i] = value;
      continue;
    }
    for (let k = 0; k < n; k++) {
      const a = o + k * 2;
      const b = o + ((k + 1) % n) * 2;
      const ax = c[a] * scale - ox;
      const ay = c[a + 1] * scale - oy;
      const bx = c[b] * scale - ox;
      const by = c[b + 1] * scale - oy;
      if (ay === by) continue;
      const ylo = Math.min(ay, by);
      const yhi = Math.max(ay, by);
      if (yhi < 0 || ylo > size) continue;
      if (ne * 4 + 4 > edgeBuf.length) {
        const bigger = new Float64Array(edgeBuf.length * 2);
        bigger.set(edgeBuf);
        edgeBuf = bigger;
      }
      // Store as (yTop, yBottom, x at yTop, dx/dy)
      const slope = (bx - ax) / (by - ay);
      edgeBuf[ne * 4] = ylo;
      edgeBuf[ne * 4 + 1] = yhi;
      edgeBuf[ne * 4 + 2] = ay < by ? ax : bx;
      edgeBuf[ne * 4 + 3] = slope;
      ne++;
    }
  }
  if (!ne) return;
  // Sweep the rows top to bottom, keeping only the edges that span the current row
  if (order.length < ne) order = new Uint32Array(ne * 2);
  const idx = order.subarray(0, ne);
  for (let e = 0; e < ne; e++) idx[e] = e;
  idx.sort((a, b) => edgeBuf[a * 4] - edgeBuf[b * 4]);
  active.length = 0;
  let next = 0;
  for (let j = 0; j < size; j++) {
    const yc = j + 0.5;
    while (next < ne && edgeBuf[idx[next] * 4] <= yc) active.push(idx[next++]);
    let nx = 0;
    let keep = 0;
    for (let k = 0; k < active.length; k++) {
      const e = active[k];
      if (yc >= edgeBuf[e * 4 + 1]) continue;
      active[keep++] = e;
      if (nx >= xs.length) {
        const bigger = new Float64Array(xs.length * 2);
        bigger.set(xs);
        xs = bigger;
      }
      xs[nx++] = edgeBuf[e * 4 + 2] + (yc - edgeBuf[e * 4]) * edgeBuf[e * 4 + 3];
    }
    active.length = keep;
    if (nx < 2) continue;
    const row = xs.subarray(0, nx).sort();
    const base = j * size;
    for (let k = 0; k + 1 < nx; k += 2) {
      const from = Math.max(0, Math.ceil(row[k] - 0.5));
      const to = Math.min(size, Math.ceil(row[k + 1] - 0.5));
      for (let i = from; i < to; i++) out[base + i] = value;
    }
  }
}

/** Liang–Barsky: clip segment a→b to [lo, hi]², or null when it misses. */
export function clipSegment(ax: number, ay: number, bx: number, by: number, lo: number, hi: number) {
  let t0 = 0;
  let t1 = 1;
  const dx = bx - ax;
  const dy = by - ay;
  const sides: [number, number][] = [
    [-dx, ax - lo],
    [dx, hi - ax],
    [-dy, ay - lo],
    [dy, hi - ay],
  ];
  for (const [p, q] of sides) {
    if (p === 0) {
      if (q < 0) return null;
    } else {
      const t = q / p;
      if (p < 0) {
        if (t > t1) return null;
        if (t > t0) t0 = t;
      } else {
        if (t < t0) return null;
        if (t < t1) t1 = t;
      }
    }
  }
  return [ax + t0 * dx, ay + t0 * dy, ax + t1 * dx, ay + t1 * dy] as const;
}

/** Bresenham polylines of feature `f`, drawn with a square brush `width` pixels wide. */
export function strokeFeature(layer: Layer, f: number, g: Grid, out: Uint8Array, value: number, width = 1) {
  const { size, scale, ox, oy } = g;
  const c = layer.coords;
  const r0 = layer.featRing[f];
  const off = (width - 1) >> 1;
  const plot = (x: number, y: number) => {
    for (let dy = 0; dy < width; dy++)
      for (let dx = 0; dx < width; dx++) {
        const i = x + dx - off;
        const j = y + dy - off;
        if (i >= 0 && j >= 0 && i < size && j < size) out[j * size + i] = value;
      }
  };
  for (let r = r0; r < r0 + layer.featRings[f]; r++) {
    if (!boxHits(layer.ringBox, r, g)) continue;
    const n = layer.ringPoints[r];
    const o = layer.ringOffset[r];
    for (let k = 1; k < n; k++) {
      const seg = clipSegment(
        c[o + k * 2 - 2] * scale - ox,
        c[o + k * 2 - 1] * scale - oy,
        c[o + k * 2] * scale - ox,
        c[o + k * 2 + 1] * scale - oy,
        -width,
        size + width
      );
      if (!seg) continue;
      let x = Math.floor(seg[0]);
      let y = Math.floor(seg[1]);
      const qi = Math.floor(seg[2]);
      const qj = Math.floor(seg[3]);
      const dx = Math.abs(qi - x);
      const dy = -Math.abs(qj - y);
      const sx = x < qi ? 1 : -1;
      const sy = y < qj ? 1 : -1;
      let err = dx + dy;
      for (;;) {
        plot(x, y);
        if (x === qi && y === qj) break;
        const e2 = 2 * err;
        if (e2 >= dy) {
          err += dy;
          x += sx;
        }
        if (e2 <= dx) {
          err += dx;
          y += sy;
        }
      }
    }
  }
}
