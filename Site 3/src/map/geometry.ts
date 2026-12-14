/**
 * Geometry layers from public/data/<layer>-<lod>.bin, and the pixel rasterisers that draw them.
 *
 * File layout (all little-endian, 4-byte words):
 *   u32 [features, rings, floats]
 *   u32 [attr, ringCount] × features
 *   u32 ringPoints × rings
 *   f32 [x, y, ...] Web Mercator coordinates, or tile-local ones (see Layer.k)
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
  /**
   * Coordinates are `ox + coord · k` in Mercator units. Streamed tiles keep theirs local to the
   * tile (k = tile size), so 32-bit floats stay exact to a fraction of a pixel at street level.
   */
  ox: number;
  oy: number;
  k: number;
  /** Bounding box of each ring and feature (Mercator units): x0, y0, x1, y1. */
  ringBox: Float64Array;
  featBox: Float64Array;
}

export function parseLayer(buf: ArrayBuffer, origin = { ox: 0, oy: 0, k: 1 }): Layer {
  const { ox, oy, k } = origin;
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
      const x = ox + coords[i] * k;
      const y = oy + coords[i + 1] * k;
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
  return { attrs, featRing, featRings, ringOffset, ringPoints, coords, ox, oy, k, ringBox, featBox };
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
export function fillFeature(layer: Layer, f: number, g: Grid, out: Uint8Array | Uint16Array, value: number) {
  const { size } = g;
  // Pixel = coord · scale + offset (the layer's origin folded in, in double precision)
  const scale = layer.k * g.scale;
  const ox = g.ox - layer.ox * g.scale;
  const oy = g.oy - layer.oy * g.scale;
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
  // Only the rows the edges span (most features are small: a building in a city tile)
  let yTop = Infinity;
  let yBottom = -Infinity;
  for (let e = 0; e < ne; e++) {
    if (edgeBuf[e * 4] < yTop) yTop = edgeBuf[e * 4];
    if (edgeBuf[e * 4 + 1] > yBottom) yBottom = edgeBuf[e * 4 + 1];
  }
  const jEnd = Math.min(size, Math.ceil(yBottom));
  for (let j = Math.max(0, Math.floor(yTop - 0.5)); j < jEnd; j++) {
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

/** Visit every segment of feature `f` in pixel coordinates (unclipped), ring by ring. */
function eachSegment(
  layer: Layer,
  f: number,
  g: Grid,
  fn: (ax: number, ay: number, bx: number, by: number, first: boolean) => void
) {
  const c = layer.coords;
  const scale = layer.k * g.scale;
  const ox = g.ox - layer.ox * g.scale;
  const oy = g.oy - layer.oy * g.scale;
  const r0 = layer.featRing[f];
  for (let r = r0; r < r0 + layer.featRings[f]; r++) {
    if (!boxHits(layer.ringBox, r, g)) continue;
    const n = layer.ringPoints[r];
    const o = layer.ringOffset[r];
    for (let k = 1; k < n; k++) {
      // Outlines cut at 180° run along the edge of the world there: no real line, the world wraps on
      const wa = layer.ox + c[o + k * 2 - 2] * layer.k;
      const wb = layer.ox + c[o + k * 2] * layer.k;
      if ((wa < 1e-7 && wb < 1e-7) || (wa > 1 - 1e-7 && wb > 1 - 1e-7)) continue;
      fn(
        c[o + k * 2 - 2] * scale - ox,
        c[o + k * 2 - 1] * scale - oy,
        c[o + k * 2] * scale - ox,
        c[o + k * 2 + 1] * scale - oy,
        k === 1
      );
    }
  }
}

/** Bresenham line from (ax, ay) to (bx, by), clipped to the grid, with a square brush. */
function line(
  out: Uint8Array,
  size: number,
  value: number,
  width: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
) {
  const seg = clipSegment(ax, ay, bx, by, -width, size + width);
  if (!seg) return;
  const off = (width - 1) >> 1;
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
    for (let v = 0; v < width; v++)
      for (let u = 0; u < width; u++) {
        const i = x + u - off;
        const j = y + v - off;
        if (i >= 0 && j >= 0 && i < size && j < size) out[j * size + i] = value;
      }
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

/** Fill a convex polygon (pixel coordinates, flat [x, y, …]) by pixel centres. */
function fillConvex(out: Uint8Array, size: number, value: number, pts: number[]) {
  let y0 = Infinity;
  let y1 = -Infinity;
  for (let i = 1; i < pts.length; i += 2) {
    y0 = Math.min(y0, pts[i]);
    y1 = Math.max(y1, pts[i]);
  }
  const n = pts.length / 2;
  for (let j = Math.max(0, Math.ceil(y0 - 0.5)); j < Math.min(size, Math.ceil(y1 - 0.5)); j++) {
    const yc = j + 0.5;
    let lo = Infinity;
    let hi = -Infinity;
    for (let k = 0; k < n; k++) {
      const ax = pts[k * 2];
      const ay = pts[k * 2 + 1];
      const bx = pts[((k + 1) % n) * 2];
      const by = pts[((k + 1) % n) * 2 + 1];
      if (ay > yc === by > yc) continue;
      const x = ax + ((yc - ay) * (bx - ax)) / (by - ay);
      lo = Math.min(lo, x);
      hi = Math.max(hi, x);
    }
    const from = Math.max(0, Math.ceil(lo - 0.5));
    const to = Math.min(size, Math.ceil(hi - 0.5));
    for (let i = from; i < to; i++) out[j * size + i] = value;
  }
}

/** A filled disc of radius r around (cx, cy). */
function disc(out: Uint8Array, size: number, value: number, cx: number, cy: number, r: number) {
  const r2 = r * r;
  for (let j = Math.max(0, Math.floor(cy - r)); j <= Math.min(size - 1, Math.ceil(cy + r)); j++)
    for (let i = Math.max(0, Math.floor(cx - r)); i <= Math.min(size - 1, Math.ceil(cx + r)); i++)
      if ((i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2 <= r2) out[j * size + i] = value;
}

/**
 * Polylines of feature `f`, `width` pixels wide: Bresenham with a square brush for thin lines,
 * true-width quads with round joins for wide ones (real road widths close up).
 */
export function strokeFeature(layer: Layer, f: number, g: Grid, out: Uint8Array, value: number, width = 1) {
  const size = g.size;
  if (width <= 3) {
    eachSegment(layer, f, g, (ax, ay, bx, by) => line(out, size, value, width, ax, ay, bx, by));
    return;
  }
  const h = width / 2;
  eachSegment(layer, f, g, (ax, ay, bx, by, first) => {
    const lo = -width;
    const hi = size + width;
    if ((ax < lo && bx < lo) || (ay < lo && by < lo) || (ax > hi && bx > hi) || (ay > hi && by > hi)) return;
    const len = Math.hypot(bx - ax, by - ay);
    if (len > 0) {
      const nx = (-(by - ay) / len) * h;
      const ny = ((bx - ax) / len) * h;
      fillConvex(out, size, value, [ax + nx, ay + ny, bx + nx, by + ny, bx - nx, by - ny, ax - nx, ay - ny]);
    }
    if (first) disc(out, size, value, ax, ay, h);
    disc(out, size, value, bx, by, h);
  });
}

/** A line `offset` pixels to the right of each segment of feature `f` (lane lines, the two rails). */
export function strokeOffset(
  layer: Layer,
  f: number,
  g: Grid,
  out: Uint8Array,
  value: number,
  offset: number,
  width = 1
) {
  const size = g.size;
  eachSegment(layer, f, g, (ax, ay, bx, by) => {
    const len = Math.hypot(bx - ax, by - ay);
    if (!len) return;
    const nx = (-(by - ay) / len) * offset;
    const ny = ((bx - ax) / len) * offset;
    line(out, size, value, width, ax + nx, ay + ny, bx + nx, by + ny);
  });
}

/**
 * Walk along each line of feature `f`, calling `fn` every `step` pixels with the point and the
 * unit direction there; `d` is the distance walked since the start of the line. Stretches far
 * outside the grid are skipped without walking them.
 */
export function walkFeature(
  layer: Layer,
  f: number,
  g: Grid,
  step: number,
  fn: (x: number, y: number, tx: number, ty: number, d: number) => void,
  pad = 4
) {
  const size = g.size;
  let walked = 0;
  let next = 0;
  eachSegment(layer, f, g, (ax, ay, bx, by, first) => {
    if (first) {
      walked = 0;
      next = 0;
    }
    const len = Math.hypot(bx - ax, by - ay);
    if (!len) return;
    const end = walked + len;
    const out =
      (ax < -pad && bx < -pad) ||
      (ay < -pad && by < -pad) ||
      (ax > size + pad && bx > size + pad) ||
      (ay > size + pad && by > size + pad);
    if (out) {
      if (next < end) next += Math.ceil((end - next) / step) * step;
    } else {
      const tx = (bx - ax) / len;
      const ty = (by - ay) / len;
      for (; next < end; next += step) {
        const t = next - walked;
        fn(ax + tx * t, ay + ty * t, tx, ty, next);
      }
    }
    walked = end;
  });
}

/** Set one pixel (when inside the grid). */
export function plot(out: Uint8Array, size: number, x: number, y: number, value: number) {
  const i = Math.floor(x);
  const j = Math.floor(y);
  if (i >= 0 && j >= 0 && i < size && j < size) out[j * size + i] = value;
}

/** A line between two pixel points (for patterns along a walk: sleepers, crossings). */
export function segment(out: Uint8Array, size: number, value: number, ax: number, ay: number, bx: number, by: number) {
  line(out, size, value, 1, ax, ay, bx, by);
}

/** A building's frame in pixels: centre, long axis (unit), half length along it and half width. */
export interface Frame {
  cx: number;
  cy: number;
  ax: number;
  ay: number;
  half: number;
  width: number;
  /** Area of the outer ring in square pixels (how far the shape is from a plain rectangle). */
  area: number;
}

/**
 * The frame of feature `f`'s outer ring: its long axis runs along its longest edge, and the
 * half sizes are measured along and across that axis (enough to lay a ridge on a roof).
 */
export function featureFrame(layer: Layer, f: number, g: Grid): Frame {
  const r = layer.featRing[f];
  const n = layer.ringPoints[r];
  const o = layer.ringOffset[r];
  const c = layer.coords;
  const scale = layer.k * g.scale;
  const ox = g.ox - layer.ox * g.scale;
  const oy = g.oy - layer.oy * g.scale;
  const X = (i: number) => c[o + i * 2] * scale - ox;
  const Y = (i: number) => c[o + i * 2 + 1] * scale - oy;
  let ax = 1;
  let ay = 0;
  let best = -1;
  let mx = 0;
  let my = 0;
  let twice = 0;
  for (let i = 0; i < n; i++) {
    const k = (i + 1) % n;
    twice += X(i) * Y(k) - X(k) * Y(i);
    mx += X(i) / n;
    my += Y(i) / n;
    const j = (i + 1) % n;
    const dx = X(j) - X(i);
    const dy = Y(j) - Y(i);
    const l = dx * dx + dy * dy;
    if (l > best) {
      best = l;
      const len = Math.sqrt(l) || 1;
      ax = dx / len;
      ay = dy / len;
    }
  }
  let a0 = Infinity;
  let a1 = -Infinity;
  let b0 = Infinity;
  let b1 = -Infinity;
  for (let i = 0; i < n; i++) {
    const dx = X(i) - mx;
    const dy = Y(i) - my;
    const a = dx * ax + dy * ay;
    const b = -dx * ay + dy * ax;
    a0 = Math.min(a0, a);
    a1 = Math.max(a1, a);
    b0 = Math.min(b0, b);
    b1 = Math.max(b1, b);
  }
  // The longer side is the axis
  if (b1 - b0 > a1 - a0) {
    [ax, ay] = [-ay, ax];
    [a0, a1, b0, b1] = [b0, b1, -a1, -a0];
  }
  const am = (a0 + a1) / 2;
  const bm = (b0 + b1) / 2;
  return {
    cx: mx + ax * am - ay * bm,
    cy: my + ay * am + ax * bm,
    ax,
    ay,
    half: (a1 - a0) / 2,
    width: (b1 - b0) / 2,
    area: Math.abs(twice) / 2,
  };
}

/** Fill a convex quad or polygon given in pixel coordinates (a parked car, a crossing bar). */
export function fillPolygon(out: Uint8Array, size: number, value: number, pts: number[]) {
  fillConvex(out, size, value, pts);
}
