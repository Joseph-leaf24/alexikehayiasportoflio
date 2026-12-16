/**
 * Geometry layers from public/data/<layer>-<lod>.bin, and the pixel rasterisers that draw them.
 *
 * File layout (all little-endian, 4-byte words):
 *   u32 [features, rings, floats]
 *   u32 [attr, ringCount] × features
 *   u32 ringPoints × rings
 *   f32 [x, y, ...] Web Mercator coordinates, or tile-local ones (see Layer.k)
 *   u32 a second word × features (optional: streamed building tiles, see Layer.more)
 * A ring of one point is a "dot": a feature too small to fill at that level of detail.
 */

export interface Layer {
  attrs: Uint32Array;
  /** A second word per feature, when the layer has them (buildings: the roof, see ROOF_SHAPE). */
  more?: Uint32Array;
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
    // The box in the file's own units, then once into Mercator (k > 0)
    for (let i = off, end = off + n * 2; i < end; i += 2) {
      const x = coords[i];
      const y = coords[i + 1];
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
    x0 = ox + x0 * k;
    x1 = ox + x1 * k;
    y0 = oy + y0 * k;
    y1 = oy + y1 * k;
    // (written one by one: an array per ring is a lot of garbage in a chunk of 100 000 rings)
    ringBox[r * 4] = x0;
    ringBox[r * 4 + 1] = y0;
    ringBox[r * 4 + 2] = x1;
    ringBox[r * 4 + 3] = y1;
    off += n * 2;
  }
  const featBox = new Float64Array(nf * 4);
  for (let f = 0; f < nf; f++) {
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (let r = featRing[f], end = featRing[f] + featRings[f]; r < end; r++) {
      const q = r * 4;
      if (ringBox[q] < x0) x0 = ringBox[q];
      if (ringBox[q + 1] < y0) y0 = ringBox[q + 1];
      if (ringBox[q + 2] > x1) x1 = ringBox[q + 2];
      if (ringBox[q + 3] > y1) y1 = ringBox[q + 3];
    }
    featBox[f * 4] = x0;
    featBox[f * 4 + 1] = y0;
    featBox[f * 4 + 2] = x1;
    featBox[f * 4 + 3] = y1;
  }
  const more =
    buf.byteLength >= (words + nfloat + nf) * 4 && nf ? new Uint32Array(buf, (words + nfloat) * 4, nf) : undefined;
  return { attrs, more, featRing, featRings, ringOffset, ringPoints, coords, ox, oy, k, ringBox, featBox };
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

/** The longer side of feature `f`'s bounding box, in pixels of the grid. */
export const featureSpan = (layer: Layer, f: number, g: Grid) =>
  Math.max(layer.featBox[f * 4 + 2] - layer.featBox[f * 4], layer.featBox[f * 4 + 3] - layer.featBox[f * 4 + 1]) *
  g.scale;

// Scratch space reused across fills
let edgeBuf = new Float64Array(4096 * 4);
let xs = new Float64Array(256);
let order = new Uint32Array(4096);
const active: number[] = [];

/**
 * Even–odd scanline fill of every ring of feature `f`: sets out[j·size + i] = value for each pixel
 * whose centre lies inside (and out2 to value2 there, when given: one pass for two buffers). Dots
 * set the one pixel they fall in.
 */
export function fillFeature(
  layer: Layer,
  f: number,
  g: Grid,
  out: Uint8Array | Uint16Array,
  value: number,
  out2: Uint8Array | Uint16Array | null = null,
  value2 = 0
) {
  const { size } = g;
  // Pixel = coord · scale + offset (the layer's origin folded in, in double precision)
  const scale = layer.k * g.scale;
  const ox = g.ox - layer.ox * g.scale;
  const oy = g.oy - layer.oy * g.scale;
  // Most features in a city tile are houses smaller than a pixel: when the outline covers no pixel
  // centre there is nothing to fill (only dots, below, still set their pixel)
  const fb = layer.featBox;
  const centres =
    Math.ceil(fb[f * 4 + 2] * g.scale - g.ox - 0.5) > Math.ceil(fb[f * 4] * g.scale - g.ox - 0.5) &&
    Math.ceil(fb[f * 4 + 3] * g.scale - g.oy - 0.5) > Math.ceil(fb[f * 4 + 1] * g.scale - g.oy - 0.5);
  let ne = 0;
  const r0 = layer.featRing[f];
  for (let r = r0; r < r0 + layer.featRings[f]; r++) {
    const n = layer.ringPoints[r];
    if (!centres && n !== 1) continue;
    if (!boxHits(layer.ringBox, r, g)) continue;
    const o = layer.ringOffset[r];
    const c = layer.coords;
    if (n === 1) {
      const i = Math.floor(c[o] * scale - ox);
      const j = Math.floor(c[o + 1] * scale - oy);
      if (i >= 0 && j >= 0 && i < size && j < size) {
        out[j * size + i] = value;
        if (out2) out2[j * size + i] = value2;
      }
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
  const idx = order;
  for (let e = 0; e < ne; e++) idx[e] = e;
  // By top edge: an insertion sort for the handful of edges of a building, no comparator calls
  if (ne <= 32)
    for (let a = 1; a < ne; a++) {
      const e = idx[a];
      const y = edgeBuf[e * 4];
      let b = a - 1;
      for (; b >= 0 && edgeBuf[idx[b] * 4] > y; b--) idx[b + 1] = idx[b];
      idx[b + 1] = e;
    }
  else order.subarray(0, ne).sort((a, b) => edgeBuf[a * 4] - edgeBuf[b * 4]);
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
    // The crossings in order: a swap for the usual two, an insertion sort for a few
    if (nx === 2) {
      if (xs[0] > xs[1]) {
        const t = xs[0];
        xs[0] = xs[1];
        xs[1] = t;
      }
    } else if (nx <= 16)
      for (let a = 1; a < nx; a++) {
        const v = xs[a];
        let b = a - 1;
        for (; b >= 0 && xs[b] > v; b--) xs[b + 1] = xs[b];
        xs[b + 1] = v;
      }
    else xs.subarray(0, nx).sort();
    const base = j * size;
    for (let k = 0; k + 1 < nx; k += 2) {
      const from = Math.max(0, Math.ceil(xs[k] - 0.5));
      const to = Math.min(size, Math.ceil(xs[k + 1] - 0.5));
      for (let i = from; i < to; i++) out[base + i] = value;
      if (out2) for (let i = from; i < to; i++) out2[base + i] = value2;
    }
  }
}

/** The clipped segment from clipInto (reused: no array per segment). */
const clipped = new Float64Array(4);

/**
 * Liang–Barsky: clip segment a→b to [lo, hi]² into `clipped`; false when it misses. Most segments
 * lie wholly inside and are copied as they are.
 */
function clipInto(ax: number, ay: number, bx: number, by: number, lo: number, hi: number) {
  if (ax >= lo && ax <= hi && ay >= lo && ay <= hi && bx >= lo && bx <= hi && by >= lo && by <= hi) {
    clipped[0] = ax;
    clipped[1] = ay;
    clipped[2] = bx;
    clipped[3] = by;
    return true;
  }
  let t0 = 0;
  let t1 = 1;
  const dx = bx - ax;
  const dy = by - ay;
  // The four sides: p · t ≤ q
  for (let side = 0; side < 4; side++) {
    const p = side === 0 ? -dx : side === 1 ? dx : side === 2 ? -dy : dy;
    const q = side === 0 ? ax - lo : side === 1 ? hi - ax : side === 2 ? ay - lo : hi - ay;
    if (p === 0) {
      if (q < 0) return false;
    } else {
      const t = q / p;
      if (p < 0) {
        if (t > t1) return false;
        if (t > t0) t0 = t;
      } else {
        if (t < t0) return false;
        if (t < t1) t1 = t;
      }
    }
  }
  clipped[0] = ax + t0 * dx;
  clipped[1] = ay + t0 * dy;
  clipped[2] = ax + t1 * dx;
  clipped[3] = ay + t1 * dy;
  return true;
}

/** Liang–Barsky: clip segment a→b to [lo, hi]², or null when it misses. */
export function clipSegment(ax: number, ay: number, bx: number, by: number, lo: number, hi: number) {
  return clipInto(ax, ay, bx, by, lo, hi) ? ([clipped[0], clipped[1], clipped[2], clipped[3]] as const) : null;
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
  if (!clipInto(ax, ay, bx, by, -width, size + width)) return;
  const seg = clipped;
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

/** Pixels of the polyline being walked (x, y pairs) and whether each step ran mostly across (1) or down (0). */
let pathXY = new Int32Array(4096);
let pathAcross = new Uint8Array(2048);

/**
 * A thin polyline (1 – 3 pixels wide) the way a pixel artist would draw it: each line of the
 * feature walked as one path, so the turns between its segments don't leave doubled corners
 * (a pixel that only makes an L where a diagonal step would do is dropped), and drawn 2 or 3
 * pixels thick across its direction rather than with a square brush, so a diagonal road is no
 * heavier than a straight one.
 */
function strokeThin(layer: Layer, f: number, g: Grid, out: Uint8Array, value: number, width: number) {
  const size = g.size;
  const off = (width - 1) >> 1;
  let n = 0;
  const put = (x: number, y: number) => {
    if (x >= 0 && y >= 0 && x < size && y < size) out[y * size + x] = value;
  };
  const flush = () => {
    let px = 0;
    let py = 0;
    let pa = -1;
    let kept = 0;
    for (let k = 0; k < n; k++) {
      const x = pathXY[k * 2];
      const y = pathXY[k * 2 + 1];
      // An L-corner: a sideways step then a step down (or the other way) where one diagonal step
      // reaches the same pixel
      if (kept && k + 1 < n) {
        const nx = pathXY[k * 2 + 2];
        const ny = pathXY[k * 2 + 3];
        if (
          Math.abs(x - px) + Math.abs(y - py) === 1 &&
          Math.abs(nx - x) + Math.abs(ny - y) === 1 &&
          Math.abs(nx - px) === 1 &&
          Math.abs(ny - py) === 1
        )
          continue;
      }
      const across = pathAcross[k];
      if (width === 1) put(x, y);
      else if (pa >= 0 && pa !== across)
        // Where the line turns between running across and down, a square fills the join
        for (let v = 0; v < width; v++) for (let u = 0; u < width; u++) put(x + u - off, y + v - off);
      else if (across) for (let v = 0; v < width; v++) put(x, y + v - off);
      else for (let u = 0; u < width; u++) put(x + u - off, y);
      px = x;
      py = y;
      pa = across;
      kept++;
    }
    n = 0;
  };
  const add = (x: number, y: number, across: number) => {
    if (n) {
      const lx = pathXY[n * 2 - 2];
      const ly = pathXY[n * 2 - 1];
      if (lx === x && ly === y) return;
      // Not next to the last pixel (the line left the grid and came back): a new path
      if (Math.abs(lx - x) > 1 || Math.abs(ly - y) > 1) flush();
    }
    if (n >= pathAcross.length) {
      const xy = new Int32Array(pathXY.length * 2);
      xy.set(pathXY);
      pathXY = xy;
      const ac = new Uint8Array(pathAcross.length * 2);
      ac.set(pathAcross);
      pathAcross = ac;
    }
    pathXY[n * 2] = x;
    pathXY[n * 2 + 1] = y;
    pathAcross[n] = across;
    n++;
  };
  eachSegment(layer, f, g, (ax, ay, bx, by, first) => {
    if (first) flush();
    if (!clipInto(ax, ay, bx, by, -width - 1, size + width + 1)) {
      flush();
      return;
    }
    const seg = clipped;
    let x = Math.floor(seg[0]);
    let y = Math.floor(seg[1]);
    const qi = Math.floor(seg[2]);
    const qj = Math.floor(seg[3]);
    const dx = Math.abs(qi - x);
    const dy = -Math.abs(qj - y);
    const across = dx >= -dy ? 1 : 0;
    const sx = x < qi ? 1 : -1;
    const sy = y < qj ? 1 : -1;
    let err = dx + dy;
    for (;;) {
      add(x, y, across);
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
  });
  flush();
}

/**
 * Polylines of feature `f`, `width` pixels wide: Bresenham with a square brush for thin lines,
 * true-width quads with round joins for wide ones (real road widths close up).
 */
export function strokeFeature(layer: Layer, f: number, g: Grid, out: Uint8Array, value: number, width = 1) {
  const size = g.size;
  if (width <= 3) {
    strokeThin(layer, f, g, out, value, width);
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

/** Each line of a feature as walkFeature walks it: its length, and its two ends with the way out of each. */
export interface LineEnds {
  len: number;
  /** Start point and the unit direction pointing away from the line there. */
  ax: number;
  ay: number;
  atx: number;
  aty: number;
  /** End point and the unit direction pointing away from the line there. */
  bx: number;
  by: number;
  btx: number;
  bty: number;
}

export function featureEnds(layer: Layer, f: number, g: Grid): LineEnds[] {
  const out: LineEnds[] = [];
  let cur: LineEnds | null = null;
  eachSegment(layer, f, g, (ax, ay, bx, by, first) => {
    const len = Math.hypot(bx - ax, by - ay);
    if (first || !cur) {
      cur = { len: 0, ax, ay, atx: 0, aty: 0, bx, by, btx: 0, bty: 0 };
      out.push(cur);
    }
    if (!len) return;
    if (!cur.len) {
      cur.atx = (ax - bx) / len;
      cur.aty = (ay - by) / len;
    }
    cur.len += len;
    cur.bx = bx;
    cur.by = by;
    cur.btx = (bx - ax) / len;
    cur.bty = (by - ay) / len;
  });
  return out;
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
