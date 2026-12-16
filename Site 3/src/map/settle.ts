/**
 * Buildings where OpenStreetMap has none yet. Much of the world is mapped house by house, but
 * whole cities are not (Handan, Kano, Lahore, the outskirts of Lima): there the map knows the
 * streets and, from the World Settlement Footprint (DLR, 10 m), exactly which ground is built
 * over, but not the buildings themselves.
 *
 * This lays them out from those two real sources: on a lattice fixed to the world (so a house stays
 * where it is from zoom to zoom and across tile edges), wherever the footprint says the ground is
 * built and no road, rail, water or mapped building is in the way, each turned to face its nearest
 * street. The kind follows the region and how many people live there: detached houses with yards
 * in North America and Oceania, packed flat-roofed houses from Morocco to Bangladesh, tin roofs
 * across Africa, slab blocks of flats turned to the south in China, panel blocks across the former
 * Soviet Union, and in every dense core mid-rise blocks; sheds on industrial land.
 *
 * A district already mapped (OSM's buildings cover a fair share of what the footprint calls built)
 * is left alone, so a well-mapped town never gets extra houses in its gardens.
 */
import type { Grid, Layer } from "./geometry";
import { walkFeature } from "./geometry";
import { hash } from "./hash";
import { estimateHeight, LAND, OSM_ROAD } from "./osmCodes";

/** How buildings are laid out in a region. */
export type SettleStyle = "detached" | "compact" | "tin" | "slab" | "panel";

/** The way settlements are built at a point (lon, lat in degrees). */
export function settleStyle(lon: number, lat: number): SettleStyle {
  if (lon < -30) return lat > 23 || lat < -30 ? "detached" : "compact";
  // Europe: houses, and Soviet panel blocks in the east
  if (lon > -30 && lon < 40 && lat > 36) return lon > 23 && lat > 44 ? "panel" : "detached";
  if (lat > 40 && lon >= 40 && lon < 135) return lon > 73 && lat < 50 ? "slab" : "panel";
  if (lon > 98 && lat > 18) return "slab";
  if (lon > 110 && lat < -8) return "detached";
  if (lon > 165 || (lon > 110 && lat < 0)) return "detached";
  if (lon > 92) return "compact";
  if (lat < 15 && lon < 52) return "tin";
  return "compact";
}

/** Land uses buildings never stand on (fields, woods, parks, sport, airfields…). */
const OPEN = new Uint8Array(64);
for (const k of [
  LAND.Wood,
  LAND.Farmland,
  LAND.Grass,
  LAND.Park,
  LAND.Wetland,
  LAND.Sand,
  LAND.Rock,
  LAND.Ice,
  LAND.Cemetery,
  LAND.Quarry,
  LAND.Railway,
  LAND.Sport,
  LAND.Apron,
  LAND.Taxiway,
  LAND.Runway,
  LAND.Orchard,
  LAND.Vineyard,
  LAND.Greenhouse,
  LAND.Allotment,
  LAND.Plaza,
  LAND.Landfill,
  LAND.Platform,
  LAND.Pier,
  LAND.Bridge,
  LAND.Golf,
  LAND.Playground,
])
  OPEN[k] = 1;

export interface SettleInput {
  g: Grid;
  z: number;
  /** Tile centre, degrees. */
  lon: number;
  lat: number;
  /** Metres per art pixel. */
  mPerPx: number;
  /** Share of the ground built over at a pixel (0 – 255), or null where unknown. */
  builtAt: ((i: number, j: number) => number) | null;
  /** People per km² around a pixel. */
  people: (i: number, j: number) => number;
  lu: Uint8Array;
  road: Uint8Array;
  rail: Uint8Array;
  /** Water at a pixel. */
  wet: (q: number) => boolean;
  /** Mapped buildings already drawn (feature ids). */
  bld: Uint16Array;
  /** The tile's streets, to turn houses to face them (close up only). */
  roads: Layer | null;
  /** The average building height (metres) around a pixel, where known (GHSL), else 0. */
  heightAt?: ((i: number, j: number) => number) | null;
}

/** Laid-out buildings, in the grid's pixels: centre, long axis, half length and half width. */
export interface Settlement {
  count: number;
  cx: Float32Array;
  cy: Float32Array;
  ax: Float32Array;
  ay: Float32Array;
  half: Float32Array;
  width: Float32Array;
  /** Height in decimetres (as OSM's buildings carry it). */
  height: Uint16Array;
  /** 1 for a flat roof. */
  flat: Uint8Array;
  /** Which of the region's roof colours (most of a district alike). */
  tone: Uint8Array;
  /** The lot's own hash (fixed to the world, not the tile): its roof shape and details. */
  seed: Uint32Array;
}

export const NO_SETTLEMENT: Settlement = {
  count: 0,
  cx: new Float32Array(0),
  cy: new Float32Array(0),
  ax: new Float32Array(0),
  ay: new Float32Array(0),
  half: new Float32Array(0),
  width: new Float32Array(0),
  height: new Uint16Array(0),
  flat: new Uint8Array(0),
  tone: new Uint8Array(0),
  seed: new Uint32Array(0),
};

let seedBuf = new Int32Array(0);
let tanBuf = new Float32Array(0);

/**
 * For every pixel, the nearest street pixel (its index) and the street's direction there, by two
 * chamfer passes from the pixels the streets walk through.
 */
function streetField(roads: Layer, g: Grid) {
  const S = g.size;
  const n = S * S;
  if (seedBuf.length < n) {
    seedBuf = new Int32Array(n);
    tanBuf = new Float32Array(n * 2);
  }
  const seed = seedBuf;
  const tan = tanBuf;
  seed.fill(-1, 0, n);
  for (let f = 0; f < roads.attrs.length; f++) {
    const cls = roads.attrs[f] & 255;
    if (cls === OSM_ROAD.Ferry || cls === OSM_ROAD.Path) continue;
    const b = roads.featBox;
    const k = f * 4;
    if (
      b[k + 2] * g.scale < g.ox ||
      b[k] * g.scale > g.ox + S ||
      b[k + 3] * g.scale < g.oy ||
      b[k + 1] * g.scale > g.oy + S
    )
      continue;
    walkFeature(roads, f, g, 1, (x, y, tx, ty) => {
      const i = Math.floor(x);
      const j = Math.floor(y);
      if (i < 0 || j < 0 || i >= S || j >= S) return;
      const q = j * S + i;
      seed[q] = q;
      tan[q * 2] = tx;
      tan[q * 2 + 1] = ty;
    });
  }
  const d2 = (q: number, s: number) => {
    const dx = (q % S) - (s % S);
    const dy = ((q / S) | 0) - ((s / S) | 0);
    return dx * dx + dy * dy;
  };
  const relax = (q: number, o: number) => {
    const s = seed[o];
    if (s < 0) return;
    if (seed[q] < 0 || d2(q, s) < d2(q, seed[q])) seed[q] = s;
  };
  for (let j = 0; j < S; j++)
    for (let i = 0; i < S; i++) {
      const q = j * S + i;
      if (i > 0) relax(q, q - 1);
      if (j > 0) {
        relax(q, q - S);
        if (i > 0) relax(q, q - S - 1);
        if (i < S - 1) relax(q, q - S + 1);
      }
    }
  for (let j = S - 1; j >= 0; j--)
    for (let i = S - 1; i >= 0; i--) {
      const q = j * S + i;
      if (i < S - 1) relax(q, q + 1);
      if (j < S - 1) {
        relax(q, q + S);
        if (i < S - 1) relax(q, q + S + 1);
        if (i > 0) relax(q, q + S - 1);
      }
    }
  return { seed, tan, d2 };
}

/**
 * Lay out the buildings OSM is missing over grid `g`. Returns nothing where the tile's own
 * buildings already cover the built-up ground.
 */
export function settle(inp: SettleInput): Settlement {
  const { g, z, lu, road, rail, wet, bld, builtAt, mPerPx } = inp;
  const S = g.size;
  if (!builtAt) return NO_SETTLEMENT;
  const style = settleStyle(inp.lon, inp.lat);
  const cos = Math.cos((inp.lat * Math.PI) / 180);
  // A lot is a power-of-two square of the world (12 – 19 m), so lots line up across tiles and zooms
  const L = cos > 0.66 ? 21 : 20;
  const cell = g.scale / 2 ** L;
  const cellM = cell * mPerPx;
  // Districts (about 120 – 300 m) decide whether OSM already has the buildings
  const BL = Math.min(L - 3, z + 4);
  const block = g.scale / 2 ** BL;
  const blockKeyOf = (i: number, j: number) =>
    Math.floor((g.ox + i) / block) * 4096 + (Math.floor((g.oy + j) / block) & 4095);
  /** Per district: -1 where OSM already has the buildings, else the share of it built over (0 – 1). */
  const districts = new Map<number, number>();
  const district = (i: number, j: number) => {
    const key = blockKeyOf(i, j);
    let v = districts.get(key);
    if (v !== undefined) return v;
    const bx0 = Math.floor((g.ox + i) / block) * block - g.ox;
    const by0 = Math.floor((g.oy + j) / block) * block - g.oy;
    const i0 = Math.max(0, Math.floor(bx0));
    const j0 = Math.max(0, Math.floor(by0));
    const i1 = Math.min(S, Math.ceil(bx0 + block));
    const j1 = Math.min(S, Math.ceil(by0 + block));
    let built = 0;
    let have = 0;
    let all = 0;
    for (let jj = j0; jj < j1; jj++)
      for (let ii = i0; ii < i1; ii++) {
        all++;
        built += builtAt(ii, jj);
        if (bld[jj * S + ii]) have++;
      }
    // Zoomed out a mapped house takes a whole pixel, so the share it seems to cover is larger
    // (industry and yards cover a third of their plots or less, so a low bar)
    const need = z <= 13 ? 0.25 : z <= 14 ? 0.12 : 0.08;
    v = all === 0 || have / all >= (need * built) / (all * 255) ? -1 : built / (all * 255);
    districts.set(key, v);
    return v;
  };
  const field = inp.roads && z >= 15 ? streetField(inp.roads, g) : null;

  const out = {
    cx: [] as number[],
    cy: [] as number[],
    ax: [] as number[],
    ay: [] as number[],
    half: [] as number[],
    width: [] as number[],
    height: [] as number[],
    flat: [] as number[],
    tone: [] as number[],
    seed: [] as number[],
  };
  // The lattice cell being laid out (each lays out one building at most)
  let lot = 0;
  const blocked = (x: number, y: number) => {
    const i = Math.floor(x);
    const j = Math.floor(y);
    if (i < 0 || j < 0 || i >= S || j >= S) return false;
    const q = j * S + i;
    const r = road[q];
    return (r > 0 && r - 1 !== OSM_ROAD.Ferry) || rail[q] > 0 || bld[q] > 0 || OPEN[lu[q]] === 1 || wet(q);
  };
  /** Whether a rectangle (centre, axis, half sizes) is clear, tested on a grid over it. */
  const clear = (cx: number, cy: number, ax: number, ay: number, a: number, b: number) => {
    const n = Math.min(6, Math.max(2, Math.ceil(Math.max(a, b) / 2)));
    for (let u = 0; u <= n; u++)
      for (let v = 0; v <= n; v++) {
        const aa = (u / n - 0.5) * 2 * a;
        const bb = (v / n - 0.5) * 2 * b;
        if (blocked(cx + ax * aa - ay * bb, cy + ay * aa + ax * bb)) return false;
      }
    return true;
  };
  /** Turn to face the nearest street (close up), else keep to the lattice. */
  const facing = (x: number, y: number, h: number): [number, number] => {
    if (field) {
      const i = Math.min(S - 1, Math.max(0, Math.floor(x)));
      const j = Math.min(S - 1, Math.max(0, Math.floor(y)));
      const q = j * S + i;
      const s = field.seed[q];
      // Within about 80 m of a street the houses line it; further in, by the district
      if (s >= 0 && field.d2(q, s) * mPerPx * mPerPx < 6400) return [field.tan[s * 2], field.tan[s * 2 + 1]];
    }
    const t = ((h >>> 20) & 7) * 0.04;
    return [Math.cos(t), Math.sin(t)];
  };
  const add = (
    cx: number,
    cy: number,
    ax: number,
    ay: number,
    a: number,
    b: number,
    hDm: number,
    flat: boolean,
    tone: number
  ) => {
    // The long side along the axis
    if (b > a) {
      [a, b] = [b, a];
      [ax, ay] = [-ay, ax];
    }
    out.cx.push(cx);
    out.cy.push(cy);
    out.ax.push(ax);
    out.ay.push(ay);
    out.half.push(a);
    out.width.push(b);
    // As tall as the buildings around it are on average, where that is known
    const avg = inp.heightAt?.(cx, cy) ?? 0;
    if (avg > 0) hDm = estimateHeight(avg, 4 * a * b * inp.mPerPx * inp.mPerPx, ((lot >>> 8) & 1023) / 1023) * 10;
    out.height.push(Math.min(65535, Math.round(hDm)));
    out.flat.push(flat ? 1 : 0);
    out.tone.push(tone);
    out.seed.push(lot);
  };

  // Lots covering the grid, a little past it so a house across the edge is laid out in both tiles
  const c0 = Math.floor((g.ox - cell) / cell);
  const c1 = Math.ceil((g.ox + S + cell) / cell);
  const r0 = Math.floor((g.oy - cell) / cell);
  const r1 = Math.ceil((g.oy + S + cell) / cell);
  const m = 1 / mPerPx;
  for (let cy = r0; cy < r1; cy++)
    for (let cx = c0; cx < c1; cx++) {
      const h = hash(cx, cy + 7919);
      lot = h >>> 0;
      const px = (cx + 0.5) * cell - g.ox;
      const py = (cy + 0.5) * cell - g.oy;
      const pi = Math.floor(px);
      const pj = Math.floor(py);
      if (pi < 0 || pj < 0 || pi >= S || pj >= S) continue;
      const q = pj * S + pi;
      const use = lu[q];
      const share = builtAt(pi, pj) / 255;
      if (share < 0.2) continue;
      if (blocked(px, py)) continue;
      const area = district(pi, pj);
      if (area < 0) continue;
      // The district's own colour: most of its roofs alike, as they are on a real estate
      const dh = hash(Math.floor((g.ox + pi) / block), Math.floor((g.oy + pj) / block) + 31);
      const tone = (h & 3) === 0 ? (h >>> 8) & 255 : dh & 255;
      // People per km² from the night-lights grid (smoothed over about 7 km: a city's core reads
      // 1500 – 5000, its suburbs some hundreds)
      const ppl = inp.people(pi, pj);
      // Industry: big sheds on every few lots
      if (use === LAND.Industrial) {
        if (cx % 3 !== 0 || cy % 3 !== 0) continue;
        const a = (cellM * 1.05 + (h & 15)) * m;
        const b = (cellM * 0.75 + ((h >> 4) & 7)) * m;
        const [ax, ay] = facing(px + cell, py + cell, h);
        const ox = px + cell;
        const oy = py + cell;
        if (clear(ox, oy, ax, ay, a, b)) add(ox, oy, ax, ay, a, b, 70 + ((h >> 8) & 63), true, dh & 255);
        continue;
      }
      const commercial = use === LAND.Commercial || use === LAND.Civic;
      // Blocks of flats on a coarser lattice: slabs turned to the south in Chinese cities, panel
      // blocks in the east, mid-rise blocks in every other dense core and in town centres (a
      // village is built up too, but has few people around it)
      const blocks =
        (commercial && share > 0.4) ||
        (style === "slab" && ppl > 700 && area > 0.5) ||
        (style === "panel" && ppl > 800 && area > 0.55) ||
        (ppl > 2500 && area > 0.7);
      if (blocks) {
        const step = style === "slab" ? 4 : 3;
        if (cx % step !== 0 || cy % 3 !== 0) continue;
        const ox = px + cell * ((step - 1) / 2);
        const oy = py + cell;
        if ((h & 7) === 0) continue;
        let ax: number;
        let ay: number;
        if (style === "slab" && !commercial) {
          // Long east–west slabs, every flat facing south
          ax = 1;
          ay = 0;
        } else [ax, ay] = facing(ox, oy, h);
        // Each a little longer or shorter, so an estate is not a grid of one block
        const a = cellM * step * (0.3 + ((h >> 12) & 7) * 0.02) * m;
        const b = (style === "slab" || style === "panel" ? 6.5 : cellM * 0.85) * m;
        const storeys =
          style === "slab"
            ? ((h >> 16) & 7) === 0 && ppl > 1200
              ? 18 + ((h >>> 8) % 14)
              : 6 + ((h >>> 8) % 7)
            : style === "panel"
              ? 5 + ((h >>> 8) % 12)
              : 4 + ((h >>> 8) % (ppl > 4000 ? 10 : 5));
        if (clear(ox, oy, ax, ay, a, b)) add(ox, oy, ax, ay, a, b, storeys * 30, true, tone);
        continue;
      }
      // Houses: as many lots built as the footprint says the ground is
      const fill = style === "detached" ? 0.75 : 0.95;
      if ((h & 1023) / 1024 > share * fill) continue;
      const [ax, ay] = facing(px, py, h);
      // A little off the lot's centre, its size by the region's way of building
      const jx = ((((h >> 10) & 15) - 7.5) / 7.5) * cell * 0.08;
      const jy = ((((h >> 14) & 15) - 7.5) / 7.5) * cell * 0.08;
      const big = style === "detached" ? 0.36 : style === "tin" ? 0.34 : 0.43;
      let a = cell * (big + ((h >> 18) & 7) * 0.012);
      let b = cell * (big * 0.72 + ((h >> 21) & 7) * 0.01);
      if (cellM < 14) {
        a *= 1.2;
        b *= 1.2;
      }
      const flat = style === "compact" ? (h & 3) !== 0 : style === "tin" ? (h & 7) === 0 : (h & 15) === 0;
      const storeys = style === "compact" ? 1 + ((h >>> 24) % (ppl > 1500 ? 4 : 2)) : 1 + ((h >> 24) & 1);
      const x = px + jx;
      const y = py + jy;
      if (!clear(x, y, ax, ay, a, b)) {
        // A smaller house where the full one does not fit
        a *= 0.7;
        b *= 0.7;
        if (!clear(x, y, ax, ay, a, b)) continue;
      }
      add(x, y, ax, ay, a, b, 25 + storeys * 30, flat, tone);
    }
  const count = out.cx.length;
  if (!count) return NO_SETTLEMENT;
  return {
    count,
    cx: Float32Array.from(out.cx),
    cy: Float32Array.from(out.cy),
    ax: Float32Array.from(out.ax),
    ay: Float32Array.from(out.ay),
    half: Float32Array.from(out.half),
    width: Float32Array.from(out.width),
    height: Uint16Array.from(out.height),
    flat: Uint8Array.from(out.flat),
    tone: Uint8Array.from(out.tone),
    seed: Uint32Array.from(out.seed),
  };
}

/**
 * Fill building `k` of a settlement into `out` (and its height into `out2`), on a grid `size`
 * wide whose origin is `dx`, `dy` pixels from the settlement's. A house smaller than a pixel keeps
 * the pixel it stands in, as a mapped one does.
 */
export function fillSettled(
  st: Settlement,
  k: number,
  size: number,
  out: Uint16Array,
  value: number,
  out2: Uint16Array | null,
  value2: number,
  dx = 0,
  dy = 0
) {
  const cx = st.cx[k] + dx;
  const cy = st.cy[k] + dy;
  const ax = st.ax[k];
  const ay = st.ay[k];
  const a = st.half[k];
  const b = st.width[k];
  const ex = Math.abs(ax * a) + Math.abs(ay * b);
  const ey = Math.abs(ay * a) + Math.abs(ax * b);
  let any = false;
  for (let j = Math.max(0, Math.floor(cy - ey)); j <= Math.min(size - 1, Math.ceil(cy + ey)); j++)
    for (let i = Math.max(0, Math.floor(cx - ex)); i <= Math.min(size - 1, Math.ceil(cx + ex)); i++) {
      const x = i + 0.5 - cx;
      const y = j + 0.5 - cy;
      const u = x * ax + y * ay;
      const v = -x * ay + y * ax;
      if (u < -a || u >= a || v < -b || v >= b) continue;
      const q = j * size + i;
      out[q] = value;
      if (out2) out2[q] = value2;
      any = true;
    }
  if (!any && a < 1.5) {
    const i = Math.floor(cx);
    const j = Math.floor(cy);
    if (i >= 0 && j >= 0 && i < size && j < size && !out[j * size + i]) {
      out[j * size + i] = value;
      if (out2) out2[j * size + i] = value2;
    }
  }
}
