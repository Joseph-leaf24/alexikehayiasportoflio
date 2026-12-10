/**
 * Draws one map tile as pixel art: `art` × `art` pixels covering tile (tx, ty) at integer zoom z.
 * Every pixel is chosen from a palette; nothing is anti-aliased, so tiles stay crisp when scaled up.
 * One pass fills a day image and, when asked, the same tile at night with its lights on.
 */
import { featureHits, fillFeature, strokeFeature, type Grid } from "./geometry";
import { kmPerUnit, yToLat } from "./mercator";
import { LIGHTS, STYLES, darken, night, type StyleName } from "./palette";
import type { MapData } from "./store";
import { sampleGrid, terrainAt } from "./terrain";
import type { Place } from "./types";

/** Extra pixels drawn around the tile so outlines, casings and shallows match across tile edges. */
const M = 3;

const BAYER4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((v) => v / 16);
export const bayer = (gx: number, gy: number) => BAYER4[(gy & 3) * 4 + (gx & 3)];

export function hash(x: number, y: number) {
  let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

/** Field type at a global art pixel, or -1 for meadow and woodland (two fields in five). */
export function fieldAt(gx: number, gy: number) {
  const fy = Math.floor(gy / 12);
  const fh = hash(Math.floor((gx + (fy & 1) * 8) / 16) + 101, fy + 37);
  return fh % 5 < 2 ? -1 : fh % 3;
}

const BUFFERS = ["id", "lake", "ice", "urban", "line", "water", "town", "depth", "road", "rail"] as const;
type Scratch = Record<(typeof BUFFERS)[number], Uint8Array> & { size: number };
let scratch: Scratch | null = null;
function getScratch(size: number): Scratch {
  if (!scratch || scratch.size !== size) {
    const s = { size } as Scratch;
    for (const k of BUFFERS) s[k] = new Uint8Array(size * size);
    scratch = s;
  } else for (const k of BUFFERS) scratch[k].fill(0);
  return scratch;
}

const LINE_REGION = 1;
const LINE_RIVER = 2;

/** Settlement pixels: paved ground, the rows of a 3×3 house (roof light, roof, wall, door), parks. */
const T_PAVED = 1;
const T_ROOF_LIGHT = 2;
const T_ROOF = 3;
const T_WALL = 4;
const T_DOOR = 5;
const T_PARK = 6;
/** Zoom from which settlements are drawn from their population rather than from urban-area polygons. */
export const TOWN_ZOOM = 10;
/** Built-up radius in km for a population: 500 people ≈ 270 m, 50 000 ≈ 2.7 km. */
export const townRadiusKm = (pop: number) => Math.sqrt(Math.max(pop, 300) / 7000);

/** Road classes as stored in the roads layer (attr & 255). */
export const ROAD = { Motorway: 0, Trunk: 1, Primary: 2, Minor: 3, Ferry: 4 } as const;

/** Road width in pixels by class and zoom. */
export function roadWidth(cls: number, z: number) {
  if (cls === ROAD.Motorway) return z >= 10 ? 3 : z >= 7 ? 2 : 1;
  if (cls === ROAD.Trunk) return z >= 11 ? 3 : z >= 8 ? 2 : 1;
  if (cls === ROAD.Primary) return z >= 9 ? 2 : 1;
  if (cls === ROAD.Minor) return z >= 11 ? 2 : 1;
  return 1;
}

/**
 * Houses on a 4-pixel grid around each place, dense in the middle and thinning out to the edge;
 * the grid is global, so a town drawn across several tiles lines up. Places of 20 000+ also get
 * paved streets, avenues and parks.
 */
function drawTowns(places: Place[], g: Grid, town: Uint8Array) {
  const S = g.size;
  for (const pl of places) {
    const r = townRadiusKm(pl.pop) * (g.scale / kmPerUnit(yToLat(pl.y)));
    if (r < 1.5) continue;
    const cx = pl.x * g.scale - g.ox;
    const cy = pl.y * g.scale - g.oy;
    const reach = r * 1.25;
    const i0 = Math.max(0, Math.floor(cx - reach));
    const i1 = Math.min(S - 1, Math.ceil(cx + reach));
    const j0 = Math.max(0, Math.floor(cy - reach));
    const j1 = Math.min(S - 1, Math.ceil(cy + reach));
    const paved = pl.pop >= 20000;
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++) {
        const d = Math.hypot(i + 0.5 - cx, j + 0.5 - cy) / r;
        if (d > 1.25) continue;
        const gx = i + g.ox;
        const gy = j + g.oy;
        const lx = gx & 3;
        const ly = gy & 3;
        const p = j * S + i;
        const density = d < 0.5 ? 0.95 : d < 1 ? 0.95 - (d - 0.5) * 1.3 : (0.3 * (1.25 - d)) / 0.25;
        const has = (hash((gx >> 2) + 911, (gy >> 2) + 353) & 255) / 256 < density;
        let v = 0;
        // Towns get avenues every 32 pixels and the odd park between them
        if (paved && d < 0.95 && ((gx & 31) < 2 || (gy & 31) < 2)) v = T_PAVED;
        else if (paved && hash((gx >> 5) + 77, (gy >> 5) + 13) % 6 === 0) v = d < 0.9 ? T_PARK : 0;
        else if (lx === 3 || ly === 3) v = paved && d < 0.8 ? T_PAVED : 0;
        else if (has) v = ly === 0 ? T_ROOF_LIGHT : ly === 1 ? T_ROOF : lx === 1 ? T_DOOR : T_WALL;
        else if (paved && d < 0.45) v = T_PAVED;
        if (v > town[p]) town[p] = v;
      }
  }
}

export interface TileOptions {
  style: StyleName;
  /** Settlements near the tile (used from TOWN_ZOOM). */
  places?: Place[];
}

/**
 * Render tile (z, tx, ty) with level of detail `lod` into `day` (art × art, 0xAABBGGRR), and the
 * same tile after dark into `nightOut` when given.
 */
export function renderTile(
  data: MapData,
  z: number,
  tx: number,
  ty: number,
  lod: number,
  opts: TileOptions,
  day: Uint32Array,
  nightOut: Uint32Array | null = null
) {
  const { art, countries } = data.meta;
  const st = STYLES[opts.style];
  const S = art + M * 2;
  const g: Grid = { size: S, scale: art * 2 ** z, ox: tx * art - M, oy: ty * art - M };
  const s = getScratch(S);
  const { id, lake, ice, urban, line, water, town, depth, road, rail } = s;

  // Land, by country
  const cl = data.layer("countries", lod);
  if (cl) for (let f = 0; f < cl.attrs.length; f++) if (featureHits(cl, f, g)) fillFeature(cl, f, g, id, cl.attrs[f]);
  // Close one-pixel gaps that simplification leaves between neighbouring countries
  let seaPixels = 0;
  for (let j = 1; j < S - 1; j++)
    for (let i = 1; i < S - 1; i++) {
      const p = j * S + i;
      if (id[p]) continue;
      const a = id[p - 1];
      const b = id[p + 1];
      const c = id[p - S];
      const d = id[p + S];
      const land = (a ? 1 : 0) + (b ? 1 : 0) + (c ? 1 : 0) + (d ? 1 : 0);
      if (land >= 3) id[p] = a || b || c || d;
      else if (land === 2 && ((a && b && a !== b) || (c && d && c !== d))) id[p] = a || c;
      else seaPixels++;
    }

  const dl = seaPixels ? data.layer("depth", lod) : undefined;
  if (dl)
    for (let f = 0; f < dl.attrs.length; f++) if (featureHits(dl, f, g)) fillFeature(dl, f, g, depth, dl.attrs[f]);
  const ll = data.layer("lakes", lod);
  if (ll)
    for (let f = 0; f < ll.attrs.length; f++)
      if (ll.attrs[f] / 10 <= z + 1.5 && featureHits(ll, f, g)) fillFeature(ll, f, g, lake, 1);
  const gl = data.layer("glaciers", lod);
  if (gl && z >= 3) for (let f = 0; f < gl.attrs.length; f++) if (featureHits(gl, f, g)) fillFeature(gl, f, g, ice, 1);
  const ul = z >= 8 && z <= TOWN_ZOOM ? data.layer("urban", lod) : undefined;
  if (ul) for (let f = 0; f < ul.attrs.length; f++) if (featureHits(ul, f, g)) fillFeature(ul, f, g, urban, 1);
  const rl = z >= 6 ? data.layer("regions", lod) : undefined;
  if (rl)
    for (let f = 0; f < rl.attrs.length; f++)
      if (rl.attrs[f] / 10 <= z + 1 && featureHits(rl, f, g)) strokeFeature(rl, f, g, line, LINE_REGION);
  const rv = data.layer("rivers", lod);
  if (rv)
    for (let f = 0; f < rv.attrs.length; f++) {
      const minZ = (rv.attrs[f] & 255) / 10;
      const wide = rv.attrs[f] >> 8;
      if (minZ <= z + 1 && featureHits(rv, f, g)) strokeFeature(rv, f, g, line, LINE_RIVER, wide && z >= 7 ? 2 : 1);
    }
  const rw = z >= 5 ? data.layer("rails", lod) : undefined;
  if (rw)
    for (let f = 0; f < rw.attrs.length; f++)
      if (rw.attrs[f] / 10 <= z && featureHits(rw, f, g)) strokeFeature(rw, f, g, rail, 1);
  // Roads are stored minor first, so bigger roads are drawn over smaller ones
  const rd = data.layer("roads", lod);
  if (rd)
    for (let f = 0; f < rd.attrs.length; f++) {
      const cls = rd.attrs[f] & 255;
      if ((rd.attrs[f] >> 8) / 10 <= z && featureHits(rd, f, g))
        strokeFeature(rd, f, g, road, cls + 1, roadWidth(cls, z));
    }
  if (z >= TOWN_ZOOM && opts.places) drawTowns(opts.places, g, town);

  for (let p = 0; p < S * S; p++) water[p] = id[p] === 0 || lake[p] ? 1 : 0;

  const t = data.terrain;
  const lights = nightOut ? data.lights : null;
  const scale = g.scale;
  // Terrain cells per art pixel: below one, cell edges are dithered so they don't show as blocks
  const lonPerPx = 360 / scale;
  const jitter = Math.min(1, 1 / (lonPerPx * t.res));
  const deco = z >= 9;
  const farms = z >= TOWN_ZOOM;
  const casings = z >= 7;
  const east = t.west + t.w / t.res;
  const south = t.north - t.h / t.res;
  const glints = z >= 4;
  // Houses carry their own lights from TOWN_ZOOM, so the population glow fades there
  const lightGain = z >= TOWN_ZOOM ? 0.13 : 1;

  for (let j = 0; j < art; j++) {
    const bj = j + M;
    const gy = ty * art + j;
    const y = (gy + 0.5) / scale;
    const lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180) / Math.PI;
    const row = (t.north - lat) * t.res;
    const outRow = lat > t.north || lat < south;
    for (let i = 0; i < art; i++) {
      const bi = i + M;
      const p = bj * S + bi;
      const gx = tx * art + i;
      const lon = ((gx + 0.5) / scale) * 360 - 180;
      let c: number;
      /** The night colour, when it is not simply night(c). */
      let n = 0;
      const rv = road[p];
      if (outRow || lon < t.west || lon > east) c = (gx + gy) % 4 === 0 && gx % 2 === 0 ? st.edgeDot : st.edge;
      else if (water[p]) {
        // Distance to the nearest land, up to 2 pixels
        let near = 3;
        for (let r = 1; r <= 2 && near > 2; r++)
          for (let dj = -r; dj <= r && near > 2; dj++)
            for (let di = -r; di <= r; di++)
              if (!water[p + dj * S + di]) {
                near = r;
                break;
              }
        if (rv === ROAD.Ferry + 1 && z >= 6) {
          const dash = ((gx + gy) >> 1) & 1;
          c = dash ? st.road[ROAD.Ferry] : st.casing[ROAD.Ferry];
          n = dash ? LIGHTS.moon : night(st.depth[0]);
        } else if (lake[p] && id[p]) c = near === 1 ? st.lakeShore : st.lake;
        else if (near === 1) c = st.shallow;
        else {
          // Depth bands, dithered one pixel where two bands meet
          let d = depth[p];
          const left = depth[p - 1];
          const up = depth[p - S];
          if ((left !== d || up !== d) && (gx + gy) & 1) d = Math.min(d, left, up);
          c = st.depth[d];
          if (glints && near > 2) {
            const h = hash(Math.floor(gx / 8), Math.floor(gy / 5));
            if ((h & 15) === 0 && gy % 5 === ((h >> 4) & 3) && ((gx % 8) - ((h >> 6) & 3) + 8) % 8 < 2) {
              c = st.glint;
              n = LIGHTS.moon;
            }
          }
        }
      } else {
        const cid = id[p] || id[p - 1] || id[p + 1];
        const eu = countries[cid - 1]?.eu ?? false;
        const coast = water[p - 1] || water[p + 1] || water[p - S] || water[p + S];
        const r = id[p + 1];
        const d = id[p + S];
        const border = (r && r !== id[p]) || (d && d !== id[p]);
        const b = bayer(gx, gy) - 0.5;
        const cell = terrainAt(t, (lon - t.west) * t.res + b * jitter, row + b * jitter);
        const cls = (cell / 3) | 0;
        const base = eu ? st.land : st.landMuted;
        const h = hash(gx, gy);
        const tv = town[p];
        // Casing: the outline beside motorways and trunk roads (and primary roads when zoomed in)
        let casing = -1;
        if (casings && !rv) {
          const nb = Math.min(road[p - 1] || 9, road[p + 1] || 9, road[p - S] || 9, road[p + S] || 9) - 1;
          if (nb < ROAD.Primary || (nb === ROAD.Primary && z >= 9)) casing = nb;
        }
        if (coast) c = st.coast;
        else if (border && (z < 9 || !rv)) c = st.border;
        else if (rv && rv <= ROAD.Minor + 1) {
          const rc = rv - 1;
          c = st.road[rc];
          n =
            rc === ROAD.Motorway
              ? LIGHTS.motorway
              : rc === ROAD.Trunk
                ? LIGHTS.trunk
                : rc === ROAD.Primary
                  ? LIGHTS.primary
                  : night(darken(c, 0.6));
        } else if (casing >= 0) c = st.casing[casing];
        else if (rail[p]) c = st.rail[((gx + gy) >> 1) & 1];
        else if (line[p] === LINE_RIVER) c = eu ? st.river : st.riverMuted;
        else if (tv === T_PARK) {
          c = base[cell];
          if ((hash(gx >> 1, gy >> 1) & 3) === 0) c = st.treeDark;
          else if ((h & 7) === 0) c = st.treeLight;
        } else if (tv) {
          c =
            tv === T_PAVED
              ? st.paved
              : tv === T_ROOF_LIGHT
                ? st.roofLight
                : tv === T_ROOF
                  ? st.roof
                  : tv === T_WALL
                    ? st.wall
                    : st.door;
          if (tv === T_WALL) n = (h & 3) !== 0 ? LIGHTS.window : night(c);
          else if (tv === T_DOOR) n = LIGHTS.bright;
          else if (tv === T_PAVED) n = (gx & 3) === 0 && (gy & 3) === 0 ? LIGHTS.lamp : night(c);
        } else if (ice[p]) c = (h & 7) === 0 ? st.iceShade : st.ice;
        else if (urban[p]) {
          const street = gx % 5 === 0 || gy % 4 === 0;
          c = street ? st.urbanDark : z >= 10 && (h & 3) === 0 ? st.roof : st.urban;
          n = street ? (h & 1 ? LIGHTS.lamp : LIGHTS.glow) : (h & 3) === 0 ? LIGHTS.window : night(c);
        } else if (line[p] === LINE_REGION) {
          c = base[cell];
          if (((gx + gy) & 1) === 0) c = darken(c, st.regionDarken);
        } else if (farms && cls <= 3 && fieldAt(gx, gy) >= 0) {
          // Farmland: brick-laid 16×12 fields with hedges and furrows
          const fy = Math.floor(gy / 12);
          const sx = gx + (fy & 1) * 8;
          const fh = hash(Math.floor(sx / 16) + 101, fy + 37);
          const type = fh % 3;
          const lx = sx % 16;
          const ly = gy % 12;
          const set = eu ? st.fields : st.fieldsMuted;
          if (lx === 0 || ly === 0) c = (eu ? st.landDark : st.landMutedDark)[cell];
          else if (type !== 2 && ((fh >> 4) & 1 ? lx : ly) % 2 === 0) c = set.furrow[type][cell];
          else c = set.fill[type][cell];
        } else {
          c = base[cell];
          if (deco && cls <= 3) {
            // Scattered trees: one 2×2 crown and a trunk in some 6×6 cells
            const th = hash(Math.floor(gx / 6) + 7919, Math.floor(gy / 6));
            if ((th & 7) < (cls === 1 || cls === 2 ? 3 : 1)) {
              const dx = (gx % 6) - (1 + ((th >> 3) % 3));
              const dy = (gy % 6) - (1 + ((th >> 5) % 2));
              if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) c = dx === 0 && dy === 0 ? st.treeLight : st.treeDark;
              else if (dx === 0 && dy === 2) c = st.trunk;
            }
          } else if (st.speckle && z >= 6 && h % 19 === 0) c = (eu ? st.landDark : st.landMutedDark)[cell];
        }
        // City lights: scattered pixels, denser and brighter where more people live
        if (lights && !n && !coast) {
          const I = sampleGrid(t, lights, (lon - t.west) * t.res, row) * lightGain;
          if (I > 0.04) {
            const q = Math.min(1, I * I * 1.5);
            if ((h & 1023) / 1024 < q)
              n = I > 0.8 ? LIGHTS.core : I > 0.55 ? LIGHTS.bright : I > 0.3 ? LIGHTS.mid : LIGHTS.dim;
            else if (I > 0.45 && bayer(gx, gy) < I - 0.4) n = LIGHTS.glow;
          }
        }
      }
      const o = j * art + i;
      day[o] = c;
      if (nightOut) nightOut[o] = n || night(c);
    }
  }
}
