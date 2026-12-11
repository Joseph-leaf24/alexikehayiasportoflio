/**
 * Draws one map tile as pixel art: `art` × `art` pixels covering tile (tx, ty) at integer zoom z.
 * Every pixel is chosen from a palette; nothing is anti-aliased, so tiles stay crisp when scaled up.
 * One pass fills a day image and, when asked, the same tile at night with its lights on.
 */
import {
  featureFrame,
  featureHits,
  fillFeature,
  fillPolygon,
  plot,
  segment,
  strokeFeature,
  strokeOffset,
  walkFeature,
  type Frame,
  type Grid,
  type Layer,
} from "./geometry";
import { kmPerUnit, yToLat } from "./mercator";
import type { OsmTile } from "./osm";
import { LAND, OSM_ROAD, RAIL, ROAD_RAMP, WATER, WATERWAY } from "./osmCodes";
import { LIGHTS, STYLES, darken, mix, night, rgba, shade, type StyleName } from "./palette";
import { coniferShare, sandAt, shallowsAt, townColours } from "./regional";
import { reliefExaggeration, shadeAt, shadeStep } from "./relief";
import type { MapData } from "./store";
import { sampleGrid, terrainAt } from "./terrain";
import type { Place } from "./types";

/**
 * Extra pixels drawn around the tile so outlines, casings and shallows match across tile edges;
 * close up, enough for a tall building's shadow cast from the next tile.
 */
const marginFor = (z: number) => (z >= 15 ? 24 : 3);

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

const BUFFERS = [
  "id",
  "lake",
  "ice",
  "urban",
  "line",
  "water",
  "town",
  "depth",
  "road",
  "rail",
  "tall",
  "osmWater",
  "lu",
  "off",
  "walk",
  "mark",
  "lamp",
  "car",
] as const;
type Scratch = Record<(typeof BUFFERS)[number], Uint8Array> & {
  size: number;
  bh: Uint16Array;
  bld: Uint16Array;
  /** Height (dm) of the building whose shadow falls on each pixel. */
  shadowH: Uint16Array;
};
/** One set of buffers per size (the margin grows close up). */
const scratches = new Map<number, Scratch>();
function getScratch(size: number): Scratch {
  let s = scratches.get(size);
  if (!s) {
    s = { size } as Scratch;
    for (const k of BUFFERS) s[k] = new Uint8Array(size * size);
    s.bh = new Uint16Array(size * size);
    s.bld = new Uint16Array(size * size);
    s.shadowH = new Uint16Array(size * size);
    scratches.set(size, s);
  } else {
    for (const k of BUFFERS) s[k].fill(0);
    s.bh.fill(0);
    s.bld.fill(0);
    s.shadowH.fill(0);
  }
  return s;
}

/** Real widths in metres of one OpenStreetMap line by road class (a carriageway for dual ones). */
const ROAD_M = [11.5, 10, 10, 6, 0, 8.5, 7, 4.2, 3, 2];
/** Widths in metres of rivers, canals, streams and ditches drawn as lines. */
const WATERWAY_M = [0, 16, 12, 2.5, 1.2];
/** Rail tracks: the ballast bed, the sleepers' length and spacing, the gauge (metres). */
const TRACK = { bed: 3.4, sleeper: 2.6, every: 0.65, gauge: 1.435 };
/** Values in the rail buffer close up. */
const R_BED = 3;
const R_SLEEPER = 4;
const R_RAIL = 5;
const R_TRAM = 6;
/** Asphalt and paving close up (terrain style), and the painted lines. */
const ASPHALT = [rgba("#55585d"), rgba("#5d6065"), rgba("#64676b"), rgba("#6c6e71")];
const KERB = rgba("#b9b4aa");
/** Lawns: open grass, and garden lawns under the trees. */
const GRASS = rgba("#7aa04c");
const GARDEN = rgba("#6b8c43");
const PAVEMENT = [rgba("#a9a49a"), rgba("#b3aea4")];
const PAINT = rgba("#eeece4");
const LAMP_POST = rgba("#3b3d42");
const BALLAST = [rgba("#8c8378"), rgba("#7c746a"), rgba("#9a9187")];
const SLEEPER = rgba("#5b4636");
const STEEL = rgba("#c9ccd2");
const TRAM_RAIL = rgba("#8a8d93");
const DIRT = [rgba("#7d6e52"), rgba("#8f7f60")];

/**
 * Metres per art pixel at 48°N. Patterns laid out in metres (trees, crop rows) use it rather than
 * the tile's own scale, so they line up exactly across tile edges.
 */
const refMetresPerPx = (z: number) => (40075016 * Math.cos((48 * Math.PI) / 180)) / (128 * 2 ** z);

let treeU = 0;
let treeV = 0;
/**
 * Trees on a jittered grid of `cell` pixels, one in a cell with chance `prob`, crowns `rMin` –
 * `rMax` pixels across the radius: 1 inside a crown (treeU / treeV then give the offset from its
 * centre, in radii), 2 in a crown's shadow to the south-east, 0 elsewhere.
 */
function treeAt(gx: number, gy: number, cell: number, prob: number, rMin: number, rMax: number, seed: number) {
  const cx = Math.floor(gx / cell);
  const cy = Math.floor(gy / cell);
  let best = -1;
  let shadow = false;
  for (let dy = -1; dy <= 1; dy++)
    for (let dx = -1; dx <= 1; dx++) {
      const th = hash(cx + dx + seed * 7919, cy + dy + seed * 104729);
      if ((th & 1023) / 1024 >= prob) continue;
      const tx = (cx + dx + ((th >>> 10) & 255) / 256) * cell;
      const ty = (cy + dy + ((th >>> 18) & 255) / 256) * cell;
      const r = rMin + (((th >>> 26) & 63) / 63) * (rMax - rMin);
      const ux = gx + 0.5 - tx;
      const uy = gy + 0.5 - ty;
      if (ux * ux + uy * uy <= r * r) {
        // Where crowns overlap, the taller one (by its hash) is on top
        if (th > best) {
          best = th;
          treeU = ux / r;
          treeV = uy / r;
        }
      } else {
        const sx = ux - r * 0.75;
        const sy = uy - r * 0.75;
        if (sx * sx + sy * sy <= r * r) shadow = true;
      }
    }
  return best >= 0 ? 1 : shadow ? 2 : 0;
}

/** A crown pixel at (treeU, treeV): lit to the north-west, shaded to the south-east, a dark rim. */
function crown(dark: number, light: number, h: number) {
  const u = treeU;
  const v = treeV;
  const lit = -(u + v) * Math.SQRT1_2;
  let c = u * u + v * v > 0.7 ? darken(dark, 0.82) : lit > 0.3 ? light : lit < -0.25 ? dark : mix(dark, light, 0.5);
  if ((h & 7) === 0) c = darken(c, 0.88);
  else if ((h & 7) === 1 && lit > 0) c = mix(c, 0xffffffff, 0.08);
  return c;
}

/** Grass with a gentle mottle of tufts. */
function lawn(c: number, gx: number, gy: number) {
  const k = hash(gx >> 1, (gy >> 1) + 77) & 7;
  return k === 0 ? darken(c, 0.93) : k === 1 ? mix(c, 0xffffffff, 0.05) : c;
}

/** Flat roofs: gravel (two tones), bitumen, white membrane, sedum; plant boxes; solar panels. */
const ROOF_FLAT = [rgba("#8d8a84"), rgba("#7f7c76"), rgba("#4f5155"), rgba("#d6d6d0"), rgba("#6f8a4a")];
const ROOF_PLANT = [rgba("#c4c6c9"), rgba("#8e9196")];
const SOLAR = [rgba("#2a3550"), rgba("#46557a")];
/** Glasshouses: the white frames, and panes glaring with the sky. */
const GLASS_FRAME = rgba("#eef3f5");
const GLASS_GLARE = rgba("#f7fbff");
const GLASS_PANE = rgba("#c9dbe4");
/** Parked cars (their colours, then the value for glass) and drain covers. */
const PARKED = ["#e6e1d6", "#2a2c33", "#c8281e", "#1f4fa0", "#8a8f96", "#b8bcc4", "#5c7a52", "#f0c419"].map((h) =>
  rgba(h)
);
const CAR_GLASS = 200;
const GLASS = rgba("#22303d");
const MANHOLE = [rgba("#3e4045"), rgba("#4c4e53")];
const CHIMNEY = rgba("#6b3a2e");
/** How long shadows are for their height (the sun about 50° up). */
const SHADOW = 0.6;

/** A pixel of a real track: ballast (speckled), sleeper, steel rail, tram rail. */
function trackColour(v: number, h: number) {
  return v === R_BED ? BALLAST[h % 3] : v === R_SLEEPER ? SLEEPER : v === R_RAIL ? STEEL : TRAM_RAIL;
}

/** Surf on the shore, and the crests of waves out at sea. */
const FOAM = rgba("#eef7f2");
/** Tree tints laid over the true colour: dark spruce and pine, brighter oak and beech. */
const CONIFER = [rgba("#173528"), rgba("#2c5a3e")];
const BROADLEAF = [rgba("#35561c"), rgba("#77a33a")];

/**
 * Wave crests: a short arc of lighter water in some cells of a staggered grid. 0 for none, 1 for
 * the arc's foot, 2 for its top.
 */
function crest(gx: number, gy: number) {
  const cy = Math.floor(gy / 7);
  const cx = Math.floor((gx + (cy & 1) * 6) / 12);
  const wh = hash(cx + 501, cy + 907);
  if ((wh >> 5) % 3 !== 0) return 0;
  const wx = (gx + (cy & 1) * 6) % 12;
  const wy = gy % 7;
  const ox = 2 + (wh & 7);
  const oy = 2 + ((wh >> 3) & 3);
  return wy === oy && wx >= ox && wx <= ox + 2 ? 1 : wy === oy - 1 && wx === ox + 1 ? 2 : 0;
}

/** Whether a satellite colour is open water (the true colour is only used at sea where it is). */
function watery(c: number) {
  const r = c & 255;
  const g = (c >> 8) & 255;
  const b = (c >> 16) & 255;
  return b > r + 12 && b + 6 >= g;
}

/**
 * How much a satellite colour looks like woodland, 0 – 1: forests show far darker than fields
 * and pasture in Blue Marble (sampled over the Ardennes, Black Forest, Landes and the taiga).
 */
function woody(c: number) {
  const r = c & 255;
  const g = (c >> 8) & 255;
  const b = (c >> 16) & 255;
  const sum = r + g + b;
  if (r > 48 || g < r + 12 || sum >= 140) return 0;
  return Math.min(1, (140 - sum) / 50);
}

/** Field tints laid over true-colour land: ripe grain, ploughed earth, young crops. */
const FIELD_TINTS = ["#dcc35c", "#8f6a45", "#a6dc72"].map((h) => rgba(h));
/** Buildings rise this much more than their real height in the 3D view, so streets read. */
const BUILDING_EXAG = 1.6;

/** Depth-layer value for land of other continents, which this map shows as open sea. */
const OFF_MAP = 6;

const LINE_REGION = 1;
const LINE_RIVER = 2;

/** Settlement pixels: paved ground, the rows of a 3×3 house (roof light, roof, wall, door), parks. */
const T_PAVED = 1;
const T_ROOF_LIGHT = 2;
const T_ROOF = 3;
const T_WALL = 4;
const T_DOOR = 5;
const T_PARK = 6;
/**
 * What stands on each pixel, for the 3D view: the kind in the low four bits, and how tall it is in
 * half art pixels above them (houses, buildings, city blocks, trees and hedges rise; the rest is
 * ground). Stored in a Uint16Array, so a skyscraper fits.
 */
export const FEAT = {
  Ground: 0,
  Sea: 1,
  Lake: 2,
  River: 3,
  Road: 4,
  Rail: 5,
  Paved: 6,
  Roof: 7,
  Facade: 8,
  Door: 9,
  Urban: 10,
  Tree: 11,
  Hedge: 12,
  Ice: 13,
} as const;
const feat = (kind: number, halfPx = 0) => kind | (Math.max(0, Math.min(4095, halfPx)) << 4);
/** House height in half art pixels before the extra storeys of big towns. */
const HOUSE_H = 4;

/** Zoom from which settlements are drawn from their population rather than from urban-area polygons. */
export const TOWN_ZOOM = 10;
/** Built-up radius in km for a population: 500 people ≈ 270 m, 50 000 ≈ 2.7 km. */
export const townRadiusKm = (pop: number) => Math.sqrt(Math.max(pop, 300) / 7000);

/** Road classes as stored in the roads layer (attr & 255); OpenStreetMap adds more after Ferry. */
export const ROAD = OSM_ROAD;

/** Width in pixels of an OpenStreetMap road by class and zoom (ramps a pixel narrower). */
export function osmRoadWidth(cls: number, z: number, ramp = false) {
  const w =
    cls === ROAD.Motorway
      ? z >= 16
        ? 5
        : z >= 15
          ? 4
          : z >= 11
            ? 3
            : z >= 9
              ? 2
              : 1
      : cls === ROAD.Trunk
        ? z >= 16
          ? 4
          : z >= 13
            ? 3
            : z >= 10
              ? 2
              : 1
        : cls === ROAD.Primary
          ? z >= 16
            ? 4
            : z >= 14
              ? 3
              : z >= 11
                ? 2
                : 1
          : cls === ROAD.Secondary
            ? z >= 15
              ? 3
              : z >= 12
                ? 2
                : 1
            : cls === ROAD.Tertiary
              ? z >= 16
                ? 3
                : z >= 13
                  ? 2
                  : 1
              : cls === ROAD.Minor
                ? z >= 16
                  ? 3
                  : z >= 15
                    ? 2
                    : 1
                : cls === ROAD.Service
                  ? z >= 16
                    ? 2
                    : 1
                  : 1;
  return Math.max(1, ramp ? w - 1 : w);
}

/** Zoom from which each OpenStreetMap road class is drawn. */
const ROAD_FROM = [0, 0, 0, 12, 0, 9, 11, 14, 14, 14];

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
function drawTowns(places: Place[], g: Grid, town: Uint8Array, tall: Uint8Array) {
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
    // Extra storeys (half art pixels) at the heart of big places: 100 000 people ≈ 3, a million ≈ 7
    const storeys = Math.max(0, Math.min(11, (Math.log10(Math.max(pl.pop, 1)) - 4.3) * 4));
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
        if (storeys && v >= T_ROOF_LIGHT && v <= T_DOOR) {
          // One height per house, from its distance to the centre and a little chance
          const hx = (gx >> 2) * 4 + 1.5 - cx - g.ox;
          const hy = (gy >> 2) * 4 + 1.5 - cy - g.oy;
          const hd = Math.hypot(hx, hy) / r;
          const k = Math.max(0, 1 - hd / 0.7) ** 1.5;
          const t = Math.round(storeys * k * (0.45 + (hash((gx >> 2) + 31, (gy >> 2) + 97) & 255) / 465));
          if (t > tall[p]) tall[p] = t;
        }
      }
  }
}

export interface TileOptions {
  style: StyleName;
  /** Settlements near the tile (used from TOWN_ZOOM). */
  places?: Place[];
  /** OpenStreetMap detail for the tile: real roads, rails, water, land use and buildings. */
  osm?: OsmTile | null;
  /** True colour of the land at a Mercator point (0 for none), and the size of its pixels. */
  colour?: { at: (x: number, y: number) => number; px: number } | null;
  /** Heights in metres at the centre of every art pixel plus a one-pixel ring ((art + 2)² values). */
  relief?: Float32Array | null;
}

const each = (layer: Layer | undefined, g: Grid, fn: (f: number, attr: number) => void) => {
  if (!layer) return;
  for (let f = 0; f < layer.attrs.length; f++) if (featureHits(layer, f, g)) fn(f, layer.attrs[f]);
};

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
  nightOut: Uint32Array | null = null,
  featOut: Uint16Array | null = null
) {
  const { art } = data.meta;
  const st = STYLES[opts.style];
  const M = marginFor(z);
  const S = art + M * 2;
  const g: Grid = { size: S, scale: art * 2 ** z, ox: tx * art - M, oy: ty * art - M };
  const s = getScratch(S);
  const { id, lake, ice, urban, line, water, town, depth, road, rail, tall, osmWater, lu, bld, bh, off } = s;
  const { walk, mark, lamp, car, shadowH } = s;
  /** Metres per art pixel at the tile's centre (real widths close up, building heights). */
  const mPerPx = (kmPerUnit(yToLat((ty + 0.5) / 2 ** z)) * 1000) / (art * 2 ** z);
  /** Pixels for a length in metres, at least `min`. */
  const px = (m: number, min = 1) => Math.max(min, Math.round(m / mPerPx));
  const close = z >= 15;
  const terrain = opts.style === "terrain";
  const osm = opts.osm ?? null;
  const hasOsmWater = !!osm && z >= 8 && osm.water.attrs.length > 0;

  // Land, by country
  const cl = data.layer("countries", lod);
  if (cl) for (let f = 0; f < cl.attrs.length; f++) if (featureHits(cl, f, g)) fillFeature(cl, f, g, id, cl.attrs[f]);
  // Close one-pixel gaps that simplification leaves between neighbouring countries
  let seaPixels = 0;
  const idCount = new Map<number, number>();
  for (let j = 1; j < S - 1; j++)
    for (let i = 1; i < S - 1; i++) {
      const p = j * S + i;
      if (id[p]) {
        if (osm) idCount.set(id[p], (idCount.get(id[p]) ?? 0) + 1);
        continue;
      }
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
    for (let f = 0; f < dl.attrs.length; f++)
      if (featureHits(dl, f, g)) {
        const a = dl.attrs[f];
        // Land of other continents: open sea, deep, with nothing drawn on it
        if (a === OFF_MAP) {
          fillFeature(dl, f, g, depth, 3);
          fillFeature(dl, f, g, off, 1);
        } else fillFeature(dl, f, g, depth, a);
      }
  const ll = data.layer("lakes", lod);
  if (ll)
    for (let f = 0; f < ll.attrs.length; f++)
      if (ll.attrs[f] / 10 <= z + 1.5 && featureHits(ll, f, g)) fillFeature(ll, f, g, lake, 1);
  const gl = data.layer("glaciers", lod);
  if (gl && z >= 3) for (let f = 0; f < gl.attrs.length; f++) if (featureHits(gl, f, g)) fillFeature(gl, f, g, ice, 1);
  const ul = z >= 8 && z <= TOWN_ZOOM && !osm ? data.layer("urban", lod) : undefined;
  if (ul) for (let f = 0; f < ul.attrs.length; f++) if (featureHits(ul, f, g)) fillFeature(ul, f, g, urban, 1);
  const rl = z >= 6 ? data.layer("regions", lod) : undefined;
  if (rl)
    for (let f = 0; f < rl.attrs.length; f++)
      if (rl.attrs[f] / 10 <= z + 1 && featureHits(rl, f, g)) strokeFeature(rl, f, g, line, LINE_REGION);
  const rv = osm && z >= 9 ? undefined : data.layer("rivers", lod);
  if (rv)
    for (let f = 0; f < rv.attrs.length; f++) {
      const minZ = (rv.attrs[f] & 255) / 10;
      const wide = rv.attrs[f] >> 8;
      if (minZ <= z + 1 && featureHits(rv, f, g)) strokeFeature(rv, f, g, line, LINE_RIVER, wide && z >= 7 ? 2 : 1);
    }
  const rw = z >= 5 && !osm ? data.layer("rails", lod) : undefined;
  if (rw)
    for (let f = 0; f < rw.attrs.length; f++)
      if (rw.attrs[f] / 10 <= z && featureHits(rw, f, g)) strokeFeature(rw, f, g, rail, 1);
  // Roads are stored minor first, so bigger roads are drawn over smaller ones
  const rd = osm ? undefined : data.layer("roads", lod);
  if (rd)
    for (let f = 0; f < rd.attrs.length; f++) {
      const cls = rd.attrs[f] & 255;
      if ((rd.attrs[f] >> 8) / 10 <= z && featureHits(rd, f, g))
        strokeFeature(rd, f, g, road, cls + 1, roadWidth(cls, z));
    }
  if (z >= TOWN_ZOOM && opts.places && !osm) drawTowns(opts.places, g, town, tall);

  if (osm) {
    // Land cover and use, then airports (runway and taxiway lines are stroked)
    each(osm.land, g, (f, attr) => {
      const code = attr & 255;
      if (attr >> 8) {
        const w = code === LAND.Runway ? (z >= 16 ? 9 : z >= 15 ? 6 : z >= 14 ? 4 : z >= 12 ? 2 : 1) : z >= 15 ? 2 : 1;
        if (z >= 10) strokeFeature(osm.land, f, g, lu, code, w);
      } else fillFeature(osm.land, f, g, lu, code);
    });
    if (hasOsmWater)
      each(osm.water, g, (f, attr) => {
        if (attr !== WATER.Pool || z >= 15) fillFeature(osm.water, f, g, osmWater, attr);
      });
    each(osm.waterway, g, (f, attr) => {
      const from = attr === WATERWAY.River ? 0 : attr === WATERWAY.Canal ? 10 : attr === WATERWAY.Stream ? 12 : 15;
      if (z < from) return;
      const w = attr <= WATERWAY.Canal ? (z >= 15 ? 4 : z >= 13 ? 3 : z >= 10 ? 2 : 1) : z >= 16 ? 2 : 1;
      strokeFeature(osm.waterway, f, g, line, LINE_RIVER, close ? Math.max(w, px(WATERWAY_M[attr] ?? 1)) : w);
    });
    each(osm.rail, g, (f, attr) => {
      if ((attr === RAIL.Tram && z < 13) || (attr === RAIL.Siding && z < 14) || (attr === RAIL.Light && z < 11)) return;
      if (!close) {
        strokeFeature(osm.rail, f, g, rail, attr === RAIL.Tram ? 2 : 1, attr === RAIL.Main && z >= 15 ? 2 : 1);
        return;
      }
      // Close up, a real track: ballast, sleepers across it, two steel rails (trams: rails only)
      const gauge = TRACK.gauge / mPerPx;
      if (attr !== RAIL.Tram) {
        strokeFeature(osm.rail, f, g, rail, R_BED, px(TRACK.bed, 2));
        const every = TRACK.every / mPerPx;
        if (every >= 1.6) {
          const half = TRACK.sleeper / 2 / mPerPx;
          walkFeature(osm.rail, f, g, every, (x, y, tx, ty) =>
            segment(rail, S, R_SLEEPER, x - ty * half, y + tx * half, x + ty * half, y - tx * half)
          );
        }
      }
      const kind = attr === RAIL.Tram ? R_TRAM : R_RAIL;
      if (gauge >= 2.5) {
        strokeOffset(osm.rail, f, g, rail, kind, gauge / 2);
        strokeOffset(osm.rail, f, g, rail, kind, -gauge / 2);
      } else strokeFeature(osm.rail, f, g, rail, kind, 1);
    });
    each(osm.road, g, (f, attr) => {
      const cls = attr & 255;
      if (z < (ROAD_FROM[cls] ?? 0)) return;
      const ramp = (attr & ROAD_RAMP) !== 0;
      const base = osmRoadWidth(cls, z, ramp);
      const w = close && ROAD_M[cls] ? Math.max(base, px(ROAD_M[cls] * (ramp ? 0.65 : 1))) : base;
      strokeFeature(osm.road, f, g, road, cls + 1, w);
      if (z < 16 || !terrain) return;
      const town = cls === ROAD.Primary || cls === ROAD.Secondary || cls === ROAD.Tertiary || cls === ROAD.Minor;
      if (town) {
        // Pavements either side, street lamps along them
        const side = px(2.2);
        strokeFeature(osm.road, f, g, walk, 1, w + side * 2);
        const every = 28 / mPerPx;
        if (every >= 6)
          walkFeature(osm.road, f, g, every, (x, y, tx, ty, d) => {
            const o = (w / 2 + side * 0.6) * ((d / every) & 1 ? 1 : -1);
            const lx = x - ty * o;
            const ly = y + tx * o;
            const glow = 9 / mPerPx;
            for (let j = Math.floor(ly - glow); j <= ly + glow; j++)
              for (let i = Math.floor(lx - glow); i <= lx + glow; i++)
                if (
                  i >= 0 &&
                  j >= 0 &&
                  i < S &&
                  j < S &&
                  (i + 0.5 - lx) ** 2 + (j + 0.5 - ly) ** 2 <= glow * glow &&
                  !lamp[j * S + i]
                )
                  lamp[j * S + i] = 1;
            plot(lamp, S, lx, ly, 2);
          });
      }
      if (z < 17 || w < 6) return;
      // Painted lines: lanes and edges on motorways, a dashed centre line on main roads
      const thin = Math.max(1, Math.round(0.15 / mPerPx));
      const dash = (on: number, offM: number) => {
        const period = (on + offM) / mPerPx;
        return (d: number) => d % period < on / mPerPx;
      };
      const lines: { o: number; on: (d: number) => boolean }[] = [];
      if (cls === ROAD.Motorway || cls === ROAD.Trunk) {
        const lanes = Math.max(2, Math.round(ROAD_M[cls] / 3.6));
        const lane = (w - 2) / lanes;
        const lanesOn = dash(6, 12);
        for (let k = 1; k < lanes; k++) lines.push({ o: -w / 2 + 1 + lane * k, on: lanesOn });
        lines.push({ o: w / 2 - 1.5, on: () => true }, { o: -w / 2 + 1.5, on: () => true });
      } else if (cls === ROAD.Primary || cls === ROAD.Secondary || cls === ROAD.Tertiary) {
        lines.push({ o: 0, on: dash(3, 6) });
        if (z >= 18 && cls !== ROAD.Tertiary)
          lines.push({ o: w / 2 - 1.5, on: () => true }, { o: -w / 2 + 1.5, on: () => true });
      }
      if (!lines.length) return;
      walkFeature(osm.road, f, g, 1, (x, y, tx, ty, d) => {
        for (const l of lines)
          if (l.on(d)) for (let t = 0; t < thin; t++) plot(mark, S, x - ty * (l.o + t), y + tx * (l.o + t), 1);
      });
    });
    if (z >= 13) {
      // Lowest first: where an outline and its parts overlap, each pixel keeps its tallest height
      // (so a building does not shade its own roof)
      const order: number[] = [];
      each(osm.building, g, (f) => order.push(f));
      order.sort((a, c) => osm.building.attrs[a] - osm.building.attrs[c]);
      for (const f of order) {
        fillFeature(osm.building, f, g, bld, (f % 65535) + 1);
        fillFeature(osm.building, f, g, bh, osm.building.attrs[f]);
      }
    }
    if (z >= 15 && terrain && osm.building.attrs.length) {
      // Shadows: each footprint swept to the south-east as far as its height casts it (buildings
      // just outside the tile count too), lower ones first so a tower's shadow wins
      const perDm = SHADOW / 10 / mPerPx;
      let tallest = 0;
      for (let f = 0; f < osm.building.attrs.length; f++) tallest = Math.max(tallest, osm.building.attrs[f]);
      const reach = Math.ceil(tallest * perDm);
      const wide: Grid = { size: S + reach, scale: g.scale, ox: g.ox - reach, oy: g.oy - reach };
      const casters: number[] = [];
      for (let f = 0; f < osm.building.attrs.length; f++) if (featureHits(osm.building, f, wide)) casters.push(f);
      casters.sort((a, b) => osm.building.attrs[a] - osm.building.attrs[b]);
      for (const f of casters) {
        const len = osm.building.attrs[f] * perDm;
        const steps = Math.min(120, Math.ceil(len / 1.5));
        for (let k = 1; k <= steps; k++) {
          const t = (len * k) / steps;
          fillFeature(
            osm.building,
            f,
            { size: S, scale: g.scale, ox: g.ox - t, oy: g.oy - t },
            shadowH,
            osm.building.attrs[f]
          );
        }
      }
    }
    if (z >= 18 && terrain) {
      // Zebra crossings where footpaths cross a street (a short run over the road), and cars
      // parked along the kerbs of side streets
      const vehicular = (v: number) => v > 0 && v - 1 !== ROAD.Path && v - 1 !== ROAD.Track && v - 1 !== ROAD.Ferry;
      const bar = 0.5 / mPerPx;
      const half = 1.5 / mPerPx;
      each(osm.road, g, (f, attr) => {
        if ((attr & 255) !== ROAD.Path) return;
        let run: number[] = [];
        const finish = () => {
          const len = (run.length / 5) * mPerPx;
          if (len > 3 && len < 25)
            for (let k = 0; k < run.length; k += 5)
              if (run[k + 4] % (bar * 2) < bar)
                segment(
                  mark,
                  S,
                  1,
                  run[k] - run[k + 3] * half,
                  run[k + 1] + run[k + 2] * half,
                  run[k] + run[k + 3] * half,
                  run[k + 1] - run[k + 2] * half
                );
          run = [];
        };
        walkFeature(osm.road, f, g, 1, (x, y, tx, ty, d) => {
          const i = Math.floor(x);
          const j = Math.floor(y);
          const on = i >= 0 && j >= 0 && i < S && j < S && vehicular(road[j * S + i]);
          if (on) run.push(x, y, tx, ty, d);
          else if (run.length) finish();
        });
        if (run.length) finish();
      });
      each(osm.road, g, (f, attr) => {
        const cls = attr & 255;
        if (cls !== ROAD.Minor && cls !== ROAD.Tertiary) return;
        const w = px(ROAD_M[cls]);
        const step = 6 / mPerPx;
        const L = 2.2 / mPerPx;
        const B = 0.9 / mPerPx;
        walkFeature(osm.road, f, g, step, (x, y, tx, ty) => {
          for (const sideK of [1, -1]) {
            const hp = hash(Math.floor((g.ox + x) / step) * 2 + sideK, Math.floor((g.oy + y) / step) + 17);
            if ((hp & 7) > 3) continue;
            const o = sideK * (w / 2 - 1.2 / mPerPx);
            const cx = x - ty * o;
            const cy = y + tx * o;
            const quad = (a0: number, a1: number, b: number) => [
              cx + tx * a0 - ty * b,
              cy + ty * a0 + tx * b,
              cx + tx * a1 - ty * b,
              cy + ty * a1 + tx * b,
              cx + tx * a1 + ty * b,
              cy + ty * a1 - tx * b,
              cx + tx * a0 + ty * b,
              cy + ty * a0 - tx * b,
            ];
            // Body in one of the car colours, then the windscreen and the rear window
            fillPolygon(car, S, 1 + ((hp >>> 4) % PARKED.length), quad(-L, L, B));
            fillPolygon(car, S, CAR_GLASS, quad(L * 0.15, L * 0.55, B * 0.8));
            fillPolygon(car, S, CAR_GLASS, quad(-L * 0.85, -L * 0.6, B * 0.8));
          }
        });
      });
    }
  }

  if (hasOsmWater) {
    // OpenStreetMap's coastline is far finer than Natural Earth's: it decides land and water
    let main = 0;
    let most = 0;
    for (const [k, v] of idCount)
      if (v > most) {
        most = v;
        main = k;
      }
    for (let p = 0; p < S * S; p++) {
      if (off[p]) {
        water[p] = 1;
        continue;
      }
      const w = osmWater[p];
      // The vector tiles reach two pixels past the tile; the ring beyond takes Natural Earth's sea
      const pi = p % S;
      const pj = (p / S) | 0;
      const rim = pi === 0 || pj === 0 || pi === S - 1 || pj === S - 1;
      water[p] = w || (rim && !id[p]) ? 1 : 0;
      lake[p] = w >= WATER.Lake ? 1 : 0;
      if (!w && !id[p]) id[p] = main;
    }
  } else for (let p = 0; p < S * S; p++) water[p] = id[p] === 0 || lake[p] ? 1 : 0;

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
  const colour = opts.colour ?? null;
  // Fields keep their real size past zoom 13
  const pz = z > 13 ? z - 13 : 0;
  const buildings = !!osm && z >= 13 && osm.building.attrs.length > 0;
  const relief = opts.relief ?? null;
  const ex = reliefExaggeration(z);
  /** Roofs and walls of the region (one look per tile). */
  const look = townColours(((tx + 0.5) / 2 ** z) * 360 - 180, yToLat((ty + 0.5) / 2 ** z));

  // Close up, roofs get their shape: a ridge, a lit and a shaded side (hipped ends on some),
  // rows of tiles and chimneys; flat roofs gravel or membrane, a parapet, plant and solar panels
  /** Close up in the terrain style, trees are drawn one by one (sized in metres). */
  const trees = terrain && z >= 16;
  const mRef = refMetresPerPx(z);
  const roofDetail = buildings && terrain && z >= 16 && osm!.building.attrs.length < 65535;
  const frames = new Map<number, Frame>();
  const roofAt = (
    id: number,
    hb: number,
    flat: boolean,
    base: number,
    bi: number,
    bj: number,
    p: number,
    gx: number,
    gy: number,
    h: number
  ) => {
    let fr = frames.get(id);
    if (!fr) {
      fr = featureFrame(osm!.building, id - 1, g);
      frames.set(id, fr);
    }
    // Close up the footprint decides: big or tall buildings have flat roofs, houses pitched ones
    const area = 4 * fr.half * fr.width * mPerPx * mPerPx;
    const hm = bh[p] / 10;
    const use = lu[p];
    flat =
      hm > 22 ||
      area > 1200 ||
      (use === LAND.Industrial && area > 250) ||
      ((use === LAND.Commercial || use === LAND.Civic) && area > 600);
    const dx = bi + 0.5 - fr.cx;
    const dy = bj + 0.5 - fr.cy;
    const a = dx * fr.ax + dy * fr.ay;
    const b = -dx * fr.ay + dy * fr.ax;
    const eave = bld[p + 1] !== id || bld[p - 1] !== id || bld[p + S] !== id || bld[p - S] !== id;
    if (flat) {
      // Gravel, dark bitumen, white membrane or a green roof, inside a parapet
      const kind = hb % 7;
      let c =
        kind < 3
          ? ROOF_FLAT[(h & 3) === 0 ? 1 : 0]
          : kind < 5
            ? ROOF_FLAT[2]
            : kind === 5
              ? ROOF_FLAT[3]
              : ROOF_FLAT[4];
      if (eave) return mix(c, 0xffffffff, 0.25);
      const cell = Math.max(4, 7 / mPerPx);
      const cx = Math.floor(gx / cell);
      const cy = Math.floor(gy / cell);
      const lx = gx - cx * cell;
      const ly = gy - cy * cell;
      const ch = hash(cx + id * 7, cy + 3);
      const solar = (hb >> 8) % 8 === 0 && kind !== 6 && area > 150;
      if (solar) {
        // Rows of panels with walkways between them
        const row = Math.max(2, 2.2 / mPerPx);
        if (gy % row < row * 0.72) c = (gx + gy) % Math.max(2, Math.round(1 / mPerPx)) === 0 ? SOLAR[1] : SOLAR[0];
      } else if ((ch & 7) < 2) {
        // A rooftop plant box, with its shadow to the south-east
        const o = cell * 0.25;
        const size = cell * 0.4;
        if (lx >= o && lx < o + size && ly >= o && ly < o + size)
          c = lx >= o + size - 1 || ly >= o + size - 1 ? ROOF_PLANT[1] : ROOF_PLANT[0];
        else if (lx >= o + 1 && lx < o + size + 1.5 && ly >= o + 1 && ly < o + size + 1.5) c = darken(c, 0.75);
      }
      return c;
    }
    const W = Math.max(1, fr.width);
    const L = fr.half;
    const hip = (hb >> 4) % 5 < 2 && L > W * 1.2;
    const end = Math.abs(a) - (L - W);
    const onEnd = hip && end > Math.abs(b);
    // The slope's downhill direction, and how much it faces the sun in the north-west
    const ux = onEnd ? fr.ax * Math.sign(a) : -fr.ay * Math.sign(b);
    const uy = onEnd ? fr.ay * Math.sign(a) : fr.ax * Math.sign(b);
    const lit = -(ux + uy) * Math.SQRT1_2;
    let c = lit > 0.3 ? mix(base, 0xffffffff, 0.15) : lit < -0.3 ? darken(base, 0.7) : darken(base, 0.88);
    if (z >= 18 && Math.floor(((onEnd ? end : Math.abs(b)) * mPerPx) / 0.33) & 1) c = darken(c, 0.93);
    const ridge = Math.abs(b) < 0.75 && (!hip || end < 0.75);
    const hipLine = hip && end > -0.5 && Math.abs(end - Math.abs(b)) < 0.75;
    if (ridge || hipLine) c = darken(base, 0.62);
    if (eave) c = darken(c, 0.8);
    if (hb % 3 !== 0) {
      // A chimney on one side of the ridge, and its shadow
      const ca = (((hb >> 6) % 100) / 100 - 0.5) * L * 1.2;
      const cb = W * 0.45 * ((hb >> 3) & 1 ? 1 : -1);
      const cs = Math.max(1, 0.9 / mPerPx);
      const da = a - ca;
      const db = b - cb;
      if (Math.abs(da) < cs / 2 && Math.abs(db) < cs / 2) return CHIMNEY;
      const sx = dx - (ca * fr.ax - cb * fr.ay) - cs * 0.7;
      const sy = dy - (ca * fr.ay + cb * fr.ax) - cs * 0.7;
      if (Math.abs(sx) < cs / 2 && Math.abs(sy) < cs / 2) c = darken(c, 0.7);
    }
    return c;
  };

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
      let f: number = FEAT.Ground;
      const rv = road[p];
      // Tracks and paths are dashed until they are drawn at their real width; close up, paths and
      // service ways under a roof (station concourses, arcades) are hidden by it
      const minorWay = rv - 1 === ROAD.Track || rv - 1 === ROAD.Path;
      const rcode =
        rv && !(minorWay && z < 16 && (gx + gy) & 1) && !(z >= 15 && bld[p] && (minorWay || rv - 1 === ROAD.Service))
          ? rv - 1
          : -1;
      if (outRow || lon < t.west || lon > east) {
        // Beyond the data: open sea in the terrain style, the frame's pattern in the map style
        if (terrain) {
          const cr = glints ? crest(gx, gy) : 0;
          c = cr ? mix(st.depth[3], FOAM, cr === 1 ? 0.16 : 0.3) : st.depth[3];
        } else c = (gx + gy) % 4 === 0 && gx % 2 === 0 ? st.edgeDot : st.edge;
        f = FEAT.Sea;
      } else if (water[p]) {
        f = lake[p] && id[p] ? FEAT.Lake : FEAT.Sea;
        const offMap = off[p] === 1;
        // Distance to the nearest land, up to 3 pixels
        let near = 4;
        for (let r = 1; r <= 3 && near > 3; r++)
          for (let dj = -r; dj <= r && near > 3; dj++)
            for (let di = -r; di <= r; di++)
              if (!water[p + dj * S + di]) {
                near = r;
                break;
              }
        // Nothing OpenStreetMap has on other continents is drawn
        if (!offMap && osm && rcode >= 0 && rcode !== ROAD.Ferry && z >= 10) {
          // A bridge
          c = st.road[rcode];
          f = FEAT.Road;
          n = night(darken(c, 0.7));
        } else if (!offMap && osm && rail[p] && z >= 10) {
          c = rail[p] >= R_BED ? trackColour(rail[p], hash(gx, gy)) : st.rail[((gx + gy) >> 1) & 1];
          f = FEAT.Rail;
        } else if (!offMap && osmWater[p] === WATER.Pool) {
          c = near === 1 ? darken(st.pool, 0.85) : st.pool;
          n = LIGHTS.moon;
        } else if (!offMap && rv === ROAD.Ferry + 1 && z >= 6) {
          const dash = ((gx + gy) >> 1) & 1;
          c = dash ? st.road[ROAD.Ferry] : st.casing[ROAD.Ferry];
          n = dash ? LIGHTS.moon : night(st.depth[0]);
        } else if (lake[p] && id[p]) c = near === 1 ? st.lakeShore : st.lake;
        else if (terrain) {
          // Depth bands (dithered where two meet) tinted by the satellite's sea, turquoise shallows
          // in warm seas, surf on the shore and wave crests out at sea
          let d = depth[p];
          const left = depth[p - 1];
          const up = depth[p - S];
          if ((left !== d || up !== d) && (gx + gy) & 1) d = Math.min(d, left, up);
          let base = st.depth[d];
          const ss = colour && !offMap ? colour.at((gx + 0.5) / scale, y) : 0;
          if (ss && watery(ss)) base = mix(base, ss, 0.4);
          const sh = shallowsAt(lat);
          const h = hash(gx, gy);
          // The shallows are a few pixels wide close up and one when the whole continent shows
          if (near === 1) c = z >= 8 && (gx * 3 + gy * 5 + (h & 7)) % 6 === 0 ? FOAM : z >= 6 ? sh[2] : sh[1];
          else if (near === 2 && z >= 6) c = (h & 7) === 0 ? sh[2] : sh[1];
          else if (near === 3 && z >= 6) c = bayer(gx, gy) < 0.55 ? sh[0] : mix(sh[0], base, 0.5);
          else if (d === 0 && !offMap) c = mix(base, sh[0], 0.16);
          else c = base;
          if (near > 3 && glints) {
            const cr = crest(gx, gy);
            if (cr) c = mix(c, FOAM, cr === 1 ? 0.16 : 0.3);
            else if ((h & 2047) === 0) {
              c = st.glint;
              n = LIGHTS.moon;
            }
          }
        } else if (near === 1) c = st.shallow;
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
        const coast = water[p - 1] || water[p + 1] || water[p - S] || water[p + S];
        const r = id[p + 1];
        const d = id[p + S];
        const border = (r && r !== id[p]) || (d && d !== id[p]);
        const b = bayer(gx, gy) - 0.5;
        const tcell = terrainAt(t, (lon - t.west) * t.res + b * jitter, row + b * jitter);
        const cls = (tcell / 3) | 0;
        // With real heights the hill shading below does the relief; the classes keep only their tint
        const cell = relief ? cls * 3 + 1 : tcell;
        /** Height of the ground in metres (0 without the elevation data). */
        const hgt = relief ? relief[(j + 1) * (art + 2) + i + 1] : 0;
        // True colour where there is some (terrain style)
        const sat = colour ? colour.at((gx + 0.5 + b * 0.9) / scale, y + (b * 0.9) / scale) : 0;
        let lb: number;
        if (sat) {
          const sh = cell % 3;
          lb = sh === 0 ? darken(sat, 0.88) : sh === 2 ? mix(sat, 0xffffffff, 0.07) : sat;
        } else lb = st.land[cell];
        const landDark = sat ? darken(lb, 0.84) : st.landDark[cell];
        let treeDark = sat ? darken(lb, 0.58) : st.treeDark;
        let treeLight = sat ? darken(lb, 0.75) : st.treeLight;
        const h = hash(gx, gy);
        if (terrain) {
          // Spruce and pine in the north and the mountains, oak and beech below: one or the other
          // per crown, so mixed woods show both
          const con = (hash(Math.floor(gx / 3) + 71, Math.floor(gy / 3) + 13) & 255) / 256 < coniferShare(lat, hgt);
          const tint = con ? CONIFER : BROADLEAF;
          treeDark = mix(treeDark, tint[0], con ? 0.4 : 0.28);
          treeLight = mix(treeLight, tint[1], con ? 0.3 : 0.32);
        }
        const tv = town[p];
        const use = lu[p];
        // Casing: the outline beside big roads, and smaller ones as you zoom in
        let casing = -1;
        // Close up in the terrain style, kerbs and pavements take the casings' place
        const street = terrain && z >= 16;
        if (casings && !rv && !street) {
          const nb = Math.min(road[p - 1] || 99, road[p + 1] || 99, road[p - S] || 99, road[p + S] || 99) - 1;
          if (
            nb < ROAD.Primary ||
            (nb === ROAD.Primary && z >= 9) ||
            (nb === ROAD.Secondary && z >= 11) ||
            (nb === ROAD.Tertiary && z >= 13) ||
            (nb === ROAD.Minor && z >= 15)
          )
            casing = nb;
        }
        if (coast && terrain) {
          // The shore: wet sand on low coasts and beaches, dark rock where the land rises
          const beach = use === LAND.Sand || (!osm && hgt < 14 && !tv && !urban[p]);
          c = beach ? darken(sandAt(lat), 0.86) : mix(darken(lb, 0.72), 0xff8a96a0, 0.25);
        } else if (coast) c = st.coast;
        else if (border && (z < 9 || !rv)) c = st.border;
        else if (street && rail[p] === R_TRAM) {
          c = TRAM_RAIL;
          f = FEAT.Rail;
        } else if (street && rcode >= 0 && rcode !== ROAD.Ferry) {
          // Asphalt (or paving, or dirt), its kerb, its painted lines
          const rc = rcode;
          c =
            rc === ROAD.Path
              ? PAVEMENT[((gx >> 1) + (gy >> 1)) & 1]
              : rc === ROAD.Track
                ? DIRT[(h & 3) === 0 ? 0 : 1]
                : ASPHALT[
                    rc <= ROAD.Primary
                      ? rc === ROAD.Primary
                        ? 1
                        : 0
                      : rc === ROAD.Secondary
                        ? 1
                        : rc === ROAD.Service
                          ? 3
                          : 2
                  ];
          if (z >= 19) {
            // Coarse asphalt: three tones of grain
            const grain = h & 15;
            if (grain < 2) c = darken(c, 0.9);
            else if (grain === 2) c = mix(c, 0xffffffff, 0.06);
          } else if ((h & 31) === 0) c = darken(c, 0.92);
          const edge = !road[p - 1] || !road[p + 1] || !road[p - S] || !road[p + S];
          if (car[p] && rc !== ROAD.Path) {
            c = car[p] === CAR_GLASS ? GLASS : PARKED[car[p] - 1];
            n = car[p] === CAR_GLASS ? night(c) : night(darken(c, 0.8));
          } else if (edge && walk[p] && rc !== ROAD.Path) c = KERB;
          else if (mark[p]) c = PAINT;
          else if (z >= 20 && rc !== ROAD.Path && treeAt(gx, gy, 14 / mRef, 0.35, 0.35 / mRef, 0.35 / mRef, 93) === 1)
            c = treeU * treeU + treeV * treeV > 0.5 ? MANHOLE[0] : MANHOLE[1]; // a drain cover
          f = FEAT.Road;
          n = lamp[p] ? mix(night(c), LIGHTS.lamp, 0.3) : mark[p] ? night(darken(c, 0.8)) : night(darken(c, 0.6));
          if (rc <= ROAD.Trunk && !lamp[p]) n = mark[p] ? LIGHTS.trunk : night(darken(c, 0.7));
        } else if (rcode >= 0 && rcode !== ROAD.Ferry) {
          const rc = rcode;
          c = st.road[rc];
          f = FEAT.Road;
          n =
            rc === ROAD.Motorway
              ? LIGHTS.motorway
              : rc === ROAD.Trunk
                ? LIGHTS.trunk
                : rc === ROAD.Primary || rc === ROAD.Secondary
                  ? LIGHTS.primary
                  : rc <= ROAD.Minor || rc === ROAD.Tertiary
                    ? (gx & 7) === 0 && (gy & 7) === 0
                      ? LIGHTS.lamp
                      : night(darken(c, 0.6))
                    : night(darken(c, 0.6));
        } else if (casing >= 0) {
          c = st.casing[casing];
          f = FEAT.Road;
        } else if (street && walk[p] && !bld[p]) {
          // Pavement slabs, and a lamp post every so often
          const slab = Math.max(1, Math.round(0.6 / mPerPx));
          c = PAVEMENT[(Math.floor(gx / slab) + Math.floor(gy / slab)) & 1];
          f = FEAT.Paved;
          if (lamp[p] === 2) {
            c = LAMP_POST;
            n = LIGHTS.core;
          } else if (lamp[p]) n = mix(night(c), LIGHTS.lamp, 0.35);
        } else if (rail[p]) {
          // Close up a real track; further out sleepers and rails as a pattern (trams: one grey rail)
          c = rail[p] >= R_BED ? trackColour(rail[p], h) : rail[p] === 2 ? st.rail[0] : st.rail[((gx + gy) >> 1) & 1];
          f = FEAT.Rail;
        } else if (line[p] === LINE_RIVER) {
          c = st.river;
          f = FEAT.River;
        } else if (bld[p]) {
          // A real building: roof by its height and use, the south and east edges in shadow
          const id8 = bld[p];
          const hm = bh[p] / 10;
          const hb = hash(id8 + 17, 91);
          const flat = hm > 16 || use === LAND.Industrial || use === LAND.Commercial || use === LAND.Civic;
          c = flat ? st.roofFlat[hb & 1] : terrain ? look.roofs[hb % 3] : hb % 3 === 0 ? st.roofLight : st.roof;
          // Big low buildings out among the fields are glasshouses (OSM rarely says which)
          let glass = use === LAND.Greenhouse;
          if (
            !glass &&
            hm <= 8 &&
            (!use || use === LAND.Farmland || use === LAND.Grass) &&
            id8 <= osm!.building.attrs.length
          ) {
            const fb = osm!.building.featBox;
            const k = (id8 - 1) * 4;
            const m = kmPerUnit(lat) * 1000;
            glass = (fb[k + 2] - fb[k]) * (fb[k + 3] - fb[k + 1]) * m * m > 2500;
          }
          if (glass) {
            const pane = Math.max(2, Math.round(3.2 / mRef));
            const glare = (hash(Math.floor(gx / (pane * 5)), Math.floor(gy / (pane * 3))) & 3) === 0;
            c = gx % pane === 0 || gy % (pane * 2) === 0 ? GLASS_FRAME : glare ? GLASS_GLARE : GLASS_PANE;
            if (bld[p + 1] !== id8 || bld[p + S] !== id8) c = darken(c, 0.8);
          } else if (roofDetail) c = roofAt(id8, hb, flat, c, bi, bj, p, gx, gy, h);
          else if (bld[p + 1] !== id8 || bld[p + S] !== id8) c = darken(c, 0.8);
          else if (bld[p - 1] !== id8 || bld[p - S] !== id8) c = mix(c, 0xffffffff, 0.12);
          f = feat(FEAT.Roof, Math.max(1, Math.round((2 * hm * BUILDING_EXAG) / mPerPx)));
          n = (h & 7) === 0 ? LIGHTS.window : night(c);
          // Grow lights: glasshouses glow orange through the night
          if (glass) n = (h & 3) === 0 ? LIGHTS.mid : mix(night(c), LIGHTS.dim, 0.45);
        } else if (use) {
          const lc = st.landUse[use];
          if (trees && (use === LAND.Wood || use === LAND.Park)) {
            // Close up, every tree its own crown: a closed canopy in woods, scattered over a lawn in parks
            const dense = use === LAND.Wood;
            const ground = dense ? darken(lb, 0.6) : lawn(sat ? mix(lb, lc, 0.45) : lc, gx, gy);
            const t = dense
              ? treeAt(gx, gy, 6.5 / mRef, 0.93, 2.1 / mRef, 3.4 / mRef, 11)
              : treeAt(gx, gy, 16 / mRef, 0.55, 3 / mRef, 5.5 / mRef, 23);
            if (t === 1) {
              c = crown(treeDark, treeLight, h);
              f = feat(FEAT.Tree, 4);
            } else c = t === 2 ? darken(ground, 0.72) : ground;
          } else if (use === LAND.Wood || use === LAND.Park) {
            // Woods: a canopy of crowns; parks: lawns with trees here and there
            const cx = Math.floor(gx / 3);
            const cy = Math.floor(gy / 3);
            const th = hash(cx + 4001, cy + 77);
            const dense = use === LAND.Wood;
            const ground = dense ? darken(sat ? lb : lc, 0.8) : sat ? mix(lb, lc, 0.45) : lc;
            const dx = (gx % 3) - (th & 1);
            const dy = (gy % 3) - ((th >> 1) & 1);
            const crown = (dense ? (th & 7) !== 0 : (th & 7) < 2) && dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1;
            if (crown) {
              c = dx === 0 && dy === 0 ? treeLight : treeDark;
              if (!sat && dense) c = dx === 0 && dy === 0 ? st.treeLight : st.treeDark;
              f = feat(FEAT.Tree, 3 + ((th >> 3) & 3));
            } else if (dense && terrain && ((dx === 2 && dy >= 0 && dy <= 1) || (dy === 2 && dx >= 0 && dx <= 2)))
              c = darken(ground, 0.8); // the crown's shadow, to the south-east
            else c = ground;
          } else if (use === LAND.Farmland) {
            // Brick-laid fields with hedges and furrows, a real field's size at every zoom
            const qx = gx >> pz;
            const qy = gy >> pz;
            const fy = Math.floor(qy / 12);
            const sx = qx + (fy & 1) * 8;
            const fh = hash(Math.floor(sx / 16) + 101, fy + 37);
            const type = fh % 3;
            const lx = sx % 16;
            const ly = qy % 12;
            const fill = sat ? mix(lb, FIELD_TINTS[type], 0.24) : st.fields.fill[type][cell];
            if (trees) {
              // Close up: hedgerows at their real width with trees in them, crop rows and tramlines
              const lxp = (gx + (((fy & 1) * 8) << pz)) % (16 << pz);
              const lyp = gy % (12 << pz);
              const hw = Math.max(1, 3 / mRef);
              const across = (fh >> 4) & 1 ? lxp : lyp;
              const rowP = Math.max(2, Math.round(0.75 / mRef));
              if (lxp < hw || lyp < hw) {
                const t = treeAt(gx, gy, 9 / mRef, 0.7, 2 / mRef, 3.6 / mRef, 41);
                c = t === 1 ? crown(treeDark, treeLight, h) : (h & 3) === 0 ? treeLight : treeDark;
                f = feat(FEAT.Hedge, 2);
              } else if (Math.floor(across * mRef) % 18 === 0 && type !== 1) c = darken(fill, 0.8);
              else if (across % rowP < rowP / 2)
                c = type === 2 ? darken(mix(fill, FIELD_TINTS[1], 0.5), 0.9) : darken(fill, 0.92);
              else c = fill;
            } else if ((lx === 0 || ly === 0) && (gx & ((1 << pz) - 1)) === 0 && pz < 3) {
              c = landDark;
              f = feat(FEAT.Hedge, 1);
            } else if (type !== 2 && ((fh >> 4) & 1 ? lx : ly) % 2 === 0) c = darken(fill, 0.93);
            else c = fill;
          } else if (use === LAND.Residential && !buildings) {
            // Houses on a 4-pixel grid where real footprints are not drawn yet
            const lx = gx & 3;
            const ly = gy & 3;
            const ground = sat ? mix(lb, lc, 0.6) : lc;
            const has = (hash((gx >> 2) + 911, (gy >> 2) + 353) & 255) < 205;
            if (lx === 3 || ly === 3 || !has) {
              c = ground;
              if ((lx === 3 || ly === 3) && (h & 15) === 0) n = LIGHTS.lamp;
            } else {
              if (terrain) {
                const rt = look.roofs[hash((gx >> 2) + 5, (gy >> 2) + 9) % 3];
                c = ly === 0 ? mix(rt, 0xffffffff, 0.16) : ly === 1 ? rt : lx === 1 ? look.door : look.walls;
              } else c = ly === 0 ? st.roofLight : ly === 1 ? st.roof : lx === 1 ? st.door : st.wall;
              f = feat(ly <= 1 ? FEAT.Roof : lx === 1 ? FEAT.Door : FEAT.Facade, HOUSE_H);
              if (ly === 2) n = lx === 1 ? LIGHTS.bright : (h & 3) !== 0 ? LIGHTS.window : night(c);
            }
          } else if ((use === LAND.Industrial || use === LAND.Commercial) && !buildings) {
            // Big flat-roofed sheds and shops between yards
            const bx = Math.floor(gx / 8);
            const by = Math.floor(gy / 6);
            const bh8 = hash(bx + 55, by + 21);
            const yard = gx % 8 === 0 || gy % 6 === 0 || (bh8 & 3) === 0;
            c = yard ? lc : st.roofFlat[bh8 & 1];
            if (!yard) {
              f = feat(FEAT.Urban, 3 + ((bh8 >> 2) % 4));
              n = (h & 7) === 0 ? LIGHTS.window : night(c);
            } else n = (h & 31) === 0 ? LIGHTS.lamp : night(c);
          } else if (use === LAND.Cemetery) {
            c = gx % 3 === 0 && gy % 2 === 0 ? st.roofFlat[1] : sat ? mix(lb, lc, 0.5) : lc;
          } else if (use === LAND.Sport) {
            const edge = lu[p - 1] !== use || lu[p + 1] !== use || lu[p - S] !== use || lu[p + S] !== use;
            c = edge && z >= 14 ? 0xffffffff : lc;
          } else if (use === LAND.Wetland) {
            c = (h & 7) === 0 ? st.river : sat ? mix(lb, lc, 0.5) : lc;
          } else if (use === LAND.Military) {
            c = (gx + gy) % 6 === 0 ? darken(lc, 0.85) : lc;
          } else if (use === LAND.Quarry || use === LAND.Rock) {
            c = (gy + (gx >> 2)) % 5 === 0 ? darken(lc, 0.85) : h % 7 === 0 ? mix(lc, 0xffffffff, 0.15) : lc;
          } else if (use === LAND.Ice) {
            c = (h & 7) === 0 ? st.iceShade : st.ice;
            f = FEAT.Ice;
          } else if (use === LAND.Runway) {
            c =
              lu[p - 1] === use &&
              lu[p + 1] === use &&
              lu[p - S] === use &&
              lu[p + S] === use &&
              ((gx + gy) >> 2) % 3 === 0 &&
              h % 3 === 0
                ? 0xffffffff
                : lc;
            f = FEAT.Road;
            n = (h & 15) === 0 ? LIGHTS.bright : night(c);
          } else if (use === LAND.Taxiway || use === LAND.Apron) {
            c = lc;
            f = FEAT.Paved;
            n = (h & 31) === 0 ? LIGHTS.lamp : night(c);
          } else if (use === LAND.Orchard) {
            // Fruit trees in straight rows, grass between
            const rowP = Math.max(3, Math.round(6 / mRef));
            const lx = gx % rowP;
            const ly = gy % rowP;
            const r = rowP * 0.34;
            const dx = lx + 0.5 - rowP / 2;
            const dy = ly + 0.5 - rowP / 2;
            const inCrown = dx * dx + dy * dy <= r * r;
            const ground = trees ? lawn(mix(GRASS, lb, 0.4), gx, gy) : mix(lb, lc, 0.5);
            if (inCrown) {
              treeU = dx / r;
              treeV = dy / r;
              c = crown(darken(treeDark, 1.08), treeLight, h);
              f = feat(FEAT.Tree, 3);
            } else {
              // The tree's shadow, to the south-east
              const sx = dx - r * 0.75;
              const sy = dy - r * 0.75;
              c = trees && sx * sx + sy * sy <= r * r ? darken(ground, 0.75) : ground;
            }
          } else if (use === LAND.Vineyard) {
            // Rows of vines a couple of metres apart, bare earth between, along the slope
            const rowP = Math.max(2, Math.round(2.2 / mRef));
            const vine = gx % rowP < Math.max(1, rowP * 0.45);
            const earth = mix(lc, lb, 0.3);
            c = vine
              ? (h & 3) === 0
                ? treeLight
                : darken(treeDark, 1.15)
              : (h & 7) === 0
                ? darken(earth, 0.9)
                : earth;
            if (vine) f = feat(FEAT.Hedge, 2);
          } else if (use === LAND.Greenhouse) {
            // Glass houses: panes in a grid of white frames, the sky glaring off some
            const pane = Math.max(2, Math.round(3.2 / mRef));
            const frame = gx % pane === 0 || gy % (pane * 2) === 0;
            const glare = (hash(Math.floor(gx / (pane * 6)), Math.floor(gy / (pane * 4))) & 3) === 0;
            c = frame ? GLASS_FRAME : glare ? GLASS_GLARE : lc;
            f = feat(FEAT.Roof, 4);
            n = (h & 15) === 0 ? LIGHTS.lamp : mix(night(c), LIGHTS.dim, 0.25);
          } else if (use === LAND.Allotment) {
            // Allotments: a patchwork of little plots, sheds and paths
            const plotW = Math.max(3, Math.round(12 / mRef));
            const plotH = Math.max(2, Math.round(8 / mRef));
            const px0 = Math.floor(gx / plotW);
            const py0 = Math.floor(gy / plotH);
            const ph = hash(px0 + 9, py0 + 3);
            const path = gx % plotW === 0 || gy % plotH === 0;
            const shed =
              gx % plotW >= plotW - Math.max(1, plotW * 0.2) && gy % plotH >= plotH - Math.max(1, plotH * 0.3);
            c = path
              ? PAVEMENT[0]
              : shed && (ph & 1) === 0
                ? look.roofs[ph % 3]
                : [
                    mix(lc, FIELD_TINTS[2], 0.4),
                    mix(lc, FIELD_TINTS[1], 0.5),
                    darken(lc, 0.85),
                    mix(lc, FIELD_TINTS[0], 0.35),
                  ][(ph >> 3) & 3];
            if (!path && !shed && gy % 2 === 0 && ph & 4) c = darken(c, 0.9);
          } else if (use === LAND.Sand && terrain) {
            // Beaches and dunes: pale sand with a darker grain here and there
            const sand = sandAt(lat);
            c = (h & 15) === 0 ? darken(sand, 0.92) : (h & 31) === 1 ? mix(sand, 0xffffffff, 0.3) : sand;
          } else if (trees && (use === LAND.Grass || use === LAND.Residential || use === LAND.Cemetery)) {
            // Lawns and gardens, with trees
            const ground = lawn(mix(use === LAND.Grass ? GRASS : GARDEN, sat ? lb : lc, 0.35), gx, gy);
            const t =
              use === LAND.Grass
                ? treeAt(gx, gy, 28 / mRef, 0.25, 2.5 / mRef, 4.5 / mRef, 57)
                : treeAt(gx, gy, 12 / mRef, 0.4, 1.8 / mRef, 3.4 / mRef, 61);
            c = t === 1 ? crown(treeDark, treeLight, h) : t === 2 ? darken(ground, 0.72) : ground;
            if (t === 1) f = feat(FEAT.Tree, 4);
          } else if (use === LAND.Grass) c = sat ? mix(lb, lc, 0.35) : lc;
          else c = sat ? mix(lb, lc, 0.7) : lc;
        } else if (tv === T_PARK) {
          c = lb;
          if ((hash(gx >> 1, gy >> 1) & 3) === 0) {
            c = treeDark;
            f = feat(FEAT.Tree, 3 + (hash(gx >> 1, gy >> 2) & 1));
          } else if ((h & 7) === 0) {
            c = treeLight;
            f = feat(FEAT.Tree, 3);
          }
        } else if (tv) {
          const up = HOUSE_H + tall[p];
          f =
            tv === T_PAVED
              ? FEAT.Paved
              : tv === T_ROOF_LIGHT || tv === T_ROOF
                ? feat(FEAT.Roof, up)
                : tv === T_DOOR
                  ? feat(FEAT.Door, up)
                  : feat(FEAT.Facade, up);
          const rt = terrain ? look.roofs[hash((gx >> 2) + 5, (gy >> 2) + 9) % 3] : st.roof;
          c =
            tv === T_PAVED
              ? st.paved
              : tv === T_ROOF_LIGHT
                ? terrain
                  ? mix(rt, 0xffffffff, 0.16)
                  : st.roofLight
                : tv === T_ROOF
                  ? rt
                  : tv === T_WALL
                    ? terrain
                      ? look.walls
                      : st.wall
                    : terrain
                      ? look.door
                      : st.door;
          if (tv === T_WALL) n = (h & 3) !== 0 ? LIGHTS.window : night(c);
          else if (tv === T_DOOR) n = LIGHTS.bright;
          else if (tv === T_PAVED) n = (gx & 3) === 0 && (gy & 3) === 0 ? LIGHTS.lamp : night(c);
        } else if (ice[p]) {
          c = (h & 7) === 0 ? st.iceShade : st.ice;
          f = FEAT.Ice;
        } else if (urban[p]) {
          const street = gx % 5 === 0 || gy % 4 === 0;
          const ground = sat ? mix(st.urban, sat, 0.3) : st.urban;
          c = street
            ? darken(ground, 0.8)
            : z >= 10 && (h & 3) === 0
              ? terrain
                ? look.roofs[h % 3]
                : st.roof
              : ground;
          // City blocks between the streets, each its own height
          f = street ? FEAT.Paved : feat(FEAT.Urban, 2 + (hash(Math.floor(gx / 5) + 5, Math.floor(gy / 4) + 3) % 8));
          n = street ? (h & 1 ? LIGHTS.lamp : LIGHTS.glow) : (h & 3) === 0 ? LIGHTS.window : night(c);
        } else if (line[p] === LINE_REGION) {
          c = lb;
          if (((gx + gy) & 1) === 0) c = darken(c, st.regionDarken);
        } else if (farms && !osm && cls <= 3 && fieldAt(gx >> pz, gy >> pz) >= 0) {
          // Farmland: brick-laid 16×12 fields with hedges and furrows
          const qx = gx >> pz;
          const qy = gy >> pz;
          const fy = Math.floor(qy / 12);
          const sx = qx + (fy & 1) * 8;
          const fh = hash(Math.floor(sx / 16) + 101, fy + 37);
          const type = fh % 3;
          const lx = sx % 16;
          const ly = qy % 12;
          const set = st.fields;
          const fill = sat ? mix(lb, FIELD_TINTS[type], 0.24) : set.fill[type][cell];
          if (lx === 0 || ly === 0) {
            c = landDark;
            f = feat(FEAT.Hedge, 1);
          } else if (type !== 2 && ((fh >> 4) & 1 ? lx : ly) % 2 === 0)
            c = sat ? darken(fill, 0.93) : set.furrow[type][cell];
          else c = fill;
        } else if (terrain && sat && z >= 6 && woody(sat) > 0) {
          // Woodland the satellite sees: a canopy of small crowns, denser the darker the forest
          const th = hash((gx >> 1) + 313, (gy >> 1) + 71);
          const lx = gx & 1;
          const ly = gy & 1;
          if ((th & 255) / 256 < 0.3 + woody(sat) * 0.6) {
            c = lx === 0 && ly === 0 ? treeLight : treeDark;
            f = feat(FEAT.Tree, 3);
          } else c = darken(lb, 0.9);
        } else if (trees && cls <= 4) {
          // Open country close up: grass and scattered trees
          const ground = lawn(lb, gx, gy);
          const t = treeAt(gx, gy, 22 / mRef, 0.25, 2.2 / mRef, 4.2 / mRef, 71);
          c = t === 1 ? crown(treeDark, treeLight, h) : t === 2 ? darken(ground, 0.72) : ground;
          if (t === 1) f = feat(FEAT.Tree, 4);
        } else {
          c = lb;
          if (deco && cls <= 3) {
            // Scattered trees: one 2×2 crown and a trunk in some 6×6 cells
            const th = hash(Math.floor(gx / 6) + 7919, Math.floor(gy / 6));
            if ((th & 7) < (cls === 1 || cls === 2 ? 3 : 1)) {
              const dx = (gx % 6) - (1 + ((th >> 3) % 3));
              const dy = (gy % 6) - (1 + ((th >> 5) % 2));
              if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) {
                c = dx === 0 && dy === 0 ? treeLight : treeDark;
                f = feat(FEAT.Tree, 3 + ((th >> 7) & 3));
              } else if (dx === 0 && dy === 2) c = st.trunk;
            }
          } else if (st.speckle && z >= 6 && h % 19 === 0) c = landDark;
        }
        // Shadows of buildings, cast to the south-east by a sun in the north-west
        if (shadowH[p] > bh[p]) c = darken(c, bh[p] ? 0.8 : 0.66);
        // Hill shading on natural ground (roads, rails, rivers and roofs stay crisp)
        const kind = f & 15;
        if (relief && (kind === FEAT.Ground || kind === FEAT.Tree || kind === FEAT.Hedge || kind === FEAT.Ice))
          c = shade(c, shadeStep(shadeAt(relief, art, i, j, mPerPx, ex), bayer(gx, gy)));
        // Street lamps light the ground around them
        if (lamp[p] === 1 && !n) n = mix(night(c), LIGHTS.lamp, 0.25);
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
      if (featOut) featOut[o] = f;
    }
  }
}
