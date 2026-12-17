/**
 * Draws one map tile as pixel art: `art` × `art` pixels covering tile (tx, ty) at integer zoom z.
 * Every pixel is chosen from a palette; nothing is anti-aliased, so tiles stay crisp when scaled up.
 * One pass fills a day image and, when asked, the same tile at night with its lights on.
 */
import {
  featureEnds,
  featureFrame,
  featureHits,
  fillFeature,
  fillPolygon,
  plot,
  segment,
  featureSpan,
  strokeFeature,
  strokeOffset,
  walkFeature,
  type Frame,
  type Grid,
  type Layer,
} from "./geometry";
import { kmPerUnit, yToLat } from "./mercator";
import type { OsmTile } from "./osm";
import {
  LAND,
  OSM_LABEL,
  OSM_ROAD,
  RAIL,
  STATION,
  ROAD_AISLE,
  ROAD_BRIDGE,
  ROAD_BUILD,
  ROAD_STEPS,
  SPORT,
  SPORT_BASE,
  THING,
  ROAD_CYCLE,
  roadLayer,
  ROAD_ONEWAY,
  ROAD_RAMP,
  ROAD_REVERSE,
  WATER,
  WATERWAY,
  AERIAL,
  from565,
  HEIGHTS_GRID,
  ROOF_MAT,
  ROOF_SHAPE,
  ropeGap,
} from "./osmCodes";
import { CITY_GLOW, CITY_LIGHTS, LIGHTS, STYLES, darken, mix, mixOklab, night, rgba, type StyleName } from "./palette";
import { coniferShare, palmShare, sandAt, townColours, TOWN_REGIONS, waterTowersAt } from "./regional";
import { hash } from "./hash";
import { FOAM, crest, seaColour, seaGlint } from "./sea";
import { reliefExaggeration, shadeAt } from "./relief";
import { BIOME, NO_BIOME, biomeColour, lightLevel, lit, paintBiomes, terraceAt, terraceStep, vnoise } from "./biome";
import type { MapData } from "./store";
import { lightLevels, peoplePerKm2, sampleGrid, terrainAt } from "./terrain";
import { NO_SETTLEMENT, fillSettled, settle, settleStyle } from "./settle";
import type { Place } from "./types";

/**
 * Extra pixels drawn around the tile so outlines, casings and shallows match across tile edges;
 * close up, enough for a tall building's shadow cast from the next tile.
 */
const marginFor = (z: number) => (z >= 19 ? 40 : z >= 15 ? 24 : 3);

/**
 * Below this (about 25 people per km², see scripts/lights.mjs) the land stays dark at night: open
 * farmland, forest and steppe.
 */
const LIGHT_FLOOR = 0.26;

const BAYER4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((v) => v / 16);
export const bayer = (gx: number, gy: number) => BAYER4[(gy & 3) * 4 + (gx & 3)];

export { hash };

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
  "pitch",
  "stree",
  "poleShadow",
  "brg",
  "face",
  "deckShade",
  "boat",
  "plane",
  "wagon",
  "cyc",
  "cable",
  "metro",
  "furn",
  "trim",
  "thing",
] as const;
type Scratch = Record<(typeof BUFFERS)[number], Uint8Array> & {
  size: number;
  bh: Uint16Array;
  bld: Uint16Array;
  /** Height (dm) of the building whose shadow falls on each pixel. */
  shadowH: Uint16Array;
  /** Distance to the building's edge (roof shapes), made when first needed. */
  dist?: Float32Array;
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

/** Cell size (pixels) of the grid saying where a tile's car parks have real aisles. */
const AISLE_CELL = 16;
/** Width of a parking strip along a town street (metres). */
const PARK_M = 2.3;
/** Real widths in metres of one OpenStreetMap line by road class (a carriageway for dual ones). */
const ROAD_M = [11.5, 10, 10, 6, 0, 8.5, 7, 4.2, 3, 2];
/** Widths in metres of rivers, canals, streams and ditches drawn as lines. */
const WATERWAY_M = [16, 12, 2.5, 1.2];
/** Rail tracks: the ballast bed, the sleepers' length and spacing, the gauge (metres). */
const TRACK = { bed: 3.4, sleeper: 2.6, every: 0.65, gauge: 1.435 };
/** Values in the rail buffer close up. */
const R_BED = 3;
const R_SLEEPER = 4;
const R_RAIL = 5;
const R_TRAM = 6;
const R_MAST = 7;
/** Asphalt and paving close up (terrain style), and the painted lines. */
const ASPHALT = [rgba("#55585d"), rgba("#5d6065"), rgba("#64676b"), rgba("#6c6e71")];
const KERB = rgba("#b9b4aa");
/** Footpaths through parks and woods. */
const GRAVEL = rgba("#cdb88f");
/** Lawns: open grass, and garden lawns under the trees. */
const GRASS = rgba("#7aa04c");
const GARDEN = rgba("#6b8c43");
/** Swept earth and worn concrete between the houses of warm countries' cities (red laterite in the tropics). */
const YARD_EARTH = rgba("#b39b78");
const YARD_LATERITE = rgba("#a87a58");
const PAVEMENT = [rgba("#a9a49a"), rgba("#b3aea4")];
const PAINT = rgba("#eeece4");
const LAMP_POST = rgba("#3b3d42");
/** A lift's haul rope, and the steel of its pylons. */
const ROPE = rgba("#4a4c52");
const PYLON = rgba("#6c7078");
const BALLAST = [rgba("#8c8378"), rgba("#7c746a"), rgba("#9a9187")];
const SLEEPER = rgba("#5b4636");
const STEEL = rgba("#c9ccd2");
/**
 * An underground station cut open (values of the metro buffer): its walls, the platform tiles,
 * the yellow line along the edge, the dark track bed and the rails.
 */
const M_WALL = 1;
const M_PLATFORM = 2;
const M_EDGE = 3;
const M_BED = 4;
const M_RAIL = 5;
const METRO_COLOUR = [0, rgba("#24221f"), rgba("#d6d2c8"), rgba("#e8c547"), 0, rgba("#b4bac2")];
/** The track bed down in an underground station: ballast in its shadow. */
const METRO_BED = BALLAST.map((c) => darken(c, 0.55));
/** Half a platform's length (m): the metros show along it (PLATFORM_M in life.ts). */
const METRO_HALF = 80;
/** From this tile zoom underground stations are drawn cut open (and their metros seen). */
export const METRO_ZOOM = 16;
const TRAM_RAIL = rgba("#8a8d93");
const DIRT = [rgba("#7d6e52"), rgba("#8f7f60")];
/** The red asphalt of Dutch and Belgian cycle paths. */
const CYCLE_RED = rgba("#a3564a");

/**
 * Metres per art pixel at 48°N. Patterns laid out in metres (trees, crop rows) use it rather than
 * the tile's own scale, so they line up exactly across tile edges.
 */
const refMetresPerPx = (z: number) => (40075016 * Math.cos((48 * Math.PI) / 180)) / (128 * 2 ** z);

let treeU = 0;
let treeV = 0;
/** Whether the crown treeAt last found is a palm's. */
let treePalm = false;
/**
 * Trees on a jittered grid of `cell` pixels, one in a cell with chance `prob`, crowns `rMin` –
 * `rMax` pixels across the radius: 1 inside a crown (treeU / treeV then give the offset from its
 * centre, in radii), 2 in a crown's shadow to the south-east, 0 elsewhere.
 */
function treeAt(
  gx: number,
  gy: number,
  cell: number,
  prob: number,
  rMin: number,
  rMax: number,
  seed: number,
  palms = 0
) {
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
      if (palms && ((th >>> 3) & 7) < palms) {
        // A palm: a star of fronds, its shadow a thin trunk and a star further off
        const u = ux / r;
        const v = uy / r;
        if (u * u + v * v <= 1 && frond(u, v, th)) {
          if (th > best) {
            best = th;
            treeU = u;
            treeV = v;
            treePalm = true;
          }
        } else if (palmShadow(u, v, th)) shadow = true;
        continue;
      }
      if (ux * ux + uy * uy <= r * r) {
        // Where crowns overlap, the taller one (by its hash) is on top
        if (th > best) {
          best = th;
          treeU = ux / r;
          treeV = uy / r;
          treePalm = false;
        }
      } else {
        const sx = ux - r * 0.75;
        const sy = uy - r * 0.75;
        if (sx * sx + sy * sy <= r * r) shadow = true;
      }
    }
  return best >= 0 ? 1 : shadow ? 2 : 0;
}

/** Whether a point of a palm's crown (in radii from its middle) is on a frond, or the heart. */
function frond(u: number, v: number, th: number) {
  const d = Math.hypot(u, v);
  if (d < 0.2) return true;
  const k = 6 + (th & 1);
  const t = ((Math.atan2(v, u) / (2 * Math.PI) + ((th >>> 12) & 63) / 63) * k) % 1;
  const off = Math.abs(t - Math.floor(t) - 0.5);
  return off > 0.5 - (0.3 * (1 - d) + 0.06);
}

/** A palm's shadow (in radii from its crown): the trunk's thin line, then the crown's star. */
function palmShadow(u: number, v: number, th: number) {
  const along = (u + v) * Math.SQRT1_2;
  const across = (u - v) * Math.SQRT1_2;
  if (along > 0.2 && along < 1.6 && Math.abs(across) < 0.09) return true;
  const su = u - 1.3;
  const sv = v - 1.3;
  return su * su + sv * sv <= 0.8 && frond(su / 0.9, sv / 0.9, th);
}

/** A wood's canopy from zoom 11 to 15: crowns of 1.2 – 2.1 pixels on a 3.4-pixel jittered grid. */
const canopyAt = (gx: number, gy: number, prob: number, seed: number) => treeAt(gx, gy, 3.4, prob, 1.2, 2.1, seed);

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

/**
 * Green ground close up: soft patches of lusher and drier sward (a few pixels to a dozen across,
 * dithered between three tones), and with `tufts` a darker tuft or a pale seed head here and there.
 * Anything not green (sand, rock, bare earth, painted courts) is left as it is.
 */
function sward(c: number, gx: number, gy: number, h: number, tufts: boolean) {
  const r = c & 255;
  const g = (c >> 8) & 255;
  const b = (c >> 16) & 255;
  if (g <= r || g <= b) return c;
  const n = vnoise(gx * 0.09, gy * 0.09, 23) + vnoise(gx * 0.31, gy * 0.31, 29) * 0.35 + (bayer(gx, gy) - 0.5) * 0.12;
  let out = n < -0.17 ? darken(c, 0.93) : n > 0.19 ? mix(c, 0xffffffff, 0.06) : c;
  if (tufts) {
    const k = (h >>> 3) & 31;
    if (k === 0) out = darken(out, 0.86);
    else if (k === 1 && n > 0) out = mix(out, 0xffffffff, 0.1);
  }
  return out;
}

/** Flat roofs: gravel (two tones), bitumen, white membrane, sedum; plant boxes; solar panels. */
const ROOF_FLAT = [rgba("#8d8a84"), rgba("#7f7c76"), rgba("#4f5155"), rgba("#bfc0bc"), rgba("#6f8a4a")];
/** Church roofs (slate, weathered copper) and the cross on them. */
const CHURCH = [rgba("#555b66"), rgba("#6f9c86")];
const CROSS = rgba("#d8c27a");
const PLATFORM_EDGE = rgba("#e8c547");
/** A bridge's concrete parapet. */
const PARAPET = rgba("#c4beb3");
/** A raised deck's side (its slab edge, in shade on the south) and the piers under it. */
const DECK_SLAB = rgba("#6f6c66");
const DECK_PIER = rgba("#8d8a83");
/** A hospital helipad's red H; school yards; cliff rock (dark, pale streak); containers. */
const HOSPITAL_H = rgba("#e0453a");
const SCHOOLYARD = rgba("#8f8b85");
const CLIFF = [rgba("#7d776d"), rgba("#b4ab9c")];
const CONTAINERS = ["#c8502e", "#2f7d9a", "#d9a82a", "#5c8a3e", "#a33a5a", "#e6e1d6", "#3d4a66"].map((h) => rgba(h));
/** Airfields: parked planes (white body, grey details), taxi lines. Freight wagons. Golf, play. */
const PLANE = [rgba("#f4f3ef"), rgba("#9aa3ad")];
const TAXI_LINE = rgba("#e8c547");
const WAGON = ["#7a3f2a", "#2f4f7a", "#5a5f66", "#2a2c30", "#8a6a3a"].map((h) => rgba(h));
const GOLF_FAIRWAY = rgba("#8fcc5c");
const GOLF_GREEN = rgba("#a6e06c");
const PLAY = ["#e8573a", "#3f86c8", "#f2d55c", "#5fb06a"].map((h) => rgba(h));
/** Season colours: autumn leaves, bare winter branches, fresh spring leaves, blossom. */
const AUTUMN = ["#d9822b", "#b84a2a", "#d8b440", "#c0662e"].map((h) => rgba(h));
const BARE = [rgba("#5e5248"), rgba("#7a6c5e")];
const SPRING_LEAF = rgba("#a8d860");
const BLOSSOM = [rgba("#f6f1f4"), rgba("#f2c4d6")];

/** How much of each season's look a month has (0 – 1 each). */
export function seasonOf(month: number) {
  const pick = (table: number[]) => (month < 0 ? 0 : table[month]);
  return {
    autumn: pick([0, 0, 0, 0, 0, 0, 0, 0, 0.3, 1, 0.7, 0]),
    bare: pick([1, 1, 0.6, 0.2, 0, 0, 0, 0, 0, 0, 0.3, 0.9]),
    spring: pick([0, 0, 0, 0.7, 1, 0.4, 0, 0, 0, 0, 0, 0]),
    harvest: pick([0, 0, 0, 0, 0, 0.3, 1, 0.8, 0.2, 0, 0, 0]),
    ploughed: pick([0.6, 0.6, 0.5, 0.2, 0, 0, 0, 0, 0.3, 0.5, 0.6, 0.6]),
  };
}

/** Fresh snow, and a little drifted shade in it. */
const SNOW = [rgba("#f2f5f8"), rgba("#dfe6ee")];
/** Land cover the mountains' rock and snow may take over (not fields, towns or parks). */
const MOUNTAIN_LAND: Record<number, boolean> = {
  [LAND.Rock]: true,
  [LAND.Grass]: true,
  [LAND.Ice]: true,
  [LAND.Wood]: true,
};

/**
 * Height above which snow lies all year (metres): about 5000 m in the tropics and 5500 m on the
 * dry Tibetan plateau, near 3000 m in the Alps, 1300 m in Norway and Alaska, the sea in the Arctic.
 */
export function permanentSnow(lat: number) {
  const a = Math.abs(lat);
  return a < 30 ? 4900 + a * 20 : a < 45 ? 5500 - (a - 30) * 160 : Math.max(0, 3100 - (a - 45) * 110);
}

/**
 * Where winter snow lies (metres): about 1000 m in the Alps, falling to sea level in Scandinavia
 * and the continental east, higher on the mild Atlantic side; higher still in half-winter months.
 * Elsewhere it follows the latitude alone (either hemisphere): the plains of Canada and Siberia
 * lie under snow, Patagonia's mountains carry it.
 */
export function snowLine(lat: number, lon: number, winter: number) {
  const europe = lon > -32 && lon < 66 && lat > 25;
  const atlantic = !europe ? 0 : lon < 10 ? (10 - lon) * 40 : -(lon - 10) * 25;
  // Continental interiors (the Prairies, Siberia) are colder than their latitude
  const inland = !europe && lat > 40 && ((lon > -120 && lon < -70) || lon > 66) ? 600 : 0;
  return (1650 - (Math.abs(lat) - 40) * 95 + atlantic - inland) / Math.max(0.01, winter);
}

/** How wintry a month is (0 – 1) in the northern hemisphere: Dec – Feb full, Nov and Mar half. */
export const winterOfMonth = (m: number) => (m < 0 ? 0 : m === 11 || m <= 1 ? 1 : m === 10 || m === 2 ? 0.5 : 0);

/** How much the seasons show at a latitude: none in the tropics, fully from 32° north or south. */
export const seasonFade = (lat: number) => Math.max(0, Math.min(1, (Math.abs(lat) - 18) / 14));

const SEASONS = new Map<number, { winter: number; season: ReturnType<typeof seasonOf>; id: number }>();
/**
 * The season at a latitude in a month (0 – 11, as in the north): the southern hemisphere six
 * months on, everything scaled by seasonFade (looked up in steps of a twentieth).
 */
export function seasonAt(month: number, lat: number) {
  const south = lat < 0;
  const f = Math.round(seasonFade(lat) * 20);
  const key = (month * 2 + (south ? 1 : 0)) * 32 + f;
  let s = SEASONS.get(key);
  if (!s) {
    const m = south ? (month + 6) % 12 : month;
    const base = seasonOf(m);
    const k = f / 20;
    s = {
      id: key + 1,
      winter: winterOfMonth(m) * k,
      season: {
        autumn: base.autumn * k,
        bare: base.bare * k,
        spring: base.spring * k,
        harvest: base.harvest * k,
        ploughed: base.ploughed * k,
      },
    };
    SEASONS.set(key, s);
  }
  return s;
}
/** Storage tanks, helipads (pad and H), moored boats (hull, deck), beach parasols. */
const TANK = rgba("#dcdcd6");
const HELI_PAD = rgba("#3d4a44");
const HELI_H = rgba("#f2d55c");
const BOAT = [rgba("#f4f2ec"), rgba("#b88a5a")];
const PARASOLS = ["#e8573a", "#f2d55c", "#3f86c8", "#f4f2ec", "#5fb06a"].map((h) => rgba(h));
/**
 * Small things in squares and outside cafés (`trim` buffer values − 1): a café table, a fountain's
 * water and its spray, stone (basin rims, plinths), a bronze statue, then five parasol colours and
 * five market awnings.
 */
const DECO = [
  "#6a5440",
  "#4fa6cc",
  "#dff2f8",
  "#d4cdbd",
  "#55634f",
  "#c8452f",
  "#e9c64a",
  "#2f6fa8",
  "#f1eee6",
  "#3f8a54",
  "#d9483b",
  "#f2f0ea",
  "#2f7fb8",
  "#e3a93a",
  "#4f9a5a",
].map((h) => rgba(h));
const DECO_TABLE = 1;
const DECO_WATER = 2;
const DECO_SPRAY = 3;
const DECO_STONE = 4;
const DECO_BRONZE = 5;
const DECO_PARASOL = 6;
const DECO_AWNING = 11;
/** Car parks and yards: bay lines, a lorry trailer's roof, pallets, concrete aprons. */
const TRAILER = [rgba("#e4e5e2"), rgba("#c9ccce"), rgba("#9fa7ad"), rgba("#c23b2e"), rgba("#2f5e8e")];
const PALLET = [rgba("#a57c4f"), rgba("#8a6440")];
const APRON_CONCRETE = rgba("#b9b6ae");
/** Stone quays along town waters, swimming-pool coping, gravestones, tennis courts (clay, hard). */
const QUAY = rgba("#8e8a82");
/** Canals, rivers and lakes close up: open water, near the bank, at the bank. */
const INLAND_WATER = [rgba("#4a7a8c"), rgba("#43707f"), rgba("#3a6170")];
const POOL_EDGE = rgba("#e6e2da");
/** Garden pools: clear turquoise, a lighter glint; and their glow at night. */
const POOL = [rgba("#3fb8cf"), rgba("#7fd8e4")];
const POOL_NIGHT = rgba("#2a9fb8");
const TRAMPOLINE = rgba("#2f7d9a");
const GRAVE = [rgba("#a9a8a4"), rgba("#8f8e8a")];
const COURT = [rgba("#c46a3f"), rgba("#4f7fa8")];
/** Flower beds: soil and the flowers' colours; a meadow's pale swathes and wild flowers. */
const FLOWER_SOIL = rgba("#5e4630");
const FLOWERS = ["#d8324a", "#f0c419", "#e88ab8", "#f4f0ea", "#8a5ac8", "#e8702a"].map((h) => rgba(h));
const MEADOW_PALE = rgba("#d8d49a");
const MEADOW_FLOWERS = ["#f4f0ea", "#f0d84a", "#b88ad8"].map((h) => rgba(h));
/** Salt pans: a dyke, then the pools' colours. */
const SALT = ["#a8987c", "#ece8e0", "#e0c8c8", "#c8dcd8", "#d8a8a8", "#f2f0ec"].map((h) => rgba(h));
/** Tidal mud: open mud, damp, a wet channel. */
const MUD = ["#8a8270", "#7a7262", "#5f6a6e"].map((h) => rgba(h));
/** A running track's tartan, and the colours a pitch's buffer value (5 – 14) paints in its area. */
const TARTAN = rgba("#b5523e");
const SPORT_FILL: number[] = [];
SPORT_FILL[5] = rgba("#b98a5a"); // a ball field's clay
SPORT_FILL[6] = TARTAN;
SPORT_FILL[7] = rgba("#a3a19c"); // concrete or asphalt court
SPORT_FILL[8] = rgba("#e0cc94"); // sand
SPORT_FILL[9] = rgba("#3f7a5a"); // green hard court
SPORT_FILL[10] = rgba("#6fb84e"); // putting green
SPORT_FILL[11] = rgba("#2f6aa0"); // table-tennis table
SPORT_FILL[12] = rgba("#c8b48a"); // boules gravel
SPORT_FILL[13] = rgba("#7c7a76"); // a ramp's shade, a lane's board
SPORT_FILL[14] = rgba("#c9b583"); // cricket strip

/**
 * Things on the ground close up (the `thing` buffer holds one of these, 1-based): street
 * furniture, barriers, racks of bikes, chargers, fuel canopies, statues, helipads, roadworks.
 */
const TH = {
  Shadow: 1,
  Bin: 2,
  RecGreen: 3,
  RecBlue: 4,
  RecYellow: 5,
  Bollard: 6,
  BarRed: 7,
  BarWhite: 8,
  BikeA: 9,
  BikeB: 10,
  BikeC: 11,
  MotoA: 12,
  MotoB: 13,
  PostRed: 14,
  PostYellow: 15,
  PostBlue: 16,
  PostGreen: 17,
  PhoneRed: 18,
  PhoneGrey: 19,
  Stone: 20,
  Water: 21,
  KioskRoof: 22,
  GlassRoof: 23,
  Frame: 24,
  Board: 25,
  EvPaint: 26,
  EvPost: 27,
  Canopy: 28,
  CanopyEdge: 29,
  Plinth: 30,
  Bronze: 31,
  Obelisk: 32,
  PadDark: 33,
  PadWhite: 34,
  PadYellow: 35,
  Wood: 36,
  Table: 37,
  Grill: 38,
  Dirt: 39,
  DirtDark: 40,
  Cone: 41,
  Tread: 42,
  Stair: 43,
  ShareA: 44,
  ShareB: 45,
  ShareC: 46,
  TaxiPaint: 47,
  Awning: 48,
  AwningPink: 49,
  Locker: 50,
  SignPost: 51,
} as const;
const TH_COLOUR: number[] = [
  0,
  0,
  "#2f4a3a",
  "#3f7a3a",
  "#2f5a9a",
  "#d8b23a",
  "#3a3a3e",
  "#c8402e",
  "#ecebe6",
  "#2a2d33",
  "#8a8f96",
  "#b0503a",
  "#2e3a58",
  "#9a2e2e",
  "#c8281e",
  "#f0c419",
  "#24508c",
  "#2f6a3a",
  "#b8241c",
  "#9aa2aa",
  "#d8d2c6",
  "#4a9ac8",
  "#6a7a6a",
  "#9fb8c8",
  "#3a3f46",
  "#2a3a5a",
  "#3aa86a",
  "#e8ece8",
  "#eceae4",
  "#c43a2e",
  "#b8b0a2",
  "#5a4a32",
  "#e0dace",
  "#4a4d52",
  "#f2f2ee",
  "#e8c547",
  "#8a5a3a",
  "#9a6a40",
  "#2a2a2a",
  "#9a7a56",
  "#82664a",
  "#e87a2a",
  "#8a857c",
  "#3a3632",
  "#2a9aa6",
  "#7ab03a",
  "#e0782a",
  "#e8c020",
  "#c8503a",
  "#ee9ab4",
  "#c9a43a",
  "#2c4f7a",
].map((h) => (typeof h === "string" ? rgba(h) : 0));
/** Things that may stand on a road (barriers, bollards, treads, roadworks, canopies, paint). */
const TH_ON_ROAD = new Set<number>([
  TH.Bollard,
  TH.BarRed,
  TH.BarWhite,
  TH.EvPaint,
  TH.EvPost,
  TH.Canopy,
  TH.CanopyEdge,
  TH.Dirt,
  TH.DirtDark,
  TH.Cone,
  TH.Tread,
  TH.PadDark,
  TH.PadWhite,
  TH.PadYellow,
  TH.TaxiPaint,
  // (bike-share docks often take a parking lane)
  TH.ShareA,
  TH.ShareB,
  TH.ShareC,
]);
/** A post box's colour where the tile is: blue in the US, yellow across most of Europe, green in Ireland and China, red elsewhere. */
function postBoxColour(lon: number, lat: number) {
  if (lon > -170 && lon < -50 && lat > 15 && lat < 49) return TH.PostBlue;
  if (lon > -10.7 && lon < -5.9 && lat > 51.3 && lat < 55.5 && !(lon > -8.2 && lat > 54)) return TH.PostGreen;
  if (lon > -8.7 && lon < 1.8 && lat > 49.9 && lat < 60.9) return TH.PostRed;
  if (lon > -10 && lon < 32 && lat > 35 && lat < 71) return TH.PostYellow;
  if (lon > 124 && lon < 146 && lat > 30 && lat < 46) return TH.PostRed;
  if (lon > 73 && lon < 135 && lat > 18 && lat < 54) return TH.PostGreen;
  return TH.PostRed;
}
/** Things with a roof or a top (cars and people pass under them, and they stand up from the ground). */
const TH_TALL = new Set<number>([
  TH.KioskRoof,
  TH.Awning,
  TH.AwningPink,
  TH.GlassRoof,
  TH.Frame,
  TH.Canopy,
  TH.CanopyEdge,
  TH.PhoneRed,
  TH.PhoneGrey,
]);
/** Street furniture, length along the street and depth (metres), and colours: bin, bench, postbox, bus shelter, kiosk. */
const FURN_SIZE: [number, number][] = [
  [0.7, 0.7],
  [1.9, 0.7],
  [0.7, 0.7],
  [3.4, 1.5],
  [1.4, 1.4],
];
const FURN = [rgba("#2f4a3a"), rgba("#8a5a3a"), rgba("#c8281e"), rgba("#9fb8c8"), rgba("#3a4a6a")];
/** Street-lamp buffer values: the outer pool, the bright inner pool, the lamp itself. */
const LAMP_OUTER = 1;
const LAMP_INNER = 3;
const LAMP_HEAD = 2;
/** Sodium-warm lamplight. */
const LAMPLIGHT = rgba("#ffcf7a");
const ROOF_PLANT = [rgba("#c4c6c9"), rgba("#8e9196")];
/** A rooftop fan, a mast, black water tanks, rust on tin. */
const FAN = rgba("#3e4147");
const ANTENNA = rgba("#d8dadd");
const TANK_DARK = [rgba("#232528"), rgba("#3a3d42")];
/** New York's wooden water towers: weathered staves, the cone's shaded and lit sides. */
const WOOD_TANK = [rgba("#5e4331"), rgba("#7e5c43"), rgba("#a07a58")];
/** Blue and grey tarpaulins weighed down on roofs against the monsoon, and their creases. */
const TARP = [rgba("#2f6fb3"), rgba("#3f86c6"), rgba("#6f7f8c")];
/** Landfills: bare soil, wet patches, fresh cover soil, the grassed cap and its benches, haul roads, the compactors. */
const LANDFILL = {
  soil: rgba("#6f604c"),
  wet: rgba("#54493c"),
  cover: rgba("#977f5e"),
  cap: rgba("#8b9a58"),
  bench: rgba("#a59a74"),
  haul: rgba("#b9ae95"),
  machine: rgba("#e0b52a"),
  cab: rgba("#2b3946"),
  wheel: rgba("#2a2b2e"),
};
/** Rubbish on the working face: paper and plastic, blue and red bags, black sacks, green waste. */
const RUBBISH = ["#e9e6dc", "#8fb3cc", "#c8503a", "#e0c24a", "#2a2c30", "#6f8f5a", "#d9d2c0"].map((h) => rgba(h));
/** Palm fronds: a yellower, brighter green than broadleaf crowns. */
const PALM = [rgba("#4c7a2e"), rgba("#93b84a")];
const RUST = rgba("#8a4a32");
/** Round bales of straw, and their lit side. */
const BALE = [rgba("#c9a54e"), rgba("#e6c97a")];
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
/** Roofs by their material (ROOF_MAT), where the roof has no colour of its own. */
const ROOF_MAT_COLOUR = [
  0,
  rgba("#a8553a"),
  rgba("#4c535c"),
  rgba("#8f969b"),
  rgba("#5f9b86"),
  rgba("#8d8a84"),
  rgba("#22303d"),
  rgba("#6f8a4a"),
  rgba("#b59a5a"),
  rgba("#7a5a3c"),
];
/** Dark tinted glass: what a facade OSM calls black (or near it) looks like in daylight. */
const DARK_FACADE = rgba("#3b4552");
/**
 * A building's own facade colour (RGB565 from OSM). Black and near-black towers are dark glass
 * or stone, which daylight shows as charcoal blue-grey; drawn as tagged they read as holes.
 */
function facade565(v: number) {
  const c = from565(v);
  const L = 0.3 * (c & 255) + 0.59 * ((c >> 8) & 255) + 0.11 * ((c >> 16) & 255);
  return L >= 64 ? c : mix(c, DARK_FACADE, 1 - L / 64);
}
/** How long shadows are for their height (the sun about 50° up). */
const SHADOW = 0.6;
/**
 * Buildings stand up close up: a roof is drawn this share of its real height north of its
 * footprint (up the screen), its south wall showing below it, a fixed three-quarter view.
 */
const LIFT = 0.5;
export const LIFT_ZOOM = 13;
/** Curtain walls of towers: blue, teal, grey, dark and bronze glass. */
const CURTAIN = ["#4f6f8f", "#55777a", "#69707a", "#3e4f63", "#7d6f55"].map((h) => rgba(h));
/** Concrete, render and stone of the city's mid-rise blocks. */
const CONCRETE = ["#cbc4b6", "#b9b3a7", "#d8cfbd", "#aaa59d", "#c4b59b", "#bfa58f"].map((h) => rgba(h));
/** Window glass by day (dark, and catching the sky), a shopfront's glass, a window frame. */
const WINDOW = [rgba("#34465a"), rgba("#7f97ad")];
const SHOPFRONT = rgba("#2b3946");
const MULLION = rgba("#c9d2d9");
/** The red aviation lights on the corners of the highest roofs, at night. */
const BEACON = rgba("#ff4a3a");

/** A pixel of a real track: ballast (speckled), sleeper, steel rail, tram rail. */
function trackColour(v: number, h: number) {
  return v === R_BED
    ? BALLAST[h % 3]
    : v === R_SLEEPER
      ? SLEEPER
      : v === R_RAIL
        ? STEEL
        : v === R_MAST
          ? LAMP_POST
          : TRAM_RAIL;
}

/** Tree tints laid over the true colour: dark spruce and pine, brighter oak and beech. */
const CONIFER = [rgba("#173528"), rgba("#2c5a3e")];
const BROADLEAF = [rgba("#35561c"), rgba("#77a33a")];

/** Biomes that are farmed (fields are drawn on them); NO_BIOME leaves it to the terrain class. */
const farmable = (b: number) =>
  b === NO_BIOME || b === BIOME.Farmland || b === BIOME.Pasture || b === BIOME.Scrub || b === BIOME.Steppe;

let shores = new Uint8Array(0);
function shoreScratch(n: number) {
  if (shores.length !== n) shores = new Uint8Array(n);
  return shores;
}

let biomes = new Uint8Array(0);
/** Each pixel's neighbouring biome and its share of the blend (0 – 128 of 256), close up. */
let biomes2 = new Uint8Array(0);
let biomeShare = new Uint8Array(0);
function biomeScratch(art: number) {
  if (biomes.length !== art * art) {
    biomes = new Uint8Array(art * art);
    biomes2 = new Uint8Array(art * art);
    biomeShare = new Uint8Array(art * art);
  }
  return biomes;
}

/** Field tints laid over the painted land: ripe grain, ploughed earth, young crops. */
const FIELD_TINTS = ["#dcc35c", "#8f6a45", "#a6dc72"].map((h) => rgba(h));
/** Buildings rise this much more than their real height in the 3D view, so streets read. */
const BUILDING_EXAG = 1.6;

/** Depth-layer value for land of other continents, which this map shows as open sea. */
const OFF_MAP = 6;

const LINE_REGION = 1;
const LINE_RIVER = 2;
/** A country's border, from OpenStreetMap (closer in than Natural Earth's outlines are true). */
const LINE_BORDER = 3;

/** Settlement pixels: paved ground, the rows of a 3×3 house (roof light, roof, wall, door), parks. */
const T_PAVED = 1;
const T_ROOF_LIGHT = 2;
const T_ROOF = 3;
const T_WALL = 4;
const T_DOOR = 5;
const T_PARK = 6;
/** A village church (zoom 10 – 12): nave roof lit and shaded, the tower, its gold cross, the shadow. */
const T_NAVE_LIT = 7;
const T_NAVE = 8;
const T_TOWER = 9;
const T_CROSS = 10;
const T_CHURCH_SHADOW = 11;
const NAVE = [rgba("#a3a9b3"), rgba("#68707c")];
/** Spires in slate or in copper gone green. */
const SPIRE = [rgba("#545b66"), rgba("#4f8f7a")];
const CROSS_GOLD = rgba("#f2c94c");

/**
 * A church at the heart of every village and town (zoom 10 – 12, before the real buildings come
 * in): a nave running east from a tower at the west end, its spire and a gold cross, and a shadow
 * to the south-east. Cities have many; they get none here.
 */
function drawChurches(places: Place[], g: Grid, town: Uint8Array, z: number) {
  const S = g.size;
  const big = z >= 12 ? 1 : 0;
  const len = 4 + big * 2;
  const tall = 2 + big;
  const tw = 2 + big;
  for (const pl of places) {
    if (pl.pop >= 100000) continue;
    const cx = Math.round(pl.x * g.scale - g.ox);
    const cy = Math.round(pl.y * g.scale - g.oy);
    const x0 = cx - Math.floor((len + tw) / 2);
    const y0 = cy - 1;
    if (x0 < -12 || y0 < -12 || x0 > S + 12 || y0 > S + 12) continue;
    const set = (x: number, y: number, v: number) => {
      if (x >= 0 && y >= 0 && x < S && y < S) town[y * S + x] = v;
    };
    // Shadow first, so the church covers its own part of it
    for (let i = 1; i <= tw + len; i++) set(x0 + i, y0 + tall, T_CHURCH_SHADOW);
    for (let j = 1; j <= tall; j++) set(x0 + tw + len, y0 + j, T_CHURCH_SHADOW);
    for (let j = 0; j < tall; j++)
      for (let i = 0; i < len; i++) set(x0 + tw + i, y0 + j, j < tall / 2 ? T_NAVE_LIT : T_NAVE);
    for (let j = -1; j < tall; j++) for (let i = 0; i < tw; i++) set(x0 + i, y0 + j - big, T_TOWER);
    set(x0 + Math.floor(tw / 2), y0 - 1 - big, T_CROSS);
  }
}

/** Set by houseAt: which of the region's roof colours the house has, and the plot's own hash. */
let houseRoof = 0;
let houseHash = 0;
/**
 * A little house of a village or suburb before the real footprints arrive (zoom 10 – 12), on a
 * jittered grid of 4 – 6 pixel plots: 0 garden, 1 lit roof, 2 shaded roof, 3 wall, 4 its shadow,
 * 5 a tree in the garden. Gabled roofs run either way, lit from the north-west.
 */
function houseAt(gx: number, gy: number, z: number) {
  const cell = z >= 12 ? 6 : z >= 11 ? 5 : 4;
  const cx = Math.floor(gx / cell);
  const cy = Math.floor(gy / cell);
  const hh = hash(cx + 4409, cy + 2203);
  const lx = gx - cx * cell;
  const ly = gy - cy * cell;
  houseRoof = hh % 3;
  houseHash = (hh >>> 12) & 255;
  // Some plots are gardens, with a tree in some of those
  if (((hh >> 2) & 7) < 2) return (hh >> 5) & 1 && lx >= 1 && lx <= 2 && ly >= 1 && ly <= 2 ? 5 : 0;
  const w = cell - 1 - ((hh >> 8) & 1);
  const h = cell - 2;
  const ox = w < cell - 1 ? (hh >> 9) & 1 : 0;
  const ux = lx - ox;
  if (ux >= 0 && ux < w && ly < h) {
    const walled = z >= 11;
    if (walled && ly === h - 1) return 3;
    const rows = walled ? h - 1 : h;
    // Ridge along the plot or across it
    const lit = (hh >> 10) & 1 ? ly < rows / 2 : ux < w / 2;
    return lit ? 1 : 2;
  }
  if ((ux === w && ly >= 1 && ly <= h) || (ly === h && ux >= 1 && ux <= w)) return 4;
  return 0;
}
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
  /** An underground station drawn cut open (its track and platforms). */
  Station: 14,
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

/**
 * Metres from a street's line to where people walk on its pavement (the house side of the street
 * trees), as the map draws it close up; 0 for footpaths, walked down the middle.
 */
export function pavementM(cls: number, z: number) {
  if (cls === ROAD.Path || cls === ROAD.Track) return 0;
  const half = (ROAD_M[cls] ?? 6) / 2 + (z >= 17 && (cls === ROAD.Minor || cls === ROAD.Tertiary) ? PARK_M : 0);
  // Service roads and yards have no pavement: along their edge
  return cls === ROAD.Service ? half + 0.5 : half + 1.7;
}

/** How big a road is, for who gives way to whom (paths, tracks and ferries have none). */
export const ROAD_LEVEL: Record<number, number> = { 7: 0, 3: 1, 6: 2, 5: 3, 2: 4, 1: 5, 0: 6 };

/** Zoom from which each OpenStreetMap road class is drawn. */
// Side streets from zoom 13: at 12 a city's streets would cover every pixel and hide its houses
const ROAD_FROM = [0, 0, 0, 13, 0, 9, 11, 14, 14, 14];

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
  /** How wintry (0 – 1): snow lies above a line that drops with latitude and deepens with winter. */
  winter?: number;
  /** The real month (0 – 11) in the live view, for the season's colours; -1 (or absent) for summer. */
  month?: number;
  /** Landfill outlines reaching into the tile (Mercator x, y pairs). */
  landfills?: Float32Array[] | null;
}

const each = (layer: Layer | undefined, g: Grid, fn: (f: number, attr: number) => void) => {
  if (!layer) return;
  for (let f = 0; f < layer.attrs.length; f++) if (featureHits(layer, f, g)) fn(f, layer.attrs[f]);
};

/** Fills any outline (concave too) of pixel points into an S × S buffer, by the even-odd rule. */
function fillRing(out: Uint8Array, S: number, value: number, pts: number[]) {
  const n = pts.length / 2;
  if (n < 3) return;
  let y0 = Infinity;
  let y1 = -Infinity;
  for (let k = 1; k < pts.length; k += 2) {
    y0 = Math.min(y0, pts[k]);
    y1 = Math.max(y1, pts[k]);
  }
  const xs: number[] = [];
  for (let j = Math.max(0, Math.floor(y0)); j <= Math.min(S - 1, Math.ceil(y1)); j++) {
    const yc = j + 0.5;
    xs.length = 0;
    for (let k = 0, m = n - 1; k < n; m = k++) {
      const ay = pts[m * 2 + 1];
      const by = pts[k * 2 + 1];
      if (ay <= yc === by <= yc) continue;
      const ax = pts[m * 2];
      xs.push(ax + ((yc - ay) / (by - ay)) * (pts[k * 2] - ax));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const i0 = Math.max(0, Math.ceil(xs[k] - 0.5));
      const i1 = Math.min(S - 1, Math.floor(xs[k + 1] - 0.5));
      for (let i = i0; i <= i1; i++) out[j * S + i] = value;
    }
  }
}

/** The casters still in reach along one diagonal (height and the step their shadow ends at). */
let queueH = new Uint16Array(1024);
let queueEnd = new Int32Array(1024);

/**
 * Shadows cast to the south-east: every pixel of `casterH` (W × W, its origin `reach` pixels
 * north-west of the tile's) throws its height's shadow `height · perDm` pixels down its diagonal.
 * Each pixel of the tile (S × S) gets the height of the tallest shadow falling on it. One sweep down
 * each diagonal, keeping the casters still in reach, tallest first (a lower one stays only while
 * its shadow runs on past the taller ones').
 */
function castShadows(casterH: Uint16Array, W: number, reach: number, S: number, perDm: number, out: Uint16Array) {
  if (queueH.length < W) {
    queueH = new Uint16Array(W * 2);
    queueEnd = new Int32Array(W * 2);
  }
  for (let start = -(W - 1); start < W; start++) {
    // The diagonal through (I, J) with I − J = start, from its north-west end
    let I = start > 0 ? start : 0;
    let J = start > 0 ? 0 : -start;
    let head = 0;
    let tail = 0;
    for (let v = 0; I < W && J < W; v++, I++, J++) {
      while (head < tail && queueEnd[head] < v) head++;
      const i = I - reach;
      const j = J - reach;
      if (head < tail && i >= 0 && j >= 0 && i < S && j < S) out[j * S + i] = queueH[head];
      const h = casterH[J * W + I];
      if (h) {
        const end = v + Math.floor(h * perDm);
        while (tail > head && queueH[tail - 1] <= h && queueEnd[tail - 1] <= end) tail--;
        // (anything left behind is taller; this one only matters once those have ended)
        if (tail === head || queueEnd[tail - 1] < end) {
          queueH[tail] = h;
          queueEnd[tail] = end;
          tail++;
        }
      }
    }
  }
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
  nightOut: Uint32Array | null = null,
  featOut: Uint16Array | null = null
) {
  const { art } = data.meta;
  const st = STYLES[opts.style];
  const M = marginFor(z);
  const S = art + M * 2;
  const g: Grid = { size: S, scale: art * 2 ** z, ox: tx * art - M, oy: ty * art - M };
  // The tile centre picks the chunk of a finer level of detail
  const cxm = (tx + 0.5) / 2 ** z;
  const cym = (ty + 0.5) / 2 ** z;
  const s = getScratch(S);
  const { id, lake, ice, urban, line, water, town, depth, road, rail, tall, osmWater, lu, bld, bh, off } = s;
  const {
    walk,
    mark,
    lamp,
    car,
    shadowH,
    pitch,
    stree,
    poleShadow,
    brg,
    face,
    deckShade,
    boat,
    plane,
    wagon,
    cyc,
    cable,
    metro,
    furn,
    trim,
    thing,
  } = s;
  /** Metres per art pixel at the tile's centre (real widths close up, building heights). */
  const mPerPx = (kmPerUnit(yToLat((ty + 0.5) / 2 ** z)) * 1000) / (art * 2 ** z);
  /** Pixels for a length in metres, at least `min`. */
  const px = (m: number, min = 1) => Math.max(min, Math.round(m / mPerPx));
  const close = z >= 15;
  const terrain = opts.style === "terrain";
  /** Car-park bays laid out along the real aisles (1), close up. */
  const lotPave = new Uint8Array(z >= 17 && terrain ? S * S : 0);
  /** Cells of the tile (16 px) near real aisles. */
  const aisleCols = Math.ceil(S / AISLE_CELL);
  const aisleCell = new Uint8Array(aisleCols * aisleCols);
  /** Of every eight trees in town, how many are palms (none in the map style). */
  const palms = terrain ? palmShare(((tx + 0.5) / 2 ** z) * 360 - 180, yToLat((ty + 0.5) / 2 ** z)) : 0;
  /** A street tree's crown (shaded 1 – 4 from rim to the lit side) and its shadow (5), into `stree`. */
  const plantTree = (cx: number, cy: number, r: number, palm = -1) => {
    if (palm >= 0) {
      // A palm: fronds 6 – 9 (shaded from the rim to the lit side), its trunk's and star's shadow
      const reach = r * 2.3;
      for (let j = Math.max(0, Math.floor(cy - r)); j <= Math.min(S - 1, Math.ceil(cy + reach)); j++)
        for (let i = Math.max(0, Math.floor(cx - r)); i <= Math.min(S - 1, Math.ceil(cx + reach)); i++) {
          const u = (i + 0.5 - cx) / r;
          const v = (j + 0.5 - cy) / r;
          const q = j * S + i;
          if (u * u + v * v <= 1 && frond(u, v, palm)) {
            const lit = -(u + v) * Math.SQRT1_2;
            stree[q] = u * u + v * v > 0.7 ? 6 : lit > 0.3 ? 9 : lit < -0.25 ? 7 : 8;
          } else if (!stree[q] && palmShadow(u, v, palm)) stree[q] = 5;
        }
      return;
    }
    const sh = r * 0.75;
    for (let j = Math.max(0, Math.floor(cy - r)); j <= Math.min(S - 1, Math.ceil(cy + r + sh)); j++)
      for (let i = Math.max(0, Math.floor(cx - r)); i <= Math.min(S - 1, Math.ceil(cx + r + sh)); i++) {
        const u = (i + 0.5 - cx) / r;
        const v = (j + 0.5 - cy) / r;
        const d2 = u * u + v * v;
        const q = j * S + i;
        if (d2 <= 1) {
          const lit = -(u + v) * Math.SQRT1_2;
          stree[q] = d2 > 0.7 ? 1 : lit > 0.3 ? 4 : lit < -0.25 ? 2 : 3;
        } else if (!stree[q] && (u - 0.75) ** 2 + (v - 0.75) ** 2 <= 1) stree[q] = 5;
      }
  };
  /**
   * A runway's painted lines (a dashed centreline and threshold bars at each end) or a taxiway's
   * yellow centreline, along a line feature `w` pixels wide.
   */
  const airfieldLines = (layer: Layer, f: number, code: number, w: number) => {
    const m = 1 / mPerPx;
    if (code === LAND.Runway) {
      const period = 50 * m;
      walkFeature(layer, f, g, 1, (x, y, _tx, _ty, d) => {
        if (d % period < 30 * m) plot(pitch, S, x, y, 1);
      });
      // Threshold bars across both ends
      const r = layer.featRing[f];
      const n = layer.ringPoints[r];
      if (n < 2) return;
      const o = layer.ringOffset[r];
      const X = (i: number) => (layer.ox + layer.coords[o + i * 2] * layer.k) * g.scale - g.ox;
      const Y = (i: number) => (layer.oy + layer.coords[o + i * 2 + 1] * layer.k) * g.scale - g.oy;
      for (const [i0, i1] of [
        [0, 1],
        [n - 1, n - 2],
      ]) {
        const len = Math.hypot(X(i1) - X(i0), Y(i1) - Y(i0)) || 1;
        const tx = (X(i1) - X(i0)) / len;
        const ty = (Y(i1) - Y(i0)) / len;
        for (let a = 6 * m; a < 36 * m; a += 1) {
          for (let b = -w / 2 + 2 * m; b < w / 2 - 2 * m; b += 3 * m)
            for (let bb = 0; bb < 1.8 * m; bb++)
              plot(pitch, S, X(i0) + tx * a - ty * (b + bb), Y(i0) + ty * a + tx * (b + bb), 1);
        }
      }
    } else if (w >= 4) walkFeature(layer, f, g, 1, (x, y) => plot(pitch, S, x, y, 4));
  };
  /** Planes parked on an apron, in rows along it, some stands empty. */
  const parkPlanes = (layer: Layer, f: number) => {
    const fr = featureFrame(layer, f, g);
    const m = 1 / mPerPx;
    const step = 60 * m;
    if (fr.half < 20 * m || fr.width < 20 * m) return;
    for (let a = -fr.half + step / 2; a < fr.half; a += step)
      for (let b = -fr.width + step / 2; b < fr.width; b += step) {
        const ph = hash(Math.floor((g.ox + fr.cx + a) / step), Math.floor((g.oy + fr.cy + b) / step) + f);
        if ((ph & 3) < 2) continue;
        const at = (aa: number, bb: number): number[] => [
          fr.cx + fr.ax * (a + aa) - fr.ay * (b + bb),
          fr.cy + fr.ay * (a + aa) + fr.ax * (b + bb),
        ];
        const L = (34 + ((ph >>> 4) % 12)) * m;
        const span = L * 0.9;
        // Nose along the apron's short axis, as at a gate
        const q = (u: number, v: number) => at(v, u);
        fillPolygon(plane, S, 1, [
          ...q(-L / 2, -L * 0.05),
          ...q(L / 2, -L * 0.05),
          ...q(L / 2, L * 0.05),
          ...q(-L / 2, L * 0.05),
        ]);
        fillPolygon(plane, S, 1, [
          ...q(L * 0.08, -span / 2),
          ...q(L * 0.18, -span / 2),
          ...q(-L * 0.08, 0),
          ...q(L * 0.18, span / 2),
          ...q(L * 0.08, span / 2),
          ...q(-L * 0.12, 0),
        ]);
        fillPolygon(plane, S, 2, [
          ...q(-L / 2, -span * 0.18),
          ...q(-L * 0.42, -span * 0.18),
          ...q(-L * 0.42, span * 0.18),
          ...q(-L / 2, span * 0.18),
        ]);
      }
  };
  /** Boats moored along both sides of a pier, bows to the pier, a few berths empty. */
  const mooring = (layer: Layer, f: number) => {
    const fr = featureFrame(layer, f, g);
    const m = 1 / mPerPx;
    const every = 4.2 * m;
    for (let a = -fr.half + every / 2; a < fr.half; a += every)
      for (const side of [1, -1]) {
        const bh8 = hash(Math.floor((g.ox + fr.cx + fr.ax * a) / every) * 2 + side, Math.floor(g.oy + fr.cy) + f);
        if ((bh8 & 3) === 0) continue;
        const len = (6 + ((bh8 >>> 3) & 7)) * m;
        const beam = len * 0.33;
        const b0 = side * (fr.width + 0.6 * m);
        const b1 = side * (fr.width + 0.6 * m + len);
        const at = (aa: number, bb: number): [number, number] => [
          fr.cx + fr.ax * aa - fr.ay * bb,
          fr.cy + fr.ay * aa + fr.ax * bb,
        ];
        const hull = [
          at(a - beam / 2, b0),
          at(a + beam / 2, b0),
          at(a + beam / 2, b1 - side * beam * 0.5),
          at(a, b1),
          at(a - beam / 2, b1 - side * beam * 0.5),
        ].flat();
        fillPolygon(boat, S, 1, hull);
        const deck = [
          at(a - beam / 4, b0 + side * len * 0.25),
          at(a + beam / 4, b0 + side * len * 0.25),
          at(a + beam / 4, b0 + side * len * 0.6),
          at(a - beam / 4, b0 + side * len * 0.6),
        ].flat();
        fillPolygon(boat, S, 2, deck);
      }
  };
  /**
   * A town square's centrepiece, on the square itself: a fountain (a stone basin, water, the spray
   * at its middle), a statue on its plinth, or on a big square rows of market stalls.
   */
  const squareDecor = (layer: Layer, f: number) => {
    const fr = featureFrame(layer, f, g);
    const m = 1 / mPerPx;
    const areaM2 = 4 * fr.half * fr.width * mPerPx * mPerPx;
    if (areaM2 < 300) return;
    const at = (a: number, b: number): [number, number] => [
      fr.cx + fr.ax * a - fr.ay * b,
      fr.cy + fr.ay * a + fr.ax * b,
    ];
    const on = (i: number, j: number) =>
      i >= 0 && j >= 0 && i < S && j < S && lu[j * S + i] === LAND.Plaza && !bld[j * S + i];
    // A square with a mapped fountain or pond keeps just that
    for (let a = -fr.half; a < fr.half; a += 2 * m)
      for (let b = -fr.width; b < fr.width; b += 2 * m) {
        const [x, y] = at(a, b);
        const i = Math.floor(x);
        const j = Math.floor(y);
        if (i >= 0 && j >= 0 && i < S && j < S && osmWater[j * S + i] && lu[j * S + i] === LAND.Plaza) return;
      }
    const h = hash(f * 7 + 3, 61);
    const pick = h % 6;
    if (pick === 5 && areaM2 > 1500) {
      // A market: stalls 3 m wide and 2.5 m deep, back to back in rows, with aisles between
      const rowsHalf = Math.min(fr.width * 0.35, 9 * m);
      const alongHalf = Math.min(fr.half * 0.45, 18 * m);
      for (let b = -rowsHalf; b < rowsHalf; b += 11 * m)
        for (let a = -alongHalf; a < alongHalf; a += 3.2 * m)
          for (const back of [0, 2.6 * m]) {
            const sh = hash(Math.round(a * 13 + b * 7 + back), f + 5);
            if ((sh & 7) === 0) continue; // an empty pitch
            const colour = DECO_AWNING + ((sh >>> 3) % 5);
            const striped = (sh >> 6) & 1;
            for (let aa = 0; aa < 3 * m; aa += 0.5)
              for (let bb = 0; bb < 2.5 * m; bb += 0.5) {
                const [x, y] = at(a + aa, b + back + bb);
                const i = Math.floor(x);
                const j = Math.floor(y);
                if (!on(i, j)) continue;
                trim[j * S + i] = striped && Math.floor(aa / (0.5 * m)) & 1 ? DECO_AWNING + 1 : colour;
              }
          }
      return;
    }
    if (pick > 2) return;
    const [x0, y0] = at(0, 0);
    if (!on(Math.floor(x0), Math.floor(y0))) return;
    // A fountain as big as the square allows (a basin 3 to 7 m across), or a statue
    const fountain = pick < 2;
    const R = fountain ? Math.min(7 * m, Math.max(3 * m, Math.min(fr.half, fr.width) * 0.3)) : 1.6 * m;
    const rim = Math.max(1, 0.5 * m);
    const r = Math.ceil(R) + 1;
    for (let j = Math.floor(y0 - r); j <= y0 + r; j++)
      for (let i = Math.floor(x0 - r); i <= x0 + r; i++) {
        if (!on(i, j)) continue;
        const dx = i + 0.5 - x0;
        const dy = j + 0.5 - y0;
        if (fountain) {
          const d = Math.hypot(dx, dy);
          if (d > R) continue;
          trim[j * S + i] =
            d > R - rim ? DECO_STONE : d < R * 0.18 ? DECO_SPRAY : d < R * 0.3 ? DECO_STONE : DECO_WATER;
        } else {
          // A square plinth, the figure on it
          if (Math.abs(dx) > R || Math.abs(dy) > R) continue;
          trim[j * S + i] = Math.hypot(dx, dy) < R * 0.45 ? DECO_BRONZE : DECO_STONE;
        }
      }
  };
  /**
   * A pitch's lines along its long axis: the touchline, and for a football-sized pitch the halfway
   * line, centre circle, penalty and goal areas (real measurements), into `pitch`.
   */
  /** The sport points of the tile (x, y in pixels, SPORT code), gathered when first needed. */
  let sportPts: number[] | null = null;
  /** Whether pixel (x, y) is inside feature `f`'s outer ring (even-odd). */
  const inOutline = (layer: Layer, f: number, x: number, y: number) => {
    const r = layer.featRing[f];
    const n = layer.ringPoints[r];
    const o = layer.ringOffset[r];
    const X = (i: number) => (layer.ox + layer.coords[o + i * 2] * layer.k) * g.scale - g.ox;
    const Y = (i: number) => (layer.oy + layer.coords[o + i * 2 + 1] * layer.k) * g.scale - g.oy;
    let inside = false;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const yi = Y(i);
      const yj = Y(j);
      if (yi > y !== yj > y && x < ((X(j) - X(i)) * (y - yi)) / (yj - yi) + X(i)) inside = !inside;
    }
    return inside;
  };
  /**
   * Which sports ground each sport point belongs to: the smallest whose outline holds it. A park's
   * big playing field (North Meadow) holds the points of the ball fields and pitches mapped
   * inside it, each with an outline of its own: they mark themselves out, not the meadow.
   */
  let sportOwner: Int32Array | null = null;
  const sportsIn = (layer: Layer, f: number) => {
    if (!sportPts) {
      sportPts = [];
      for (const l of opts.osm?.labels ?? [])
        if (l.kind === OSM_LABEL.Thing && l.rank >= SPORT_BASE)
          sportPts.push(l.x * g.scale - g.ox, l.y * g.scale - g.oy, l.rank - SPORT_BASE);
    }
    if (!sportOwner) {
      sportOwner = new Int32Array(sportPts.length / 3).fill(-1);
      const best = new Float64Array(sportOwner.length).fill(Infinity);
      for (let e = 0; e < layer.attrs.length; e++) {
        if ((layer.attrs[e] & 255) !== LAND.Sport || layer.attrs[e] >> 8 || !featureHits(layer, e, g)) continue;
        const fe = featureFrame(layer, e, g);
        const size = fe.half * fe.width;
        for (let k = 0; k < sportOwner.length; k++) {
          const x = sportPts[k * 3];
          const y = sportPts[k * 3 + 1];
          if (size >= best[k] || Math.hypot(x - fe.cx, y - fe.cy) > fe.half + fe.width) continue;
          if (inOutline(layer, e, x, y)) {
            best[k] = size;
            sportOwner[k] = e;
          }
        }
      }
    }
    const found: number[] = [];
    for (let k = 0; k < sportOwner.length; k++)
      if (sportOwner[k] === f) found.push(sportPts[k * 3], sportPts[k * 3 + 1], sportPts[k * 3 + 2]);
    return found;
  };
  /** Scratch for a running track's band (made when first needed). */
  let trackTmp: Uint8Array | null = null;
  /**
   * A running track: the tartan band between the outline and its innermost lane, the lanes' white
   * lines (the outline drawn smaller towards its middle, one lane at a time), the infield inside.
   */
  const drawTrack = (layer: Layer, f: number) => {
    const fr = featureFrame(layer, f, g);
    const m = 1 / mPerPx;
    const lane = 1.22 * m;
    const lanes = fr.width > 30 * m ? 6 : 4;
    if (fr.width < lanes * lane * 1.6 || fr.half < lanes * lane * 1.6) return;
    const r = layer.featRing[f];
    const n = layer.ringPoints[r];
    const o = layer.ringOffset[r];
    const ring = (d: number) => {
      const out: number[] = [];
      const ka = (fr.half - d) / fr.half;
      const kb = (fr.width - d) / fr.width;
      for (let i = 0; i < n; i++) {
        const dx = (layer.ox + layer.coords[o + i * 2] * layer.k) * g.scale - g.ox - fr.cx;
        const dy = (layer.oy + layer.coords[o + i * 2 + 1] * layer.k) * g.scale - g.oy - fr.cy;
        const a = (dx * fr.ax + dy * fr.ay) * ka;
        const b = (-dx * fr.ay + dy * fr.ax) * kb;
        out.push(fr.cx + fr.ax * a - fr.ay * b, fr.cy + fr.ay * a + fr.ax * b);
      }
      return out;
    };
    const outer = ring(0);
    let x0 = S;
    let y0 = S;
    let x1 = 0;
    let y1 = 0;
    for (let i = 0; i < outer.length; i += 2) {
      x0 = Math.min(x0, outer[i]);
      x1 = Math.max(x1, outer[i]);
      y0 = Math.min(y0, outer[i + 1]);
      y1 = Math.max(y1, outer[i + 1]);
    }
    const i0 = Math.max(0, Math.floor(x0));
    const i1 = Math.min(S - 1, Math.ceil(x1));
    const j0 = Math.max(0, Math.floor(y0));
    const j1 = Math.min(S - 1, Math.ceil(y1));
    if (i0 > i1 || j0 > j1) return;
    trackTmp ??= new Uint8Array(S * S);
    const tmp = trackTmp;
    for (let j = j0; j <= j1; j++) tmp.fill(0, j * S + i0, j * S + i1 + 1);
    fillRing(tmp, S, 1, outer);
    fillRing(tmp, S, 2, ring(lanes * lane));
    for (let j = j0; j <= j1; j++)
      for (let i = i0, q = j * S + i0; i <= i1; i++, q++) {
        if (tmp[q] === 1 && pitch[q] !== 1) pitch[q] = 6;
        // The infield is a sports ground (its own pitch, if it has one, keeps its lines)
        else if (tmp[q] === 2 && lu[q] === LAND.Track) lu[q] = LAND.Sport;
      }
    for (let k = 1; k <= lanes; k++) {
      const pts = ring(k * lane);
      for (let i = 0; i < pts.length; i += 2) {
        const nx = (i + 2) % pts.length;
        segment(pitch, S, 1, pts[i], pts[i + 1], pts[nx], pts[nx + 1]);
      }
    }
  };
  /**
   * A pitch's markings and surface, for its sport (OSM's point inside it says which), else
   * guessed from its size: tennis courts in a row, basketball and five-a-side courts, a football
   * or American football field, a baseball diamond, a cricket strip, volleyball, boules, a skate
   * park, a putting green, a track.
   */
  /** Half length and half width (metres) of each sport's ground, for fields marked at their points. */
  const SPORT_SIZE: Record<number, [number, number]> = {
    [SPORT.Tennis]: [17.5, 8.5],
    [SPORT.Basketball]: [15, 8.5],
    [SPORT.Soccer]: [50, 32],
    [SPORT.TableTennis]: [3, 2],
    [SPORT.Volleyball]: [10, 5.5],
    [SPORT.BeachVolleyball]: [10, 5.5],
    [SPORT.Boules]: [8, 4],
    [SPORT.Skate]: [15, 10],
    [SPORT.Cricket]: [60, 55],
    [SPORT.AmericanFootball]: [56, 26],
    [SPORT.Court]: [15, 8.5],
    [SPORT.Golf]: [8, 6],
  };
  const drawPitch = (layer: Layer, f: number) => {
    const fr = featureFrame(layer, f, g);
    const pts = sportsIn(layer, f);
    let balls = 0;
    for (let k = 2; k < pts.length; k += 3) if (pts[k] === SPORT.Baseball) balls++;
    if (pts.length <= 3 || balls === 1) {
      // One field (a ball field's outline often takes in the football pitch over its outfield)
      markPitch(fr, balls === 1 ? SPORT.Baseball : pts.length ? pts[2] : -1, layer, f, hash(f, 41));
      return;
    }
    // Several fields joined into one area (the tiles merge touching pitches): each marked out at
    // its own point at its sport's size; ball fields with home plate out at the edge, their
    // outfields towards the middle, as they are laid out on a big meadow
    const m = 1 / mPerPx;
    /** Big fields already marked (x, y, half width): two seldom overlap, so a second is left out. */
    const big: number[] = [];
    for (let k = 0; k < pts.length; k += 3) {
      const x = pts[k];
      const y = pts[k + 1];
      const sp = pts[k + 2];
      const seed = hash(Math.round(x * 64), Math.round(y * 64));
      if (sp === SPORT.Baseball) {
        let ux = fr.cx - x;
        let uy = fr.cy - y;
        const ul = Math.hypot(ux, uy);
        if (ul < 1) {
          ux = fr.ax;
          uy = fr.ay;
        } else {
          ux /= ul;
          uy /= ul;
        }
        const reach = 70 * m;
        diamondAt(x - ux * reach * 0.45, y - uy * reach * 0.45, ux, uy, reach, reach);
        continue;
      }
      const size = SPORT_SIZE[sp];
      if (!size) continue;
      if (size[1] > 20) {
        let clash = false;
        for (let b = 0; b < big.length; b += 3)
          if (Math.hypot(big[b] - x, big[b + 1] - y) < (big[b + 2] + size[1]) * m * 0.9) clash = true;
        // (nor over a ball field: the point of one inside it)
        for (let b = 0; b < pts.length; b += 3) {
          if (pts[b + 2] !== SPORT.Baseball) continue;
          const dx = pts[b] - x;
          const dy = pts[b + 1] - y;
          if (Math.abs(dx * fr.ax + dy * fr.ay) < size[0] * m && Math.abs(-dx * fr.ay + dy * fr.ax) < size[1] * m)
            clash = true;
        }
        if (clash) continue;
        big.push(x, y, size[1]);
      }
      const local: Frame = {
        cx: x,
        cy: y,
        ax: fr.ax,
        ay: fr.ay,
        half: size[0] * m + 1.5 * m,
        width: size[1] * m + 1.5 * m,
        area: 0,
      };
      markPitch(local, sp, layer, f, seed);
    }
  };
  const markPitch = (fr: Frame, given: number, layer: Layer, f: number, seed: number) => {
    const m = 1 / mPerPx;
    const L = fr.half - 1.5 * m;
    const Wd = fr.width - 1.5 * m;
    if (L < 4 || Wd < 3) return;
    const at = (a: number, b: number): [number, number] => [
      fr.cx + fr.ax * a - fr.ay * b,
      fr.cy + fr.ay * a + fr.ax * b,
    ];
    const line = (a0: number, b0: number, a1: number, b1: number, v = 1) => {
      const [x0, y0] = at(a0, b0);
      const [x1, y1] = at(a1, b1);
      segment(pitch, S, v, x0, y0, x1, y1);
    };
    const rect = (a0: number, b0: number, a1: number, b1: number, v = 1) => {
      line(a0, b0, a1, b0, v);
      line(a1, b0, a1, b1, v);
      line(a1, b1, a0, b1, v);
      line(a0, b1, a0, b0, v);
    };
    const box = (a0: number, b0: number, a1: number, b1: number, v: number) => {
      const [p0x, p0y] = at(a0, b0);
      const [p1x, p1y] = at(a1, b0);
      const [p2x, p2y] = at(a1, b1);
      const [p3x, p3y] = at(a0, b1);
      fillPolygon(pitch, S, v, [p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y]);
    };
    const arc = (ca: number, cb: number, R: number, t0 = 0, t1 = Math.PI * 2, v = 1) => {
      const k = Math.max(8, Math.ceil(R / 2));
      for (let i = 0; i < k; i++) {
        const a0 = t0 + ((t1 - t0) * i) / k;
        const a1 = t0 + ((t1 - t0) * (i + 1)) / k;
        line(ca + Math.cos(a0) * R, cb + Math.sin(a0) * R, ca + Math.cos(a1) * R, cb + Math.sin(a1) * R, v);
      }
    };
    const lengthM = (2 * L) / m;
    const widthM = (2 * Wd) / m;
    const h = seed;
    let sport = given;
    if (sport <= SPORT.Other) {
      // No sport given: a football pitch or a tennis court by its size, else just its outline
      const football = lengthM > 55 && lengthM < 130 && widthM > 35 && widthM < 95 && lengthM / widthM > 1.2;
      const tennis = lengthM > 18 && lengthM < 30 && widthM > 8 && widthM < 20;
      sport = football ? SPORT.Soccer : tennis ? SPORT.Tennis : -1;
    }
    if (sport === SPORT.Athletics) {
      if (fr.area) drawTrack(layer, f);
      return;
    }
    if (sport === SPORT.Baseball) return diamond(layer, f, fr);
    if (sport === SPORT.Tennis) {
      // Tennis courts side by side, each 34.7 × 17 m with its run-off, laid out whichever way more fit
      box(-fr.half, -fr.width, fr.half, fr.width, [2, 3, 9][h % 3]);
      const along = Math.floor(lengthM / 33) * Math.floor(widthM / 16);
      const across = Math.floor(widthM / 33) * Math.floor(lengthM / 16);
      const swap = across > along;
      const spanU = swap ? Wd : L;
      const spanV = swap ? L : Wd;
      const nu = Math.max(1, Math.floor((2 * spanU) / m / 33));
      const nv = Math.max(1, Math.floor((2 * spanV) / m / 16));
      const cl = (2 * spanU) / nu;
      const cw = (2 * spanV) / nv;
      const hl = Math.min(11.885 * m, cl / 2 - 0.5 * m);
      const hw = Math.min(5.485 * m, cw / 2 - 0.5 * m);
      if (hl < 3 || hw < 2) return;
      const ln = (u0: number, v0: number, u1: number, v1: number) =>
        swap ? line(v0, u0, v1, u1) : line(u0, v0, u1, v1);
      for (let iu = 0; iu < nu; iu++)
        for (let iv = 0; iv < nv; iv++) {
          const cu = -spanU + cl * (iu + 0.5);
          const cv = -spanV + cw * (iv + 0.5);
          ln(cu - hl, cv - hw, cu + hl, cv - hw);
          ln(cu + hl, cv - hw, cu + hl, cv + hw);
          ln(cu + hl, cv + hw, cu - hl, cv + hw);
          ln(cu - hl, cv + hw, cu - hl, cv - hw);
          const inset = Math.min(1.37 * m, hw * 0.2);
          ln(cu - hl, cv - hw + inset, cu + hl, cv - hw + inset);
          ln(cu - hl, cv + hw - inset, cu + hl, cv + hw - inset);
          ln(cu, cv - hw, cu, cv + hw);
          const service = Math.min(6.4 * m, hl * 0.55);
          ln(cu - service, cv - hw + inset, cu - service, cv + hw - inset);
          ln(cu + service, cv - hw + inset, cu + service, cv + hw - inset);
          ln(cu - service, cv, cu + service, cv);
        }
      return;
    }
    if (sport === SPORT.TableTennis) {
      // Concrete tables on a paved patch, a white edge and the net across
      box(-fr.half, -fr.width, fr.half, fr.width, 7);
      const ha = 1.37 * m;
      const hb = 0.76 * m;
      box(-ha, -hb, ha, hb, 11);
      rect(-ha, -hb, ha, hb);
      line(0, -hb - 0.2 * m, 0, hb + 0.2 * m);
      return;
    }
    if (sport === SPORT.Golf) {
      box(-fr.half, -fr.width, fr.half, fr.width, 10);
      line(-0.3 * m, 0, 0.3 * m, 0);
      return;
    }
    if (sport === SPORT.Cricket) {
      // The square in the middle of the oval: a worn strip with its creases
      const ha = Math.min(10.06 * m, L * 0.3);
      const hb = Math.min(1.52 * m, Wd * 0.2);
      box(-ha - 1.2 * m, -hb, ha + 1.2 * m, hb, 14);
      for (const e of [-1, 1]) {
        line(e * ha, -hb, e * ha, hb);
        line(e * (ha - 1.22 * m), -hb - 0.6 * m, e * (ha - 1.22 * m), hb + 0.6 * m);
      }
      return;
    }
    const s = Math.min(1, lengthM / 28.5, widthM / 15.5);
    if (sport === SPORT.Basketball || sport === SPORT.Court) {
      box(-fr.half, -fr.width, fr.half, fr.width, [7, 3, 9][h % 3]);
      const hl = Math.min(L, 14 * s * m);
      const hw = Math.min(Wd, 7.5 * s * m);
      rect(-hl, -hw, hl, hw);
      line(0, -hw, 0, hw);
      arc(0, 0, 1.8 * s * m);
      for (const e of [-1, 1]) {
        const end = e * hl;
        if (sport === SPORT.Basketball) {
          // The key, its free-throw circle and the three-point line
          const key = 5.8 * s * m;
          box(end, -2.45 * s * m, end - e * key, 2.45 * s * m, h & 4 ? 2 : 3);
          rect(end, -2.45 * s * m, end - e * key, 2.45 * s * m);
          arc(end - e * key, 0, 1.8 * s * m);
          const hoop = end - e * 1.575 * s * m;
          const R = 6.75 * s * m;
          const t = Math.asin(Math.min(1, (6.6 * s * m) / R));
          if (e > 0) arc(hoop, 0, R, Math.PI - t, Math.PI + t);
          else arc(hoop, 0, R, -t, t);
          line(end, -6.6 * s * m, hoop - e * Math.cos(t) * R, -6.6 * s * m);
          line(end, 6.6 * s * m, hoop - e * Math.cos(t) * R, 6.6 * s * m);
        } else if (e > 0) arc(end, 0, 6 * s * m, Math.PI / 2, (Math.PI * 3) / 2);
        else arc(end, 0, 6 * s * m, -Math.PI / 2, Math.PI / 2);
      }
      return;
    }
    if (sport === SPORT.Volleyball || sport === SPORT.BeachVolleyball) {
      box(-fr.half, -fr.width, fr.half, fr.width, sport === SPORT.BeachVolleyball ? 8 : 7);
      const hl = Math.min(L, 9 * m);
      const hw = Math.min(Wd, 4.5 * m);
      rect(-hl, -hw, hl, hw);
      line(0, -hw - 0.5 * m, 0, hw + 0.5 * m, 13);
      if (sport === SPORT.Volleyball) {
        line(-3 * m, -hw, -3 * m, hw);
        line(3 * m, -hw, 3 * m, hw);
      }
      return;
    }
    if (sport === SPORT.Boules) {
      // Gravel lanes, boards between them
      box(-fr.half, -fr.width, fr.half, fr.width, 12);
      for (let b = -Wd + 4 * m; b < Wd; b += 4 * m) line(-L, b, L, b, 13);
      rect(-L, -Wd, L, Wd, 13);
      return;
    }
    if (sport === SPORT.Skate) {
      // Concrete with quarter pipes along its ends and a box in the middle, their shaded faces
      box(-fr.half, -fr.width, fr.half, fr.width, 7);
      const deep = Math.min(3 * m, L * 0.2);
      box(-L, -Wd, -L + deep, Wd, 13);
      if (h & 1) box(L - deep, -Wd, L, Wd, 13);
      box(-L * 0.2, -Wd * 0.25, L * 0.2, Wd * 0.25, 13);
      return;
    }
    if (sport === SPORT.AmericanFootball) {
      // Yard lines every five yards between the end zones
      const hl = Math.min(L, 54.86 * m);
      const hw = Math.min(Wd, 24.38 * m);
      const zone = Math.min(9.14 * m, hl * 0.1);
      rect(-hl, -hw, hl, hw);
      box(-hl, -hw, -hl + zone, hw, 15);
      box(hl - zone, -hw, hl, hw, 15);
      const step = ((2 * hl - 2 * zone) / 100) * 5;
      for (let a = -hl + zone; a <= hl - zone + 0.5; a += step) line(a, -hw, a, hw);
      return;
    }
    if (sport !== SPORT.Soccer) {
      // (a park's whole playing field gets no outline: only the pitches marked on it)
      if (lengthM < 130) rect(-L, -Wd, L, Wd);
      return;
    }
    // Football: the halfway line and centre circle, both penalty areas and goal areas
    rect(-L, -Wd, L, Wd);
    line(0, -Wd, 0, Wd);
    arc(0, 0, Math.min(9.15 * m, Wd * 0.3));
    for (const end of [-1, 1]) {
      const goal = end * L;
      const pen = Math.min(20.15 * m, Wd * 0.9);
      rect(goal, -pen, goal - end * Math.min(16.5 * m, L * 0.3), pen);
      const gb = Math.min(9.15 * m, Wd * 0.5);
      rect(goal, -gb, goal - end * Math.min(5.5 * m, L * 0.12), gb);
    }
  };
  /**
   * A baseball or softball diamond: home plate at the corner where two long edges meet near a
   * right angle, the infield's clay fan, the grass square inside the base paths, the mound,
   * bases and the foul lines out along both edges.
   */
  const diamond = (layer: Layer, f: number, fr: Frame) => {
    const r = layer.featRing[f];
    const n = layer.ringPoints[r];
    const o = layer.ringOffset[r];
    const X = (i: number) => (layer.ox + layer.coords[o + ((i + n) % n) * 2] * layer.k) * g.scale - g.ox;
    const Y = (i: number) => (layer.oy + layer.coords[o + ((i + n) % n) * 2 + 1] * layer.k) * g.scale - g.oy;
    let hx = fr.cx - fr.ax * fr.half;
    let hy = fr.cy - fr.ay * fr.half;
    let ux = fr.ax;
    let uy = fr.ay;
    let reach = fr.half * 2;
    let best = 0;
    for (let i = 0; i < n; i++) {
      const ax = X(i - 1) - X(i);
      const ay = Y(i - 1) - Y(i);
      const bx = X(i + 1) - X(i);
      const by = Y(i + 1) - Y(i);
      const la = Math.hypot(ax, ay);
      const lb = Math.hypot(bx, by);
      if (la < 1 || lb < 1) continue;
      const cos = (ax * bx + ay * by) / (la * lb);
      const score = Math.min(la, lb);
      if (Math.abs(cos) < 0.35 && score > best) {
        best = score;
        hx = X(i);
        hy = Y(i);
        const ex = ax / la + bx / lb;
        const ey = ay / la + by / lb;
        const el = Math.hypot(ex, ey) || 1;
        ux = ex / el;
        uy = ey / el;
        reach = score;
      }
    }
    // OSM's outline of a ball field is mostly its infield: about 50 m across for baseball, 40 for
    // softball. A bigger outline is the whole field, home plate to the fence
    const m = 1 / mPerPx;
    const across = (2 * Math.max(fr.half, fr.width)) / m;
    const sc = across < 70 ? Math.max(0.6, Math.min(1, across / 50)) : Math.max(0.6, Math.min(1, reach / m / 95));
    diamondAt(hx, hy, ux, uy, sc * 95 * m, sc * 95 * m);
  };
  /** A diamond with home plate at (hx, hy), the field opening along (ux, uy), foul lines `far` long. */
  const diamondAt = (hx: number, hy: number, ux: number, uy: number, reach: number, far: number) => {
    const m = 1 / mPerPx;
    // Little-league fields are smaller: everything scaled to the field's reach
    const sc = Math.max(0.6, Math.min(1, reach / m / 95));
    const B = 27.43 * sc * m;
    const Rin = 28.95 * sc * m;
    const mound = 18.44 * sc * m;
    const R = Math.ceil(mound + Rin + 2);
    for (let j = Math.max(0, Math.floor(hy - R)); j <= Math.min(S - 1, hy + R); j++)
      for (let i = Math.max(0, Math.floor(hx - R)); i <= Math.min(S - 1, hx + R); i++) {
        const dx = i + 0.5 - hx;
        const dy = j + 0.5 - hy;
        const u = dx * ux + dy * uy;
        const v = -dx * uy + dy * ux;
        const q = j * S + i;
        const d = Math.hypot(u, v);
        // In the rotated frame of the base paths: first base along one foul line, third along the other
        const pp = (u + v) * Math.SQRT1_2;
        const qq = (u - v) * Math.SQRT1_2;
        if (u < 0 || Math.abs(v) > u + 1) continue;
        const grass = pp > 1.2 * m && qq > 1.2 * m && pp < B - 1.2 * m && qq < B - 1.2 * m;
        const onMound = Math.hypot(u - mound, v) < 2.74 * sc * m;
        // (the infield's grass edge is an arc round the mound, not home plate)
        const infield = Math.hypot(u - mound, v) < Rin;
        if (d < 3.96 * sc * m || onMound || (infield && !grass)) pitch[q] = 5;
        else if (grass) pitch[q] = 0;
      }
    // The foul lines, out to the fence
    for (const sgn of [-1, 1]) {
      const fx = (ux - sgn * uy) * Math.SQRT1_2;
      const fy = (uy + sgn * ux) * Math.SQRT1_2;
      segment(pitch, S, 1, hx, hy, hx + fx * far, hy + fy * far);
    }
    // Home plate and the three bases
    for (const [bp, bq] of [
      [0, 0],
      [B, 0],
      [B, B],
      [0, B],
    ]) {
      const u = (bp + bq) * Math.SQRT1_2;
      const v = (bp - bq) * Math.SQRT1_2;
      plot(pitch, S, hx + ux * u - uy * v, hy + uy * u + ux * v, 1);
    }
  };
  /** A helipad at (x, y): a dark disc ringed white (yellow on a roof), a white H, on the pixels `on` allows. */
  const drawPad = (x: number, y: number, roof: boolean, on: (q: number) => boolean) => {
    const mm = 1 / mPerPx;
    const R = 10 * mm;
    for (let j = Math.max(0, Math.floor(y - R)); j <= Math.min(S - 1, y + R); j++)
      for (let i = Math.max(0, Math.floor(x - R)); i <= Math.min(S - 1, x + R); i++) {
        const u = (i + 0.5 - x) / mm;
        const v = (j + 0.5 - y) / mm;
        const d = Math.hypot(u, v);
        const q = j * S + i;
        if (d > 10 || osmWater[q] || !on(q)) continue;
        const h =
          Math.abs(v) <= 2.5 && (Math.abs(Math.abs(u) - 1.4) <= 0.45 || (Math.abs(u) <= 1.4 && Math.abs(v) <= 0.45));
        thing[q] = h ? TH.PadWhite : d > 8.6 && d <= 9.6 ? (roof ? TH.PadYellow : TH.PadWhite) : TH.PadDark;
      }
  };
  /**
   * Things on the ground close up, from OpenStreetMap's points: bins and recycling banks,
   * bollards and barriers, bikes and scooters in their racks, post boxes and phone boxes in the
   * country's colours, drinking fountains, toilets, shelters, boards, chargers with their green
   * bays, fuel canopies, statues and monuments with their shadows, benches, picnic tables,
   * helipads (on roofs too, lifted with the roof).
   */
  const placeThings = (tile: OsmTile) => {
    const lonT = ((tx + 0.5) / 2 ** z) * 360 - 180;
    const latT = yToLat((ty + 0.5) / 2 ** z);
    const postBox = postBoxColour(lonT, latT);
    const phone = lonT > -8.7 && lonT < 1.8 && latT > 49.9 && latT < 60.9 ? TH.PhoneRed : TH.PhoneGrey;
    const mm = 1 / mPerPx;
    const tiny = z >= 18;
    const free = (q: number, v: number, roof: boolean) =>
      !osmWater[q] && (roof || !bld[q]) && (!road[q] || TH_ON_ROAD.has(v));
    /** A box `a` × `b` metres (a pixel at least) centred on (cx, cy), of thing `v`. */
    const stamp = (cx: number, cy: number, a: number, b: number, v: number, over = true) => {
      const ha = Math.max(0.5, (a * mm) / 2);
      const hb = Math.max(0.5, (b * mm) / 2);
      for (let j = Math.max(0, Math.floor(cy - hb)); j < Math.min(S, cy + hb); j++)
        for (let i = Math.max(0, Math.floor(cx - ha)); i < Math.min(S, cx + ha); i++) {
          const q = j * S + i;
          if (free(q, v, false) && (over || !thing[q])) thing[q] = v;
        }
    };
    /** Its shadow, `len` metres to the south-east (the sun in the north-west), under other things. */
    const shade = (cx: number, cy: number, a: number, b: number, len: number) =>
      stamp(cx + len * mm * 0.7, cy + len * mm * 0.7, a, b, TH.Shadow, false);
    const disc = (cx: number, cy: number, r: number, v: number) => {
      const R = Math.max(0.5, r * mm);
      for (let j = Math.max(0, Math.floor(cy - R)); j <= Math.min(S - 1, cy + R); j++)
        for (let i = Math.max(0, Math.floor(cx - R)); i <= Math.min(S - 1, cx + R); i++) {
          const q = j * S + i;
          if ((i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2 <= R * R && free(q, v, false)) thing[q] = v;
        }
    };
    /** Whether the road near (x, y) runs east–west rather than north–south (the way it reaches further). */
    const roadAcross = (x: number, y: number) => {
      const r = Math.max(2, Math.round(3 * mm));
      let along = 0;
      let down = 0;
      for (let k = -r; k <= r; k++) {
        const i = Math.floor(x + k);
        const j = Math.floor(y + k);
        if (i >= 0 && i < S && y >= 0 && y < S && road[Math.floor(y) * S + i]) along++;
        if (j >= 0 && j < S && x >= 0 && x < S && road[j * S + Math.floor(x)]) down++;
      }
      return along >= down;
    };
    /** A barrier across the road: red and white, half a metre each. */
    const barrier = (x: number, y: number) => {
      const ew = roadAcross(x, y);
      const ux = ew ? 0 : 1;
      const uy = ew ? 1 : 0;
      const half = 2.2 * mm;
      for (let k = -half; k <= half; k += 0.5) {
        const v = Math.floor((k + half) / (0.5 * mm)) & 1 ? TH.BarWhite : TH.BarRed;
        const i = Math.floor(x + ux * k);
        const j = Math.floor(y + uy * k);
        if (i >= 0 && j >= 0 && i < S && j < S && free(j * S + i, v, false)) thing[j * S + i] = v;
      }
    };
    /** A helipad on the ground, or on a roof when roofs are not raised (raised ones: see the lift). */
    const helipad = (x: number, y: number) => {
      const i0 = Math.floor(x);
      const j0 = Math.floor(y);
      const roof = i0 >= 0 && j0 >= 0 && i0 < S && j0 < S && bld[j0 * S + i0] !== 0;
      if (roof && z >= LIFT_ZOOM) return;
      drawPad(x, y, roof, (q) => (roof ? bld[q] !== 0 : !bld[q]));
    };
    /** An outline `a` × `b` metres round (cx, cy), one pixel wide. */
    const frame = (cx: number, cy: number, a: number, b: number, v: number) => {
      const ha = Math.max(1, (a * mm) / 2);
      const hb = Math.max(1, (b * mm) / 2);
      const i0 = Math.round(cx - ha);
      const i1 = Math.round(cx + ha) - 1;
      const j0 = Math.round(cy - hb);
      const j1 = Math.round(cy + hb) - 1;
      for (let j = Math.max(0, j0); j <= Math.min(S - 1, j1); j++)
        for (let i = Math.max(0, i0); i <= Math.min(S - 1, i1); i++)
          if ((i === i0 || i === i1 || j === j0 || j === j1) && free(j * S + i, v, false)) thing[j * S + i] = v;
    };
    // A city's shared bikes are all one scheme's colour
    const share = [TH.ShareA, TH.ShareB, TH.ShareC][hash(Math.round(lonT * 2), Math.round(latT * 2)) % 3];
    for (const l of tile.labels) {
      if (l.kind !== OSM_LABEL.Thing || l.rank >= SPORT_BASE) continue;
      const x = l.x * g.scale - g.ox;
      const y = l.y * g.scale - g.oy;
      // (a fuel canopy or a helipad a little outside the grid still reaches into it)
      if (x < -16 * mm || y < -16 * mm || x > S + 16 * mm || y > S + 16 * mm) continue;
      const hv = hash(Math.round(l.x * 1e7), Math.round(l.y * 1e7));
      switch (l.rank) {
        case THING.Bin:
          if (tiny) {
            shade(x, y, 0.6, 0.6, 0.6);
            stamp(x, y, 0.6, 0.6, TH.Bin);
          }
          break;
        case THING.Recycling:
          shade(x, y, 5, 1.4, 1.2);
          for (let k = 0; k < 3; k++)
            stamp(x + (k - 1) * 1.75 * mm, y, 1.5, 1.4, [TH.RecGreen, TH.RecBlue, TH.RecYellow][(k + hv) % 3]);
          break;
        case THING.Bollard:
          if (tiny) stamp(x, y, 0.3, 0.3, TH.Bollard);
          break;
        case THING.Barrier:
          barrier(x, y);
          break;
        case THING.BikeRack:
          if (tiny)
            for (let k = 0; k < 6; k++)
              if ((hv >> k) % 5 !== 0)
                stamp(x + (k - 2.5) * 0.75 * mm, y, 0.45, 1.8, [TH.BikeA, TH.BikeB, TH.BikeC][(hv >> (k * 2)) % 3]);
          break;
        case THING.MotoParking:
          for (let k = 0; k < 4; k++)
            if ((hv >> k) % 3 !== 0)
              stamp(x + (k - 1.5) * 1.2 * mm, y, 0.8, 2, (hv >> (k + 8)) & 1 ? TH.MotoA : TH.MotoB);
          break;
        case THING.PostBox:
          if (tiny) stamp(x, y, 0.6, 0.6, postBox);
          break;
        case THING.Phone:
          shade(x, y, 1, 1, 2);
          stamp(x, y, 1, 1, phone);
          break;
        case THING.Water:
          if (tiny) {
            disc(x, y, 0.5, TH.Stone);
            disc(x, y, 0.2, TH.Water);
          }
          break;
        case THING.Toilets:
          shade(x, y, 2.6, 2.2, 2.5);
          stamp(x, y, 2.6, 2.2, TH.KioskRoof);
          break;
        case THING.Shelter:
          shade(x, y, 3.6, 1.4, 2.2);
          stamp(x, y, 3.8, 1.6, TH.Frame);
          stamp(x, y, 3.2, 1.1, TH.GlassRoof);
          break;
        case THING.Board:
          if (tiny) stamp(x, y, 1.4, 0.35, TH.Board);
          break;
        case THING.Charger:
          stamp(x - 1.6 * mm, y, 2.5, 5, TH.EvPaint);
          stamp(x + 1.6 * mm, y, 2.5, 5, TH.EvPaint);
          stamp(x, y, 0.6, 0.6, TH.EvPost);
          break;
        case THING.Fuel:
          shade(x, y, 16, 10, 2.5);
          stamp(x, y, 16, 10, TH.CanopyEdge);
          stamp(x, y, 14.6, 8.6, TH.Canopy);
          break;
        case THING.Artwork:
          shade(x, y, 1.2, 1.2, 2);
          stamp(x, y, 1.6, 1.6, TH.Plinth);
          stamp(x, y, 0.8, 0.8, TH.Bronze);
          break;
        case THING.Monument:
          for (let k = 1; k <= 8; k++) stamp(x + k * 0.7 * mm, y + k * 0.7 * mm, 1.2, 1.2, TH.Shadow, false);
          stamp(x, y, 3.5, 3.5, TH.Plinth);
          stamp(x, y, 1.2, 1.2, TH.Obelisk);
          break;
        case THING.Helipad:
          helipad(x, y);
          break;
        case THING.Bench:
          if (tiny) stamp(x, y, 1.8, 0.6, TH.Wood);
          break;
        case THING.Picnic:
          if (tiny) {
            stamp(x, y, 2, 0.8, TH.Table);
            stamp(x, y - 0.75 * mm, 2, 0.3, TH.Wood);
            stamp(x, y + 0.75 * mm, 2, 0.3, TH.Wood);
          }
          break;
        case THING.Bbq:
          if (tiny) stamp(x, y, 0.7, 0.7, TH.Grill);
          break;
        case THING.Subway: {
          // A stairwell down, with its railing and a sign on a post at the top
          const ew = hv & 1;
          const a = ew ? 5 : 2.2;
          const b = ew ? 2.2 : 5;
          stamp(x, y, a + 0.6, b + 0.6, TH.Frame);
          const n = Math.max(2, Math.round(5 * mm));
          for (let k = 0; k < n; k++) {
            const t = (k + 0.5) / n - 0.5;
            stamp(
              x + (ew ? t * 5 * mm : 0),
              y + (ew ? 0 : t * 5 * mm),
              ew ? 5 / n : 1.8,
              ew ? 1.8 : 5 / n,
              k & 1 ? TH.Stair : TH.Tread
            );
          }
          const sx = x + (ew ? -3.2 * mm : 1.6 * mm);
          const sy = y + (ew ? -1.6 * mm : -3.2 * mm);
          shade(sx, sy, 0.5, 0.5, 2.5);
          stamp(sx, sy, 0.7, 0.7, TH.SignPost);
          break;
        }
        case THING.BikeShare: {
          // A docking rail with its bikes side by side, a few bays empty
          const ew = roadAcross(x, y);
          const n = 8;
          stamp(x, y, ew ? n * 0.8 : 0.4, ew ? 0.4 : n * 0.8, TH.Bollard);
          if (tiny)
            for (let k = 0; k < n; k++)
              if ((hv >> k) % 4 !== 0) {
                const t = (k - (n - 1) / 2) * 0.8 * mm;
                stamp(x + (ew ? t : 0.9 * mm), y + (ew ? 0.9 * mm : t), ew ? 0.45 : 1.8, ew ? 1.8 : 0.45, share);
              }
          break;
        }
        case THING.Taxi: {
          // A rank painted along the kerb: a long yellow box
          const ew = roadAcross(x, y);
          frame(x, y, ew ? 15 : 2.4, ew ? 2.4 : 15, TH.TaxiPaint);
          break;
        }
        case THING.Kiosk:
        case THING.IceCream: {
          // A booth under a striped awning
          shade(x, y, 2.6, 2.2, 2);
          const v = l.rank === THING.Kiosk ? TH.Awning : TH.AwningPink;
          const n = Math.max(1, Math.round(2.6 * mm));
          for (let k = 0; k < n; k++)
            stamp(x + ((k + 0.5) / n - 0.5) * 2.6 * mm, y, 2.6 / n, 2.2, k & 1 ? TH.BarWhite : v);
          break;
        }
        case THING.Locker:
          if (tiny) {
            shade(x, y, 3, 0.7, 1.6);
            stamp(x, y, 3, 0.7, TH.Locker);
          }
          break;
      }
    }
  };
  const osm = opts.osm ?? null;
  const hasOsmWater = !!osm && z >= 7 && osm.water.attrs.length > 0;
  // A vector tile with streets, buildings or land use but no water is all land: Natural Earth's
  // coarse lakes and coast (Mälaren's reaches through central Stockholm) must not flood it
  const osmDry =
    !!osm && z >= 7 && !hasOsmWater && osm.land.attrs.length + osm.road.attrs.length + osm.building.attrs.length > 0;
  const osmCoast = hasOsmWater || osmDry;

  // Land, by country
  const cl = data.layer("countries", lod, cxm, cym);
  if (cl) for (let f = 0; f < cl.attrs.length; f++) if (featureHits(cl, f, g)) fillFeature(cl, f, g, id, cl.attrs[f]);
  // At 180° the margin is the other end of the world: its land too, so no false coast runs down
  // the date line (Chukotka, Fiji, the Aleutians)
  const ends = (tx === 0 ? [1] : tx === 2 ** z - 1 ? [-1] : []).map((side) => ({
    ex: side > 0 ? 1 - 1e-9 : 1e-9,
    ge: { ...g, ox: g.ox + side * g.scale } as Grid,
  }));
  for (const { ex, ge } of ends) {
    const ce = data.layer("countries", data.readyLod(lod, ex, cym), ex, cym);
    if (ce)
      for (let f = 0; f < ce.attrs.length; f++) if (featureHits(ce, f, ge)) fillFeature(ce, f, ge, id, ce.attrs[f]);
  }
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

  // The sea's depths, lakes and glaciers, also across 180° in the margin (or a pale contour runs
  // down the date line)
  const fillDepth = (dl: Layer, gg: Grid) => {
    for (let f = 0; f < dl.attrs.length; f++)
      if (featureHits(dl, f, gg)) {
        const a = dl.attrs[f];
        // Land of other continents: open sea, deep, with nothing drawn on it
        if (a === OFF_MAP) {
          fillFeature(dl, f, gg, depth, 3);
          fillFeature(dl, f, gg, off, 1);
        } else fillFeature(dl, f, gg, depth, a);
      }
  };
  const fillLakes = (ll: Layer, gg: Grid) => {
    for (let f = 0; f < ll.attrs.length; f++)
      if (ll.attrs[f] / 10 <= z + 1.5 && featureHits(ll, f, gg)) fillFeature(ll, f, gg, lake, 1);
  };
  const fillIce = (gl: Layer, gg: Grid) => {
    for (let f = 0; f < gl.attrs.length; f++) if (featureHits(gl, f, gg)) fillFeature(gl, f, gg, ice, 1);
  };
  const dl = seaPixels ? data.layer("depth", lod, cxm, cym) : undefined;
  if (dl) fillDepth(dl, g);
  const ll = data.layer("lakes", lod, cxm, cym);
  if (ll) fillLakes(ll, g);
  const gl = data.layer("glaciers", lod, cxm, cym);
  if (gl && z >= 3) fillIce(gl, g);
  for (const { ex, ge } of ends) {
    const lodE = data.readyLod(lod, ex, cym);
    const de = seaPixels ? data.layer("depth", lodE, ex, cym) : undefined;
    if (de) fillDepth(de, ge);
    const le = data.layer("lakes", lodE, ex, cym);
    if (le) fillLakes(le, ge);
    const ie = z >= 3 ? data.layer("glaciers", lodE, ex, cym) : undefined;
    if (ie) fillIce(ie, ge);
  }
  // The built-up areas stay until the settlement footprint takes over (from zoom 10), not only until
  // the streets arrive: OSM's own housing areas are patchy in much of the world, and a city drawn a
  // moment ago would otherwise turn to fields under its streets
  const ul = z >= 8 && z <= TOWN_ZOOM && !osm?.built ? data.layer("urban", lod, cxm, cym) : undefined;
  if (ul) for (let f = 0; f < ul.attrs.length; f++) if (featureHits(ul, f, g)) fillFeature(ul, f, g, urban, 1);
  // Close in the borders are OpenStreetMap's own (true to the street, Baarle's enclaves and all);
  // Natural Earth's outlines are a few hundred metres out there, so they only draw further out
  const osmBorders = !!osm && z >= 8;
  const rl = z >= 6 && !osmBorders ? data.layer("regions", lod, cxm, cym) : undefined;
  if (rl)
    for (let f = 0; f < rl.attrs.length; f++)
      if (rl.attrs[f] / 10 <= z + 1 && featureHits(rl, f, g)) strokeFeature(rl, f, g, line, LINE_REGION);
  const rv = osm && z >= 9 ? undefined : data.layer("rivers", lod, cxm, cym);
  if (rv)
    for (let f = 0; f < rv.attrs.length; f++) {
      const minZ = (rv.attrs[f] & 255) / 10;
      const wide = rv.attrs[f] >> 8;
      if (minZ <= z + 1 && featureHits(rv, f, g)) strokeFeature(rv, f, g, line, LINE_RIVER, wide && z >= 7 ? 2 : 1);
    }
  if (osmBorders)
    each(osm.border, g, (f, attr) => {
      const level = attr & 15;
      if (level <= 2) strokeFeature(osm.border, f, g, line, LINE_BORDER, z >= 15 ? 2 : 1);
      else if (z >= 6) strokeFeature(osm.border, f, g, line, LINE_REGION);
    });
  const rw = z >= 6 && !osm ? data.layer("rails", lod, cxm, cym) : undefined;
  if (rw)
    for (let f = 0; f < rw.attrs.length; f++)
      if (rw.attrs[f] / 10 <= z && featureHits(rw, f, g)) strokeFeature(rw, f, g, rail, 1);
  // Roads are stored minor first, so bigger roads are drawn over smaller ones
  const rd = osm ? undefined : data.layer("roads", lod, cxm, cym);
  if (rd)
    for (let f = 0; f < rd.attrs.length; f++) {
      const cls = rd.attrs[f] & 255;
      // Zoomed out, only the main network: motorways, then trunk roads, then primary ones
      const from =
        cls === ROAD.Motorway || cls === ROAD.Ferry ? 0 : cls === ROAD.Trunk ? 6 : cls === ROAD.Primary ? 7.5 : 9;
      if ((rd.attrs[f] >> 8) / 10 <= z && z >= from && featureHits(rd, f, g))
        strokeFeature(rd, f, g, road, cls + 1, roadWidth(cls, z));
    }
  // (only while a house is a pixel or two: closer in, rows of stamped houses look wrong, and the
  // real streets and buildings are moments away)
  if (z >= TOWN_ZOOM && opts.places && (!osm ? z < 15 : !osm.built && z < 13)) drawTowns(opts.places, g, town, tall);
  if (z >= TOWN_ZOOM && z < 13 && opts.places && terrain) drawChurches(opts.places, g, town, z);

  // The real built-up area (zoom 10 – 12, where the tiles have no buildings): housing wherever the
  // settlement footprint says a pixel is at least a quarter built over and OSM names no other use
  // (zoom 13 – 14 too, and deeper from the zoom-14 tile's finer copy, for the buildings OSM lacks)
  const built = osm?.built ?? null;
  const builtRes = built ? Math.round(Math.sqrt(built.length)) : 0;
  const builtK = osm ? (builtRes * 2 ** osm.z) / g.scale : 0;
  const builtOx = osm ? (g.ox / g.scale) * 2 ** osm.z * builtRes - osm.x * builtRes : 0;
  const builtOy = osm ? (g.oy / g.scale) * 2 ** osm.z * builtRes - osm.y * builtRes : 0;
  /** Share of pixel (i, j) built over, 0 – 255. */
  const builtIJ = (i: number, j: number) => {
    const u = Math.min(builtRes - 1, Math.max(0, Math.floor(builtOx + (i + 0.5) * builtK)));
    const v = Math.min(builtRes - 1, Math.max(0, Math.floor(builtOy + (j + 0.5) * builtK)));
    return built![v * builtRes + u];
  };
  const builtAt = (p: number) => builtIJ(p % S, (p / S) | 0);
  // Landfills from their own file, over whatever land use the base map gave the ground there
  if (opts.landfills)
    for (const ring of opts.landfills) {
      const pts: number[] = [];
      for (let k = 0; k < ring.length; k += 2) pts.push(ring[k] * g.scale - g.ox, ring[k + 1] * g.scale - g.oy);
      fillRing(lu, S, LAND.Landfill, pts);
    }
  if (built) for (let p = 0; p < S * S; p++) if (!lu[p] && builtAt(p) >= 48) lu[p] = LAND.Residential;
  /** Mapped buildings, and those laid out where OSM has none (their ids follow OSM's). */
  const nOsm = osm ? osm.building.attrs.length : 0;
  // Building ids are 16-bit: past 65 535 buildings (a merged zoom-13 tile of Tokyo) they repeat, and
  // an id no longer names one footprint
  const idsExact = nOsm < 65535;
  let synth = NO_SETTLEMENT;

  if (osm) {
    /** Town squares, given their centrepieces once the water is drawn (a real fountain wins). */
    const squares: number[] = [];
    // Land cover and use, then airports (runway and taxiway lines are stroked)
    each(osm.land, g, (f, attr) => {
      const code = attr & 255;
      if (attr >> 8) {
        const base =
          code === LAND.Runway ? (z >= 16 ? 9 : z >= 15 ? 6 : z >= 14 ? 4 : z >= 12 ? 2 : 1) : z >= 15 ? 2 : 1;
        // Close up at their real width: runways 45 m, taxiways 23 m
        const w = close ? Math.max(base, px(code === LAND.Runway ? 45 : 23)) : base;
        if (z >= 10) strokeFeature(osm.land, f, g, lu, code, w);
        if (z >= 14 && terrain) airfieldLines(osm.land, f, code, w);
      } else {
        fillFeature(osm.land, f, g, lu, code);
        if (code === LAND.Apron && z >= 15 && terrain) parkPlanes(osm.land, f);
        if (code === LAND.Runway && z >= 14 && terrain) {
          // A runway drawn as an area: the same centreline and threshold bars, along its long axis
          const fr = featureFrame(osm.land, f, g);
          const m = 1 / mPerPx;
          const at = (a: number, b: number) => [fr.cx + fr.ax * a - fr.ay * b, fr.cy + fr.ay * a + fr.ax * b];
          for (let a = -fr.half; a < fr.half; a += 1)
            if ((a + fr.half) % (50 * m) < 30 * m) {
              const [x, y] = at(a, 0);
              plot(pitch, S, x, y, 1);
            }
          for (const end of [-1, 1])
            for (let a = 6 * m; a < 36 * m; a += 1)
              for (let b = -fr.width + 2 * m; b < fr.width - 2 * m; b += 3 * m)
                for (let bb = 0; bb < 1.8 * m; bb++) {
                  const [x, y] = at(end * (fr.half - a), b + bb);
                  plot(pitch, S, x, y, 1);
                }
        }
      }
      if (code === LAND.Sport && !(attr >> 8) && z >= 16 && terrain) drawPitch(osm.land, f);
      if (code === LAND.Track && !(attr >> 8) && z >= 16 && terrain) drawTrack(osm.land, f);
      if (code === LAND.Pier && !(attr >> 8) && z >= 16 && terrain) mooring(osm.land, f);
      if (code === LAND.Plaza && !(attr >> 8) && z >= 17 && terrain) squares.push(f);
    });
    if (hasOsmWater)
      each(osm.water, g, (f, attr) => {
        // Zoomed out, a pond smaller than two pixels would only be a speck of blue
        if (z < 12 && featureSpan(osm.water, f, g) < 2) return;
        if (attr === WATER.Pool && z < 15) return;
        fillFeature(osm.water, f, g, osmWater, attr);
        // A river's banks narrower than a pixel catch only the odd pixel centre: their outline
        // keeps the river whole (and gives a lake no more than a pixel round its edge)
        if (z < 13 && attr === WATER.Lake) strokeFeature(osm.water, f, g, osmWater, attr);
      });
    // The vector tile stops a few metres past its own edge, short of the margin close up: there its
    // land cover and water run on as they reach the edge, or every forest, field, glacier and lake
    // cut at the edge would be outlined along it (a straight line across the map)
    const on = 2 ** osm.z;
    const edgeAt = (v: number) => Math.min(S - 1, Math.max(0, v));
    const i0 = edgeAt(Math.ceil((osm.x / on) * g.scale - g.ox));
    const i1 = edgeAt(Math.ceil(((osm.x + 1) / on) * g.scale - g.ox) - 1);
    const j0 = edgeAt(Math.ceil((osm.y / on) * g.scale - g.oy));
    const j1 = edgeAt(Math.ceil(((osm.y + 1) / on) * g.scale - g.oy) - 1);
    if (i0 > 0 || j0 > 0 || i1 < S - 1 || j1 < S - 1)
      for (const b of hasOsmWater ? [lu, osmWater] : [lu]) {
        for (let j = 0; j < S; j++) {
          const r = j * S;
          if (i0 > 0) b.fill(b[r + i0], r, r + i0);
          if (i1 < S - 1) b.fill(b[r + i1], r + i1 + 1, r + S);
        }
        for (let j = 0; j < j0; j++) b.copyWithin(j * S, j0 * S, j0 * S + S);
        for (let j = j1 + 1; j < S; j++) b.copyWithin(j * S, j1 * S, j1 * S + S);
      }
    for (const f of squares) squareDecor(osm.land, f);
    each(osm.waterway, g, (f, attr) => {
      const from = attr === WATERWAY.River ? 0 : attr === WATERWAY.Canal ? 10 : attr === WATERWAY.Stream ? 12 : 15;
      if (z < from) return;
      const w = attr <= WATERWAY.Canal ? (z >= 15 ? 4 : z >= 13 ? 3 : z >= 10 ? 2 : 1) : z >= 16 ? 2 : 1;
      strokeFeature(osm.waterway, f, g, line, LINE_RIVER, close ? Math.max(w, px(WATERWAY_M[attr] ?? 1)) : w);
    });
    // Cable cars and ski lifts: the rope from zoom 13 (drag lifts from 14), and close up a
    // pylon every 120 m (drag lifts every 60)
    if (z >= 13)
      each(osm.aerial, g, (f, attr) => {
        if (attr === AERIAL.Drag && z < 14) return;
        // Close enough to tell them apart, the two ropes (and a cross-beam on each pylon)
        const gap = close ? ropeGap(attr) / mPerPx : 0;
        if (gap >= 1.5) {
          strokeOffset(osm.aerial, f, g, cable, 1, gap);
          strokeOffset(osm.aerial, f, g, cable, 1, -gap);
        } else strokeFeature(osm.aerial, f, g, cable, 1, 1);
        if (!close) return;
        const r = Math.max(0.5, (attr === AERIAL.Drag ? 0.4 : 0.9) / mPerPx);
        walkFeature(osm.aerial, f, g, (attr === AERIAL.Drag ? 60 : 120) / mPerPx, (x, y, tx, ty) => {
          for (let j = Math.floor(y - r); j <= y + r; j++)
            for (let i = Math.floor(x - r); i <= x + r; i++) plot(cable, S, i, j, 2);
          if (gap >= 1.5) segment(cable, S, 2, x - ty * gap, y + tx * gap, x + ty * gap, y - tx * gap);
        });
      });
    each(osm.rail, g, (f, attr) => {
      if (attr === RAIL.Subway) return; // underground
      if ((attr === RAIL.Tram && z < 13) || (attr === RAIL.Siding && z < 14) || (attr === RAIL.Light && z < 11)) return;
      if (!close) {
        strokeFeature(osm.rail, f, g, rail, attr === RAIL.Tram ? 2 : 1, attr === RAIL.Main && z >= 15 ? 2 : 1);
        return;
      }
      // Close up, a real track: ballast, sleepers across it, two steel rails (trams: rails only)
      const gauge = TRACK.gauge / mPerPx;
      if (attr === RAIL.Siding && z >= 16) {
        // Freight wagons standing in the yard, in strings with gaps between
        const every = 15 / mPerPx;
        const half = 7 / mPerPx;
        const wide = 1.5 / mPerPx;
        walkFeature(osm.rail, f, g, every, (x, y, tx, ty) => {
          const k = Math.floor((g.ox + x) / every) + Math.floor((g.oy + y) / every) * 7;
          if ((hash(Math.floor(k / 6) + f, 3) & 3) === 0 || (hash(k, f) & 7) === 0) return;
          const colour = 1 + (hash(Math.floor(k / 6), f + 9) % WAGON.length);
          const q = (a: number, b: number) => [x + tx * a - ty * b, y + ty * a + tx * b];
          fillPolygon(wagon, S, colour, [...q(-half, -wide), ...q(half, -wide), ...q(half, wide), ...q(-half, wide)]);
        });
      }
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
      if (attr === RAIL.Main && z >= 17 && terrain) {
        // The overhead line's masts beside the track every 60 m, and from zoom 18 the arm out over it
        const side = (TRACK.bed / 2 + 0.9) / mPerPx;
        const arm = z >= 18;
        walkFeature(osm.rail, f, g, 60 / mPerPx, (x, y, tx, ty, d) => {
          if (d === 0) return;
          const mx = x - ty * side;
          const my = y + tx * side;
          if (arm) segment(rail, S, R_MAST, mx, my, x + ty * (gauge * 0.6), y - tx * (gauge * 0.6));
          const r = Math.max(0.5, 0.3 / mPerPx);
          for (let j = Math.floor(my - r); j <= my + r; j++)
            for (let i = Math.floor(mx - r); i <= mx + r; i++) plot(rail, S, i, j, R_MAST);
        });
      }
    });
    // Underground stations, cut open close up: platforms either side of the track (with their
    // yellow edge lines) and walls round them, along the line for METRO_HALF each way of the stop.
    // Seen through the open ground above only (streets, squares): a building over it hides it
    if (z >= METRO_ZOOM && osm.rail.attrs.includes(RAIL.Subway)) {
      const reach = (METRO_HALF + 10) / mPerPx;
      const stops: { x: number; y: number; near: number }[] = [];
      for (const l of osm.labels) {
        if (l.kind !== OSM_LABEL.Transit || (l.sub !== STATION.Metro && l.sub !== STATION.Rail)) continue;
        const x = l.x * g.scale - g.ox;
        const y = l.y * g.scale - g.oy;
        if (x > -reach && y > -reach && x < S + reach && y < S + reach) stops.push({ x, y, near: Infinity });
      }
      const step = Math.min(1, 2 / mPerPx);
      const subway = (fn: (x: number, y: number, tx: number, ty: number) => void) =>
        each(osm.rail, g, (f, attr) => {
          if (attr === RAIL.Subway) walkFeature(osm.rail, f, g, step, fn, reach);
        });
      // Only stations on the line (as the trains find their stops: within 60 m)
      if (stops.length)
        subway((x, y) => {
          for (const st of stops) st.near = Math.min(st.near, Math.hypot(x - st.x, y - st.y));
        });
      const on = stops.filter((st) => st.near * mPerPx <= 60);
      if (on.length) {
        const half = METRO_HALF / mPerPx;
        // Across the line (m from its middle): bed, edge line, platform, wall
        const bed = 2.1;
        const edge = 2.7;
        const plat = 7.5;
        const wall = 8.6;
        const put = (x: number, y: number, v: number) => {
          const i = Math.floor(x);
          const j = Math.floor(y);
          if (i >= 0 && j >= 0 && i < S && j < S && metro[j * S + i] < v) metro[j * S + i] = v;
        };
        subway((x, y, tx, ty) => {
          let inside = false;
          for (const st of on) if (Math.hypot(x - st.x, y - st.y) <= half) inside = true;
          if (!inside) return;
          for (let o = -wall; o <= wall; o += Math.min(0.5, mPerPx / 2)) {
            const a = Math.abs(o);
            const v = a <= bed ? M_BED : a <= edge ? M_EDGE : a <= plat ? M_PLATFORM : M_WALL;
            put(x - (ty * o) / mPerPx, y + (tx * o) / mPerPx, v);
          }
          // The two rails, when there is room for them
          const gauge = TRACK.gauge / 2 / mPerPx;
          if (gauge >= 1) {
            put(x - ty * gauge, y + tx * gauge, M_RAIL);
            put(x + ty * gauge, y - tx * gauge, M_RAIL);
          }
        });
      }
    }
    /** Whether a point (tile pixels) is in town: built-up land, or land used as towns use it. */
    const townAt = (x: number, y: number) => {
      const i = Math.floor(x);
      const j = Math.floor(y);
      if (i < 0 || j < 0 || i >= S || j >= S) return true;
      const q = j * S + i;
      const u = lu[q];
      return (
        urban[q] > 0 ||
        u === LAND.Residential ||
        u === LAND.Commercial ||
        u === LAND.Industrial ||
        u === LAND.Civic ||
        u === LAND.Plaza ||
        u === LAND.Sport ||
        u === LAND.Cemetery
      );
    };
    const tileLat = yToLat((g.oy + S / 2) / g.scale);
    const temperate = Math.abs(tileLat) > 35 && Math.abs(tileLat) < 60;
    each(osm.road, g, (f, attr) => {
      const cls = attr & 255;
      if (z < (ROAD_FROM[cls] ?? 0)) return;
      const ramp = (attr & ROAD_RAMP) !== 0;
      const base = osmRoadWidth(cls, z, ramp);
      let w = close && ROAD_M[cls] ? Math.max(base, px(ROAD_M[cls] * (ramp ? 0.65 : 1))) : base;
      if (attr & ROAD_BUILD) {
        // A road being built: graded earth between rows of orange and white barriers close up;
        // further out a plain line of its class
        if (!close || !terrain) {
          strokeFeature(osm.road, f, g, road, cls + 1, w);
          return;
        }
        strokeFeature(osm.road, f, g, thing, TH.Dirt, w);
        if (z >= 17) {
          const gap = Math.max(2, 2.5 / mPerPx);
          walkFeature(osm.road, f, g, gap, (x, y, tx, ty, d) => {
            const k = Math.round(d / gap);
            const o = w / 2 - 0.5;
            for (const sgn of [-1, 1])
              plot(thing, S, x - ty * o * sgn, y + tx * o * sgn, k & 1 ? TH.Cone : TH.BarWhite);
            // Ruts of the machines down the middle
            if (w > 6)
              for (const sgn of [-1, 1]) plot(thing, S, x - ty * w * 0.18 * sgn, y + tx * w * 0.18 * sgn, TH.DirtDark);
          });
        }
        return;
      }
      // Town side streets close up: a parking strip either side of the carriageway
      if (z >= 17 && terrain && (cls === ROAD.Minor || cls === ROAD.Tertiary)) w += 2 * px(PARK_M);
      strokeFeature(osm.road, f, g, road, cls + 1, w);
      if (close && attr & ROAD_CYCLE) strokeFeature(osm.road, f, g, cyc, 1, w);
      if (attr & ROAD_STEPS && terrain && z >= 18) {
        // Steps: a riser across the way every tread
        const tread = Math.max(2, 0.6 / mPerPx);
        const hw = w / 2;
        walkFeature(osm.road, f, g, tread, (x, y, tx, ty) =>
          segment(thing, S, TH.Tread, x - ty * hw, y + tx * hw, x + ty * hw, y - tx * hw)
        );
      }
      if (close && terrain && attr & ROAD_BRIDGE) {
        // A bridge: its parapets either side (odd) around the deck (even), by its level, so a
        // higher flyover's deck and edges lie over a lower one's
        const L = Math.max(1, roadLayer(attr));
        strokeFeature(osm.road, f, g, brg, L * 2 - 1, w + 2);
        strokeFeature(osm.road, f, g, brg, L * 2, w);
        // Whatever was painted on the roads beneath (lane lines, kerbside cars, lamp pools) is
        // hidden by the deck; its own markings go on next
        for (const under of [mark, car, lamp, poleShadow, cyc]) strokeFeature(osm.road, f, g, under, 0, w + 2);
        if (attr & ROAD_CYCLE) strokeFeature(osm.road, f, g, cyc, 1, w);
      }
      if (
        z >= 18 &&
        terrain &&
        attr & ROAD_ONEWAY &&
        cls !== ROAD.Motorway &&
        cls !== ROAD.Trunk &&
        cls !== ROAD.Path
      ) {
        // One-way streets: a white arrow on the asphalt every so often, pointing the way traffic goes
        const sense = attr & ROAD_REVERSE ? -1 : 1;
        const half = 1.6 / mPerPx;
        const head = 0.9 / mPerPx;
        walkFeature(osm.road, f, g, 36 / mPerPx, (x, y, tx, ty, d) => {
          if (d === 0) return;
          const ux = tx * sense;
          const uy = ty * sense;
          const hx = x + ux * half;
          const hy = y + uy * half;
          segment(mark, S, 1, x - ux * half, y - uy * half, hx, hy);
          segment(mark, S, 1, hx, hy, hx - ux * head - uy * head * 0.7, hy - uy * head + ux * head * 0.7);
          segment(mark, S, 1, hx, hy, hx - ux * head + uy * head * 0.7, hy - uy * head - ux * head * 0.7);
        });
      }
      if (!terrain || z < 13) return;
      const town = cls === ROAD.Primary || cls === ROAD.Secondary || cls === ROAD.Tertiary || cls === ROAD.Minor;
      const side = px(2.2);
      // A street in town has pavements, lamps and street trees; a lane through the fields has none
      // of them (now and then a row of trees along its verges instead)
      let townShare = 1;
      if (town && z >= 15) {
        let n = 0;
        let inTown = 0;
        walkFeature(osm.road, f, g, 25 / mPerPx, (x, y) => {
          n++;
          if (townAt(x, y)) inTown++;
        });
        townShare = n ? inTown / n : 1;
      }
      if (town && z >= 16 && townShare >= 0.5) strokeFeature(osm.road, f, g, walk, 1, w + side * 2); // pavements
      // Street lamps along town streets (and park paths close up): on the pavement close up,
      // at the kerb further out, so at night the street grid glows as it does from the air
      const lit = town || (cls === ROAD.Path && z >= 17);
      // Real spacing close up; further out at least a few pixels apart, so the grid still reads
      const every = Math.max(4, (z >= 16 ? 28 : 34) / mPerPx);
      // A lamp's pool reaches this far past the street's line: lamps that far outside the grid
      // still light its edge (or the pools stop at the tile seam close up)
      const lampPad = Math.ceil(Math.max(1.5, 9 / mPerPx) + w / 2 + side + 2);
      if (lit)
        walkFeature(
          osm.road,
          f,
          g,
          every,
          (x, y, tx, ty, d) => {
            if (cls !== ROAD.Path && !townAt(x, y)) return;
            const o = cls === ROAD.Path ? w / 2 + 1 : z >= 16 ? (w / 2 + side * 0.6) * ((d / every) & 1 ? 1 : -1) : 0;
            const lx = x - ty * o;
            const ly = y + tx * o;
            const outer = Math.max(1.5, 9 / mPerPx);
            const inner = Math.max(1, 4 / mPerPx);
            for (let j = Math.floor(ly - outer); j <= ly + outer; j++)
              for (let i = Math.floor(lx - outer); i <= lx + outer; i++) {
                if (i < 0 || j < 0 || i >= S || j >= S) continue;
                const r2 = (i + 0.5 - lx) ** 2 + (j + 0.5 - ly) ** 2;
                const q = j * S + i;
                if (r2 <= inner * inner && lamp[q] !== LAMP_HEAD) lamp[q] = LAMP_INNER;
                else if (r2 <= outer * outer && !lamp[q]) lamp[q] = LAMP_OUTER;
              }
            if (z >= 17) {
              // The pole's shadow by day, a thin line to the south-east
              const len = 3.5 / mPerPx;
              for (let k = 1; k <= len; k++) {
                const pi = Math.floor(lx + k * 0.7);
                const pj = Math.floor(ly + k * 0.7);
                // (a lamp just outside the grid: not wrapped round onto the next row)
                if (pi < 0 || pj < 0 || pi >= S || pj >= S) continue;
                const q = pj * S + pi;
                if (lamp[q] !== LAMP_HEAD) poleShadow[q] = 1;
              }
            }
            plot(lamp, S, lx, ly, LAMP_HEAD);
          },
          lampPad
        );
      if (town && z >= 18 && townShare >= 0.5) {
        // Street furniture at the pavement's outer edge: bins, benches, postboxes, bus shelters and
        // kiosks, a few metres apart, on either side
        const o = w / 2 + side * 0.85;
        walkFeature(
          osm.road,
          f,
          g,
          13 / mPerPx,
          (x, y, tx, ty, d) => {
            const h = hash(f * 131 + Math.round(d), 29);
            const kind = h % 9;
            if (kind >= FURN_SIZE.length) return;
            const k = (h >> 4) & 1 ? 1 : -1;
            const cx = x - ty * o * k;
            const cy = y + tx * o * k;
            const ha = Math.max(0.5, FURN_SIZE[kind][0] / mPerPx / 2);
            const hc = Math.max(0.5, FURN_SIZE[kind][1] / mPerPx / 2);
            const r = Math.ceil(Math.max(ha, hc)) + 1;
            for (let j = Math.floor(cy - r); j <= cy + r; j++)
              for (let i = Math.floor(cx - r); i <= cx + r; i++) {
                if (i < 0 || j < 0 || i >= S || j >= S) continue;
                const a = (i + 0.5 - cx) * tx + (j + 0.5 - cy) * ty;
                const b = -(i + 0.5 - cx) * ty + (j + 0.5 - cy) * tx;
                if (Math.abs(a) <= ha && Math.abs(b) <= hc && lamp[j * S + i] !== LAMP_HEAD) furn[j * S + i] = kind + 1;
              }
          },
          4
        );
      }
      // Country lanes in the temperate farmland lined with trees (poplars, oaks, planes), as in the
      // Low Countries and France: on some lanes, a tree every 9 m either side, out on the verge
      const avenue = town && z >= 16 && townShare < 0.5 && temperate && hash(f, 59) % 5 < 2;
      if (avenue) {
        const every = 9 / mPerPx;
        const r = 3 / mPerPx;
        walkFeature(
          osm.road,
          f,
          g,
          every,
          (x, y, tx, ty) => {
            if (townAt(x, y)) return;
            for (const k of [1, -1]) {
              const th = hash(Math.floor((g.ox + x) / every) * 2 + k, Math.floor((g.oy + y) / every) + 61);
              if ((th & 15) === 0) continue; // a gap where one has fallen
              const o = k * (w / 2 + 2 / mPerPx);
              const ci = Math.floor(x - ty * o);
              const cj = Math.floor(y + tx * o);
              if (ci >= 0 && cj >= 0 && ci < S && cj < S && (road[cj * S + ci] || osmWater[cj * S + ci])) continue;
              plantTree(x - ty * o, y + tx * o, r * (0.8 + ((th >>> 4) & 7) / 25));
            }
          },
          Math.ceil(r * 2 + w / 2 + 4 / mPerPx)
        );
      }
      if (town && z >= 17 && townShare >= 0.5 && (hash(f + 13, 7) & 3) !== 0) {
        // A row of trees along each pavement (most streets), every ten metres or so
        const side = px(2.2);
        const every = 10 / mPerPx;
        const r = 2.6 / mPerPx;
        // A crown and its shadow reach this far from the street's line
        const treePad = Math.ceil(r * 2 + w / 2 + side + 2);
        walkFeature(
          osm.road,
          f,
          g,
          every,
          (x, y, tx, ty) => {
            for (const k of [1, -1]) {
              const th = hash(Math.floor((g.ox + x) / every) * 2 + k, Math.floor((g.oy + y) / every) + 3);
              if ((th & 7) === 0) continue; // a gap now and then
              const o = k * (w / 2 + side * 0.55);
              // (a street is palms or broadleaf trees all along, as it was planted)
              const palm = palms && (hash(f, 41) & 7) < palms ? th : -1;
              plantTree(x - ty * o, y + tx * o, r * (palm >= 0 ? 0.85 : 0.8 + ((th >>> 4) & 7) / 20), palm);
            }
          },
          treePad
        );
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
        // Edge lines along the carriageway (a side street's between the traffic and the parked cars)
        const cw = close && ROAD_M[cls] ? Math.max(base, px(ROAD_M[cls])) : w;
        if (z >= 18) lines.push({ o: cw / 2 - 1.5, on: () => true }, { o: -cw / 2 + 1.5, on: () => true });
      } else if (cls === ROAD.Minor && z >= 18 && !(attr & ROAD_ONEWAY)) {
        // Residential streets: short dashes down the middle
        lines.push({ o: 0, on: dash(1.5, 4.5) });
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
      order.sort((a, c) => (osm.building.attrs[a] & 0xffff) - (osm.building.attrs[c] & 0xffff));
      const fb = osm.building.featBox;
      for (const f of order) {
        fillFeature(osm.building, f, g, bld, (f % 65535) + 1, bh, osm.building.attrs[f] & 0xffff);
        // Zoomed out a house is smaller than a pixel and its outline covers no pixel centre: give
        // it the pixel it stands in, so a village still reads as a cluster of roofs
        const k = f * 4;
        if (z < 15 && (fb[k + 2] - fb[k]) * g.scale < 1.5 && (fb[k + 3] - fb[k + 1]) * g.scale < 1.5) {
          const i = Math.floor(((fb[k] + fb[k + 2]) / 2) * g.scale - g.ox);
          const j = Math.floor(((fb[k + 1] + fb[k + 3]) / 2) * g.scale - g.oy);
          if (i >= 0 && j >= 0 && i < S && j < S && !bld[j * S + i]) {
            bld[j * S + i] = (f % 65535) + 1;
            bh[j * S + i] = osm.building.attrs[f] & 0xffff;
          }
        }
      }
      // The buildings OSM has not mapped yet, laid out on the real built-up ground and streets
      if (built && terrain && nOsm < 60000) {
        const t = data.terrain;
        const lightsGrid = data.lights;
        synth = settle({
          g,
          z,
          lon: ((tx + 0.5) / 2 ** z) * 360 - 180,
          lat: yToLat((ty + 0.5) / 2 ** z),
          mPerPx,
          builtAt: builtIJ,
          people: (i, j) => {
            if (!lightsGrid) return 1000;
            const lon = ((g.ox + i) / g.scale) * 360 - 180;
            const la = yToLat((g.oy + j) / g.scale);
            return peoplePerKm2(sampleGrid(t, lightsGrid, (lon - t.west) * t.res, (t.north - la) * t.res));
          },
          lu,
          road,
          rail,
          wet: (q) => osmWater[q] > 0 || (!osmDry && (lake[q] > 0 || (!hasOsmWater && id[q] === 0))),
          bld,
          roads: osm.road,
          heightAt: osm.heights
            ? (i, j) => {
                const n = 2 ** osm.z;
                const fx = ((g.ox + i) / g.scale) * n - osm.x;
                const fy = ((g.oy + j) / g.scale) * n - osm.y;
                const N = HEIGHTS_GRID;
                const ci = Math.max(0, Math.min(N - 1, Math.floor(fx * N)));
                const cj = Math.max(0, Math.min(N - 1, Math.floor(fy * N)));
                return osm.heights![cj * N + ci];
              }
            : null,
        });
        const room = Math.min(synth.count, 65535 - nOsm);
        for (let k = 0; k < room; k++) fillSettled(synth, k, S, bld, nOsm + 1 + k, bh, synth.height[k]);
      }
    }
    if (z >= 14 && terrain && (osm.building.attrs.length || synth.count)) {
      // Shadows: each footprint swept to the south-east as far as its height casts it (buildings
      // just outside the tile count too), lower ones first so a tower's shadow wins
      const perDm = SHADOW / 10 / mPerPx;
      // The tallest building whose shadow can reach the tile (not the tallest anywhere in the
      // 2.4 km of the zoom-14 tile every closer tile draws from: a tower there would make every
      // tile's grid thousands of pixels wide)
      let tallest = 0;
      const fb = osm.building.featBox;
      for (let f = 0; f < osm.building.attrs.length; f++) {
        const hDm = osm.building.attrs[f] & 0xffff;
        if (hDm <= tallest) continue;
        const r = hDm * perDm + 1;
        const k = f * 4;
        if (
          fb[k + 2] * g.scale - g.ox >= -r &&
          fb[k] * g.scale - g.ox <= S + 1 &&
          fb[k + 3] * g.scale - g.oy >= -r &&
          fb[k + 1] * g.scale - g.oy <= S + 1
        )
          tallest = hDm;
      }
      for (let k = 0; k < synth.count; k++) tallest = Math.max(tallest, synth.height[k]);
      // A skyscraper's shadow at zoom 21 – 22 is cut at 3000 px (a grid of 9 M cells at most)
      const reach = Math.min(3000, Math.ceil(tallest * perDm));
      const wide: Grid = { size: S + reach, scale: g.scale, ox: g.ox - reach, oy: g.oy - reach };
      const casters: number[] = [];
      for (let f = 0; f < osm.building.attrs.length; f++) if (featureHits(osm.building, f, wide)) casters.push(f);
      casters.sort((a, b) => (osm.building.attrs[a] & 0xffff) - (osm.building.attrs[b] & 0xffff));
      // Each footprint once, tallest last (it wins where they overlap), on a grid reaching far
      // enough north-west for the longest shadow to fall into the tile
      const W = wide.size;
      const casterH = new Uint16Array(W * W);
      for (const f of casters) fillFeature(osm.building, f, wide, casterH, osm.building.attrs[f] & 0xffff);
      for (let k = 0; k < synth.count; k++) fillSettled(synth, k, W, casterH, synth.height[k], null, 0, reach, reach);
      castShadows(casterH, W, reach, S, perDm, shadowH);
    }
    if (z >= 17 && terrain) {
      // What a raised deck already carries (its own lane lines): the passes below paint the
      // streets and car parks under it, which the deck hides
      const deckPx: number[] = [];
      for (let p = 0; p < S * S; p++) if (brg[p]) deckPx.push(p, mark[p], car[p]);
      // Zebra crossings where footpaths cross a street (a short run over the road), and cars
      // parked along the kerbs of side streets
      const vehicular = (v: number) => v > 0 && v - 1 !== ROAD.Path && v - 1 !== ROAD.Track && v - 1 !== ROAD.Ferry;
      const bar = 0.5 / mPerPx;
      const half = 1.5 / mPerPx;
      each(osm.road, g, (f, attr) => {
        if (attr & ROAD_BUILD) return;
        if ((attr & 255) !== ROAD.Path || z < 18) return;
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
      // Where a smaller street meets a bigger one: a dashed give-way line across it, a solid stop
      // line where a main road meets a bigger one, set back to the bigger road's edge
      if (z >= 18)
        each(osm.road, g, (f, attr) => {
          if (attr & ROAD_BUILD) return;
          const cls = attr & 255;
          const mine = ROAD_LEVEL[cls] ?? -1;
          if (mine < 0 || mine > 3 || !ROAD_M[cls]) return;
          const cw = px(ROAD_M[cls]);
          const solid = mine >= 2;
          for (const e of featureEnds(osm.road, f, g))
            for (const [ex, ey, ux, uy] of [
              [e.ax, e.ay, e.atx, e.aty],
              [e.bx, e.by, e.btx, e.bty],
            ]) {
              // Out along the street beyond its end: a bigger road there?
              const at = (t: number) => {
                const i = Math.floor(ex + ux * t);
                const j = Math.floor(ey + uy * t);
                return i < 0 || j < 0 || i >= S || j >= S ? -1 : road[j * S + i] - 1;
              };
              const other = at(0);
              const theirs = other < 0 ? -1 : (ROAD_LEVEL[other] ?? -1);
              // A crossing street in town, tertiary to primary: a painted crossing over this one
              const crossing = mine >= 1 && theirs >= 2 && theirs <= 4 && townAt(ex, ey);
              if (other < 0 || (theirs <= mine && !crossing)) continue;
              // Back along it to where its own carriageway starts again
              let t = 0;
              while (t > -cw * 4 && at(t) === other) t--;
              if (at(t) !== cls) continue;
              const half = cw / 2 - 1;
              let back = 0;
              if (crossing) {
                // Bars along the street (a zebra or ladder crossing), 3 m deep, half a metre each
                const deep = 3 / mPerPx;
                const bar = Math.max(1, Math.round(0.5 / mPerPx));
                for (let k = -half; k <= half; k++) {
                  if (Math.floor((k + half) / bar) & 1) continue;
                  for (let d = 1; d <= deep + 1; d++)
                    plot(mark, S, ex + ux * (t - d) - uy * k, ey + uy * (t - d) + ux * k, 1);
                }
                back = deep + 2;
              }
              if (theirs <= mine) continue;
              // The give-way or stop line behind the crossing, if there is one
              const lx = ex + ux * (t + 0.5 - back);
              const ly = ey + uy * (t + 0.5 - back);
              for (let k = -half; k <= half; k++)
                if (solid || ((k + half) & 3) < 2) plot(mark, S, lx - uy * k, ly + ux * k, 1);
            }
        });
      // Every carriageway (no parking strips), each marked with its own number: a parked car never
      // stands on another street's carriageway where streets meet or cross
      const lanesOf = new Uint8Array(S * S);
      each(osm.road, g, (f, attr) => {
        if (attr & ROAD_BUILD) return;
        const cls = attr & 255;
        if (vehicular(cls + 1) && ROAD_M[cls]) strokeFeature(osm.road, f, g, lanesOf, (f % 251) + 1, px(ROAD_M[cls]));
      });
      // Nor at a bus stop, where the kerb is kept clear
      const stops: number[] = [];
      for (const l of osm.labels)
        if (l.kind === OSM_LABEL.BusStop) stops.push(l.x * g.scale - g.ox, l.y * g.scale - g.oy);
      const clearM = 12 / mPerPx;
      each(osm.road, g, (f, attr) => {
        if (attr & ROAD_BUILD) return;
        const cls = attr & 255;
        if (cls !== ROAD.Minor && cls !== ROAD.Tertiary) return;
        const w = px(ROAD_M[cls]);
        // Bays 6 m long, end to end along the kerb, most of them taken
        const step = 6 / mPerPx;
        const L = 2.2 / mPerPx;
        const B = 0.9 / mPerPx;
        const own = (f % 251) + 1;
        const ends = featureEnds(osm.road, f, g);
        const len = ends.length === 1 ? ends[0].len : Infinity;
        // Kept back from the junction at each end of the street (and from the corner's kerb)
        const back = (ROAD_M[cls] / 2 + 6) / mPerPx;
        const free = (x: number, y: number) => {
          const i = Math.floor(x);
          const j = Math.floor(y);
          if (i < 0 || j < 0 || i >= S || j >= S) return true;
          const q = j * S + i;
          const lv = lanesOf[q];
          return (!lv || lv === own) && road[q] === cls + 1 && !mark[q];
        };
        walkFeature(osm.road, f, g, step, (x, y, tx, ty, d) => {
          if (d < back || (len !== Infinity && d > len - back)) return;
          // (out in the fields nobody parks along the lane)
          if (!townAt(x, y)) return;
          for (let k = 0; k < stops.length; k += 2)
            if (Math.abs(stops[k] - x) < clearM && Math.abs(stops[k + 1] - y) < clearM) return;
          for (const sideK of [1, -1]) {
            const hp = hash(Math.floor((g.ox + x) / step) * 2 + sideK, Math.floor((g.oy + y) / step) + 17);
            // In the parking strip beside the carriageway, clear of the traffic, lined up with the kerb
            const o = sideK * (w / 2 + px(PARK_M) / 2);
            const cx = x - ty * o;
            const cy = y + tx * o;
            const oo = sideK * B * 0.9;
            if (
              !free(cx, cy) ||
              !free(cx + tx * L, cy + ty * L) ||
              !free(cx - tx * L, cy - ty * L) ||
              !free(cx + tx * L - ty * oo, cy + ty * L + tx * oo) ||
              !free(cx - tx * L - ty * oo, cy - ty * L + tx * oo)
            )
              continue;
            if (z >= 18) {
              // The bay's painted ends: short white lines across the strip
              const half = px(PARK_M) / 2;
              for (const e of [-step / 2, step / 2])
                segment(
                  mark,
                  S,
                  1,
                  cx + tx * e - ty * half,
                  cy + ty * e + tx * half,
                  cx + tx * e + ty * half,
                  cy + ty * e - tx * half
                );
            }
            if ((hp & 7) > 4) continue;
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
      // Car parks: rows of bays square to each service road (the lot's aisles) through shops',
      // works' and public land, cars parked nose to the aisle, so the painted rows follow the real
      // aisles (the lot near an aisle is plain asphalt, not the stand-in grid of rows)
      const lotLand = (q: number) => {
        const u = lu[q];
        // (a stadium's grounds too, off its pitches: the lots round it)
        return (
          (u === LAND.Commercial || u === LAND.Industrial || u === LAND.Civic || (u === LAND.Sport && !pitch[q])) &&
          !bld[q] &&
          !road[q]
        );
      };
      // A mapped parking aisle has its bays on whatever land it crosses (a stadium's or a park's lot)
      const freeLand = (q: number) => !bld[q] && !road[q] && !rail[q] && !osmWater[q];
      // So does a service road near a mapped car park (its middle, within about 150 m)
      const parks: number[] = [];
      const parkR = 150 / mPerPx;
      for (const l of osm.labels)
        if (l.kind === OSM_LABEL.Parking) {
          const px0 = l.x * g.scale - g.ox;
          const py0 = l.y * g.scale - g.oy;
          if (px0 > -parkR && py0 > -parkR && px0 < S + parkR && py0 < S + parkR) parks.push(px0, py0);
        }
      const nearPark = (x: number, y: number) => {
        for (let k = 0; k < parks.length; k += 2)
          if ((parks[k] - x) ** 2 + (parks[k + 1] - y) ** 2 < parkR * parkR) return true;
        return false;
      };
      each(osm.road, g, (f, attr) => {
        if (attr & ROAD_BUILD) return;
        if ((attr & 255) !== ROAD.Service || attr & ROAD_BRIDGE) return;
        const aisle = (attr & ROAD_AISLE) !== 0;
        const w = px(ROAD_M[ROAD.Service]);
        const bayW = 2.5 / mPerPx;
        const depth = 5 / mPerPx;
        const L = 2.2 / mPerPx;
        const B = 0.85 / mPerPx;
        let lotHere = aisle;
        const lotAt = (x: number, y: number) => {
          const i = Math.floor(x);
          const j = Math.floor(y);
          return i >= 0 && j >= 0 && i < S && j < S && (lotHere ? freeLand : lotLand)(j * S + i);
        };
        walkFeature(
          osm.road,
          f,
          g,
          bayW,
          (x, y, tx, ty) => {
            lotHere = aisle || (parks.length > 0 && nearPark(x, y));
            for (const sideK of [1, -1]) {
              // Across the bay (away from the aisle) and along the aisle
              const nx = -ty * sideK;
              const ny = tx * sideK;
              const at = (a: number, b: number): [number, number] => [x + nx * a + tx * b, y + ny * a + ty * b];
              const a0 = w / 2 + 0.5;
              const a1 = a0 + depth;
              const corners = [
                at(a0, -bayW / 2),
                at(a0, bayW / 2),
                at(a1, -bayW / 2),
                at(a1, bayW / 2),
                at(a0 + depth / 2, 0),
              ];
              if (!corners.every(([cx, cy]) => lotAt(cx, cy))) continue;
              const quad = (p0: number, p1: number, q0: number, q1: number) => [
                ...at(p0, q0),
                ...at(p1, q0),
                ...at(p1, q1),
                ...at(p0, q1),
              ];
              // The bay's asphalt, with a little more behind it for the row of bays beyond
              fillPolygon(lotPave, S, 1, quad(a0 - 1, a1 + 1.5 / mPerPx, -bayW / 2 - 0.5, bayW / 2 + 0.5));
              // Its painted sides
              const [sx0, sy0] = at(a0, -bayW / 2);
              const [sx1, sy1] = at(a1, -bayW / 2);
              segment(mark, S, 1, sx0, sy0, sx1, sy1);
              const hp = hash(Math.floor((g.ox + x) / bayW) * 2 + sideK, Math.floor((g.oy + y) / bayW) + 523);
              if ((hp & 3) === 0) continue;
              // A parked car, nose to the aisle: its body, the windscreen, the rear window
              const mid = a0 + depth / 2;
              fillPolygon(car, S, 1 + ((hp >>> 4) % PARKED.length), quad(mid - L, mid + L, -B, B));
              fillPolygon(car, S, CAR_GLASS, quad(mid - L * 0.55, mid - L * 0.15, -B * 0.8, B * 0.8));
              fillPolygon(car, S, CAR_GLASS, quad(mid + L * 0.6, mid + L * 0.85, -B * 0.8, B * 0.8));
            }
          },
          Math.ceil(w / 2 + 6 / mPerPx + 2)
        );
      });
      // Which parts of the tile have real aisles (a cell and its neighbours): no stand-in rows there
      for (let q = 0; q < S * S; q++) {
        if (!lotPave[q]) continue;
        const ci = Math.floor((q % S) / AISLE_CELL);
        const cj = Math.floor(Math.floor(q / S) / AISLE_CELL);
        for (let dj = -1; dj <= 1; dj++)
          for (let di = -1; di <= 1; di++) {
            const ii = ci + di;
            const jj = cj + dj;
            if (ii >= 0 && jj >= 0 && ii < aisleCols && jj < aisleCols) aisleCell[jj * aisleCols + ii] = 1;
          }
      }
      if (z >= 18)
        for (const l of osm.labels) {
          if (l.kind !== OSM_LABEL.Food) continue;
          // A café's or restaurant's terrace: tables on the open ground just outside its building
          // (pavement, square or yard, never the carriageway), under parasols at most of them
          const lx = l.x * g.scale - g.ox;
          const ly = l.y * g.scale - g.oy;
          const reach = 14 / mPerPx;
          if (lx < -reach || ly < -reach || lx > S + reach || ly > S + reach) continue;
          const lh = hash(Math.round(l.x * 1e7), Math.round(l.y * 1e7));
          const parasols = (lh & 3) !== 0;
          const colour = DECO_PARASOL + ((lh >>> 2) % 5);
          const cell = 2.6 / mPerPx;
          const near = Math.round(4 / mPerPx);
          const r = (parasols ? 1.1 : 0.45) / mPerPx;
          let tables = 0;
          const c0 = Math.floor((g.ox + lx - reach) / cell);
          const c1 = Math.floor((g.ox + lx + reach) / cell);
          const r0 = Math.floor((g.oy + ly - reach) / cell);
          const r1 = Math.floor((g.oy + ly + reach) / cell);
          for (let cy = r0; cy <= r1 && tables < 14; cy++)
            for (let cx = c0; cx <= c1 && tables < 14; cx++) {
              const tx = (cx + 0.5) * cell - g.ox;
              const ty = (cy + 0.5) * cell - g.oy;
              if ((tx - lx) ** 2 + (ty - ly) ** 2 > reach * reach) continue;
              const i = Math.floor(tx);
              const j = Math.floor(ty);
              if (i < near || j < near || i >= S - near || j >= S - near) continue;
              const q = j * S + i;
              if (bld[q] || vehicular(road[q]) || osmWater[q]) continue;
              // Only against a wall: some building within four metres
              if (!bld[q - near] && !bld[q + near] && !bld[q - near * S] && !bld[q + near * S]) continue;
              tables++;
              for (let jj = Math.floor(ty - r); jj <= ty + r; jj++)
                for (let ii = Math.floor(tx - r); ii <= tx + r; ii++) {
                  if (ii < 0 || jj < 0 || ii >= S || jj >= S) continue;
                  const qq = jj * S + ii;
                  if (bld[qq] || vehicular(road[qq])) continue;
                  if ((ii + 0.5 - tx) ** 2 + (jj + 0.5 - ty) ** 2 <= r * r) trim[qq] = parasols ? colour : DECO_TABLE;
                }
            }
        }
      for (let k = 0; k < deckPx.length; k += 3) {
        const p = deckPx[k];
        mark[p] = deckPx[k + 1];
        car[p] = deckPx[k + 2];
        lotPave[p] = 0;
        trim[p] = 0;
      }
    }
    if (z >= 17 && terrain) placeThings(osm);
  }

  // Land OpenStreetMap adds past Natural Earth's coast, given the tile's main country: no border is
  // drawn along its edge (that would trace the old coastline through the next country)
  const guessed = osmCoast ? new Uint8Array(S * S) : null;
  if (osmCoast) {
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
      // So does the margin across 180°, where the vector tiles have nothing
      const rim = pi === 0 || pj === 0 || pi === S - 1 || pj === S - 1 || g.ox + pi < 0 || g.ox + pi >= g.scale;
      water[p] = w || (rim && !id[p] && hasOsmWater) ? 1 : 0;
      lake[p] = w >= WATER.Lake ? 1 : 0;
      if (!w && !id[p]) {
        id[p] = main;
        guessed![p] = 1;
      }
    }
  } else for (let p = 0; p < S * S; p++) water[p] = id[p] === 0 || lake[p] ? 1 : 0;
  // Inland water: with OpenStreetMap's water, whatever it calls a lake, pond or canal (a dock where
  // Natural Earth has sea too); otherwise Natural Earth's lakes on land
  const inland = (p: number) => lake[p] === 1 && (hasOsmWater || id[p] !== 0);

  const t = data.terrain;
  const scale = g.scale;
  // The night lights at the level of detail of this zoom: one grid cell or more per art pixel
  const lightK = Math.max(0, Math.min(3, Math.floor(Math.log2((360 / scale) * t.res))));
  const lightPyr = nightOut && data.lights ? lightLevels(t, data.lights, lightK) : null;
  const lightGrid = lightPyr ? lightPyr[lightK] : null;
  const lightF = 2 ** lightK;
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
  const lightGain = z >= TOWN_ZOOM ? 0.1 : 1;
  // Zoomed far out a pixel holds a whole town, so lights cover more of it and burn brighter
  const lightBoost = z <= 3 ? 2 : z <= 4 ? 1.75 : z <= 6 ? 1.4 : z <= 7 ? 1.15 : 1;
  // and the dense countryside between the cities (the Low Countries, the Po valley) shows too
  const lightFloor = z <= 4 ? LIGHT_FLOOR - 0.08 : LIGHT_FLOOR;
  const colour = opts.colour ?? null;
  // Fields keep their real size past zoom 13
  const pz = z > 13 ? z - 13 : 0;
  const buildings = !!osm && z >= 13 && (osm.building.attrs.length > 0 || synth.count > 0);
  const relief = opts.relief ?? null;
  // The seasons turn the other way south of the equator and fade out across the tropics: set for
  // each row of pixels (see seasonAt), so a tile spanning the equator turns both ways
  const month = opts.month ?? -1;
  let winter = month < 0 ? (opts.winter ?? 0) : 0;
  let season = seasonOf(-1);
  /** Which season (see seasonAt), for the tree colours remembered below. */
  let seasonId = 0;
  const treeMemo = new Int32Array(1024).fill(-1);
  let memoSeason = -1;
  const memoDark: number[] = [];
  const memoLight: number[] = [];
  const ex = reliefExaggeration(z);
  /** Row length of the relief grid (a one-pixel ring round the tile). */
  const RW = art + 2;
  /** Roofs and walls of the region (one look per tile). */
  const look = townColours(((tx + 0.5) / 2 ** z) * 360 - 180, yToLat((ty + 0.5) / 2 ** z));
  const tileLon = ((tx + 0.5) / 2 ** z) * 360 - 180;
  const tileLat = yToLat((ty + 0.5) / 2 ** z);
  /** How the region builds (water tanks on flat roofs, tin, pools in the yards). */
  const way = settleStyle(tileLon, tileLat);
  /** Wooden water towers on New York's roofs; tarpaulins on South Asia's against the monsoon. */
  const nycTanks = waterTowersAt(tileLon, tileLat);
  const tarps = look === TOWN_REGIONS.southAsia;
  /** Cycle paths are red asphalt in the Netherlands and Belgium. */
  const cycleRed = tileLat > 50.6 && tileLat < 53.7 && tileLon > 2.5 && tileLon < 7.3;
  /** Back gardens with swimming pools: the sunbelt, the Mediterranean, Australia… */
  const pools = way === "detached" && Math.abs(tileLat) < 42;
  /** Garden sheds and trampolines: where houses have back gardens. */
  const gardens = way === "detached";
  /** Warm countries' cities: yards of earth and concrete between the houses, few lawns. */
  const bare = way === "compact" || way === "tin";
  /**
   * The ground between houses, by how built over it is (the settlement footprint): lawns in a
   * leafy suburb, paving and bare yards in a dense city, so the city close up reads as it does
   * from afar. Returns the share of the yard taken from lawn (0 – 1), and the ground's colour.
   */
  const yardShare = (p: number) => {
    const b = built ? builtAt(p) / 255 : 0;
    // (where houses have gardens they stay mostly green however close the houses stand: lawns,
    // hedges and a patio, never the bare earth that made a mapped lawn stand out as a green block)
    return Math.min(bare ? 0.85 : 0.28, b * (bare ? 1.1 : 0.4) + (bare ? 0.2 : 0));
  };
  const yardGround = (ground: number, k: number) =>
    k <= 0 ? ground : mix(ground, bare ? (way === "tin" ? YARD_LATERITE : YARD_EARTH) : st.urban, k);

  // Close up, roofs get their shape: a ridge, a lit and a shaded side (hipped ends on some),
  // rows of tiles and chimneys; flat roofs gravel or membrane, a parapet, plant and solar panels
  /** Close up in the terrain style, trees are drawn one by one (sized in metres). */
  const trees = terrain && z >= 16;
  const mRef = refMetresPerPx(z);
  /** Crop strips about 12 m wide, at least a pixel each: the same on the ground at every zoom. */
  const furrowPer = Math.max(2, Math.round(12 / mRef));
  const furrow = (across: number) => across % furrowPer < furrowPer / 2;
  /** A bridge deck (paving with a railing at its edge) or a pier (planks across it). */
  const deckAt = (kind: number, p: number, gx: number, gy: number) => {
    const edge = lu[p - 1] !== kind || lu[p + 1] !== kind || lu[p - S] !== kind || lu[p + S] !== kind;
    if (kind === LAND.Bridge) return edge ? darken(st.landUse[kind], 0.7) : st.landUse[kind];
    const plank = Math.max(2, Math.round(0.4 / mRef));
    return edge
      ? darken(st.landUse[kind], 0.65)
      : (gx + gy) % plank === 0
        ? darken(st.landUse[kind], 0.85)
        : st.landUse[kind];
  };
  /**
   * Things in the back gardens close up (a lattice of plots about 16 m square, each with at most one
   * thing, and only where it fits clear of houses, streets and pavements): swimming pools in the
   * warm regions, a shed in many, a trampoline now and then. Returns 0 for plain garden.
   */
  const yardAt = (gx: number, gy: number, p: number) => {
    const cell = 16 / mRef;
    const cx = Math.floor(gx / cell);
    const cy = Math.floor(gy / cell);
    const yh = hash(cx + 4099, cy + 2711);
    const pick = yh & 31;
    const kind =
      pools && pick < 9 ? 1 : gardens && pick >= 9 && pick < 14 ? 2 : gardens && !pools && pick === 14 ? 3 : 0;
    if (!kind) return 0;
    // Its size (metres), and where in the plot
    const wM = kind === 1 ? 4 + ((yh >> 5) & 3) : kind === 2 ? 2.6 : 3.6;
    const hM = kind === 1 ? 7 + ((yh >> 7) & 3) : kind === 2 ? 3.2 : 3.6;
    const turn = (yh >> 9) & 1;
    const w = (turn ? hM : wM) / mRef;
    const hh = (turn ? wM : hM) / mRef;
    const x0 = cx * cell + (((yh >> 10) & 15) / 15) * Math.max(0, cell - w);
    const y0 = cy * cell + (((yh >> 14) & 15) / 15) * Math.max(0, cell - hh);
    const lx = gx - x0;
    const ly = gy - y0;
    if (lx < 0 || ly < 0 || lx >= w || ly >= hh) return 0;
    // Clear of houses and streets at its corners and middle (with a pixel to spare)
    const clearAt = (ax: number, ay: number) => {
      const q = p + Math.round(ay - ly) * S + Math.round(ax - lx);
      return q >= 0 && q < S * S && !bld[q] && !road[q] && !walk[q] && !rail[q] && !water[q];
    };
    if (
      !clearAt(-1, -1) ||
      !clearAt(w + 1, -1) ||
      !clearAt(-1, hh + 1) ||
      !clearAt(w + 1, hh + 1) ||
      !clearAt(w / 2, hh / 2)
    )
      return 0;
    const rim = Math.max(1, 0.45 / mRef);
    const edge = lx < rim || ly < rim || lx >= w - rim || ly >= hh - rim;
    if (kind === 1) return edge ? POOL_EDGE : (gx + gy) % 7 === 0 || ly < rim * 2.2 ? POOL[1] : POOL[0];
    if (kind === 2) return lx >= w - rim || ly >= hh - rim ? darken(look.roofs[2], 0.7) : darken(look.roofs[2], 0.9);
    // A trampoline: a black mat in a coloured ring
    const r = Math.hypot(lx - w / 2, ly - hh / 2) / (w / 2);
    return r > 1 ? 0 : r > 0.8 ? TRAMPOLINE : darken(TRAMPOLINE, 0.25);
  };
  /** How far (pixels) a bridge's shadow falls, about four metres to the south-east. */
  const bridgeShade = close && terrain ? Math.max(1, Math.min(M - 1, Math.round(4 / mPerPx))) : 0;
  /** A deck's level (0: not on one). */
  const deckLevel = (p: number) => (brg[p] + 1) >> 1;
  // Raised decks, seen as the buildings are: south of each its slab edge and piers down to the
  // ground (about 6 m a level), and its shadow to the south-east, longer the higher it stands
  let decks = false;
  if (bridgeShade) {
    const perLift = (6 * LIFT) / mPerPx;
    const perShade = 5 / mPerPx;
    const slab = Math.max(1, Math.round(1.6 / mPerPx));
    const pierEvery = Math.max(4, Math.round(32 / mPerPx));
    const pierW = Math.max(1, Math.round(1.8 / mPerPx));
    const lim = M - 1;
    for (let j = 1; j < S - 1; j++)
      for (let i = 1; i < S - 1; i++) {
        const q = j * S + i;
        if (!brg[q]) continue;
        decks = true;
        const L = deckLevel(q);
        const d = Math.min(lim, Math.round(L * perShade));
        if (d > 0 && i + d < S && j + d < S && deckShade[q + d * (S + 1)] < L) deckShade[q + d * (S + 1)] = L;
        // The side shows only below the deck's southern edge, down to the ground or a deck as high
        if (deckLevel(q + S) >= L) continue;
        const hgt = Math.min(lim, Math.round(L * perLift));
        const gxq = tx * art + i - M;
        const pier = ((gxq % pierEvery) + pierEvery) % pierEvery < pierW;
        for (let k = 1; k <= hgt && j + k < S; k++) {
          const p = q + k * S;
          if (deckLevel(p) >= L) break;
          if (k <= slab) face[p] = 1;
          else if (pier && face[p] !== 1) face[p] = 2;
        }
      }
  }
  /** Whether a pixel is within a hundred metres or so of water (a quay), looking all four ways. */
  const portside = (p: number) => {
    const k = Math.min(M, Math.max(1, Math.round(110 / mPerPx)));
    return !!(water[p + k] || water[p - k] || water[p + k * S] || water[p - k * S]);
  };
  /**
   * Where the flat roof is the rule (from Morocco and Egypt to India, and in Latin America's
   * cities), most mapped buildings have one too, whatever their size.
   */
  // (and the American north-east's row houses and tenements, three storeys and up, are flat-topped)
  const flatRegion = (hb: number, hm: number) =>
    (way === "compact" && (hb & 7) !== 0) || (look === TOWN_REGIONS.northeast && hm >= 9.5);
  /** Whether a laid-out building (not a mapped one) has a flat roof. */
  const synthFlat = (id: number) => id > nOsm && synth.flat[id - 1 - nOsm] === 1;
  // A laid-out building's ids differ from tile to tile (its index in each tile's own layout): its
  // details hash its lot instead, so a house across a tile edge is the same house on both sides
  const seedOf = (id: number) => (id > nOsm ? synth.seed[id - 1 - nOsm] : id);
  const roofDetail = buildings && terrain && z >= 15 && nOsm < 65535;
  const frames = new Map<number, Frame>();
  const frameOf = (id: number) => {
    let fr = frames.get(id);
    if (!fr) {
      const k = id - 1 - nOsm;
      fr =
        k >= 0
          ? {
              cx: synth.cx[k],
              cy: synth.cy[k],
              ax: synth.ax[k],
              ay: synth.ay[k],
              half: synth.half[k],
              width: synth.width[k],
              area: 4 * synth.half[k] * synth.width[k],
            }
          : featureFrame(osm!.building, id - 1, g);
      frames.set(id, fr);
    }
    return fr;
  };
  /** Churches: buildings with a place of worship inside them (from the tile's points of interest). */
  const churches = new Set<number>();
  /** Hospitals and clinics: buildings with a health point of interest inside. */
  const clinics = new Set<number>();
  if (roofDetail)
    for (const l of osm!.labels) {
      if (l.kind !== OSM_LABEL.Worship && l.kind !== OSM_LABEL.Health) continue;
      const i = Math.floor(l.x * g.scale - g.ox);
      const j = Math.floor(l.y * g.scale - g.oy);
      if (i >= 0 && j >= 0 && i < S && j < S && bld[j * S + i])
        (l.kind === OSM_LABEL.Worship ? churches : clinics).add(bld[j * S + i]);
    }
  /**
   * Distance from each roof pixel to its building's edge (chamfer, within one building), so an
   * L-, T- or U-shaped house gets a hipped roof that follows its real outline.
   */
  let dist: Float32Array | null = null;
  const distances = () => {
    if (dist) return dist;
    const d = (dist = s.dist ?? (s.dist = new Float32Array(S * S)));
    // Row by row (no modulo per pixel), comparisons rather than Math.min: tens of thousands of pixels
    for (let j = 0, q = 0; j < S; j++)
      for (let i = 0; i < S; i++, q++) {
        const id = bld[q];
        if (!id) d[q] = 0;
        else
          d[q] =
            (i > 0 && bld[q - 1] !== id) ||
            (i < S - 1 && bld[q + 1] !== id) ||
            (j > 0 && bld[q - S] !== id) ||
            (j < S - 1 && bld[q + S] !== id)
              ? 1
              : 1e9;
      }
    const D = Math.SQRT2;
    for (let q = S + 1; q < S * S - 1; q++) {
      const id = bld[q];
      if (!id) continue;
      let v = d[q];
      if (v <= 1) continue;
      let t: number;
      if (bld[q - 1] === id && (t = d[q - 1] + 1) < v) v = t;
      if (bld[q - S] === id && (t = d[q - S] + 1) < v) v = t;
      if (bld[q - S - 1] === id && (t = d[q - S - 1] + D) < v) v = t;
      if (bld[q - S + 1] === id && (t = d[q - S + 1] + D) < v) v = t;
      d[q] = v;
    }
    for (let q = S * S - S - 2; q > 0; q--) {
      const id = bld[q];
      if (!id) continue;
      let v = d[q];
      if (v <= 1) continue;
      let t: number;
      if (bld[q + 1] === id && (t = d[q + 1] + 1) < v) v = t;
      if (bld[q + S] === id && (t = d[q + S] + 1) < v) v = t;
      if (bld[q + S + 1] === id && (t = d[q + S + 1] + D) < v) v = t;
      if (bld[q + S - 1] === id && (t = d[q + S - 1] + D) < v) v = t;
      d[q] = v;
    }
    return d;
  };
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
    const fr = frameOf(id);
    const sid = seedOf(id);
    // Close up the footprint decides: big or tall buildings have flat roofs, houses pitched ones
    const area = fr.area * mPerPx * mPerPx;
    const hm = bh[p] / 10;
    const use = lu[p];
    const church = churches.has(id) && area > 120;
    flat =
      !church &&
      (synthFlat(id) ||
        flatRegion(hb, hm) ||
        hm > 22 ||
        area > 1200 ||
        // (a block of four storeys and more, bigger than a villa: flat or a low mansard, never
        // one huge hip over the lot)
        (area > 650 && hm >= 12) ||
        (use === LAND.Industrial && area > 250) ||
        ((use === LAND.Commercial || use === LAND.Civic) && area > 600));
    // The roof as mapped, where Overture knows it (its colour or material is already in base)
    const roofW = id <= nOsm ? (osm!.building.more?.[id - 1] ?? 0) : 0;
    const shape = roofW & 7;
    const known = roofW >>> 16 !== 0 || ((roofW >> 3) & 15) !== 0;
    // (a whole city block mapped as one outline is a run of roofs, not one giant hip: flat-topped)
    if (shape && !church) flat = shape === ROOF_SHAPE.Flat || shape === ROOF_SHAPE.Dome || area > 2500;
    const dx = bi + 0.5 - fr.cx;
    const dy = bj + 0.5 - fr.cy;
    const a = dx * fr.ax + dy * fr.ay;
    const b = -dx * fr.ay + dy * fr.ax;
    const eave = bld[p + 1] !== id || bld[p - 1] !== id || bld[p + S] !== id || bld[p - S] !== id;
    // Its own colour where OSM gives one (brick, plaster), shown on the shaded south and east edges
    const own = id <= nOsm ? osm!.building.attrs[id - 1] >>> 16 : 0;
    const wall = own ? facade565(own) : look.wallTones[(hb >>> 5) % look.wallTones.length];
    const southEast = bld[p + 1] !== id || bld[p + S] !== id;
    // Round buildings (tanks, silos, gasholders): a pale cylinder lit from the north-west
    const ellipse = Math.PI * fr.half * fr.width;
    // A circle fills about π/4 of its box: a square (or any box shape) fills more, so it is not round
    // (tanks, silos and gasholders: none bigger than about 90 m across, nor towers)
    const round =
      fr.half < fr.width * 1.15 &&
      fr.area > 0.86 * ellipse &&
      fr.area < 1.1 * ellipse &&
      area > 25 &&
      hm < 60 &&
      // (an octagon or a cross-shaped hall fills its box much as a circle does: big round roofs
      // are only taken for tanks out in the works and the docks, where gasholders and silos stand)
      (area < 1200 || (area < 6500 && (use === LAND.Industrial || use === LAND.Farmland)));
    // A big building tagged with a dome has one dome on it (a reading room, a rotunda), not a dome
    // across its whole footprint: a dome only fills the roof of a round building or a small one
    const domeR =
      round || area < 1500 ? 1 : (Math.min(fr.half, fr.width) * 0.5) / Math.max(1, (fr.half + fr.width) / 2);
    if (shape === ROOF_SHAPE.Dome && !church && Math.hypot(dx, dy) / Math.max(1, (fr.half + fr.width) / 2) < domeR) {
      // A dome in the roof's own colour, lit from the north-west
      const r = Math.hypot(dx, dy) / Math.max(1, (fr.half + fr.width) / 2) / domeR;
      const litR = -(dx + dy) / Math.max(1, Math.hypot(dx, dy)) / Math.SQRT2;
      if (r > 0.92) return darken(base, 0.68);
      return litR > 0.2 ? mix(base, 0xffffffff, 0.12 + 0.18 * (1 - r)) : litR < -0.2 ? darken(base, 0.78) : base;
    }
    if (round && !church && !shape) {
      const r = Math.hypot(dx, dy) / Math.max(1, (fr.half + fr.width) / 2);
      const litR = -(dx + dy) / Math.max(1, Math.hypot(dx, dy)) / Math.SQRT2;
      if (r > 0.86) return darken(TANK, 0.72);
      if (r < 0.08) return darken(TANK, 0.8);
      return r > 0.6 ? (litR > 0.2 ? mix(TANK, 0xffffffff, 0.3) : darken(TANK, 0.86)) : TANK;
    }
    if (flat) {
      // A helipad on big hospitals and on some towers: a dark square, a white ring and the H
      const hospital = clinics.has(id) && area > 2500;
      if ((hm > 55 && area > 500 && (hb >>> 6) % 3 === 0) || hospital) {
        const pad = 7 / mPerPx;
        const ar = Math.abs(a);
        const br = Math.abs(b);
        if (ar < pad && br < pad) {
          const rr = Math.hypot(a, b) / pad;
          const hStroke = Math.max(0.6, 0.45 / mPerPx);
          const inH = (Math.abs(ar - pad * 0.35) < hStroke && br < pad * 0.45) || (br < hStroke && ar < pad * 0.35);
          return inH ? (hospital ? HOSPITAL_H : HELI_H) : rr > 0.78 && rr < 0.92 ? 0xffffffff : HELI_PAD;
        }
      }
      // Gravel, dark bitumen, a grey membrane or a green roof, inside a parapet
      const kind = hb % 7;
      let c =
        kind < 3
          ? ROOF_FLAT[(h & 7) === 0 ? 1 : 0]
          : kind < 5
            ? ROOF_FLAT[2]
            : kind === 5
              ? ROOF_FLAT[3]
              : ROOF_FLAT[4];
      if (known) c = base;
      if (eave) return southEast ? darken(wall, 0.72) : mix(c, 0xffffffff, 0.22);
      const Lh = fr.half;
      const Wh = Math.max(1, fr.width);
      const m1 = 1 / mPerPx;
      /** Whether frame point (a, b) lies in the box |a − ca| < ha, |b − cb| < hb2. */
      const inBox = (aa: number, bb: number, ca: number, cb: number, ha: number, hb2: number) =>
        Math.abs(aa - ca) < ha && Math.abs(bb - cb) < hb2;
      // The same point a few metres to the north-west: what casts a shadow on it
      const sh = 2.2 * m1;
      const sa = (dx - sh) * fr.ax + (dy - sh) * fr.ay;
      const sb = -(dx - sh) * fr.ay + (dy - sh) * fr.ax;
      if (hm > 28 && Lh > 5 * m1 && Wh > 4 * m1) {
        // A tower: the plant room in the middle a storey higher, an antenna on the tallest
        const pa = Lh * 0.36;
        const pb = Wh * 0.45;
        if (hm > 110 && Math.hypot(a, b) < Math.max(0.8, 0.8 * m1)) return ANTENNA;
        if (inBox(a, b, 0, 0, pa, pb)) {
          if (Math.abs(a) > pa - 1 || Math.abs(b) > pb - 1) return darken(ROOF_PLANT[0], 0.82);
          // (louvres along a big plant room)
          return hm > 50 && pa > 4 && Math.floor(a + pa) % 3 === 0 ? darken(ROOF_PLANT[0], 0.9) : ROOF_PLANT[0];
        }
        if (inBox(sa, sb, 0, 0, pa, pb)) c = darken(c, 0.78);
        // High towers: the cleaning gantry's track round the roof, just inside the parapet
        if (hm > 60 && Lh > 9 * m1 && Wh > 7 * m1) {
          const ea = Lh - Math.abs(a);
          const eb = Wh - Math.abs(b);
          const e = Math.min(ea, eb);
          if (e > 1.2 * m1 && e < 1.2 * m1 + Math.max(1, 0.5 * m1)) c = mix(c, 0xffffffff, 0.22);
        }
      } else if (hm >= 12 && Lh > 14 * m1 && Wh < 9 * m1) {
        // A long block of flats: a stair and lift housing over each entrance, every 25 m or so
        const every = 25 * m1;
        const n = Math.max(1, Math.round((2 * Lh) / every));
        const step = (2 * Lh) / n;
        const ca = -Lh + step * (Math.floor((a + Lh) / step) + 0.5);
        const cs = -Lh + step * (Math.floor((sa + Lh) / step) + 0.5);
        const ha = 2 * m1;
        const hb2 = Math.min(Wh * 0.55, 2.6 * m1);
        if (inBox(a, b, ca, 0, ha, hb2)) return Math.abs(a - ca) > ha - 1 ? darken(ROOF_PLANT[0], 0.85) : ROOF_PLANT[0];
        if (inBox(sa, sb, cs, 0, ha, hb2)) c = darken(c, 0.8);
      } else if ((use === LAND.Industrial || area > 1500) && hm < 20 && (hb >>> 3) % 3 === 0) {
        // A big shed: north-light skylights in strips across it
        const every = 9 * m1;
        const at = (((a + Lh) % every) + every) % every;
        if (at < 1.8 * m1 && Math.abs(b) < Wh - 1.5 * m1) return at < 0.6 * m1 ? GLASS_FRAME : GLASS_PANE;
      }
      if (nycTanks && hm >= 14 && hm <= 90 && area > 150 && (hb >>> 5) % 3 !== 0 && z >= 17) {
        // A wooden water tower on stilts: its cone lit from the north-west, a long shadow
        const r = 2.3 * m1;
        const ta = (((hb >> 9) & 7) / 7 - 0.5) * Math.max(0, Lh - r * 1.6) * 2;
        const tb = (((hb >> 12) & 7) / 7 - 0.5) * Math.max(0, Wh - r * 1.6) * 2;
        const da = a - ta;
        const db = b - tb;
        const d = Math.hypot(da, db);
        if (d < r) {
          if (d > r - Math.max(0.7, 0.3 * m1)) return WOOD_TANK[0];
          if (d < r * 0.15) return darken(WOOD_TANK[0], 0.8);
          // (back from the roof's frame to the screen, where the light comes from)
          const sx = da * fr.ax - db * fr.ay;
          const sy = da * fr.ay + db * fr.ax;
          const lit = -(sx + sy) / (d * Math.SQRT2);
          return lit > 0.3 ? WOOD_TANK[2] : lit < -0.3 ? WOOD_TANK[0] : WOOD_TANK[1];
        }
        const s2 = 2.6 * sh;
        const qa = (dx - s2) * fr.ax + (dy - s2) * fr.ay - ta;
        const qb = -(dx - s2) * fr.ay + (dy - s2) * fr.ax - tb;
        if (Math.hypot(qa, qb) < r) c = darken(c, 0.72);
      }
      if (tarps && hm < 16 && (hb >>> 6) % 3 === 0 && z >= 17) {
        // A tarpaulin over part of the roof, roped down, creased where the ropes pull
        const ta = Lh * 0.45 * (((hb >> 9) & 1) * 2 - 1) * (((hb >> 10) & 3) / 6);
        const tb = Wh * 0.4 * (((hb >> 12) & 1) * 2 - 1) * (((hb >> 13) & 3) / 6);
        const ha = Lh * (0.45 + ((hb >> 14) & 3) * 0.1);
        const hb3 = Wh * (0.5 + ((hb >> 16) & 3) * 0.1);
        if (inBox(a, b, ta, tb, ha, hb3)) {
          const blue = TARP[(hb >>> 18) % 5 === 0 ? 2 : (hb >> 19) & 1];
          const crease = Math.abs(((a - ta + ha) % (2.2 * m1)) - 1.1 * m1) < 0.5;
          return crease ? darken(blue, 0.82) : (h & 7) === 0 ? mix(blue, 0xffffffff, 0.12) : blue;
        }
      }
      if ((way === "compact" || way === "tin" || way === "slab") && area < 450 && z >= 17) {
        // Warm countries' flat roofs: a black water tank or two, a white one, a dish, the stair head
        const r = 0.7 * m1;
        const t1a = (((hb >> 4) & 7) / 7 - 0.5) * Lh * 1.2;
        const t1b = (((hb >> 7) & 7) / 7 - 0.5) * Wh * 1.2;
        const d1 = Math.hypot(a - t1a, b - t1b);
        if (d1 < r) return d1 < r * 0.4 ? TANK_DARK[1] : TANK_DARK[0];
        if (Math.hypot(sa - t1a, sb - t1b) < r) c = darken(c, 0.75);
        if ((hb >> 10) & 1) {
          const t2a = t1a + (t1a > 0 ? -1.6 : 1.6) * m1;
          const d2 = Math.hypot(a - t2a, b - t1b);
          if (d2 < r) return d2 < r * 0.4 ? TANK : darken(TANK, 0.86);
        }
        if ((hb >>> 11) % 3 === 0) {
          const da = -t1a * 0.8;
          const db = -t1b * 0.8;
          if (Math.hypot(a - da, (b - db) * 1.6) < 0.5 * m1) return 0xffeeeeee;
        }
        // The stair head: a little box at one corner
        const ca = (Lh - 1.6 * m1) * ((hb >> 12) & 1 ? 1 : -1);
        const cb = (Wh - 1.4 * m1) * ((hb >> 13) & 1 ? 1 : -1);
        if (inBox(a, b, ca, cb, 1.3 * m1, 1.1 * m1)) return darken(wall, 0.92);
        if (inBox(sa, sb, ca, cb, 1.3 * m1, 1.1 * m1)) c = darken(c, 0.8);
      }
      if (area > 600 && hm <= 28) {
        // Air-handling units in a loose grid: a grey box with its round fan
        const every = 16 * m1;
        const ua = Math.floor((a + Lh) / every);
        const ub = Math.floor((b + Wh) / every);
        const uh = hash(ua + sid * 13, ub + 71);
        if ((uh & 3) === 0) {
          const ca = -Lh + (ua + 0.5) * every;
          const cb = -Wh + (ub + 0.5) * every;
          if (Math.abs(ca) < Lh - 3 * m1 && Math.abs(cb) < Wh - 3 * m1) {
            if (inBox(a, b, ca, cb, 2.2 * m1, 1.5 * m1)) {
              const fan = Math.hypot(a - ca - 0.8 * m1, b - cb) < 1.1 * m1;
              return fan ? FAN : ROOF_PLANT[0];
            }
            if (inBox(sa, sb, ca, cb, 2.2 * m1, 1.5 * m1)) c = darken(c, 0.8);
          }
        }
      }
      const cell = Math.max(5, 9 / mPerPx);
      const cx = Math.floor(gx / cell);
      const cy = Math.floor(gy / cell);
      const ch = hash(cx + sid * 7, cy + 3);
      // Each box at its own spot in its cell, and only in some cells
      const lx = gx - cx * cell - (ch & 3) * (cell / 8);
      const ly = gy - cy * cell - ((ch >> 2) & 3) * (cell / 8);
      // (common in Europe and North America, rarer elsewhere)
      const solar = (hb >>> 8) % (way === "detached" || way === "panel" ? 8 : 24) === 0 && kind !== 6 && area > 150;
      if (solar) {
        // Rows of panels with walkways between them, a fine line between panels
        const row = Math.max(3, 2.4 / mPerPx);
        const panel = Math.max(2, Math.round(1 / mPerPx));
        if (gy % row < row * 0.7) c = gx % panel === 0 ? SOLAR[1] : SOLAR[0];
      } else if ((ch & 15) < 2) {
        // A rooftop plant box, with its shadow to the south-east
        const size = cell * 0.35;
        if (lx >= 0 && lx < size && ly >= 0 && ly < size)
          c = lx >= size - 1 || ly >= size - 1 ? ROOF_PLANT[1] : ROOF_PLANT[0];
        else if (lx >= 1 && lx < size + 1.5 && ly >= 1 && ly < size + 1.5) c = darken(c, 0.78);
      }
      return c;
    }
    if (church) base = (hb & 1) === 0 ? CHURCH[0] : CHURCH[1];
    const W = Math.max(1, fr.width);
    const L = fr.half;
    // Plain rectangles get a gable (or a hipped end, some); other shapes a hip that follows them
    const gable =
      shape === ROOF_SHAPE.Gable ||
      (shape !== ROOF_SHAPE.Hip && fr.area / Math.max(1, 4 * L * W) > 0.84 && L > W * 1.05);
    let c: number;
    let ux: number;
    let uy: number;
    let across: number;
    let ridge: boolean;
    if (shape === ROOF_SHAPE.Skillion) {
      // One slope across the whole roof, down to one long side
      ux = -fr.ay;
      uy = fr.ax;
      across = b + W;
      ridge = false;
    } else if (gable) {
      const hip = shape !== ROOF_SHAPE.Gable && (hb >>> 4) % 5 < 2 && L > W * 1.2;
      const end = Math.abs(a) - (L - W);
      const onEnd = hip && end > Math.abs(b);
      ux = onEnd ? fr.ax * Math.sign(a) : -fr.ay * Math.sign(b);
      uy = onEnd ? fr.ay * Math.sign(a) : fr.ax * Math.sign(b);
      across = onEnd ? end : Math.abs(b);
      ridge = (Math.abs(b) < 0.75 && (!hip || end < 0.75)) || (hip && end > -0.5 && Math.abs(end - Math.abs(b)) < 0.75);
    } else {
      // Downhill is down the distance field, away from the ridge
      const d = distances();
      const gxD = d[p + 1] - d[p - 1];
      const gyD = d[p + S] - d[p - S];
      const len = Math.hypot(gxD, gyD) || 1;
      ux = -gxD / len;
      uy = -gyD / len;
      across = W - d[p];
      const v = d[p];
      ridge = v > 1.5 && v >= d[p - 1] && v >= d[p + 1] && v >= d[p - S] && v >= d[p + S];
    }
    const lit = -(ux + uy) * Math.SQRT1_2;
    c = lit > 0.3 ? mix(base, 0xffffffff, 0.15) : lit < -0.3 ? darken(base, 0.7) : darken(base, 0.88);
    // Rows of tiles running along the slope
    if (z >= 18 && Math.floor((across * mPerPx) / 0.33) & 1) c = darken(c, 0.93);
    if (z >= 17 && !ridge) {
      // Along the roof, across its slope
      const along = -dx * uy + dy * ux;
      if (
        way === "tin" ||
        ((roofW >> 3) & 15) === ROOF_MAT.Metal ||
        (id > nOsm && way === "compact" && (hb & 3) === 0) ||
        (look === TOWN_REGIONS.east && (hb & 1) === 0)
      ) {
        // Corrugated metal: ribs down the slope, a rusty sheet here and there
        if (z >= 18 && Math.floor((along * mPerPx) / 0.4) & 1) c = darken(c, 0.9);
        const sheet = hash(Math.floor((along * mPerPx) / 2.4) + sid, Math.floor((across * mPerPx) / 3) + 5);
        if ((sheet & 7) === 0) c = mix(c, RUST, 0.4);
      } else if ((hb >>> 13) % 4 === 0) {
        // An old roof: patches of darker, weathered tiles
        const patch = hash(Math.floor((along * mPerPx) / 2.5) + sid, Math.floor((across * mPerPx) / 2.5) + 9);
        if ((patch & 7) === 0) c = darken(c, 0.92);
      }
    }
    if (ridge) c = darken(base, 0.62);
    if (church) {
      // A gold cross on the roof, along the nave
      const arm = Math.max(1, 0.5 / mPerPx);
      if (
        (Math.abs(b) < arm && Math.abs(a - L * 0.15) < L * 0.3) ||
        (Math.abs(a - L * 0.3) < arm && Math.abs(b) < W * 0.4)
      )
        return CROSS;
    } else if (area > 30 && area < 600) {
      const slopeOk = !ridge && !eave;
      // Solar panels on a slope facing south
      if (slopeOk && (hb >>> 9) % 6 === 0 && uy > 0.55 && across > 1 && across < W * 0.8 && Math.abs(a) < L * 0.7) {
        const panel = Math.max(2, Math.round(1.1 / mPerPx));
        return gx % panel === 0 || gy % panel === 0 ? SOLAR[1] : SOLAR[0];
      }
      // A dormer or two on a gable roof: a little window poking out of the slope
      if (gable && slopeOk && (hb >> 11) & 1) {
        const side = (hb >> 12) & 1 ? 1 : -1;
        const dw = Math.max(1.5, 0.9 / mPerPx);
        for (const ca of [-L * 0.35, L * 0.3]) {
          if (Math.abs(a - ca) < dw && b * side > W * 0.25 && b * side < W * 0.72)
            return b * side > W * 0.6 ? GLASS : mix(base, 0xffffffff, 0.22);
        }
      }
      // Skylights here and there
      if (slopeOk && z >= 17) {
        const cell = Math.max(4, 3.2 / mPerPx);
        const sh = hash(Math.floor(gx / cell) + sid * 3, Math.floor(gy / cell) + 11);
        if ((sh & 15) === 0) {
          const lx = gx % cell;
          const ly = gy % cell;
          const w = Math.max(1, 0.8 / mPerPx);
          if (lx >= 1 && lx < 1 + w && ly >= 1 && ly < 1 + w * 1.4)
            return lx < 1.5 || ly < 1.5 ? mix(GLASS, 0xffffffff, 0.3) : GLASS;
        }
      }
    }
    if (eave) c = southEast ? darken(wall, 0.72) : darken(c, 0.82);
    if (hb % 3 !== 0 && !church) {
      // A chimney on one side of the ridge, and its shadow
      const ca = (((hb >>> 6) % 100) / 100 - 0.5) * L * 1.2;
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

  // Tall buildings stand up (close up, terrain style): every roof drawn raised to the north by its
  // height, the south wall below it. Down each column, a footprint pixel covers itself and the
  // pixels its height reaches north of it; where several do, the nearest (most southern) wins, as
  // it hides the ones behind it. Buildings south of the tile reach into it too. The ground under a
  // raised roof or a wall is hidden, so its layers are cleared there; the roof keeps its shape
  // and detail, just moved (`rise` is how far, for the roof patterns laid out on the footprint).
  /** 1 on a raised roof, 2 on a wall. */
  let cover: Uint8Array | null = null;
  /** On a wall: its height above the ground (pixels) plus one, its building, the whole wall's height. */
  let wallU: Uint16Array | null = null;
  let wallId: Uint16Array | null = null;
  let wallD: Uint16Array | null = null;
  /** On a raised roof: how far north of its footprint it is drawn. */
  let rise: Uint16Array | null = null;
  if (buildings && terrain && z >= LIFT_ZOOM) {
    const perDm = LIFT / 10 / mPerPx;
    const fb = osm!.building.featBox;
    // The tallest building whose roof can reach the tile, from as far south as its height lifts it
    let tallest = 0;
    for (let f = 0; f < osm!.building.attrs.length; f++) {
      const hDm = osm!.building.attrs[f] & 0xffff;
      if (hDm <= tallest) continue;
      const k = f * 4;
      if (
        fb[k + 2] * g.scale - g.ox >= -1 &&
        fb[k] * g.scale - g.ox <= S + 1 &&
        fb[k + 3] * g.scale - g.oy >= -1 &&
        fb[k + 1] * g.scale - g.oy <= S + hDm * perDm + 1
      )
        tallest = hDm;
    }
    for (let k = 0; k < synth.count; k++) tallest = Math.max(tallest, synth.height[k]);
    // (a skyscraper close in at zoom 20 – 22 is cut at 1200 px: by then it fills the screen)
    const R = Math.min(1200, Math.ceil(tallest * perDm));
    const W = S + R;
    const wide: Grid = { size: W, scale: g.scale, ox: g.ox, oy: g.oy };
    const wId = new Uint16Array(W * W);
    const wH = new Uint16Array(W * W);
    // Lowest first, so where an outline and its parts overlap each pixel keeps the tallest
    const order: number[] = [];
    for (let f = 0; f < osm!.building.attrs.length; f++) if (featureHits(osm!.building, f, wide)) order.push(f);
    order.sort((a, c) => (osm!.building.attrs[a] & 0xffff) - (osm!.building.attrs[c] & 0xffff));
    for (const f of order)
      fillFeature(osm!.building, f, wide, wId, (f % 65535) + 1, wH, osm!.building.attrs[f] & 0xffff);
    const room = Math.min(synth.count, 65535 - nOsm);
    for (let k = 0; k < room; k++) fillSettled(synth, k, W, wId, nOsm + 1 + k, wH, synth.height[k]);
    const N = S * S;
    cover = new Uint8Array(N);
    wallU = new Uint16Array(N);
    wallId = new Uint16Array(N);
    wallD = new Uint16Array(N);
    rise = new Uint16Array(N);
    const nbld = new Uint16Array(N);
    const nbh = new Uint16Array(N);
    // The footprint pixels still reaching up to the current row, nearest first; each further one
    // kept only while it reaches higher than all the nearer ones (else it is hidden behind them)
    const qB = new Int32Array(W);
    const qT = new Int32Array(W);
    for (let i = 0; i < S; i++) {
      let head = 0;
      let tail = 0;
      for (let j = W - 1; j >= 0; j--) {
        const q = j * W + i;
        if (wId[q]) {
          const top = j - Math.floor(wH[q] * perDm);
          if (tail === head || top < qT[tail - 1]) {
            qB[tail] = j;
            qT[tail] = top;
            tail++;
          }
        }
        while (head < tail && qT[head] > j) head++;
        if (j >= S || head === tail) continue;
        const b = qB[head];
        const bq = b * W + i;
        const d = b - qT[head];
        const o = j * S + i;
        nbh[o] = wH[bq];
        if (b - j === d) {
          // The roof, `d` pixels north of its footprint (with that footprint's land use)
          nbld[o] = wId[bq];
          rise[o] = d;
          cover[o] = 1;
        } else {
          wallU[o] = b - j + 1;
          wallId[o] = wId[bq];
          wallD[o] = d;
          cover[o] = 2;
        }
      }
    }
    const hidden = [lake, ice, line, water, town, road, rail, osmWater, walk, mark, lamp, car, pitch, stree];
    hidden.push(poleShadow, brg, face, deckShade, boat, plane, wagon, cyc, furn, trim);
    // Cleared a run of covered pixels at a time (a typed-array fill per layer), not pixel by pixel
    const runs: number[] = [];
    for (let o = 0; o < N; o++) {
      if (!cover[o]) continue;
      const from = o;
      for (; o < N && cover[o]; o++) {
        const src = rise[o] && o + rise[o] * S < N ? o + rise[o] * S : o;
        lu[o] = lu[src];
        // A roof keeps what stands on it (a helipad), raised with it; a wall has nothing on it
        thing[o] = cover[o] === 2 ? 0 : thing[src];
      }
      runs.push(from, o);
    }
    for (const b of hidden) for (let k = 0; k < runs.length; k += 2) b.fill(0, runs[k], runs[k + 1]);
    // Helipads on the roofs, drawn on the raised roof from wherever its building stands (in this
    // tile or south of it, where a tower's roof reaches up into this one)
    if (osm)
      for (const l of osm.labels) {
        if (l.kind !== OSM_LABEL.Thing || l.rank !== THING.Helipad) continue;
        const x = l.x * g.scale - g.ox;
        const y = l.y * g.scale - g.oy;
        const i = Math.floor(x);
        const j = Math.floor(y);
        if (i < 0 || j < 0 || i >= S || j >= W) continue;
        const id = wId[j * W + i];
        if (!id) continue;
        drawPad(x, y - Math.floor(wH[j * W + i] * perDm), true, (q) => nbld[q] === id);
      }
    bld.set(nbld);
    bh.set(nbh);
  }
  /** The night colour of the last facade pixel (lit windows), alongside its day colour. */
  let facadeNight = 0;
  /**
   * A wall pixel: glass curtain walls on towers, a grid of windows on concrete and stone blocks,
   * small windows and doors on houses, shopfronts under awnings on a commercial street. In the
   * shade (the sun is in the north-west), lit at the north-west corner and the parapet.
   */
  const facadeAt = (p: number, gx: number, h: number) => {
    const id = wallId![p];
    const u = wallU![p] - 1;
    const d = wallD![p];
    const hm = bh[p] / 10;
    const hb = hash(seedOf(id) + 17, 91);
    const own = id <= nOsm ? osm!.building.attrs[id - 1] >>> 16 : 0;
    const use = lu[p];
    /** Metres of height per wall pixel; window widths go by the real metres per pixel. */
    const mH = mPerPx / LIFT;
    // (floors under two pixels are drawn two pixels tall: a little taller than real, but each
    // still a row of windows; under about one pixel they are too thin to draw at all)
    const realFloor = 3.3 / mH;
    const floorPx = Math.max(2, realFloor);
    const tower = hm >= 40;
    const block = !tower && hm >= 11;
    const works = use === LAND.Industrial;
    let wall = tower
      ? CURTAIN[hb % CURTAIN.length]
      : own
        ? facade565(own)
        : block || works
          ? mix(CONCRETE[hb % CONCRETE.length], look.wallTones[(hb >>> 5) % look.wallTones.length], look.blockTone)
          : look.wallTones[(hb >>> 5) % look.wallTones.length];
    wall = darken(wall, 0.8);
    let c = wall;
    let n = night(wall);
    const spacing = Math.max(2, Math.round((tower ? 1.6 : block ? 2.8 : 3.6) / mPerPx));
    const col = (((gx + (hb >> 3)) % spacing) + spacing) % spacing;
    const winW = Math.max(1, Math.round(spacing * (tower ? 1 : 0.5)));
    const fl = Math.floor(u / Math.max(1, floorPx));
    const v = u - fl * floorPx;
    const cell = hash(Math.floor((gx + (hb >> 3)) / spacing) + id * 7, fl + 31);
    // How much of a building is lit late in the evening: offices more than flats
    const litShare = tower ? 0.45 : block ? 0.4 : 0.3;
    const lit = (cell & 1023) / 1024 < litShare;
    const shopFloor = use === LAND.Commercial && hm >= 6 && u < floorPx * 1.2;
    if (realFloor >= 1.1) {
      if (shopFloor) {
        // A shopfront: glass, and an awning along its top in one shop's colour
        const shop = hash(Math.floor(gx / Math.max(3, 6 / mPerPx)) + id, 5);
        if (v >= floorPx * 0.85) c = PARASOLS[shop % PARASOLS.length];
        else c = col === 0 ? darken(wall, 0.8) : SHOPFRONT;
        n = c === SHOPFRONT ? ((shop >> 3) & 3 ? LIGHTS.mid : night(c)) : night(c);
      } else if (tower) {
        // A curtain wall: glass between thin mullions, a dark spandrel at each floor
        const pane = mix(wall, WINDOW[1], Math.min(0.45, (u / Math.max(1, d)) * 0.5));
        c = v < floorPx * 0.22 ? darken(wall, 0.72) : col === 0 && spacing > 2 ? mix(pane, MULLION, 0.5) : pane;
        n = v >= floorPx * 0.22 && col !== 0 && lit ? (cell & 2048 ? LIGHTS.window : LIGHTS.mid) : night(c);
      } else if (v >= floorPx * 0.3 && v < floorPx * 0.85 && col < winW && !works) {
        // A window: dark glass, now and then catching the sky
        c = (cell >>> 11) % 6 === 0 ? WINDOW[1] : WINDOW[0];
        n = lit ? LIGHTS.window : night(c);
      } else if (!block && !tower && !works && u < floorPx * 0.75 && (gx + hb) % (spacing * 4) === 1) {
        c = look.door;
        n = night(c);
      } else if (works && v >= floorPx * 0.6 && col < winW && fl > 0) {
        // A works shed: a band of high windows under the eaves, ribbed metal below
        c = WINDOW[0];
        n = lit ? LIGHTS.dim : night(c);
      } else if (works && gx & 1) c = darken(wall, 0.9);
    } else if (u > 0) {
      // Further out the floors are too thin to draw: a scatter of windows by day; at night every
      // other row and column a window, lit as its floor is, so a tower still reads as a lit block
      if ((h & 7) === 0) c = darken(wall, 0.82);
      if (!works && !(u & 1) && col !== 0 && lit) n = cell & 2048 ? LIGHTS.window : LIGHTS.mid;
    }
    // The corners: the west one catching the light, the east one deeper in shade; the parapet's
    // lit lip along the top; the wall's foot darkened where it meets the ground
    if (wallId![p - 1] !== id) c = mix(c, 0xffffffff, 0.12);
    else if (wallId![p + 1] !== id) c = darken(c, 0.85);
    if (u === d - 1 && d >= 3) c = mix(wall, 0xffffffff, 0.18);
    else if (u === 0) c = darken(c, 0.78);
    facadeNight = n;
    return c;
  };

  // The painted land: one biome per pixel from the satellite colour, climate and height
  const bio = colour && terrain ? biomeScratch(art) : null;
  if (bio) paintBiomes(colour!.at, colour!.px, z, tx, ty, art, relief, bio, biomes2, biomeShare);
  /** Terraces for the hills (0: none, close up). */
  const tStep = bio && relief ? terraceStep(z) : 0;
  // Each water pixel's distance to land (Chebyshev, capped at 4): two passes over the buffer
  // instead of searching around every pixel of open sea
  const shore = shoreScratch(S * S);
  for (let q = 0; q < S * S; q++) shore[q] = water[q] ? 4 : 0;
  for (let y = 1; y < S; y++)
    for (let x = 1, q = y * S + 1; x < S - 1; x++, q++)
      if (shore[q]) {
        const m = Math.min(shore[q - 1], shore[q - S - 1], shore[q - S], shore[q - S + 1]) + 1;
        if (m < shore[q]) shore[q] = m;
      }
  for (let y = S - 2; y >= 0; y--)
    for (let x = S - 2, q = y * S + S - 2; x > 0; x--, q--)
      if (shore[q]) {
        const m = Math.min(shore[q + 1], shore[q + S + 1], shore[q + S], shore[q + S - 1]) + 1;
        if (m < shore[q]) shore[q] = m;
      }

  for (let j = 0; j < art; j++) {
    const bj = j + M;
    const gy = ty * art + j;
    const y = (gy + 0.5) / scale;
    const lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180) / Math.PI;
    const row = (t.north - lat) * t.res;
    const outRow = lat > t.north || lat < south;
    if (month >= 0) ({ winter, season, id: seasonId } = seasonAt(month, lat));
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
        rv &&
        !(rv - 1 === ROAD.Track && z < 16 && ((gx + gy) >> 1) & 1) &&
        !(z >= 15 && bld[p] && (minorWay || rv - 1 === ROAD.Service))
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
        f = inland(p) ? FEAT.Lake : FEAT.Sea;
        const offMap = off[p] === 1;
        // Distance to the nearest land, up to 3 pixels
        const near = shore[p];
        // Nothing OpenStreetMap has on other continents is drawn
        if (!offMap && boat[p]) {
          // A moored boat
          c = BOAT[boat[p] - 1];
          n = (hash(gx, gy) & 7) === 0 ? LIGHTS.window : night(c);
        } else if (!offMap && brg[p] & 1 && !rv) {
          c = PARAPET;
          f = FEAT.Road;
        } else if (!offMap && osm && rcode >= 0 && rcode !== ROAD.Ferry && z >= 10) {
          // A bridge
          c = st.road[rcode];
          f = FEAT.Road;
          n = night(darken(c, 0.7));
        } else if (!offMap && osm && z >= 14 && (lu[p] === LAND.Bridge || lu[p] === LAND.Pier)) {
          // A bridge deck or a pier over the water
          c = deckAt(lu[p], p, gx, gy);
          f = FEAT.Paved;
          n = (hash(gx, gy) & 15) === 0 ? LIGHTS.lamp : night(c);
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
        } else if (inland(p) && terrain && z >= 14) {
          // Close up, inland water is the muted teal it really is: darker by the bank (the quay's
          // shadow), with faint ripples
          c = near === 1 ? INLAND_WATER[2] : near === 2 ? INLAND_WATER[1] : INLAND_WATER[0];
          if (near > 2 && z >= 16 && crest(gx, gy)) c = mix(c, FOAM, 0.12);
        } else if (inland(p)) c = near === 1 ? st.lakeShore : st.lake;
        else if (terrain) {
          // The painted sea (sea.ts): depth bands with contours, shallows, surf and crests
          const d = depth[p];
          const stepDown =
            d > 0 && !offMap && (depth[p - 1] < d || depth[p - S] < d || depth[p + 1] < d || depth[p + S] < d);
          c = seaColour(st, d, stepDown, near, z, gx, gy, lat, offMap);
          if (seaGlint) n = LIGHTS.moon;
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
        const covered = cover !== null && cover[p] !== 0;
        const coast = !covered && (water[p - 1] || water[p + 1] || water[p - S] || water[p + S]);
        const r = id[p + 1];
        const d = id[p + S];
        const border = osmBorders
          ? line[p] === LINE_BORDER
          : !guessed?.[p] && ((r && r !== id[p] && !guessed?.[p + 1]) || (d && d !== id[p] && !guessed?.[p + S]));
        const b = bayer(gx, gy) - 0.5;
        const tcell = terrainAt(t, (lon - t.west) * t.res + b * jitter, row + b * jitter);
        const cls = (tcell / 3) | 0;
        // With real heights the hill shading below does the relief; the classes keep only their tint
        const cell = relief ? cls * 3 + 1 : tcell;
        /** Height of the ground in metres (0 without the elevation data). */
        const hgt = relief ? relief[(j + 1) * (art + 2) + i + 1] : 0;
        // The painted biome colour where the satellite says what grows (terrain style), paler on
        // higher terraces; `paint` is 0 where the old terrain classes paint the land instead
        const bv = bio ? bio[j * art + i] : NO_BIOME;
        const tr = tStep ? terraceAt(relief!, art, i, j, tStep) : 1;
        let paint = bv !== NO_BIOME ? biomeColour(bv, tr >> 2) : 0;
        // At an ecotone the colour is the Oklab blend of the two biomes' colours by the second's
        // share, snapped to quarter steps by ordered dithering, so the land stays a few crisp tones
        // (trees keep their own biome's shades: the memo below is by biome)
        const paint0 = paint;
        const bs = paint && bio ? biomeShare[j * art + i] : 0;
        if (bs) {
          const level = Math.floor((bs / 256) * 4 + bayer(gx, gy));
          if (level > 0) paint = mixOklab(paint, biomeColour(biomes2[j * art + i], tr >> 2), level, 4);
        }
        const lb = paint || st.land[cell];
        const landDark = paint ? darken(lb, 0.84) : st.landDark[cell];
        let treeDark = paint ? darken(paint0, 0.58) : st.treeDark;
        let treeLight = paint ? darken(paint0, 0.75) : st.treeLight;
        const h = hash(gx, gy);
        if (terrain) {
          // Spruce and pine in the north and the mountains, oak and beech below: one or the other
          // per crown, so mixed woods show both
          const con =
            bv === BIOME.Conifer ||
            (bv !== BIOME.Broadleaf &&
              bv !== BIOME.Jungle &&
              bv !== BIOME.Savanna &&
              (hash(Math.floor(gx / 3) + 71, Math.floor(gy / 3) + 13) & 255) / 256 < coniferShare(lat, hgt));
          const leafI =
            !con && season.autumn ? hash(Math.floor(gx / 3) + 17, Math.floor(gy / 3) + 29) % AUTUMN.length : 0;
          // The same few colours over and over (one per biome colour, kind of tree and leaf): once
          // each, forgotten when the season changes from one row to the next
          if (seasonId !== memoSeason) {
            memoSeason = seasonId;
            treeMemo.fill(-1);
          }
          const key = (((paint ? bv * 7 + Math.min(6, tr >> 2) + 1 : 0) * 2 + (con ? 1 : 0)) << 2) + leafI;
          const known = treeMemo[key];
          if (known >= 0) {
            treeDark = memoDark[known];
            treeLight = memoLight[known];
          } else {
            const tint = con ? CONIFER : BROADLEAF;
            treeDark = mix(treeDark, tint[0], con ? 0.4 : 0.28);
            treeLight = mix(treeLight, tint[1], con ? 0.3 : 0.32);
            if (!con && season.autumn) {
              // Autumn: oak, beech and birch turn orange, red and gold, each crown its own
              const leaf = AUTUMN[leafI];
              treeDark = mix(treeDark, darken(leaf, 0.7), season.autumn * 0.55);
              treeLight = mix(treeLight, leaf, season.autumn * 0.6);
            } else if (!con && season.bare) {
              // Winter: bare branches, grey-brown
              treeDark = mix(treeDark, BARE[0], season.bare * 0.6);
              treeLight = mix(treeLight, BARE[1], season.bare * 0.6);
            } else if (!con && season.spring) {
              // Spring: fresh, light leaves
              treeLight = mix(treeLight, SPRING_LEAF, season.spring * 0.4);
            }
            treeMemo[key] = memoDark.length;
            memoDark.push(treeDark);
            memoLight.push(treeLight);
          }
        }
        const tv = town[p];
        const use = lu[p];
        // Casing: the outline beside big roads, and smaller ones as you zoom in
        let casing = -1;
        // Close up in the terrain style, kerbs and pavements take the casings' place
        const street = terrain && z >= 16;
        if (casings && !rv && !street && !covered) {
          const nb = Math.min(road[p - 1] || 99, road[p + 1] || 99, road[p - S] || 99, road[p + S] || 99) - 1;
          if (
            nb < ROAD.Primary ||
            (nb === ROAD.Primary && z >= 11) ||
            (nb === ROAD.Secondary && z >= 11) ||
            (nb === ROAD.Tertiary && z >= 13) ||
            (nb === ROAD.Minor && z >= 15)
          )
            casing = nb;
        }
        const byPool =
          z >= 15 &&
          (osmWater[p - 1] === WATER.Pool ||
            osmWater[p + 1] === WATER.Pool ||
            osmWater[p - S] === WATER.Pool ||
            osmWater[p + S] === WATER.Pool);
        const townEdge =
          use === LAND.Residential ||
          use === LAND.Commercial ||
          use === LAND.Industrial ||
          use === LAND.Civic ||
          use === LAND.Plaza ||
          walk[p] ||
          rv ||
          bld[p] ||
          bld[p - 1] ||
          bld[p + 1];
        if (covered && cover![p] === 2) {
          c = facadeAt(p, gx, h);
          n = facadeNight;
          f = feat(FEAT.Facade, Math.max(1, Math.round((2 * bh[p] * BUILDING_EXAG) / 10 / mPerPx)));
        } else if (coast && byPool) {
          // A swimming pool's stone coping
          c = POOL_EDGE;
          f = FEAT.Paved;
        } else if (coast && terrain && z >= 15 && townEdge) {
          // In town the water meets a stone quay wall, not a beach
          c = QUAY;
          f = FEAT.Paved;
          n = (h & 15) === 0 ? LIGHTS.lamp : night(c);
        } else if (coast && terrain) {
          // The shore: wet sand on low coasts and beaches, dark rock where the land rises
          const beach = use === LAND.Sand || (!osm && hgt < 14 && !tv && !urban[p]);
          // Where the land rises fast from the water: cliffs, streaked pale and dark
          const cliff = !beach && hgt > 25 && z >= 12;
          c = beach
            ? darken(sandAt(lat), 0.86)
            : cliff
              ? (gx + gy * 2) % 4 === 0
                ? CLIFF[1]
                : CLIFF[0]
              : mix(darken(lb, 0.72), 0xff8a96a0, 0.25);
        } else if (coast) c = st.coast;
        else if (border && (z < 9 || !rv)) c = st.border;
        else if (brg[p] & 1 && !rv) {
          // A bridge's parapet
          c = PARAPET;
          f = FEAT.Road;
        } else if (street && trim[p] && !bld[p] && z >= 17) {
          // A fountain, statue, market stall or café table; parasols and awnings a shade darker at
          // their edges, warm under string lights at night
          const v = trim[p];
          c = DECO[v - 1];
          const awning = v >= DECO_PARASOL;
          if (awning && (trim[p + 1] !== v || trim[p + S] !== v)) c = darken(c, 0.8);
          f = v === DECO_WATER || v === DECO_SPRAY ? FEAT.Ground : feat(FEAT.Roof, v === DECO_BRONZE ? 3 : 1);
          n =
            v === DECO_WATER || v === DECO_SPRAY
              ? POOL_NIGHT
              : awning || v === DECO_TABLE
                ? mix(night(c), LAMPLIGHT, 0.45)
                : night(c);
        } else if (street && rail[p] === R_TRAM) {
          c = TRAM_RAIL;
          f = FEAT.Rail;
        } else if (street && rcode >= 0 && rcode !== ROAD.Ferry) {
          // Asphalt (or paving, or dirt), its kerb, its painted lines
          const rc = rcode;
          c =
            rc === ROAD.Path && cyc[p]
              ? cycleRed
                ? (h & 7) === 0
                  ? darken(CYCLE_RED, 0.9)
                  : CYCLE_RED
                : ASPHALT[2]
              : rc === ROAD.Path
                ? use === LAND.Park || use === LAND.Wood || use === LAND.Grass || !use
                  ? (h & 15) === 0
                    ? darken(GRAVEL, 0.92)
                    : GRAVEL
                  : PAVEMENT[0]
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
          n = mark[p] ? night(darken(c, 0.8)) : night(darken(c, 0.6));
          if (rc <= ROAD.Trunk && !lamp[p]) n = mark[p] ? LIGHTS.trunk : night(darken(c, 0.7));
        } else if (rcode >= 0 && rcode !== ROAD.Ferry) {
          const rc = rcode;
          // Zoomed out, roads sit a little into the land rather than on top of it
          // Roads by rank: zoomed out the main ones sit a little into the land, the minor ones a
          // lot (thin and quiet, but still there)
          const major = rc === ROAD.Motorway || rc === ROAD.Trunk;
          const blend = !terrain ? 0 : major ? (z < 9 ? 0.3 : 0) : z < 12 ? 0.45 : z < 14 ? 0.2 : 0;
          c = blend ? mix(st.road[rc], lb, blend) : st.road[rc];
          f = FEAT.Road;
          n =
            // Seen from afar only the motorways are threads of light under the cities' glow
            rc === ROAD.Motorway
              ? z < 7
                ? LIGHTS.primary
                : z < 10
                  ? LIGHTS.motorwayFar
                  : LIGHTS.motorway
              : rc === ROAD.Trunk
                ? z < 7
                  ? night(darken(c, 0.8))
                  : z < 10
                    ? LIGHTS.primary
                    : LIGHTS.trunk
                : (rc === ROAD.Primary || rc === ROAD.Secondary) && z >= 7
                  ? LIGHTS.primary
                  : rc <= ROAD.Minor || rc === ROAD.Tertiary
                    ? z < 13 && (gx & 7) === 0 && (gy & 7) === 0
                      ? LIGHTS.lamp
                      : night(darken(c, 0.6))
                    : night(darken(c, 0.6));
        } else if (casing >= 0) {
          c = st.casing[casing];
          f = FEAT.Road;
        } else if (street && furn[p] && !bld[p]) {
          // A bin, bench, postbox, bus shelter or kiosk, its edge darker
          c = FURN[furn[p] - 1];
          if (furn[p + 1] !== furn[p] || furn[p + S] !== furn[p]) c = darken(c, 0.72);
          f = FEAT.Paved;
        } else if (street && walk[p] && !bld[p]) {
          // Pavement slabs, and a lamp post every so often
          const slab = Math.max(1, Math.round(0.6 / mPerPx));
          c = PAVEMENT[(Math.floor(gx / slab) + Math.floor(gy / slab)) & 1];
          f = FEAT.Paved;
        } else if (wagon[p]) {
          // A freight wagon standing in the yard
          c = WAGON[wagon[p] - 1];
          if (wagon[p + 1] !== wagon[p] || wagon[p + S] !== wagon[p]) c = darken(c, 0.75);
          f = FEAT.Rail;
        } else if (rail[p]) {
          // Close up a real track; further out sleepers and rails as a pattern (trams: one grey rail)
          c = rail[p] >= R_BED ? trackColour(rail[p], h) : rail[p] === 2 ? st.rail[0] : st.rail[((gx + gy) >> 1) & 1];
          // Until they can be drawn as real track, railways sit back into the land
          if (rail[p] < R_BED && terrain && z < 13) c = mix(c, lb, z < 10 ? 0.55 : 0.35);
          f = FEAT.Rail;
        } else if (line[p] === LINE_RIVER) {
          c = terrain && z >= 14 ? INLAND_WATER[0] : st.river;
          f = FEAT.River;
        } else if (tv >= T_NAVE_LIT) {
          // A village church
          const ch = hash(Math.floor(gx / 16), Math.floor(gy / 16));
          c =
            tv === T_NAVE_LIT
              ? NAVE[0]
              : tv === T_NAVE
                ? NAVE[1]
                : tv === T_TOWER
                  ? SPIRE[ch & 1]
                  : tv === T_CROSS
                    ? CROSS_GOLD
                    : darken(lb, 0.7);
          if (tv !== T_CHURCH_SHADOW) f = feat(FEAT.Roof, tv === T_TOWER || tv === T_CROSS ? HOUSE_H * 3 : HOUSE_H + 2);
          // Floodlit at night
          n = tv === T_CROSS ? LIGHTS.bright : tv === T_TOWER ? mix(night(c), LAMPLIGHT, 0.55) : night(c);
        } else if (bld[p]) {
          // A real building: roof by its height and use, the south and east edges in shadow
          const id8 = bld[p];
          const hm = bh[p] / 10;
          const hb = hash(seedOf(id8) + 17, 91);
          // Flat if tall, industrial or commercial, or simply big (terminals, halls, malls)
          let flat =
            hm > 16 ||
            use === LAND.Industrial ||
            use === LAND.Commercial ||
            use === LAND.Civic ||
            synthFlat(id8) ||
            (id8 <= nOsm && flatRegion(hb, hm));
          if (!flat && idsExact && id8 <= nOsm) {
            const fb = osm!.building.featBox;
            const k = (id8 - 1) * 4;
            const m = kmPerUnit(lat) * 1000;
            flat = (fb[k + 2] - fb[k]) * (fb[k + 3] - fb[k + 1]) * m * m > 2500;
          }
          // The roof as mapped, where Overture knows it: its shape, then its colour or material
          const roofW = id8 <= nOsm ? (osm!.building.more?.[id8 - 1] ?? 0) : 0;
          const roofMat = (roofW >> 3) & 15;
          if (roofW & 7) flat = (roofW & 7) === ROOF_SHAPE.Flat;
          // One regional roof tone at mid zoom (a hint of variety), every roof its own from zoom 16
          // (laid-out buildings take their district's colour, so an estate reads as one)
          const tone = id8 > nOsm ? synth.tone[id8 - 1 - nOsm] : hb;
          c = flat
            ? st.roofFlat[tone & 1]
            : terrain
              ? z >= 14
                ? look.roofs[tone % 3]
                : mix(look.roofs[0], look.roofs[tone % 3], 0.6)
              : hb % 3 === 0
                ? st.roofLight
                : st.roof;
          // (toned down a little: "red" in OSM is a tiled roof, not a fire engine)
          if (roofW >>> 16) c = mix(from565(roofW >>> 16), ROOF_FLAT[0], 0.45);
          else if (roofMat && roofMat !== ROOF_MAT.Glass) c = ROOF_MAT_COLOUR[roofMat];
          // Big low buildings out among the fields are glasshouses (OSM rarely says which)
          let glass = use === LAND.Greenhouse || roofMat === ROOF_MAT.Glass;
          if (!glass && hm <= 8 && (!use || use === LAND.Farmland) && idsExact && id8 <= nOsm) {
            // On farmland a big low building is a glasshouse; with no land use at all it must be
            // very big (sports halls and warehouses on grass are not)
            const fb = osm!.building.featBox;
            const k = (id8 - 1) * 4;
            const m = kmPerUnit(lat) * 1000;
            const area = (fb[k + 2] - fb[k]) * (fb[k + 3] - fb[k + 1]) * m * m;
            glass = area > (use === LAND.Farmland ? 2500 : 9000);
          }
          // (a raised roof keeps the patterns of its footprint, so they stay put as it rises)
          const rz = rise ? rise[p] : 0;
          if (glass) {
            const gy2 = gy + rz;
            const pane = Math.max(2, Math.round(3.2 / mRef));
            const glare = (hash(Math.floor(gx / (pane * 5)), Math.floor(gy2 / (pane * 3))) & 3) === 0;
            c = gx % pane === 0 || gy2 % (pane * 2) === 0 ? GLASS_FRAME : glare ? GLASS_GLARE : GLASS_PANE;
            if (bld[p + 1] !== id8 || bld[p + S] !== id8) c = darken(c, 0.8);
          } else if (roofDetail) c = roofAt(id8, hb, flat, c, bi, bj + rz, p, gx, gy + rz, h);
          else {
            // Further out a roof is a few pixels: lit on its north-west side and shaded on the
            // south-east, so even a house two pixels wide reads as a little gable (one pixel
            // wide keeps its plain colour rather than turning grey)
            const e = bld[p + 1] !== id8;
            const w = bld[p - 1] !== id8;
            const s2 = bld[p + S] !== id8;
            const nn = bld[p - S] !== id8;
            if ((e && !w) || (s2 && !nn)) c = darken(c, flat ? 0.86 : 0.8);
            else if ((w && !e) || (nn && !s2)) c = mix(c, 0xffffffff, flat ? 0.1 : 0.16);
          }
          f = feat(FEAT.Roof, Math.max(1, Math.round((2 * hm * BUILDING_EXAG) / mPerPx)));
          // At night: further out a scatter of lit windows; close up the light shows where the
          // windows are, at the walls (the building's edge) and in skylights, not across the roof
          if (z >= 16) {
            // (a raised roof's windows are on its wall below it instead)
            const edge =
              rz < 2 && (bld[p + 1] !== id8 || bld[p - 1] !== id8 || bld[p + S] !== id8 || bld[p - S] !== id8);
            // (one window in four along the walls: a dense old town would otherwise glow solid)
            n = edge
              ? (h & 3) === 0
                ? LIGHTS.window
                : night(c)
              : c === GLASS
                ? (h & 1) === 0
                  ? LIGHTS.mid
                  : night(c)
                : night(c);
          } else n = (h & 15) === 0 ? LIGHTS.window : night(c);
          // A red light on each corner of the highest roofs
          // (at the corners of its frame: a rotated roof's stepped edges are not corners)
          if (hm >= 90 && z >= 15 && roofDetail) {
            const fr = frameOf(id8);
            const dx = bi + 0.5 - fr.cx;
            const dy = bj + rz + 0.5 - fr.cy;
            const a = dx * fr.ax + dy * fr.ay;
            const b = -dx * fr.ay + dy * fr.ax;
            if (fr.half - Math.abs(a) < 1.5 && Math.max(1, fr.width) - Math.abs(b) < 1.5) n = BEACON;
          }
          // Grow lights: glasshouses glow orange through the night
          if (glass) n = (h & 3) === 0 ? LIGHTS.mid : mix(night(c), LIGHTS.dim, 0.45);
        } else if (use || lotPave[p]) {
          const lc = st.landUse[use];
          if (lotPave[p] && !bld[p] && !rv) {
            // A bay along a real aisle (laid out with the roads), on any land: asphalt, its paint
            // and its car
            f = FEAT.Paved;
            c = (h & 31) === 0 ? darken(ASPHALT[2], 0.92) : ASPHALT[2];
            if (car[p]) {
              c = car[p] === CAR_GLASS ? GLASS : PARKED[car[p] - 1];
              f = feat(FEAT.Roof, 1);
            } else if (mark[p]) c = PAINT;
          } else if (trees && (use === LAND.Wood || use === LAND.Park)) {
            // Close up, every tree its own crown: a closed canopy in woods, scattered over a lawn in parks
            const dense = use === LAND.Wood;
            const ground = dense ? darken(lb, 0.6) : paint ? mix(lb, lc, 0.45) : lc;
            const t = dense
              ? treeAt(gx, gy, 6.5 / mRef, 0.93, 2.1 / mRef, 3.4 / mRef, 11)
              : treeAt(gx, gy, 16 / mRef, 0.55, 3 / mRef, 5.5 / mRef, 23);
            if (t === 1) {
              c = crown(treeDark, treeLight, h);
              f = feat(FEAT.Tree, 4);
            } else c = t === 2 ? darken(ground, 0.72) : ground;
          } else if ((use === LAND.Wood || use === LAND.Park) && z < 12) {
            // Further out, woods and parks are flat colour: the satellite already shows their shape
            c = use === LAND.Wood ? mix(treeDark, lb, 0.55) : paint ? mix(lb, lc, 0.4) : lc;
          } else if (use === LAND.Wood || use === LAND.Park) {
            // Woods: a canopy of round crowns of every size, each with its shadow; parks: lawns
            // with trees here and there
            const dense = use === LAND.Wood;
            const ground = dense ? darken(paint ? lb : lc, 0.8) : paint ? mix(lb, lc, 0.45) : lc;
            const t = canopyAt(gx, gy, dense ? 0.92 : 0.22, 5);
            if (t === 1) {
              c = crown(treeDark, treeLight, h);
              f = feat(FEAT.Tree, 3 + (h & 3));
            } else c = t === 2 && terrain ? darken(ground, 0.78) : ground;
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
            let fill = paint ? mix(lb, FIELD_TINTS[type], z < 12 ? 0.1 : 0.16) : st.fields.fill[type][cell];
            // The farming year: gold grain at harvest, bare brown earth through the winter
            if (season.harvest && type === 0) fill = mix(fill, FIELD_TINTS[0], season.harvest * 0.3);
            if (season.ploughed && type !== 1) fill = mix(fill, FIELD_TINTS[1], season.ploughed * 0.35);
            if (z < 12) {
              // A quiet patchwork of fields: one tint each, no hedges or furrows yet
              c = fill;
            } else if (trees) {
              // Close up: hedgerows at their real width with trees in them, crop rows and tramlines
              const lxp = (gx + (((fy & 1) * 8) << pz)) % (16 << pz);
              const lyp = gy % (12 << pz);
              const hw = Math.max(1, 3 / mRef);
              const across = (fh >> 4) & 1 ? lxp : lyp;
              const rowP = Math.max(2, Math.round(0.75 / mRef));
              // Harvest time: round bales of straw in rows on some cut fields, each with its shadow
              const baleCell = 14 / mRef;
              const bx = (((lxp % baleCell) + baleCell) % baleCell) - baleCell / 2;
              const by = (((lyp % baleCell) + baleCell) % baleCell) - baleCell / 2;
              const baleR = 0.8 / mRef;
              const bales = season.harvest > 0.3 && type === 0 && ((fh >> 6) & 3) === 0 && z >= 17;
              if (bales && lxp >= hw && lyp >= hw && bx * bx + by * by <= baleR * baleR) {
                c = bx + by < -baleR * 0.4 ? BALE[1] : BALE[0];
                f = feat(FEAT.Hedge, 2);
              } else if (bales && (bx - baleR * 0.6) ** 2 + (by - baleR * 0.6) ** 2 <= baleR * baleR) {
                c = darken(fill, 0.75);
              } else if (lxp < hw || lyp < hw) {
                const t = treeAt(gx, gy, 9 / mRef, 0.7, 2 / mRef, 3.6 / mRef, 41);
                c = t === 1 ? crown(treeDark, treeLight, h) : (h & 3) === 0 ? treeLight : treeDark;
                f = feat(FEAT.Hedge, 2);
              } else if (Math.floor(across * mRef) % 18 === 0 && type !== 1) c = darken(fill, 0.8);
              else if (across % rowP < rowP / 2)
                c = type === 2 ? darken(mix(fill, FIELD_TINTS[1], 0.5), 0.9) : darken(fill, 0.92);
              else c = fill;
            } else if (
              pz < 3 &&
              ((lx === 0 && (gx & ((1 << pz) - 1)) === 0) || (ly === 0 && (gy & ((1 << pz) - 1)) === 0))
            ) {
              c = darken(fill, 0.88);
              f = feat(FEAT.Hedge, 1);
            } else if (z >= 14 && type !== 2 && furrow((fh >> 4) & 1 ? gx : gy)) c = darken(fill, 0.96);
            else c = fill;
          } else if (use === LAND.Residential && !buildings && terrain && z >= TOWN_ZOOM) {
            // Villages and suburbs before the real footprints arrive: little gabled houses in the
            // region's roof colours, a wall with its windows, gardens and trees, fronting the streets
            let garden = paint ? mix(lb, GARDEN, 0.4) : mix(lc, GARDEN, 0.3);
            // Where the footprint says the ground is well built over, more paving and yards than lawn:
            // the city reads as a city from above, not as fields with a house here and there
            if (built) garden = yardGround(garden, Math.max(yardShare(p), Math.min(0.6, (builtAt(p) / 255) * 0.9)));
            let v = houseAt(gx, gy, z);
            // As densely as the footprint says the ground is built over (OSM's housing areas take in
            // gardens and fields too)
            if (built && v !== 0 && v !== 5 && houseHash > Math.max(70, builtAt(p))) v = 0;
            const rt = look.roofs[houseRoof];
            if (v === 1 || v === 2) {
              c = v === 1 ? mix(rt, 0xffffffff, 0.16) : darken(rt, 0.78);
              f = feat(FEAT.Roof, HOUSE_H);
              n = night(c);
            } else if (v === 3) {
              c = look.walls;
              f = feat(FEAT.Facade, HOUSE_H);
              // One window in four lit: rows of houses twinkle without running together into a band
              n = (h & 3) === 0 ? LIGHTS.window : night(c);
            } else if (v === 5) {
              c = (h & 3) === 0 ? treeLight : treeDark;
              f = feat(FEAT.Tree, 3);
            } else {
              c = v === 4 ? darken(garden, 0.72) : garden;
              n = (h & 63) === 0 ? LIGHTS.lamp : night(c);
            }
          } else if (use === LAND.Residential && !buildings) {
            // Housing before the real footprints arrive (map style, or zoomed out): a calm
            // built-up tint, with blocks of roofs just hinted at closer in
            const ground = paint ? mix(lb, lc, 0.6) : lc;
            const roofTint = mix(ground, terrain ? look.roofs[0] : st.roof, 0.3);
            const block =
              z >= 11 && (gx & 3) !== 3 && (gy & 3) !== 3 && (hash((gx >> 2) + 911, (gy >> 2) + 353) & 255) < 150;
            c = block ? roofTint : ground;
            if (block) f = feat(FEAT.Roof, HOUSE_H);
            n = block ? ((h & 7) === 0 ? LIGHTS.window : night(c)) : (h & 31) === 0 ? LIGHTS.lamp : night(c);
          } else if ((use === LAND.Industrial || use === LAND.Commercial) && !buildings) {
            // Big flat-roofed sheds and shops between yards
            const bx = Math.floor(gx / 8);
            const by = Math.floor(gy / 6);
            const bh8 = hash(bx + 55, by + 21);
            const yard = gx % 8 === 0 || gy % 6 === 0 || (bh8 & 3) === 0 || z < 11;
            c = yard ? mix(lc, lb, 0.3) : mix(st.roofFlat[bh8 & 1], lc, 0.4);
            if (!yard) {
              f = feat(FEAT.Urban, 3 + ((bh8 >>> 2) % 4));
              n = (h & 7) === 0 ? LIGHTS.window : night(c);
            } else n = (h & 31) === 0 ? LIGHTS.lamp : night(c);
          } else if (use === LAND.Cemetery && trees) {
            // Rows of graves (a stone at the head of each plot) between the real paths, a few trees
            const plotW = Math.max(3, Math.round(2.4 / mRef));
            const plotH = Math.max(3, Math.round(3.2 / mRef));
            const lx = gx % plotW;
            const ly = gy % plotH;
            const row = Math.floor(gy / plotH);
            const ground = mix(GARDEN, lc, 0.4);
            const t = treeAt(gx, gy, 18 / mRef, 0.35, 2.4 / mRef, 3.6 / mRef, 83);
            if (t === 1) {
              c = crown(treeDark, treeLight, h);
              f = feat(FEAT.Tree, 4);
            } else if (ly < Math.max(1, plotH * 0.25) && lx > 0 && lx < plotW - 1)
              c = GRAVE[(hash(Math.floor(gx / plotW), row) >>> 3) % 2];
            else if (ly < plotH * 0.8 && lx > 0 && lx < plotW - 1 && (hash(Math.floor(gx / plotW) + 5, row) & 3) === 0)
              c = darken(ground, 0.85); // a planted grave
            else c = t === 2 ? darken(ground, 0.75) : ground;
          } else if (use === LAND.Cemetery) {
            c = gx % 3 === 0 && gy % 2 === 0 ? st.roofFlat[1] : paint ? mix(lb, lc, 0.5) : lc;
          } else if (use === LAND.Sport || use === LAND.Track) {
            const edge = lu[p - 1] !== use || lu[p + 1] !== use || lu[p - S] !== use || lu[p + S] !== use;
            // Close up: mown stripes, the pitch's own lines and surface; further out just its edge
            const stripe = z >= 17 && Math.floor(gy / Math.max(2, 5 / mRef)) & 1;
            const pv = pitch[p];
            c =
              pv === 1
                ? PAINT
                : pv === 2
                  ? COURT[0]
                  : pv === 3
                    ? COURT[1]
                    : pv === 15
                      ? darken(lc, 0.84)
                      : pv >= 5 && SPORT_FILL[pv]
                        ? SPORT_FILL[pv]
                        : use === LAND.Track
                          ? TARTAN
                          : edge && z >= 14 && z < 16
                            ? 0xffffffff
                            : stripe
                              ? darken(lc, 0.93)
                              : lc;
          } else if (use === LAND.Wetland) {
            c = (h & 7) === 0 ? st.river : paint ? mix(lb, lc, 0.5) : lc;
          } else if (use === LAND.Military) {
            c = (gx + gy) % 6 === 0 ? darken(lc, 0.85) : lc;
          } else if (use === LAND.Quarry || use === LAND.Rock) {
            c = (gy + (gx >> 2)) % 5 === 0 ? darken(lc, 0.85) : h % 7 === 0 ? mix(lc, 0xffffffff, 0.15) : lc;
          } else if (use === LAND.Ice) {
            c = (h & 7) === 0 ? st.iceShade : st.ice;
            f = FEAT.Ice;
          } else if (use === LAND.Runway) {
            // Close up the painted markings; further out a hint of them
            c =
              pitch[p] === 1
                ? PAINT
                : z < 14 && ((gx + gy) >> 2) % 3 === 0 && h % 3 === 0
                  ? 0xffffffff
                  : (h & 15) === 0
                    ? darken(lc, 0.92)
                    : lc;
            f = FEAT.Road;
            n = (h & 15) === 0 ? LIGHTS.bright : night(c);
          } else if (use === LAND.Taxiway || use === LAND.Apron) {
            // Yellow taxi lines, and the parked planes with their shadows
            const pv = plane[p];
            const shadowed = !pv && plane[p - 3 * (S + 1)];
            c =
              pv === 1 ? PLANE[0] : pv === 2 ? PLANE[1] : pitch[p] === 4 ? TAXI_LINE : shadowed ? darken(lc, 0.75) : lc;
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
            const ground = trees ? mix(GRASS, lb, 0.4) : mix(lb, lc, 0.5);
            if (inCrown) {
              treeU = dx / r;
              treeV = dy / r;
              c = crown(darken(treeDark, 1.08), treeLight, h);
              // Spring blossom on the fruit trees
              if (season.spring && (h & 3) !== 0) c = mix(c, BLOSSOM[(h >> 2) & 1], season.spring * 0.75);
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
            // On a slope the rows follow the contours (across the slope), as they are planted
            let along = gx;
            if (relief) {
              const q = (j + 1) * (art + 2) + i + 1;
              const sx = relief[q + 1] - relief[q - 1];
              const sy = relief[q + art + 2] - relief[q - art - 2];
              const len = Math.hypot(sx, sy);
              if (len > 0.2) along = (gx * sx + gy * sy) / len;
            }
            const vine = ((along % rowP) + rowP) % rowP < Math.max(1, rowP * 0.45);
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
          } else if (use === LAND.Golf) {
            // A golf course: mown fairways winding through darker rough, round greens, sand bunkers
            const fair = Math.sin(gx * 0.045 + Math.sin(gy * 0.03) * 2) + Math.sin(gy * 0.052 + gx * 0.012);
            const rough = paint ? mix(lb, lc, 0.4) : darken(lc, 0.85);
            const cell = Math.max(6, 60 / mRef);
            const cx = Math.floor(gx / cell);
            const cy = Math.floor(gy / cell);
            const gh = hash(cx + 101, cy + 7);
            const ux = gx - (cx + 0.5) * cell;
            const uy = gy - (cy + 0.5) * cell;
            const greenR = Math.max(2, 14 / mRef);
            const bunkerR = Math.max(1.5, 6 / mRef);
            if ((gh & 3) === 0 && ux * ux + uy * uy < greenR * greenR) c = GOLF_GREEN;
            else if ((gh & 3) === 0 && (ux - greenR * 1.3) ** 2 + (uy + greenR * 0.6) ** 2 < bunkerR * bunkerR)
              c = sandAt(lat);
            else if (fair > 0.6)
              c = Math.floor(gy / Math.max(2, 8 / mRef)) & 1 ? mix(GOLF_FAIRWAY, lb, 0.2) : GOLF_FAIRWAY;
            else {
              const t = trees ? treeAt(gx, gy, 20 / mRef, 0.25, 2.5 / mRef, 4.2 / mRef, 77) : 0;
              c = t === 1 ? crown(treeDark, treeLight, h) : t === 2 ? darken(rough, 0.75) : rough;
            }
          } else if (use === LAND.Playground) {
            // A playground: soft rubber ground, a sandpit and the climbing frames
            const cell = Math.max(5, 9 / mRef);
            const cx = Math.floor(gx / cell);
            const cy = Math.floor(gy / cell);
            const ph = hash(cx + 13, cy + 41);
            const ux = gx - (cx + 0.5) * cell;
            const uy = gy - (cy + 0.5) * cell;
            const r = cell * 0.3;
            c = lc;
            if (z >= 16) {
              if ((ph & 3) === 0 && ux * ux + uy * uy < r * r) c = sandAt(lat);
              else if ((ph & 3) === 1 && Math.abs(ux) < r && Math.abs(uy) < r * 0.4) c = PLAY[(ph >>> 3) % PLAY.length];
              else if ((ph & 3) === 2 && (Math.abs(ux) < 1 || Math.abs(uy) < 1) && Math.abs(ux) < r && Math.abs(uy) < r)
                c = PLAY[(ph >>> 5) % PLAY.length];
            }
          } else if (use === LAND.Plaza) {
            // A town square: stone slabs close up, flat paving further out
            const slab = Math.max(2, Math.round(1.2 / mRef));
            c =
              z >= 17 && (gx % slab === 0 || gy % slab === 0)
                ? darken(lc, 0.92)
                : (h & 31) === 0
                  ? darken(lc, 0.95)
                  : lc;
            f = FEAT.Paved;
            n = (h & 15) === 0 ? LIGHTS.lamp : mix(night(c), LIGHTS.lamp, 0.12);
          } else if (use === LAND.Platform) {
            // A station platform: concrete with a yellow safety line along its edge
            const edge = lu[p - 1] !== use || lu[p + 1] !== use || lu[p - S] !== use || lu[p + S] !== use;
            c = edge && z >= 16 ? PLATFORM_EDGE : lc;
            f = FEAT.Paved;
            n = (h & 7) === 0 ? LIGHTS.bright : mix(night(c), LIGHTS.lamp, 0.2);
          } else if (use === LAND.Pier || use === LAND.Bridge) {
            c = deckAt(use, p, gx, gy);
            f = FEAT.Paved;
          } else if (use === LAND.Scrub && terrain) {
            // Bushes on rough ground, each with its shadow
            const ground = paint ? mix(lb, lc, 0.5) : lc;
            const t =
              z >= 16 ? treeAt(gx, gy, 3.2 / mRef, 0.42, 0.7 / mRef, 1.5 / mRef, 31) : canopyAt(gx, gy, 0.3, 31);
            if (t === 1) {
              c = crown(mix(treeDark, ground, 0.3), mix(treeLight, ground, 0.3), h);
              f = feat(FEAT.Tree, 1);
            } else c = t === 2 ? darken(ground, 0.8) : (h & 15) === 0 ? darken(ground, 0.9) : ground;
          } else if (use === LAND.Flowerbed && terrain) {
            // Dark soil planted with flowers in drifts of one colour
            const drift = FLOWERS[(hash(Math.floor(gx / 6), Math.floor(gy / 4)) >>> 4) % FLOWERS.length];
            const k = hash(gx >> 1, gy >> 1);
            c =
              z >= 16
                ? ((gx + gy) & 1) === 0 && (k & 3) !== 0
                  ? drift
                  : k & 1
                    ? mix(treeLight, FLOWER_SOIL, 0.35)
                    : FLOWER_SOIL
                : mix(drift, lc, 0.55);
          } else if (use === LAND.Hedge && terrain) {
            // Clipped shrubs: dense leaves, shaded on their south-east side
            const shadeEdge = lu[p + S] !== use || lu[p + 1] !== use;
            c = shadeEdge ? darken(treeDark, 0.8) : (h & 3) === 0 ? treeDark : mix(treeDark, treeLight, 0.45);
            f = feat(FEAT.Hedge, 1);
          } else if (use === LAND.Meadow && terrain) {
            // Long grass in soft swathes, wild flowers here and there close up
            const ground = paint ? mix(lb, lc, 0.4) : lc;
            const sw = vnoise(gx * 0.05, gy * 0.05, 41);
            c = sw > 0.25 ? mix(ground, MEADOW_PALE, 0.25) : sw < -0.3 ? darken(ground, 0.92) : ground;
            if (z >= 16 && (h & 63) === 0) c = MEADOW_FLOWERS[(h >>> 6) % MEADOW_FLOWERS.length];
          } else if (use === LAND.Saltpan && terrain) {
            // Salt pans: a grid of shallow pools behind low dykes, from white crust to pink brine
            const cell = Math.max(4, Math.round(22 / mRef));
            const dk = Math.max(1, Math.round(1.6 / mRef));
            const dyke = gx % cell < dk || gy % cell < dk;
            c = dyke ? SALT[0] : SALT[1 + (hash(Math.floor(gx / cell), Math.floor(gy / cell)) % (SALT.length - 1))];
            if (!dyke && (h & 31) === 0) c = mix(c, 0xffffffff, 0.3);
          } else if (use === LAND.Mudflat && terrain) {
            // Mud the tide leaves: wet sheen and the channels it drains by
            const ch = vnoise(gx * 0.08, gy * 0.03, 47) + vnoise(gx * 0.21, gy * 0.21, 53) * 0.4;
            c = ch < -0.35 ? MUD[2] : ch < -0.2 ? MUD[1] : (h & 31) === 0 ? mix(MUD[0], 0xffffffff, 0.25) : MUD[0];
          } else if (use === LAND.Sand && terrain) {
            // Beaches and dunes: pale sand with a darker grain here and there
            const sand = sandAt(lat);
            c = (h & 15) === 0 ? darken(sand, 0.92) : (h & 31) === 1 ? mix(sand, 0xffffffff, 0.3) : sand;
            if (z >= 17 && lat < 46.5) {
              // Southern beaches near the water: rows of parasols, each with its shadow
              const reach = 30 / mPerPx;
              const nearWater =
                water[p + Math.min(M, Math.round(reach)) * S] ||
                water[p - Math.min(M, Math.round(reach)) * S] ||
                water[p + Math.min(M, Math.round(reach))] ||
                water[p - Math.min(M, Math.round(reach))];
              if (nearWater) {
                const cell = Math.max(4, 5 / mRef);
                const cx = Math.floor(gx / cell);
                const cy = Math.floor(gy / cell);
                const ph = hash(cx + 7, cy + 19);
                const r = Math.max(1, 1.3 / mRef);
                const ux = gx - (cx + 0.5) * cell;
                const uy = gy - (cy + 0.5) * cell;
                if ((ph & 3) !== 0) {
                  if (ux * ux + uy * uy <= r * r) c = PARASOLS[ph % PARASOLS.length];
                  else if ((ux - r * 0.7) ** 2 + (uy - r * 0.7) ** 2 <= r * r) c = darken(sand, 0.8);
                }
              }
            }
          } else if (trees && (use === LAND.Grass || use === LAND.Residential || use === LAND.Cemetery)) {
            // Lawns and gardens, with trees
            const yk = use === LAND.Residential ? yardShare(p) : 0;
            const ground = yardGround(mix(use === LAND.Grass ? GRASS : GARDEN, paint ? lb : lc, 0.35), yk);
            // (a built-up yard has a tree only here and there)
            const t =
              use === LAND.Grass
                ? treeAt(gx, gy, 28 / mRef, 0.25, 2.5 / mRef, 4.5 / mRef, 57, palms)
                : treeAt(gx, gy, 12 / mRef, 0.4 * (1 - yk * 0.8), 1.8 / mRef, 3.4 / mRef, 61, palms);
            c =
              t === 1
                ? treePalm
                  ? crown(PALM[0], PALM[1], h)
                  : crown(treeDark, treeLight, h)
                : t === 2
                  ? darken(ground, 0.72)
                  : ground;
            if (t === 1) f = feat(FEAT.Tree, 4);
            if (use === LAND.Residential) {
              const y = yardAt(gx, gy, p);
              if (y) {
                c = y;
                f = y === POOL[0] || y === POOL[1] || y === POOL_EDGE ? FEAT.Ground : feat(FEAT.Roof, 2);
                // Pools glow turquoise at night, lit from below
                if (y === POOL[0] || y === POOL[1]) n = POOL_NIGHT;
              }
            }
          } else if (use === LAND.Grass) c = paint ? mix(lb, lc, 0.35) : lc;
          else if (use === LAND.Civic && trees) {
            // School and hospital grounds: asphalt yards with a painted court here and there, lawns
            const cell = Math.max(8, 30 / mRef);
            const cx = Math.floor(gx / cell);
            const cy = Math.floor(gy / cell);
            const yh = hash(cx + 211, cy + 5);
            const yard = (yh & 3) < 2;
            const ux = gx - cx * cell;
            const uy = gy - cy * cell;
            const inset = cell * 0.15;
            const court =
              yard &&
              (yh & 4) !== 0 &&
              ux > inset &&
              uy > inset * 1.6 &&
              ux < cell - inset &&
              uy < cell - inset * 1.6 &&
              (Math.abs(ux - inset) < 1 ||
                Math.abs(ux - (cell - inset)) < 1 ||
                Math.abs(uy - inset * 1.6) < 1 ||
                Math.abs(uy - (cell - inset * 1.6)) < 1 ||
                Math.abs(ux - cell / 2) < 0.6);
            c = court ? PAINT : yard ? SCHOOLYARD : mix(GARDEN, lc, 0.3);
          } else if (use === LAND.Industrial && trees && !bld[p] && portside(p)) {
            // A container yard by the water: stacks in rows, aisles for the straddle carriers
            const rowH = Math.max(3, 3 / mRef);
            const boxW = Math.max(4, 12.2 / mRef);
            const row = Math.floor(gy / rowH);
            const aisle = row % 4 === 3 || gx % Math.round(boxW * 6) < Math.max(2, 4 / mRef);
            const ch = hash(Math.floor(gx / boxW) + row * 31, row);
            c = aisle || (ch & 7) === 0 ? mix(lc, lb, 0.3) : CONTAINERS[ch % CONTAINERS.length];
            if (!aisle && (gy % rowH === 0 || gx % Math.round(boxW) === 0)) c = darken(c, 0.78);
          } else if ((use === LAND.Industrial || use === LAND.Commercial) && terrain && z >= 17 && !bld[p]) {
            // Car parks and yards between the sheds and shops: painted bays with cars in them, lorry
            // trailers and pallet stacks in industrial yards, a concrete apron along the walls
            const mod = (a: number, b: number) => ((a % b) + b) % b;
            const k = Math.min(M, Math.round(3 / mPerPx));
            const byWall = bld[p - k] || bld[p + k] || bld[p - k * S] || bld[p + k * S];
            const block = 48 / mRef;
            const bh8 = hash(Math.floor(gx / block) + 401, Math.floor(gy / block) + 77);
            const lot = use === LAND.Commercial ? (bh8 & 7) < 6 : (bh8 & 7) < 3;
            f = FEAT.Paved;
            if (lotPave[p]) {
              // A bay along a real aisle (laid out with the roads): asphalt, its paint and its car
              c = (h & 31) === 0 ? darken(ASPHALT[2], 0.92) : ASPHALT[2];
              if (car[p]) {
                c = car[p] === CAR_GLASS ? GLASS : PARKED[car[p] - 1];
                f = feat(FEAT.Roof, 1);
              } else if (mark[p]) c = PAINT;
            } else if (byWall) c = (h & 15) === 0 ? darken(APRON_CONCRETE, 0.93) : APRON_CONCRETE;
            else if (lot && aisleCell[Math.floor(i / AISLE_CELL) + Math.floor(j / AISLE_CELL) * aisleCols]) {
              // A lot with real aisles, away from their bays: plain asphalt
              c = (h & 31) === 0 ? darken(ASPHALT[2], 0.92) : ASPHALT[2];
            } else if (lot) {
              // Rows of 5 m bays either side of a 6 m aisle, each bay 2.5 m wide
              const period = 16 / mRef;
              const v = mod(gy, period);
              const bay = 5 / mRef;
              const bayW = 2.5 / mRef;
              const u = mod(gx, bayW);
              c = (h & 31) === 0 ? darken(ASPHALT[2], 0.92) : ASPHALT[2];
              if (v < bay || v >= period - bay) {
                const back = v < bay ? v : period - v; // from the back of the bay
                const ch = hash(Math.floor(gx / bayW) + 3, Math.floor(gy / period) * 2 + (v < bay ? 0 : 1) + 911);
                const edge = 0.35 / mRef;
                if (u < Math.max(1, 0.12 / mRef)) c = PAINT;
                else if ((ch & 3) !== 0 && u > edge && u < bayW - edge && back > 0.4 / mRef && back < 4.5 / mRef) {
                  // A parked car, nose to the aisle: the windscreen and rear window across it
                  const glass =
                    u > edge + 0.25 / mRef &&
                    u < bayW - edge - 0.25 / mRef &&
                    ((back > 3 / mRef && back < 3.45 / mRef) || (back > 0.85 / mRef && back < 1.1 / mRef));
                  c = glass ? GLASS : PARKED[(ch >>> 2) % PARKED.length];
                  f = feat(FEAT.Roof, 1);
                }
              }
            } else if (use === LAND.Industrial && bh8 & 8) {
              // Lorry trailers backed up in rows, 13.6 m long, a few metres apart
              const period = 18 / mRef;
              const v = mod(gy, period);
              const cell = 3.6 / mRef;
              const u = mod(gx, cell);
              const th = hash(Math.floor(gx / cell) + 71, Math.floor(gy / period) + 5);
              const on = (th & 3) !== 0 && v > 2 / mRef && v < 15.6 / mRef && u > 0.5 / mRef && u < 3.1 / mRef;
              c = on
                ? TRAILER[(th >>> 2) % TRAILER.length]
                : (h & 15) === 0
                  ? darken(lc, 0.9)
                  : mix(lc, ASPHALT[2], 0.5);
              if (on && (v < 2.4 / mRef || u < 0.8 / mRef)) c = darken(c, 0.85);
              if (on) f = feat(FEAT.Roof, 2);
            } else if (use === LAND.Industrial) {
              // Pallet stacks in a grid with forklift lanes between
              const cell = 2 / mRef;
              const lane = mod(Math.floor(gy / cell), 5) === 4 || mod(Math.floor(gx / cell), 7) === 6;
              const ph = hash(Math.floor(gx / cell) + 9, Math.floor(gy / cell) + 13);
              const on = !lane && (ph & 3) !== 0 && mod(gx, cell) < 1.3 / mRef && mod(gy, cell) < 1.3 / mRef;
              c = on ? PALLET[ph & 1] : mix(lc, APRON_CONCRETE, 0.6);
              if (on) f = feat(FEAT.Roof, 1);
            } else {
              // A paved forecourt, its slabs
              const slab = Math.max(2, Math.round(1.5 / mRef));
              c = gx % slab === 0 || gy % slab === 0 ? darken(APRON_CONCRETE, 0.92) : mix(APRON_CONCRETE, lc, 0.3);
            }
            const lampEvery = Math.max(6, Math.round(30 / mRef));
            n = mod(gx, lampEvery) === 0 && mod(gy, lampEvery) === 0 ? LIGHTS.lamp : mix(night(c), LIGHTS.lamp, 0.08);
          } else if (use === LAND.Landfill && terrain) {
            // A landfill: old mounds capped and grassed over in terraced benches, fresh soil cover,
            // the working face where the lorries tip (bare earth strewn with rubbish, a compactor or
            // two crawling over it), and pale haul roads winding between. Laid out in metres from a
            // smooth field, so it is the same tip at every zoom
            const xm = gx * mRef;
            const ym = gy * mRef;
            const field =
              Math.sin(xm / 83 + Math.sin(ym / 131) * 1.7) +
              Math.sin(ym / 97 + Math.sin(xm / 149) * 1.9) +
              0.5 * Math.sin((xm + ym) / 61);
            const haul = Math.sin(xm / 71 + Math.sin(ym / 113) * 2.3) - Math.sin(ym / 89);
            const roadW = 0.12;
            f = FEAT.Ground;
            if (Math.abs(haul) < roadW && z >= 14) {
              c = (h & 15) === 0 ? darken(LANDFILL.haul, 0.9) : LANDFILL.haul;
              if (z >= 17 && Math.abs(Math.abs(haul) - roadW * 0.45) < 0.012) c = darken(LANDFILL.haul, 0.84);
              f = FEAT.Paved;
            } else if (field > 0.9) {
              // The working face
              c = (h & 7) === 0 ? LANDFILL.wet : LANDFILL.soil;
              if (z >= 15 && (h & 7) < 3) c = RUBBISH[(h >>> 3) % RUBBISH.length];
              if (z >= 16) {
                // A compactor: a yellow machine on its spiked wheels, about 4 m by 7
                const cell = 45 / mRef;
                const ch = hash(Math.floor(gx / cell) + 91, Math.floor(gy / cell) + 17);
                if ((ch & 3) === 0) {
                  const lx = (gx % cell) - (0.3 + ((ch >> 2) & 3) * 0.1) * cell;
                  const ly = (gy % cell) - (0.3 + ((ch >> 4) & 3) * 0.1) * cell;
                  const turn = (ch >> 6) & 1;
                  const a = (turn ? ly : lx) * mRef;
                  const b = (turn ? lx : ly) * mRef;
                  if (a >= 0 && a < 7 && b >= 0 && b < 4) {
                    c =
                      a > 4.6 && b > 0.8 && b < 3.2
                        ? LANDFILL.cab
                        : b < 0.7 || b > 3.3
                          ? LANDFILL.wheel
                          : LANDFILL.machine;
                    f = feat(FEAT.Roof, 2);
                  } else if (a >= 0.8 && a < 7.8 && b >= 4 && b < 5) c = darken(c, 0.7);
                }
              }
            } else if (field > 0.35) {
              // Soil spread over yesterday's rubbish, the dozers' tracks across it
              c = (h & 15) === 0 ? LANDFILL.wet : LANDFILL.cover;
              if (z >= 17 && Math.floor(ym / 1.6) % 3 === 0) c = darken(c, 0.93);
            } else {
              // Capped and grassed over, in benches round the mound
              const bench = field * 5 - Math.floor(field * 5);
              c = bench < 0.1 && z >= 14 ? LANDFILL.bench : (h & 7) === 0 ? darken(LANDFILL.cap, 0.9) : LANDFILL.cap;
              // (and a gas well, a little white head, here and there on the cap)
              if (z >= 17) {
                const wc = 30 / mRef;
                const wh = hash(Math.floor(gx / wc) + 7, Math.floor(gy / wc) + 3);
                if ((wh & 3) === 0 && Math.abs((gx % wc) - wc / 2) < 0.8 && Math.abs((gy % wc) - wc / 2) < 0.8)
                  c = 0xffeeeeee;
              }
            }
            n = night(c);
          } else if (use === LAND.Residential && terrain && z >= 13) {
            // Gardens between the houses: green, with a tree here and there (not against a wall)
            const garden = yardGround(mix(GARDEN, paint ? lb : lc, 0.4), yardShare(p));
            const walled = bld[p - 1] || bld[p + 1] || bld[p - S] || bld[p + S];
            // OSM's zoom-13 tiles keep only about one building in six: the rest come back as
            // roofs of a pixel or two, one to a jittered 3-pixel plot, each with its shadow
            let roof = -1;
            if (z < 14 && !walled && !osm?.full) {
              const hx = Math.floor(gx / 3);
              const hy = Math.floor(gy / 3);
              const hp = hash(hx + 613, hy + 827);
              if ((hp & 7) < 5) {
                const ox = hx * 3 + ((hp >> 3) & 1);
                const oy = hy * 3 + ((hp >> 4) & 1);
                const wide = (hp >> 5) & 1;
                if (gy === oy && (gx === ox || (wide && gx === ox + 1))) roof = (hp >>> 6) % 3;
                else if (gy === oy + 1 && gx >= ox && gx <= ox + wide) roof = 3;
              }
            }
            if (roof >= 0 && roof < 3) {
              c = look.roofs[roof];
              f = feat(FEAT.Roof, HOUSE_H);
              n = (h & 3) === 0 ? LIGHTS.window : night(c);
            } else {
              const t = walled || roof === 3 ? 0 : canopyAt(gx, gy, 0.2, 23);
              c =
                roof === 3
                  ? darken(garden, 0.72)
                  : t === 1
                    ? crown(treeDark, treeLight, h)
                    : t === 2
                      ? darken(garden, 0.75)
                      : garden;
              if (t === 1) f = feat(FEAT.Tree, 3);
            }
          } else c = paint ? mix(lb, lc, 0.7) : lc;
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
          const ground = paint ? mix(st.urban, paint, 0.3) : st.urban;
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
        } else if (farms && !osm && cls <= 3 && farmable(bv) && fieldAt(gx >> pz, gy >> pz) >= 0) {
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
          const fill = paint ? mix(lb, FIELD_TINTS[type], 0.24) : set.fill[type][cell];
          if (lx === 0 || ly === 0) {
            c = landDark;
            f = feat(FEAT.Hedge, 1);
          } else if (type !== 2 && (z < 14 ? ((fh >> 4) & 1 ? lx : ly) % 2 === 0 : furrow((fh >> 4) & 1 ? gx : gy)))
            c = paint ? darken(fill, 0.93) : set.furrow[type][cell];
          else c = fill;
        } else if (z >= 11 && (bv === BIOME.Broadleaf || bv === BIOME.Conifer || bv === BIOME.Jungle)) {
          // Woodland: a canopy of round crowns, denser in the conifer forests, closed in the rainforest
          const t = canopyAt(gx, gy, bv === BIOME.Conifer ? 0.96 : bv === BIOME.Jungle ? 0.99 : 0.86, 9);
          if (t === 1) {
            c = crown(treeDark, treeLight, h);
            f = feat(FEAT.Tree, 3);
          } else c = darken(lb, t === 2 ? 0.74 : 0.88);
        } else if (trees && cls <= 4 && bv !== BIOME.Desert && bv !== BIOME.Rock && bv !== BIOME.Snow) {
          // Open country close up: grass and scattered trees
          const ground = lb;
          const t = treeAt(gx, gy, 22 / mRef, 0.25, 2.2 / mRef, 4.2 / mRef, 71);
          c = t === 1 ? crown(treeDark, treeLight, h) : t === 2 ? darken(ground, 0.72) : ground;
          if (t === 1) f = feat(FEAT.Tree, 4);
        } else {
          c = lb;
          if (deco && z >= 13 && cls <= 3) {
            // Scattered trees: one 2×2 crown and a trunk in some 6×6 cells
            const th = hash(Math.floor(gx / 6) + 7919, Math.floor(gy / 6));
            if ((th & 7) < (cls === 1 || cls === 2 ? 3 : 1)) {
              const dx = (gx % 6) - (1 + ((th >>> 3) % 3));
              const dy = (gy % 6) - (1 + ((th >>> 5) % 2));
              if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) {
                c = dx === 0 && dy === 0 ? treeLight : treeDark;
                f = feat(FEAT.Tree, 3 + ((th >> 7) & 3));
              } else if (dx === 0 && dy === 2) c = st.trunk;
            }
          }
        }
        // Winter: snow above the snow line on open ground, trees dusted, roofs white
        if (winter && terrain && !coast) {
          // A wavy edge (smooth, not blocky), as snow lies further down some slopes than others
          const wave = Math.sin(gx * 0.071) + Math.sin(gy * 0.083) + Math.sin((gx + gy) * 0.049);
          const line = snowLine(lat, lon, winter) + wave * 55;
          if (hgt > line) {
            const was = c;
            const k = f & 15;
            if (k === FEAT.Ground || k === FEAT.Hedge || k === FEAT.Ice) c = (h & 15) === 0 ? SNOW[1] : SNOW[0];
            else if (k === FEAT.Tree) c = mix(c, SNOW[0], 0.38);
            else if (k === FEAT.Roof || k === FEAT.Urban) c = mix(c, SNOW[0], 0.78);
            else if (k === FEAT.Paved) c = mix(c, SNOW[0], 0.35);
            // Snowy by night too: a night colour taken from the bare roof or paving is taken again
            // (a lamp or a lit window keeps its own)
            if (n && c !== was && n === night(was)) n = 0;
          }
        }
        // Things on the ground (street furniture, racks, canopies, roadworks) and helipads on roofs
        const tg = thing[p];
        if (tg && (!bld[p] || tg === TH.PadDark || tg === TH.PadWhite || tg === TH.PadYellow)) {
          if (tg === TH.Shadow) c = darken(c, 0.72);
          else {
            c = TH_COLOUR[tg];
            n =
              tg === TH.Canopy
                ? LIGHTS.bright
                : tg === TH.PhoneRed || tg === TH.PhoneGrey
                  ? LIGHTS.lamp
                  : tg === TH.Board || tg === TH.SignPost || tg === TH.Awning || tg === TH.AwningPink
                    ? LIGHTS.window
                    : tg === TH.EvPost
                      ? LIGHTS.core
                      : 0;
            if (TH_TALL.has(tg)) f = feat(FEAT.Roof, 1);
            else if ((f & 15) === FEAT.Ground || (f & 15) === FEAT.Tree) f = FEAT.Paved;
          }
        }
        // Street trees overhang the pavement and the kerbside lane
        if (stree[p] && !bld[p]) {
          const v = stree[p];
          if (v === 5) c = darken(c, 0.72);
          else if (v >= 6) {
            c = v === 6 ? darken(PALM[0], 0.85) : v === 7 ? PALM[0] : v === 8 ? mix(PALM[0], PALM[1], 0.5) : PALM[1];
            f = feat(FEAT.Tree, 6);
          } else {
            c =
              v === 1
                ? darken(treeDark, 0.85)
                : v === 2
                  ? treeDark
                  : v === 3
                    ? mix(treeDark, treeLight, 0.5)
                    : treeLight;
            f = feat(FEAT.Tree, 4);
          }
        }
        // Grass and crops: soft patches and tufts instead of one flat colour
        if (terrain && z >= 10 && (f & 15) === FEAT.Ground) c = sward(c, gx, gy, h, z >= 14);
        // Shadows of buildings, cast to the south-east by a sun in the north-west
        if (shadowH[p] > bh[p]) c = darken(c, bh[p] ? 0.8 : 0.66);
        // Raised decks cast a shadow on the road, rail, ground or lower deck beneath them
        if (decks && deckShade[p] > deckLevel(p)) c = darken(c, 0.72);
        const kind = f & 15;
        const natural = kind === FEAT.Ground || kind === FEAT.Tree || kind === FEAT.Hedge;
        // Mountains from the real heights: snow that lies all year above the climate's snow line,
        // bare rock on crags and the steepest slopes, scree below them. The satellite colour is a
        // kilometre a pixel and misses narrow ridges and peaks; the heights do not
        let slope = 0;
        if (relief && terrain && !coast && natural && hgt > 500 && (!use || MOUNTAIN_LAND[use])) {
          const q = (j + 1) * RW + i + 1;
          slope = Math.hypot(relief[q + 1] - relief[q - 1], relief[q + RW] - relief[q - RW]) / (2 * mPerPx);
          const ragged = Math.sin(gx * 0.093) + Math.sin(gy * 0.077) + Math.sin((gx - gy) * 0.051);
          const perm = permanentSnow(lat) + ragged * 60;
          if (hgt > perm && slope < 1.1) {
            c = (h & 15) === 0 ? SNOW[1] : SNOW[0];
            f = feat(FEAT.Ice, f >> 4);
          } else if (z >= 10 && (slope > 0.95 || (slope > 0.6 && hgt > perm - 500))) {
            // Crags: grey rock, darker in streaks down the fall line
            const streak = (hash(Math.floor(gx / 2) + 5, Math.floor(gy / 5)) & 3) === 0;
            c = streak ? CLIFF[0] : (h & 7) === 0 ? darken(CLIFF[1], 0.9) : CLIFF[1];
            if (hgt > perm - 250 && (h & 3) === 0) c = SNOW[1];
          } else if (z >= 11 && slope > 0.7 && (h & 3) !== 0) c = mix(c, CLIFF[1], 0.45);
        }
        // Hill shading on natural ground (roads, rails, rivers and roofs stay crisp)
        if (relief && (natural || kind === FEAT.Ice))
          // Three flat steps of light plus the terrace edges: lowlands quiet, mountains strong
          // (dithered across each step's edge, so gentle slopes fade from one to the next)
          c = lit(
            c,
            lightLevel(shadeAt(relief, art, i, j, mPerPx, ex) + (bayer(gx, gy) - 0.5) * 0.08, (tr & 3) - 1, hgt)
          );
        // Gullies and ridges: where the ground dips below both its neighbours across a line (a
        // valley floor, a ravine) a dark thread, where it rises above them a pale crest, only in
        // hilly country so the plains stay calm
        if (relief && terrain && z >= 8 && (natural || kind === FEAT.Ice) && hgt > 80) {
          const q = (j + 1) * RW + i + 1;
          const hc = relief[q];
          const ax = (relief[q - 1] + relief[q + 1]) / 2 - hc;
          const ay = (relief[q - RW] + relief[q + RW]) / 2 - hc;
          const dip = ax > ay ? ax : ay;
          const rise = ax < ay ? ax : ay;
          const T = Math.max(1.5, mPerPx * 0.05);
          if (dip > T && dip > -rise * 1.5) c = darken(c, dip > T * 3 ? 0.7 : 0.82);
          else if (rise < -T * 1.4 && -rise > dip * 1.5) c = mix(c, 0xffffffff, rise < -T * 4 ? 0.2 : 0.11);
        }
        // Street lamps light the ground around them
        const lv = lamp[p];
        if (lv === LAMP_HEAD) {
          // The lamp: a dark post by day (close up), a bright point at night
          if (z >= 16) c = LAMP_POST;
          n = z >= 16 ? LIGHTS.core : LAMPLIGHT;
        } else if (lv === LAMP_INNER) n = mix(night(c), LAMPLIGHT, z >= 16 ? 0.5 : 0.4);
        else if (lv === LAMP_OUTER && (!n || f === FEAT.Road || f === FEAT.Paved)) n = mix(night(c), LAMPLIGHT, 0.22);
        if (poleShadow[p] && !lv && !bld[p]) c = darken(c, 0.78);
        // City lights: scattered points, denser and brighter where more people live. Even a city's
        // core keeps about half its pixels dark, so names, trains and planes still read over it
        if (lightGrid && !n && !coast) {
          const I = sampleGrid(lightGrid, lightGrid.cells, ((lon - t.west) * t.res) / lightF, row / lightF);
          if (I > lightFloor) {
            const u = (I - lightFloor) / (1 - lightFloor);
            if ((h & 1023) / 1024 < Math.min(0.6, u * u * 0.55 * lightBoost) * lightGain) {
              // One step brighter or dimmer here and there, so a city sparkles rather than glares
              const tier = u * 4.4 * lightBoost + (((h >> 10) & 3) - 1.5) * 0.5;
              n = CITY_LIGHTS[tier <= 0 ? 0 : tier >= 4 ? 4 : tier | 0];
            } else if (lightGain === 1 && u > 0.4 && bayer(gx, gy) < (u - 0.4) * 1.2)
              n = u > 0.75 ? CITY_GLOW[1] : CITY_GLOW[0];
          }
        }
      }
      if (decks) {
        // A raised deck's slab edge and piers in front of whatever lies below; its shadow on the
        // water (on land it was cast above)
        const own = deckLevel(p);
        if (face[p] && !own) {
          c = face[p] === 1 ? DECK_SLAB : DECK_PIER;
          n = 0;
        } else if (water[p] && deckShade[p] > own) c = darken(c, 0.75);
      }
      // A lift's rope and pylons over whatever lies below, land or water
      const cv = cable[p];
      if (cv) c = cv === 2 ? PYLON : mix(c, ROPE, 0.7);
      // An underground station cut open, through the open ground above it (lit at night)
      const mv = metro[p];
      if (mv && !bld[p] && !brg[p] && !(cover && cover[p])) {
        c = mv === M_BED ? METRO_BED[hash(gx, gy) % 3] : METRO_COLOUR[mv];
        if (mv === M_PLATFORM && ((gx ^ gy) & 1) === 0) c = darken(c, 0.94);
        n = mv === M_PLATFORM || mv === M_EDGE ? mix(night(c), LAMPLIGHT, 0.35) : night(c);
        f = FEAT.Station;
      }
      const o = j * art + i;
      day[o] = c;
      if (nightOut) nightOut[o] = n || night(c);
      // (a raised deck's road keeps its level, so the traffic beneath it hides under it)
      if (featOut) featOut[o] = brg[p] && (f & 15) === FEAT.Road ? feat(FEAT.Road, deckLevel(p)) : f;
    }
  }
}
