/**
 * The map's own pixel palettes. Colours are packed as 0xAABBGGRR for a little-endian Uint32 view
 * of ImageData. Two styles share one renderer: "map" (clean and pale, for reading the map) and
 * "terrain" (hypsometric tints and relief). Night is derived from either.
 */

export function rgba(hex: string, a = 255) {
  const n = parseInt(hex.slice(1), 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
}

export function unpack(c: number): [number, number, number] {
  return [c & 255, (c >> 8) & 255, (c >> 16) & 255];
}

// Clamp and round to a byte (the same as Math.round for the values that survive the clamp)
const byte = (v: number) => (v <= 0 ? 0 : v >= 255 ? 255 : (v + 0.5) | 0);

export function pack([r, g, b]: [number, number, number]) {
  return ((255 << 24) | (byte(b) << 16) | (byte(g) << 8) | byte(r)) >>> 0;
}

export const css = (c: number) => {
  const [r, g, b] = unpack(c);
  return `rgb(${r},${g},${b})`;
};

/** Grey the colour down: land outside the EU. */
export function mute(c: number, amount = 0.7) {
  const [r, g, b] = unpack(c);
  const l = r * 0.3 + g * 0.55 + b * 0.15;
  const mix = (v: number, t: number) => Math.round(v + (t - v) * amount);
  return pack([mix(r, l * 0.98), mix(g, l * 0.98), mix(b, l * 1.04)]);
}

// darken and mix run several times for most pixels of a tile: plain arithmetic, no arrays
export function darken(c: number, f: number) {
  return (
    ((255 << 24) | (byte(((c >> 16) & 255) * f) << 16) | (byte(((c >> 8) & 255) * f) << 8) | byte((c & 255) * f)) >>> 0
  );
}

/** Blend colour `c` towards `to` by `t`. */
export function mix(c: number, to: number, t: number) {
  const r = c & 255;
  const g = (c >> 8) & 255;
  const b = (c >> 16) & 255;
  return (
    ((255 << 24) |
      (byte(b + (((to >> 16) & 255) - b) * t) << 16) |
      (byte(g + (((to >> 8) & 255) - g) * t) << 8) |
      byte(r + ((to & 255) - r) * t)) >>>
    0
  );
}

const SUNLIT = 0xffdcf4ff;
/** Light the colour by `f` (1 unchanged): shadows darken it towards blue-grey, sunlit slopes warm it. */
export function shade(c: number, f: number) {
  // Shadows lean blue-grey rather than black; sunlit slopes warm
  return f < 1
    ? mix(darken(c, f), SHADOW_TINT, (1 - f) * 0.45)
    : f > 1
      ? mix(c, SUNLIT, Math.min(0.6, (f - 1) * 0.9))
      : c;
}
const SHADOW_TINT = 0xff6e5848;

/**
 * A colour function remembered in a fixed table (direct-mapped by a hash of the colour): far
 * cheaper per pixel than a Map, and it never grows.
 */
export function memo(fn: (c: number) => number, bits = 15) {
  const keys = new Uint32Array(1 << bits);
  const vals = new Uint32Array(1 << bits);
  const shift = 32 - bits;
  return (c: number) => {
    const k = Math.imul(c, 0x9e3779b1) >>> shift;
    // Colours are opaque, so a key of 0 is never a real colour
    if (keys[k] === c >>> 0) return vals[k];
    const v = fn(c);
    keys[k] = c >>> 0;
    vals[k] = v;
    return v;
  };
}

/**
 * The same colour after dark, by moonlight: its brightness squeezed into a narrow band and most of
 * its colour gone, the rest shifted to blue. The patchwork that gives the land its texture by day
 * (biomes, crowns, terraces, speckle) differs by a step or two at most, so the ground lies calm
 * under the lights; hills still read, snow and sand glow faintly, and water stays bluer than land.
 */
export const night = memo((c: number) => {
  const [r, g, b] = unpack(c);
  const l = r * 0.3 + g * 0.55 + b * 0.15;
  const k = 0.085;
  const hue = 0.11;
  return pack([10 + l * k + (r - l) * hue, 15 + l * k + (g - l) * hue, 30 + l * k + (b - l) * hue * 1.4]);
}, 16);

export type StyleName = "map" | "terrain";

export interface Style {
  /** Land per terrain class × [shadow, base, light]: EU, outside the EU, and one step darker of each. */
  land: number[];
  landMuted: number[];
  landDark: number[];
  landMutedDark: number[];
  /** Sea: the pixel row next to land, then depth bands 0–200 m, 200–1000 m, … beyond 4000 m. */
  shallow: number;
  depth: number[];
  glint: number;
  lake: number;
  lakeShore: number;
  river: number;
  riverMuted: number;
  coast: number;
  border: number;
  /** Factor region lines darken the land by. */
  regionDarken: number;
  urban: number;
  urbanDark: number;
  roof: number;
  roofLight: number;
  wall: number;
  door: number;
  paved: number;
  ice: number;
  iceShade: number;
  treeDark: number;
  treeLight: number;
  trunk: number;
  /**
   * Road fill and casing by class: motorway, trunk, primary, minor, ferry, then the OpenStreetMap
   * classes secondary, tertiary, service, track and path.
   */
  road: number[];
  casing: number[];
  /** Ground colour of each OpenStreetMap land use (LAND codes in osmCodes.ts). */
  landUse: number[];
  /** Flat roofs (offices, factories, flats) and the tint of a swimming pool. */
  roofFlat: [number, number];
  pool: number;
  rail: [number, number];
  edge: number;
  edgeDot: number;
  /** Texture speckles on open land (terrain style only). */
  speckle: boolean;
  fields: { fill: number[][]; furrow: number[][] };
  fieldsMuted: { fill: number[][]; furrow: number[][] };
}

const ramp = (hex: string[][]) => hex.flat().map((h) => rgba(h));

const fieldSet = (land: number[], tints: string[], amount: number) => {
  const fill = tints.map((t) => land.map((c) => mix(c, rgba(t), amount)));
  return { fill, furrow: fill.map((set) => set.map((c) => darken(c, 0.93))) };
};

type BaseStyle = Omit<Style, "land" | "landMuted" | "landDark" | "landMutedDark" | "fields" | "fieldsMuted">;

function makeStyle(landHex: string[][], rest: BaseStyle, fieldTints: string[], fieldAmount: number, muteBy: number) {
  const land = ramp(landHex);
  const landMuted = land.map((c) => mute(c, muteBy));
  const style: Style = {
    ...rest,
    land,
    landMuted,
    landDark: land.map((c) => darken(c, 0.86)),
    landMutedDark: landMuted.map((c) => darken(c, 0.88)),
    fields: fieldSet(land, fieldTints, fieldAmount),
    fieldsMuted: fieldSet(landMuted, fieldTints, fieldAmount),
  };
  return style;
}

/** Clean and pale, like a road atlas: the land stays quiet so roads, water and names read first. */
const MAP = makeStyle(
  [
    ["#cfe3b8", "#d9eac4", "#e2f0cf"], // lowland
    ["#d3e1b6", "#dde8c2", "#e6eecd"], // low hills
    ["#dadfb7", "#e3e6c3", "#ebecce"], // uplands
    ["#ddd9b8", "#e6e2c4", "#eeebcf"], // hills
    ["#d3c6aa", "#dfd4bc", "#e9e0cb"], // mountains
    ["#c6b69f", "#d4c6b2", "#e1d6c5"], // high mountains
    ["#e2e8f0", "#f1f4f9", "#ffffff"], // snow and bare peaks
  ],
  {
    shallow: rgba("#b4dbf7"),
    depth: ["#a3d1f3", "#94c7ee", "#86bde8", "#7ab3e2", "#6faadc", "#65a1d6"].map((h) => rgba(h)),
    glint: rgba("#c6e4fb"),
    lake: rgba("#9fcff2"),
    lakeShore: rgba("#8cc2ea"),
    river: rgba("#8cc2ea"),
    riverMuted: rgba("#a9c4da"),
    coast: rgba("#7aa6cc"),
    border: rgba("#9b7cb2"),
    regionDarken: 0.88,
    urban: rgba("#e9e3dc"),
    urbanDark: rgba("#f7f4ef"),
    roof: rgba("#d9a28e"),
    roofLight: rgba("#e8bdab"),
    wall: rgba("#f8f3ea"),
    door: rgba("#a57e69"),
    paved: rgba("#f2eee8"),
    ice: rgba("#f5f8fc"),
    iceShade: rgba("#dfe7f1"),
    treeDark: rgba("#9cc884"),
    treeLight: rgba("#b3d79a"),
    trunk: rgba("#b59d7f"),
    road: [
      "#f3a33a",
      "#f7c65a",
      "#fde28d",
      "#ffffff",
      "#e8f4ff",
      "#fff0b3",
      "#ffffff",
      "#ffffff",
      "#c9a77a",
      "#e58a6e",
    ].map((h) => rgba(h)),
    casing: [
      "#c4782a",
      "#c99a3c",
      "#c7ae6a",
      "#c9c1b6",
      "#6f9fca",
      "#d3bf80",
      "#cfc6b8",
      "#d9d2c8",
      "#a88a62",
      "#e5ddd2",
    ].map((h) => rgba(h)),
    landUse: [
      "#f0ece3", // none
      "#bcd9a0", // wood
      "#efe6c4", // farmland
      "#d6ebbd", // grass
      "#c7e6ad", // park
      "#cfe3d4", // wetland
      "#f3e6bb", // sand
      "#ddd6cc", // rock
      "#f5f8fc", // ice
      "#ebe5de", // residential
      "#e8dde6", // industrial
      "#f2dfdc", // commercial
      "#c9dfbf", // cemetery
      "#d8d0c6", // quarry
      "#e2ddd8", // railway
      "#b9e3b0", // sport
      "#f4ead6", // civic
      "#e0e3cf", // military
      "#e2e0e6", // apron
      "#d0ccd8", // taxiway
      "#c4c0cc", // runway
      "#d3e6b5", // orchard
      "#e3dcc0", // vineyard
      "#e4eef3", // greenhouse
      "#dbe8c4", // allotment
      "#e9e1d3", // plaza
      "#d6d2cc", // platform
      "#c9b08a", // pier
      "#e2ddd6", // bridge
      "#bfe0a0", // golf
      "#e8c4b0", // playground
      "#d9d1bd", // landfill
      "#d9e3b8", // scrub
      "#e9c9d0", // flowerbed
      "#b5d39c", // hedge
      "#dcecbc", // meadow
      "#e0a58f", // track
      "#eef0f2", // salt pan
      "#d9d3c2", // mud flat
    ].map((h) => rgba(h)),
    roofFlat: [rgba("#d8d2cc"), rgba("#c9c2bd")],
    pool: rgba("#bfe8ff"),
    rail: [rgba("#8c8a98"), rgba("#f7f7f7")],
    edge: rgba("#d8d4cc"),
    edgeDot: rgba("#cbc6bd"),
    speckle: false,
  },
  ["#f1e3a2", "#e3cfb2", "#c9e6aa"],
  0.45,
  0.75
);

/** Hypsometric tints with relief, trees and texture. */
const TERRAIN = makeStyle(
  [
    ["#3f8c3d", "#52a346", "#68b955"], // lowland
    ["#57913f", "#6da84b", "#86bd5b"], // low hills
    ["#7c9644", "#93ab53", "#abc069"], // uplands
    ["#8d8547", "#a59b58", "#bfb571"], // hills
    ["#7d6248", "#977c5b", "#b39874"], // mountains
    ["#5f4b40", "#796255", "#988272"], // high mountains
    ["#b9c2d4", "#dde3ee", "#f8fbff"], // snow and bare peaks
  ],
  {
    shallow: rgba("#3f80c4"),
    depth: ["#3470b4", "#2c62a6", "#265698", "#214c8b", "#1d437f", "#193b73"].map((h) => rgba(h)),
    glint: rgba("#6fa6e0"),
    lake: rgba("#3a7cc6"),
    lakeShore: rgba("#5594d6"),
    river: rgba("#3f86d3"),
    riverMuted: rgba("#6b8bb0"),
    coast: rgba("#1d2a24"),
    border: rgba("#2b1d3a"),
    regionDarken: 0.78,
    urban: rgba("#b7a79b"),
    urbanDark: rgba("#8f7f77"),
    roof: rgba("#c4553f"),
    roofLight: rgba("#e57b55"),
    wall: rgba("#efe2c4"),
    door: rgba("#4a3122"),
    paved: rgba("#a59c92"),
    ice: rgba("#e9eef7"),
    iceShade: rgba("#c5d0e2"),
    treeDark: rgba("#2c6a2f"),
    treeLight: rgba("#3f8a3a"),
    trunk: rgba("#5a3d26"),
    road: [
      "#e89a3c",
      "#ecbd5c",
      "#f3dc94",
      "#e8dcc4",
      "#d8ecff",
      "#efe2a8",
      "#e2d8c4",
      "#d2c8b6",
      "#a8845a",
      "#c9ad84",
    ].map((h) => rgba(h)),
    // Soft outlines: a darker shade of each road, not a black line round it
    casing: [
      "#a8692a",
      "#a8853c",
      "#a3936a",
      "#968a78",
      "#1d3f7a",
      "#a0925e",
      "#968a78",
      "#8c8272",
      "#6d5c42",
      "#7d6a4f",
    ].map((h) => rgba(h)),
    landUse: [
      "#5b8a3e", // none
      "#2f5e2c", // wood
      "#9aa55a", // farmland
      "#78a84e", // grass
      "#5f9e45", // park
      "#5d7f5a", // wetland
      "#d9c48e", // sand
      "#8a8178", // rock
      "#e9eef7", // ice
      "#b4a798", // residential
      "#9b9098", // industrial
      "#b09a96", // commercial
      "#5d7d4c", // cemetery
      "#9a8c7c", // quarry
      "#8c8278", // railway
      "#4f9a3c", // sport
      "#c4b494", // civic
      "#7c7c58", // military
      "#8e8a92", // apron
      "#77737e", // taxiway
      "#5c5964", // runway
      "#6f9a45", // orchard
      "#9c8a5c", // vineyard
      "#c9dbe4", // greenhouse
      "#7fa456", // allotment
      "#c9bfae", // plaza
      "#a9a6a0", // platform
      "#9c7f58", // pier
      "#b3aca2", // bridge
      "#78b04e", // golf
      "#b8705a", // playground
      "#8c7f62", // landfill
      "#7d8a4e", // scrub
      "#6a4a32", // flowerbed
      "#2f5a2a", // hedge
      "#86ae58", // meadow
      "#4f9a3c", // track (its infield)
      "#d8d4cc", // salt pan
      "#857c69", // mud flat
    ].map((h) => rgba(h)),
    roofFlat: [rgba("#9a948e"), rgba("#837c78")],
    pool: rgba("#5fc4ee"),
    rail: [rgba("#2e2833"), rgba("#d8d0c0")],
    edge: rgba("#14121f"),
    edgeDot: rgba("#1d2135"),
    speckle: true,
  },
  ["#dcc35c", "#8f6a45", "#a6dc72"],
  0.5,
  0.7
);

export const STYLES: Record<StyleName, Style> = { map: MAP, terrain: TERRAIN };
export const TERRAIN_CLASSES = 7;

/** Night lights, dim to bright, and lit roads. */
export const LIGHTS = {
  dim: rgba("#c97a2c"),
  mid: rgba("#f2b44a"),
  bright: rgba("#ffe58a"),
  core: rgba("#fff8d6"),
  glow: rgba("#2c2230"),
  window: rgba("#ffd36a"),
  lamp: rgba("#f0a84a"),
  motorway: rgba("#c9802f"),
  /** Motorways seen from afar (below zoom 10): a thread of light, under the cities' glow. */
  motorwayFar: rgba("#8a5a2a"),
  trunk: rgba("#9a6a32"),
  primary: rgba("#5a4632"),
  moon: rgba("#33497a"),
};

/**
 * The population's lights seen from afar, dim to brightest: warm sodium and LED points, never
 * white, so the names and traffic drawn over a city stay the brightest things there.
 */
export const CITY_LIGHTS = ["#6e4423", "#a5642a", "#d98f3a", "#f2bd5c", "#ffdf96"].map((h) => rgba(h));
/** The dark amber ground between a city's lights (outer districts, then the core). */
export const CITY_GLOW = [rgba("#241a1d"), rgba("#30221d")];

/** CSS colours for markers and labels drawn over the map. */
export const INK = "#0d0b14";

export interface LabelTheme {
  halo: string;
  capital: string;
  city: string;
  town: string;
  village: string;
  country: string;
  countryMuted: string;
  highlight: string;
  water: string;
  mountains: string;
  region: string;
  poi: string;
}

/** Light text on a dark halo: terrain style and anything at night. */
export const LABELS_DARK: LabelTheme = {
  halo: INK,
  capital: "#ffcc33",
  city: "#fff6dc",
  town: "#f4ecd8",
  village: "#e3dccb",
  country: "#ffe27a",
  countryMuted: "#c9c3d6",
  highlight: "#ff7a2a",
  water: "#a9d6ff",
  mountains: "#e6cfa2",
  region: "#cbbfe0",
  poi: "#d9e4f0",
};

/** Dark text on a white halo: the map style by day. */
export const LABELS_LIGHT: LabelTheme = {
  halo: "#ffffff",
  capital: "#1a1426",
  city: "#2a2533",
  town: "#3c3644",
  village: "#55505c",
  country: "#5a3f86",
  countryMuted: "#8d8597",
  highlight: "#d4471b",
  water: "#3a72a8",
  mountains: "#7a5c3a",
  region: "#8a7a9e",
  poi: "#4b5a6e",
};

// Oklab (Björn Ottosson's perceptual colour space): linear light → cone responses by one 3 × 3
// matrix, a cube root, then a second matrix to lightness and two opponent axes. A weighted sum of
// colours there is a perceptually even blend, unlike averaging sRGB bytes (muddy, too dark).
const M1 = [
  0.4122214708, 0.5363325363, 0.0514459929, 0.2119034982, 0.6806995451, 0.1073969566, 0.0883024619, 0.2817188376,
  0.6299787005,
];
const M2 = [
  0.2104542553, 0.793617785, -0.0040720468, 1.9779984951, -2.428592205, 0.4505937099, 0.0259040371, 0.7827717662,
  -0.808675766,
];
const M2_INV = [1, 0.3963377774, 0.2158037573, 1, -0.1055613458, -0.0638541728, 1, -0.0894841775, -1.291485548];
const M1_INV = [
  4.0767416621, -3.3077115913, 0.2309699292, -1.2684380046, 2.6097574011, -0.3413193965, -0.0041960863, -0.7034186147,
  1.707614701,
];
/** y = M x for a row-major 3 × 3 matrix. */
const mul3 = (m: number[], a: number, b: number, c: number): [number, number, number] => [
  m[0] * a + m[1] * b + m[2] * c,
  m[3] * a + m[4] * b + m[5] * c,
  m[6] * a + m[7] * b + m[8] * c,
];
const toLinear = (v: number) => {
  const s = v / 255;
  return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
};
const toSrgb = (v: number) => 255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * Math.max(0, v) ** (1 / 2.4) - 0.055);

/** A packed colour in Oklab: lightness and the two opponent axes. */
export function toOklab(c: number): [number, number, number] {
  const [l, m, s] = mul3(M1, toLinear(c & 255), toLinear((c >> 8) & 255), toLinear((c >> 16) & 255));
  return mul3(M2, Math.cbrt(l), Math.cbrt(m), Math.cbrt(s));
}

/** An Oklab colour packed back to sRGB bytes. */
export function fromOklab(L: number, a: number, b: number): number {
  const [l, m, s] = mul3(M2_INV, L, a, b);
  const [r, g, bl] = mul3(M1_INV, l * l * l, m * m * m, s * s * s);
  return pack([toSrgb(r), toSrgb(g), toSrgb(bl)]);
}

const oklabMemo = new Map<number, number>();
/**
 * `a` blended towards `b` by `step` of `steps` in Oklab: the convex combination
 * (1 − t)·a + t·b of the two colour vectors, packed back. The few blends a tile uses are kept.
 */
export function mixOklab(a: number, b: number, step: number, steps: number): number {
  if (step <= 0) return a;
  if (step >= steps) return b;
  // (packed colours are 24 bits of RGB: the pair and the step make one exact key)
  const key = ((a & 0xffffff) * 16777216 + (b & 0xffffff)) * 16 + step;
  let c = oklabMemo.get(key);
  if (c === undefined) {
    if (oklabMemo.size > 50000) oklabMemo.clear();
    const t = step / steps;
    const p = toOklab(a);
    const q = toOklab(b);
    c = fromOklab(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t);
    oklabMemo.set(key, c);
  }
  return c;
}
