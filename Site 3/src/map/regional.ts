/**
 * What towns look like from above, region by region: terracotta tiles and white walls around the
 * Mediterranean, slate in Britain and northern France, red clay in central Europe, painted metal
 * and falu-red walls in the Nordics, grey and green tin roofs further east; beyond Europe, shingle
 * and metal in North America, terracotta in Latin America, grey and blue glazed tiles in East Asia,
 * flat pale roofs from North Africa to India, corrugated tin across Africa and Oceania. Also where
 * beaches are pale and where forests turn to conifers.
 */
import { rgba } from "./palette";

export interface TownColours {
  /** Pitched roofs, three tones (a town mixes them). */
  roofs: [number, number, number];
  walls: number;
  door: number;
  /** Wall colours a street mixes (painted render, brick, stone…), the first being `walls`. */
  wallTones: number[];
  /** How much of the region's own wall colour the concrete of mid-rise blocks takes (0 – 1). */
  blockTone: number;
}

const set = (
  roofs: [string, string, string],
  walls: string,
  door = "#4a3226",
  tones: string[] = [],
  blockTone = 0.25
): TownColours => ({
  roofs: roofs.map((h) => rgba(h)) as [number, number, number],
  walls: rgba(walls),
  door: rgba(door),
  wallTones: [walls, ...tones].map((h) => rgba(h)),
  blockTone,
});

export const TOWN_REGIONS = {
  aegean: set(["#b7552f", "#cf6a3d", "#e1dccf"], "#f1ece0", "#3d5f8a", ["#f6f3ec", "#e8e2d2"]),
  iberia: set(["#c0623a", "#d77a49", "#a85030"], "#f3eee2", "#5a3b2a", ["#efe2c4", "#e9d7a6", "#f6f2ea"]),
  italy: set(
    ["#b5532f", "#c96a3e", "#a3492d"],
    "#e9d6b4",
    undefined,
    ["#e3b98a", "#d99a6c", "#efe0c0", "#cf8f6a"],
    0.5
  ),
  britain: set(["#5c6069", "#8e4a3a", "#6c6f78"], "#9a5a43", undefined, ["#a8674c", "#8a4f3c", "#d9d2c2"], 0.4),
  north: set(["#55606c", "#6b7480", "#a24a33"], "#e3dccb"),
  lowlands: set(["#a8442c", "#3f4147", "#b9573a"], "#8e4a36"),
  alps: set(["#5a4234", "#6d6f73", "#7e5a42"], "#efe9dc"),
  nordic: set(["#9e2f2a", "#33363d", "#5f7368"], "#a8402f", "#f0ead8"),
  east: set(["#8a8f96", "#5d7a64", "#8a4a32"], "#e8e1cf"),
  central: set(["#a3432f", "#b85537", "#4b4d55"], "#e6dcc8"),
  america: set(["#5b5550", "#7a6a5c", "#3f4a55"], "#e8e2d6", "#6b3a2a", ["#d9d3c4", "#c9c2b0", "#b7c2c9"]),
  /** The American south-west: stucco in sand, peach and white under shingle and Spanish tile. */
  sunbelt: set(
    ["#b8613a", "#6e6a64", "#8a7a68"],
    "#ece1cb",
    "#5a3b2a",
    ["#f3eee4", "#e8cfae", "#e9d2c4", "#d9c39c", "#dfe3d2", "#efe0b8"],
    0.35
  ),
  /** The north-east's old cities: brownstone and red brick under flat tar roofs. */
  northeast: set(
    ["#4f4c4a", "#6b5a4c", "#3f454e"],
    "#8e4a36",
    "#3a2a22",
    ["#6e4b3b", "#a0583e", "#7a5244", "#cfc4ad", "#8a6a55"],
    0.7
  ),
  latin: set(
    ["#b85a34", "#c8714a", "#d9d2c3"],
    "#efe4cc",
    "#3e5f7d",
    ["#e7c86a", "#d9826a", "#8fbcc9", "#e8e0d0", "#c97a6a", "#b9cf8a"],
    0.5
  ),
  eastAsia: set(["#4b5563", "#3d5a7a", "#8a2f2a"], "#e3ddd0", "#7a2a22", ["#d6d6d0", "#c8cdd2", "#e8e4da"]),
  /** Painted concrete, streaked by the monsoon: off-white, pale yellow, pink, sky blue. */
  southAsia: set(
    ["#c9b89a", "#a85a3c", "#ddd3c0"],
    "#efe7d6",
    "#2f6f6a",
    ["#e9d48f", "#e3b7b0", "#a9c7d6", "#b8b3a6", "#d6c6a8", "#c9d9b0"],
    0.6
  ),
  desert: set(["#d8c6a0", "#c9b48a", "#e6dbc4"], "#eadcc0", "#4a6a8a"),
  africa: set(["#9aa1a8", "#a5532f", "#b9bec2"], "#d9c7a4", "#4a3226"),
  oceania: set(["#a33e2c", "#6f7a84", "#b65a3a"], "#efe9dc", "#2f4f6f"),
};

/** The look of towns outside Europe, by broad region. */
function worldColours(lon: number, lat: number): TownColours {
  const R = TOWN_REGIONS;
  if (lon < -30) {
    if (lat > 24 && lat < 36.5 && lon > -125 && lon < -79) return R.sunbelt;
    if (lat > 38.5 && lat < 45.5 && lon > -81 && lon < -66) return R.northeast;
    return lat > 23 ? R.america : R.latin;
  }
  if (lon > 110 && lat < -8) return R.oceania;
  if (lon > 165 || (lon > 110 && lat < 0)) return R.oceania;
  if (lat > 50 && lon > 60) return R.east;
  if (lon > 98 && lat > 18) return R.eastAsia;
  if (lon > 92) return R.southAsia;
  if (lon > 60 && lat > 36) return R.east;
  if (lon > 66) return R.southAsia;
  if (lat > 12 && lat < 38) return R.desert;
  return lat < 16 ? R.africa : R.desert;
}

/** The look of towns at a point. */
export function townColours(lon: number, lat: number): TownColours {
  const R = TOWN_REGIONS;
  if (lon < -32 || lon > 66 || lat < 34 || lat > 82) return worldColours(lon, lat);
  if (lat < 37.5 && lon > 35) return R.desert;
  if (lat < 42.5 && lon > 19) return R.aegean;
  if (lat < 43.8 && lon < 3.5) return R.iberia;
  if (lat < 45.5 && lon < 19) return R.italy;
  if (lat > 49.8 && lon < 1.8) return R.britain;
  if (lat >= 56 || (lat >= 54.5 && lon > 20 && lon < 28)) return lon > 28 ? R.east : R.nordic;
  if (lat > 50.7 && lat < 53.7 && lon > 3.2 && lon < 7.3) return R.lowlands;
  if (lon < 6.5) return R.north;
  if (lat < 47.6 && lat > 45.5 && lon > 6 && lon < 16.5) return R.alps;
  if (lon >= 23.5 || lat < 45.5) return R.east;
  return R.central;
}

/** Dry sand: pale and warm in the south, greyer on the northern seas. */
const SAND_SOUTH = rgba("#ecdcaa");
const SAND_NORTH = rgba("#d8d0b6");
export const sandAt = (lat: number) => (Math.abs(lat) < 47 ? SAND_SOUTH : SAND_NORTH);

/**
 * Chance that a tree is a conifer: the boreal north and the mountains are spruce and pine, the
 * lowlands of the west and south mostly broadleaf.
 */
export function coniferShare(lat: number, metres: number) {
  const north = (lat - 52) / 9;
  const high = (metres - 600) / 900;
  return Math.max(0, Math.min(1, Math.max(north, high, 0.15)));
}

/** Warm, clear seas are turquoise over the shallows; northern seas grey-green. */
export const SHALLOWS = {
  warm: [rgba("#3fa9b8"), rgba("#62c4c6"), rgba("#9fe0d6")],
  cold: [rgba("#3f7f92"), rgba("#5c98a3"), rgba("#8fbcbc")],
};
export const shallowsAt = (lat: number) => (Math.abs(lat) < 45.5 ? SHALLOWS.warm : SHALLOWS.cold);

/**
 * Of every eight trees in a town, how many are palms: most along the streets of the American
 * south-west, many in the tropics and round the Gulf, none in the cold.
 */
export function palmShare(lon: number, lat: number) {
  if (lon < -30 && lat > 24 && lat < 36.5 && lon > -125 && lon < -79) return 5;
  if (Math.abs(lat) < 27 && !(lon > 98 && lat > 18)) return 3;
  if (lat > 12 && lat < 33 && lon > 25 && lon < 62) return 3;
  return 0;
}

/** New York's five boroughs, where old roofs carry wooden water towers. */
export const waterTowersAt = (lon: number, lat: number) => lat > 40.55 && lat < 40.92 && lon > -74.1 && lon < -73.72;
