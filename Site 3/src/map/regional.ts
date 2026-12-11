/**
 * What towns look like from above, region by region: terracotta tiles and white walls around the
 * Mediterranean, slate in Britain and northern France, red clay in central Europe, painted metal
 * and falu-red walls in the Nordics, grey and green tin roofs further east. Also where beaches are
 * pale and where forests turn to conifers.
 */
import { rgba } from "./palette";

export interface TownColours {
  /** Pitched roofs, three tones (a town mixes them). */
  roofs: [number, number, number];
  walls: number;
  door: number;
}

const set = (roofs: [string, string, string], walls: string, door = "#4a3226"): TownColours => ({
  roofs: roofs.map((h) => rgba(h)) as [number, number, number],
  walls: rgba(walls),
  door: rgba(door),
});

export const TOWN_REGIONS = {
  aegean: set(["#b7552f", "#cf6a3d", "#e1dccf"], "#f1ece0", "#3d5f8a"),
  iberia: set(["#c0623a", "#d77a49", "#a85030"], "#f3eee2", "#5a3b2a"),
  italy: set(["#b5532f", "#c96a3e", "#a3492d"], "#e9d6b4"),
  britain: set(["#5c6069", "#8e4a3a", "#6c6f78"], "#9a5a43"),
  north: set(["#55606c", "#6b7480", "#a24a33"], "#e3dccb"),
  lowlands: set(["#a8442c", "#3f4147", "#b9573a"], "#8e4a36"),
  alps: set(["#5a4234", "#6d6f73", "#7e5a42"], "#efe9dc"),
  nordic: set(["#9e2f2a", "#33363d", "#5f7368"], "#a8402f", "#f0ead8"),
  east: set(["#8a8f96", "#5d7a64", "#8a4a32"], "#e8e1cf"),
  central: set(["#a3432f", "#b85537", "#4b4d55"], "#e6dcc8"),
};

/** The look of towns at a point. */
export function townColours(lon: number, lat: number): TownColours {
  const R = TOWN_REGIONS;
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
export const sandAt = (lat: number) => (lat < 47 ? SAND_SOUTH : SAND_NORTH);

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
export const shallowsAt = (lat: number) => (lat < 45.5 ? SHALLOWS.warm : SHALLOWS.cold);
