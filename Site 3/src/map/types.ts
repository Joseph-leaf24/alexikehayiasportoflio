/** Shapes of the files scripts/build-data.mjs writes to public/data. */

export interface Country {
  a3: string;
  iso2?: string;
  name: string;
  eu: boolean;
  /** Label point in Web Mercator [0, 1] units, or null when it falls outside the map. */
  label: [number, number] | null;
  labelRank: number;
}

export interface Meta {
  /** Art pixels along one tile edge. */
  art: number;
  /** CSS pixels one tile covers at an integer zoom. */
  tilePx: number;
  /** Zoom from which each level of detail is used. */
  lods: number[];
  /** Pannable area in Web Mercator units. */
  bounds: { x0: number; x1: number; y0: number; y1: number };
  /** The box the map opens on (all of bounds when absent). */
  home?: { x0: number; x1: number; y0: number; y1: number };
  terrain: { west: number; north: number; res: number; w: number; h: number };
  countries: Country[];
  /** Place-tile keys ("x-y") per tile zoom. */
  placeTiles: Record<string, string[]>;
  baseMaxZoom: number;
  maxPlaceZoom: number;
  searchShards: string[];
  /** Levels of detail each optional layer has; other layers have all of them. */
  layers: Record<string, number[]>;
  /**
   * The finer levels of detail come in chunks: Web Mercator tiles at zoom[lod], each holding every
   * layer clipped to the chunk plus `margin` (a share of a chunk) all round; `have` lists the
   * chunks that exist ("cx-cy"). Without it, each level is one file per layer.
   */
  chunks?: { zoom: number[]; margin: number; have: Record<string, string[]> };
}

/** A name that is not a settlement: [name, x, y, kind, minZoom]. */
export type LabelRec = [string, number, number, LabelKind, number];
export const LabelKind = { Sea: 0, Mountains: 1, Lake: 2, River: 3, Region: 4, Airport: 5, Port: 6 } as const;
export type LabelKind = (typeof LabelKind)[keyof typeof LabelKind];

/** [name, x, y, population, kind, minZoom, countryCode] */
export type PlaceRec = [string, number, number, number, number, number, string];

export const PlaceKind = { Village: 0, Town: 1, City: 2, Capital: 3 } as const;
export type PlaceKind = (typeof PlaceKind)[keyof typeof PlaceKind];

export interface Place {
  name: string;
  x: number;
  y: number;
  pop: number;
  kind: PlaceKind;
  minZoom: number;
  cc: string;
}

export const toPlace = (r: PlaceRec): Place => ({
  name: r[0],
  x: r[1],
  y: r[2],
  pop: r[3],
  kind: r[4] as PlaceKind,
  minZoom: r[5],
  cc: r[6],
});
