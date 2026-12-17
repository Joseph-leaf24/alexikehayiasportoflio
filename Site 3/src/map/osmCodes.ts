/**
 * Codes for OpenStreetMap features (OpenMapTiles schema, as served by OpenFreeMap), shared by the
 * worker that decodes tiles and the renderer that draws them. Each decoded tile becomes a handful of
 * geometry layers in the same format as public/data (see geometry.ts), with these codes as attrs.
 */

/** Land cover and land use, drawn under everything else (higher codes win where they overlap). */
export const LAND = {
  None: 0,
  Wood: 1,
  Farmland: 2,
  Grass: 3,
  Park: 4,
  Wetland: 5,
  Sand: 6,
  Rock: 7,
  Ice: 8,
  Residential: 9,
  Industrial: 10,
  Commercial: 11,
  Cemetery: 12,
  Quarry: 13,
  Railway: 14,
  Sport: 15,
  Civic: 16,
  Military: 17,
  Apron: 18,
  Taxiway: 19,
  Runway: 20,
  Orchard: 21,
  Vineyard: 22,
  Greenhouse: 23,
  Allotment: 24,
  /** Town squares and pedestrian streets drawn as areas, railway platforms, piers, bridge decks. */
  Plaza: 25,
  Platform: 26,
  Pier: 27,
  Bridge: 28,
  Golf: 29,
  Playground: 30,
  /** Rubbish tips (from their own file: the base map leaves them out). */
  Landfill: 31,
  /** Low bushes on rough ground (scrub, heath). */
  Scrub: 32,
  /** Flower beds in parks, squares and along avenues. */
  Flowerbed: 33,
  /** Clipped shrubs and hedges (OSM's shrubbery). */
  Hedge: 34,
  /** Long grass and wild flowers (meadow, grassland). */
  Meadow: 35,
  /** Running tracks: a tartan oval with its lanes, the infield inside. */
  Track: 36,
  /** Salt pans: shallow pools in a grid, white crusts to pink brine. */
  Saltpan: 37,
  /** Mud and sand flats the tide uncovers. */
  Mudflat: 38,
} as const;

/** Subclasses (of land cover or land use) that get their own pattern: orchards, vines, glass, plots. */
export const LAND_SUBCLASS: Record<string, number> = {
  orchard: LAND.Orchard,
  plant_nursery: LAND.Orchard,
  vineyard: LAND.Vineyard,
  greenhouse_horticulture: LAND.Greenhouse,
  greenhouse: LAND.Greenhouse,
  allotments: LAND.Allotment,
  golf_course: LAND.Golf,
  playground: LAND.Playground,
  scrub: LAND.Scrub,
  heath: LAND.Scrub,
  flowerbed: LAND.Flowerbed,
  shrubbery: LAND.Hedge,
  meadow: LAND.Meadow,
  grassland: LAND.Meadow,
  saltern: LAND.Saltpan,
  salt_pond: LAND.Saltpan,
  tidalflat: LAND.Mudflat,
};

/** Road classes as stored in the road buffer (value − 1). The first five match Natural Earth's. */
export const OSM_ROAD = {
  Motorway: 0,
  Trunk: 1,
  Primary: 2,
  Minor: 3,
  Ferry: 4,
  Secondary: 5,
  Tertiary: 6,
  Service: 7,
  Track: 8,
  Path: 9,
} as const;

/** Drawing order: small roads first so big ones are painted over them. */
export const ROAD_RANK = [8, 7, 6, 3, 9, 5, 4, 2, 1, 0];

/** Road attr: class | ramp << 8 | bridge << 9 | one-way << 10 | reversed << 11. */
export const ROAD_RAMP = 1 << 8;
export const ROAD_BRIDGE = 1 << 9;
/** One-way roads (traffic along the line), and those whose traffic runs against it. */
export const ROAD_ONEWAY = 1 << 10;
export const ROAD_REVERSE = 1 << 11;
/** A path for bicycles (OSM's cycleways): asphalt, red in the Low Countries. */
export const ROAD_CYCLE = 1 << 12;
/** A bridge's level (OpenStreetMap's layer, 1 – 7) from this bit: the decks of a stacked interchange. */
export const ROAD_LAYER_SHIFT = 13;
export const roadLayer = (attr: number) => (attr >>> ROAD_LAYER_SHIFT) & 7;
/** A car park's aisle (OSM's service=parking_aisle): bays either side, whatever land it crosses. */
export const ROAD_AISLE = 1 << 16;
/** Steps (OSM's path=steps): treads across the way, close up. */
export const ROAD_STEPS = 1 << 17;
/** A road being built (OSM's *_construction): bare earth and barriers, no traffic. */
export const ROAD_BUILD = 1 << 18;

/** Waterway attr. */
export const WATERWAY = { River: 0, Canal: 1, Stream: 2, Ditch: 3 } as const;

/** Rail attr. */
/** Railway classes; `Subway` is any line in a tunnel (metros underground), not drawn on the map. */
export const RAIL = { Main: 0, Light: 1, Tram: 2, Siding: 3, Subway: 4 } as const;

/** OpenStreetMap's railway subclasses that are main lines: standard and narrow gauge (most of Africa's), heritage lines. */
export const MAIN_RAIL = new Set(["rail", "narrow_gauge", "preserved"]);

/** A transit label's type (OsmLabel.sub): railway stations, halts, tram stops, metro stations, the rest. */
export const STATION = { Rail: 1, Halt: 2, Tram: 3, Metro: 4, Other: 5 } as const;
export const STATION_CLASS: Record<string, number> = {
  station: STATION.Rail,
  halt: STATION.Halt,
  tram_stop: STATION.Tram,
  subway: STATION.Metro,
};

/** Water polygon attr. */
export const WATER = { Ocean: 1, Lake: 2, Pool: 3 } as const;

export const LANDCOVER: Record<string, number> = {
  wood: LAND.Wood,
  forest: LAND.Wood,
  farmland: LAND.Farmland,
  grass: LAND.Grass,
  wetland: LAND.Wetland,
  sand: LAND.Sand,
  rock: LAND.Rock,
  ice: LAND.Ice,
};

/** Grass subclasses drawn as parks. */
export const PARKLIKE = new Set(["park", "garden", "village_green", "recreation_ground", "golf_course"]);

export const LANDUSE: Record<string, number> = {
  residential: LAND.Residential,
  suburb: LAND.Residential,
  quarter: LAND.Residential,
  neighbourhood: LAND.Residential,
  industrial: LAND.Industrial,
  garages: LAND.Industrial,
  dam: LAND.Industrial,
  commercial: LAND.Commercial,
  retail: LAND.Commercial,
  education: LAND.Civic,
  cemetery: LAND.Cemetery,
  quarry: LAND.Quarry,
  railway: LAND.Railway,
  stadium: LAND.Sport,
  pitch: LAND.Sport,
  track: LAND.Track,
  playground: LAND.Park,
  theme_park: LAND.Park,
  zoo: LAND.Park,
  school: LAND.Civic,
  university: LAND.Civic,
  college: LAND.Civic,
  kindergarten: LAND.Civic,
  hospital: LAND.Civic,
  library: LAND.Civic,
  bus_station: LAND.Civic,
  military: LAND.Military,
};

export const ROAD_CLASS: Record<string, number> = {
  motorway: OSM_ROAD.Motorway,
  trunk: OSM_ROAD.Trunk,
  primary: OSM_ROAD.Primary,
  secondary: OSM_ROAD.Secondary,
  tertiary: OSM_ROAD.Tertiary,
  minor: OSM_ROAD.Minor,
  busway: OSM_ROAD.Minor,
  service: OSM_ROAD.Service,
  track: OSM_ROAD.Track,
  path: OSM_ROAD.Path,
  ferry: OSM_ROAD.Ferry,
};

/** Cable cars and lifts: big cabins, small gondolas, chairs, drag lifts (T-bars and ropes). */
export const AERIAL = { CableCar: 0, Gondola: 1, Chair: 2, Drag: 3 } as const;
export const AERIAL_CLASS: Record<string, number> = {
  cable_car: AERIAL.CableCar,
  gondola: AERIAL.Gondola,
  mixed_lift: AERIAL.Gondola,
  chair_lift: AERIAL.Chair,
};
/** Metres from a lift's line to each of its two ropes (up one, down the other). */
export const ropeGap = (cls: number) => (cls === AERIAL.CableCar ? 5 : cls === AERIAL.Drag ? 0 : 2.5);

/** Names of the layers a decoded tile carries. */
export const OSM_LAYERS = ["water", "land", "building", "road", "rail", "waterway", "aerial", "border"] as const;
/** Border attr: OSM's admin level (2 countries, 3 – 4 states and provinces), disputed above it. */
export const BORDER_DISPUTED = 1 << 4;
export type OsmLayerName = (typeof OSM_LAYERS)[number];

/** Named things streamed with the tiles: points of interest by kind, peaks, streets. */
export const OSM_LABEL = {
  Food: 0,
  Shop: 1,
  Culture: 2,
  Worship: 3,
  Health: 4,
  School: 5,
  Transit: 6,
  Hotel: 7,
  Poi: 8,
  Peak: 9,
  Street: 10,
  HouseNumber: 11,
  BusStop: 12,
  /** Suburbs, quarters, neighbourhoods and hamlets; park names; lakes, rivers and bays. */
  Neighbourhood: 13,
  Park: 14,
  Water: 15,
  /** A road number (A 13, E40) on a motorway (rank 0), trunk (1) or primary road (2). */
  RoadRef: 16,
  /** Fire and police stations (unnamed in the map's legend: drawn as plain points). */
  Fire: 17,
  Police: 18,
  /** A car park (unnamed, never drawn as a name): its lot's service roads are aisles. */
  Parking: 19,
  /** A thing on the ground, unnamed and never drawn as a name: its THING code is in `rank`. */
  Thing: 20,
} as const;

/**
 * Small things drawn on the ground close up, from OpenStreetMap's points: street furniture,
 * barriers, parked bikes, chargers, fuel canopies, monuments, helipads; and the sport a pitch is
 * marked out for (SPORT_BASE + a SPORT code), which picks the lines drawn on its area.
 */
export const THING = {
  Bin: 0,
  Recycling: 1,
  Bollard: 2,
  Barrier: 3,
  BikeRack: 4,
  MotoParking: 5,
  PostBox: 6,
  Phone: 7,
  Water: 8,
  Toilets: 9,
  Shelter: 10,
  Board: 11,
  Charger: 12,
  Fuel: 13,
  Artwork: 14,
  Monument: 15,
  Helipad: 16,
  Bench: 17,
  Picnic: 18,
  Bbq: 19,
  Subway: 20,
  BikeShare: 21,
  Taxi: 22,
  Kiosk: 23,
  IceCream: 24,
  Locker: 25,
} as const;
export const SPORT_BASE = 64;
export const SPORT = {
  Other: 0,
  Tennis: 1,
  Basketball: 2,
  Soccer: 3,
  Baseball: 4,
  TableTennis: 5,
  Volleyball: 6,
  BeachVolleyball: 7,
  Boules: 8,
  Skate: 9,
  Cricket: 10,
  AmericanFootball: 11,
  Athletics: 12,
  Court: 13,
  Golf: 14,
} as const;
/** OpenMapTiles poi class or subclass to a THING. */
export const THING_CLASS: Record<string, number> = {
  waste_basket: THING.Bin,
  recycling: THING.Recycling,
  bollard: THING.Bollard,
  gate: THING.Barrier,
  lift_gate: THING.Barrier,
  cycle_barrier: THING.Barrier,
  bicycle_parking: THING.BikeRack,
  motorcycle_parking: THING.MotoParking,
  post_box: THING.PostBox,
  telephone: THING.Phone,
  drinking_water: THING.Water,
  toilets: THING.Toilets,
  shelter: THING.Shelter,
  board: THING.Board,
  map: THING.Board,
  charging_station: THING.Charger,
  fuel: THING.Fuel,
  artwork: THING.Artwork,
  monument: THING.Monument,
  memorial: THING.Monument,
  bench: THING.Bench,
  picnic_site: THING.Picnic,
  picnic_table: THING.Picnic,
  bbq: THING.Bbq,
  subway_entrance: THING.Subway,
  bicycle_rental: THING.BikeShare,
  taxi: THING.Taxi,
  kiosk: THING.Kiosk,
  ice_cream: THING.IceCream,
  parcel_locker: THING.Locker,
};
/** A pitch's sport (OSM's sport=*, the first of a list) to a SPORT code. */
export const SPORT_CLASS: Record<string, number> = {
  tennis: SPORT.Tennis,
  basketball: SPORT.Basketball,
  soccer: SPORT.Soccer,
  futsal: SPORT.Soccer,
  field_hockey: SPORT.Soccer,
  rugby_union: SPORT.Soccer,
  rugby_league: SPORT.Soccer,
  baseball: SPORT.Baseball,
  softball: SPORT.Baseball,
  table_tennis: SPORT.TableTennis,
  volleyball: SPORT.Volleyball,
  beachvolleyball: SPORT.BeachVolleyball,
  boules: SPORT.Boules,
  bowls: SPORT.Boules,
  skateboard: SPORT.Skate,
  cricket: SPORT.Cricket,
  american_football: SPORT.AmericanFootball,
  athletics: SPORT.Athletics,
  running: SPORT.Athletics,
  multi: SPORT.Court,
  netball: SPORT.Court,
  badminton: SPORT.Court,
  handball: SPORT.Court,
  schoolyard_handball: SPORT.Court,
  american_handball: SPORT.Court,
  padel: SPORT.Court,
  pickleball: SPORT.Court,
  four_square: SPORT.Court,
  golf: SPORT.Golf,
};

/** Place classes named as neighbourhoods, and how early each shows (lower first). */
export const PLACE_RANK: Record<string, number> = {
  suburb: 0,
  quarter: 1,
  island: 1,
  neighbourhood: 2,
  hamlet: 2,
  locality: 3,
  isolated_dwelling: 4,
};

/** OpenMapTiles poi classes by the kind of marker they get (others are plain points). */
export const POI_KIND: Record<string, number> = {
  restaurant: OSM_LABEL.Food,
  cafe: OSM_LABEL.Food,
  fast_food: OSM_LABEL.Food,
  bar: OSM_LABEL.Food,
  pub: OSM_LABEL.Food,
  beer: OSM_LABEL.Food,
  ice_cream: OSM_LABEL.Food,
  biergarten: OSM_LABEL.Food,
  food_court: OSM_LABEL.Food,
  shop: OSM_LABEL.Shop,
  grocery: OSM_LABEL.Shop,
  bakery: OSM_LABEL.Shop,
  butcher: OSM_LABEL.Shop,
  clothing_store: OSM_LABEL.Shop,
  convenience: OSM_LABEL.Shop,
  supermarket: OSM_LABEL.Shop,
  mall: OSM_LABEL.Shop,
  florist: OSM_LABEL.Shop,
  jewelry: OSM_LABEL.Shop,
  books: OSM_LABEL.Shop,
  hairdresser: OSM_LABEL.Shop,
  furniture: OSM_LABEL.Shop,
  hardware: OSM_LABEL.Shop,
  mobile_phone: OSM_LABEL.Shop,
  alcohol_shop: OSM_LABEL.Shop,
  shoe_shop: OSM_LABEL.Shop,
  gift: OSM_LABEL.Shop,
  museum: OSM_LABEL.Culture,
  attraction: OSM_LABEL.Culture,
  theatre: OSM_LABEL.Culture,
  cinema: OSM_LABEL.Culture,
  castle: OSM_LABEL.Culture,
  monument: OSM_LABEL.Culture,
  art_gallery: OSM_LABEL.Culture,
  zoo: OSM_LABEL.Culture,
  viewpoint: OSM_LABEL.Culture,
  music: OSM_LABEL.Culture,
  stadium: OSM_LABEL.Culture,
  place_of_worship: OSM_LABEL.Worship,
  hospital: OSM_LABEL.Health,
  doctors: OSM_LABEL.Health,
  dentist: OSM_LABEL.Health,
  pharmacy: OSM_LABEL.Health,
  veterinary: OSM_LABEL.Health,
  school: OSM_LABEL.School,
  college: OSM_LABEL.School,
  kindergarten: OSM_LABEL.School,
  university: OSM_LABEL.School,
  library: OSM_LABEL.School,
  railway: OSM_LABEL.Transit,
  ferry_terminal: OSM_LABEL.Transit,
  aerialway: OSM_LABEL.Transit,
  lodging: OSM_LABEL.Hotel,
  fire_station: OSM_LABEL.Fire,
  police: OSM_LABEL.Police,
  campsite: OSM_LABEL.Hotel,
};
/** Poi classes too common to name (they would bury everything else). */
export const POI_SKIP = new Set(["parking", "bicycle_parking", "toilets", "information", "bench", "atm"]);

/** Building colours as OpenMapTiles gives them (from building:colour or the material). */
const NAMED: Record<string, string> = {
  white: "#ffffff",
  lightgrey: "#d3d3d3",
  lightgray: "#d3d3d3",
  grey: "#808080",
  gray: "#808080",
  darkgrey: "#a9a9a9",
  darkgray: "#a9a9a9",
  silver: "#c0c0c0",
  black: "#202020",
  firebrick: "#b22222",
  brown: "#8b4513",
  maroon: "#800000",
  red: "#c0392b",
  wheat: "#f5deb3",
  beige: "#f5f5dc",
  tan: "#d2b48c",
  ivory: "#fffff0",
  linen: "#faf0e6",
  yellow: "#e8d36a",
  orange: "#e0883c",
  pink: "#e8b4b8",
  salmon: "#e08a72",
  green: "#5f8f5a",
  olive: "#808040",
  blue: "#5a7fa8",
  navy: "#2e3f66",
  sienna: "#a0522d",
  peru: "#cd853f",
  chocolate: "#8b4a2a",
  khaki: "#d6c98a",
  gainsboro: "#dcdcdc",
  whitesmoke: "#f5f5f5",
};

/** A CSS colour (hex or a common name) as RGB565, or 0 when there is none. */
export function colour565(c: unknown): number {
  if (typeof c !== "string" || !c) return 0;
  let hex = c.trim().toLowerCase();
  hex = NAMED[hex] ?? hex;
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/.exec(hex);
  if (!m) return 0;
  let h = m[1];
  if (h.length === 3) h = [...h].map((x) => x + x).join("");
  const n = parseInt(h, 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3) || 1;
}

/** RGB565 back to the palette's packed 0xAABBGGRR. */
export function from565(v: number) {
  const r = Math.round(((v >> 11) & 31) * 8.226);
  const g = Math.round(((v >> 5) & 63) * 4.048);
  const b = Math.round((v & 31) * 8.226);
  return ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
}

/**
 * A building's roof, from Overture's `roof_shape` and `roof_material` (OSM's roof:shape and
 * roof:material): packed with its roof colour into the building layer's second word per feature
 * (shape in bits 0 – 2, material in 3 – 6, colour as RGB565 in 16 – 31). 0 means not known.
 */
export const ROOF_SHAPE = { Flat: 1, Gable: 2, Hip: 3, Dome: 4, Skillion: 5 } as const;
export const ROOF_MAT = {
  Tiles: 1,
  Slate: 2,
  Metal: 3,
  Copper: 4,
  Concrete: 5,
  Glass: 6,
  Grass: 7,
  Thatch: 8,
  Wood: 9,
} as const;

const SHAPE_OF: Record<string, number> = {
  flat: ROOF_SHAPE.Flat,
  gabled: ROOF_SHAPE.Gable,
  saltbox: ROOF_SHAPE.Gable,
  gambrel: ROOF_SHAPE.Gable,
  round: ROOF_SHAPE.Gable,
  hipped: ROOF_SHAPE.Hip,
  half_hipped: ROOF_SHAPE.Hip,
  pyramidal: ROOF_SHAPE.Hip,
  mansard: ROOF_SHAPE.Hip,
  dome: ROOF_SHAPE.Dome,
  onion: ROOF_SHAPE.Dome,
  spherical: ROOF_SHAPE.Dome,
  skillion: ROOF_SHAPE.Skillion,
};

const MAT_OF: Record<string, number> = {
  roof_tiles: ROOF_MAT.Tiles,
  tiles: ROOF_MAT.Tiles,
  slate: ROOF_MAT.Slate,
  stone: ROOF_MAT.Slate,
  eternit: ROOF_MAT.Slate,
  metal: ROOF_MAT.Metal,
  plastic: ROOF_MAT.Metal,
  copper: ROOF_MAT.Copper,
  concrete: ROOF_MAT.Concrete,
  tar_paper: ROOF_MAT.Concrete,
  asphalt: ROOF_MAT.Concrete,
  gravel: ROOF_MAT.Concrete,
  glass: ROOF_MAT.Glass,
  grass: ROOF_MAT.Grass,
  thatch: ROOF_MAT.Thatch,
  wood: ROOF_MAT.Wood,
};

/** A roof's shape, material and colour as one word (see ROOF_SHAPE). */
export function roofWord(shape: unknown, material: unknown, colour: unknown): number {
  const s = SHAPE_OF[String(shape ?? "")] ?? 0;
  const m = MAT_OF[String(material ?? "")] ?? 0;
  return (s | (m << 3) | (colour565(colour) << 16)) >>> 0;
}

/** Cells across a tile's building-height grid (as the local-data server sends it). */
export const HEIGHTS_GRID = 32;

/**
 * A height (metres) for a building with none mapped, from the average building height where it
 * stands (GHSL's 100 m cells): small footprints stay low however tall their neighbours (a hut is
 * not a tower), big ones take the whole of it, and each its own share (`rnd`, 0 – 1), so a block
 * is not all one height. No average (nothing built there, as far as GHSL saw): a two-storey house.
 */
export function estimateHeight(average: number, areaM2: number, rnd: number): number {
  if (!(average > 0)) return 7;
  const cap = areaM2 < 50 ? 6 : areaM2 < 120 ? 10 : areaM2 < 300 ? 18 : areaM2 < 1000 ? 40 : Infinity;
  return Math.max(3, Math.min(cap, average * (0.7 + 0.6 * rnd)));
}
