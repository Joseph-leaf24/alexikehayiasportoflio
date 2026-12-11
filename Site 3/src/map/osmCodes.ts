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
} as const;

/** Subclasses (of land cover or land use) that get their own pattern: orchards, vines, glass, plots. */
export const LAND_SUBCLASS: Record<string, number> = {
  orchard: LAND.Orchard,
  plant_nursery: LAND.Orchard,
  vineyard: LAND.Vineyard,
  greenhouse_horticulture: LAND.Greenhouse,
  greenhouse: LAND.Greenhouse,
  allotments: LAND.Allotment,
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

/** Road attr: class | ramp << 8 | bridge << 9. */
export const ROAD_RAMP = 1 << 8;
export const ROAD_BRIDGE = 1 << 9;

/** Waterway attr. */
export const WATERWAY = { River: 0, Canal: 1, Stream: 2, Ditch: 3 } as const;

/** Rail attr. */
export const RAIL = { Main: 0, Light: 1, Tram: 2, Siding: 3 } as const;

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
  cemetery: LAND.Cemetery,
  quarry: LAND.Quarry,
  railway: LAND.Railway,
  stadium: LAND.Sport,
  pitch: LAND.Sport,
  track: LAND.Sport,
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

/** Names of the layers a decoded tile carries. */
export const OSM_LAYERS = ["water", "land", "building", "road", "rail", "waterway"] as const;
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
} as const;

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
  campsite: OSM_LABEL.Hotel,
};
/** Poi classes too common to name (they would bury everything else). */
export const POI_SKIP = new Set(["parking", "bicycle_parking", "bus", "toilets", "information", "bench", "atm"]);
