/**
 * The road traffic's kinds of vehicle (cars, taxis, vans, lorries and buses) and how they look in
 * each country: black cabs and red double-deckers in Britain, yellow cabs and school buses in North
 * America, cream taxis in Germany and so on (pixel-art approximations, nobody's livery). The
 * country is looked up once for a whole section of the map (about 80 km square) and kept, not for
 * every vehicle.
 */
import { OSM_ROAD } from "./osmCodes";

export const VEHICLE = {
  Car: 0,
  Taxi: 1,
  Van: 2,
  Truck: 3,
  Bus: 4,
  /** Scooters and motorbikes (and China's e-bikes), a rider on each. */
  Moto: 5,
  /** Three-wheelers: auto-rickshaws, tuk-tuks, kekes, bajajs. */
  Rickshaw: 6,
  /** Shared minibuses: matatus, jeepneys, marshrutkas, colectivos, minibus taxis. */
  Minibus: 7,
  Bike: 8,
  FireEngine: 9,
  Ambulance: 10,
  /** Farm tractors (some with a trailer) on country roads. */
  Tractor: 11,
  /** Bin lorries working their way slowly down the residential streets. */
  Refuse: 12,
  /** Police patrol cars, out from the stations and about town. */
  Police: 13,
} as const;
export type Vehicle = (typeof VEHICLE)[keyof typeof VEHICLE];

/** Length and width (metres) of each kind. */
export const VEHICLE_SIZE: [number, number][] = [
  [4.5, 1.9],
  [4.7, 1.9],
  [5.6, 2.1],
  [16.5, 2.55],
  [12, 2.55],
  [2.1, 0.8],
  [2.8, 1.4],
  [5.4, 2],
  [1.8, 0.6],
  [9.5, 2.5],
  [6.2, 2.2],
  [4.4, 2.3],
  [9.2, 2.5],
  [4.8, 1.9],
];

/** What each kind is called, in play messages. */
export const VEHICLE_NAMES = [
  "Car",
  "Taxi",
  "Van",
  "Lorry",
  "Bus",
  "Scooter",
  "Rickshaw",
  "Minibus",
  "Bicycle",
  "Fire engine",
  "Ambulance",
  "Tractor",
  "Bin lorry",
  "Police car",
];

/** Kinds that run with blue lights: they drive faster and others make way. */
export const isEmergency = (vt: number) => vt === VEHICLE.FireEngine || vt === VEHICLE.Ambulance;
/** Kinds narrower than a car: two-wheelers keep to the kerb side of the lane. */
export const isTwoWheel = (vt: number) => vt === VEHICLE.Moto || vt === VEHICLE.Bike;

export interface RoadStyle {
  /** Taxi body and roof sign. */
  taxi: string;
  sign: string;
  /** Bus body and stripe; double-deckers. */
  bus: string;
  stripe: string;
  double: boolean;
  /** Three-wheeler body and canopy; shared minibus body and band. */
  rick: string;
  canopy: string;
  mini: string;
  band: string;
  /** Fire engine body; ambulance body and its stripe. */
  fire: string;
  amb: string;
  ambStripe: string;
}

const BASE: RoadStyle = {
  taxi: "#f0c419",
  sign: "#2a2c33",
  bus: "#e6e1d6",
  stripe: "#1f4fa0",
  double: false,
  rick: "#f0c419",
  canopy: "#2a2c33",
  mini: "#e6e1d6",
  band: "#1f4fa0",
  fire: "#c8281e",
  amb: "#f4f1ea",
  ambStripe: "#c8281e",
};

const STYLES: Record<string, Partial<RoadStyle>> = {
  GBR: {
    taxi: "#1a1a1e",
    sign: "#f0c419",
    bus: "#c8281e",
    stripe: "#f0c419",
    double: true,
    amb: "#f0d419",
    ambStripe: "#2f8a4a",
  },
  IRL: { taxi: "#e6e1d6", sign: "#f0c419", bus: "#f0c419", stripe: "#1f4fa0" },
  HKG: { taxi: "#c8281e", sign: "#e6e1d6", bus: "#e6e1d6", stripe: "#c8281e", double: true },
  USA: { taxi: "#f5c400", sign: "#2a2c33", bus: "#f0b400", stripe: "#2a2c33", amb: "#f4f1ea", ambStripe: "#e8502a" },
  CAN: { taxi: "#f5c400", sign: "#2a2c33", bus: "#f0b400", stripe: "#2a2c33" },
  DEU: { taxi: "#efe6c8", sign: "#f0c419", bus: "#f0c419", stripe: "#2a2c33", amb: "#f4f1ea", ambStripe: "#e8502a" },
  AUT: { taxi: "#2a2c33", sign: "#f0c419", bus: "#c8281e", stripe: "#e6e1d6" },
  CHE: { taxi: "#2a2c33", sign: "#f0c419", bus: "#1f4fa0", stripe: "#e6e1d6" },
  NLD: { taxi: "#2a2c33", sign: "#1f4fa0", bus: "#e6e1d6", stripe: "#c8281e" },
  BEL: { taxi: "#2a2c33", sign: "#e6e1d6", bus: "#f0c419", stripe: "#c8281e" },
  FRA: { taxi: "#2a2c33", sign: "#3ad27a", bus: "#e6e1d6", stripe: "#3a8a5a", amb: "#f4f1ea", ambStripe: "#f0c419" },
  ITA: { taxi: "#e6e1d6", sign: "#2a2c33", bus: "#f0942a", stripe: "#e6e1d6" },
  ESP: { taxi: "#e6e1d6", sign: "#c8281e", bus: "#c8281e", stripe: "#e6e1d6" },
  PRT: { taxi: "#2a2c33", sign: "#3ad27a", bus: "#f0c419", stripe: "#2a2c33" },
  SWE: { taxi: "#e6e1d6", sign: "#f0c419", bus: "#c8281e", stripe: "#e6e1d6" },
  NOR: { taxi: "#2a2c33", sign: "#e6e1d6", bus: "#c8281e", stripe: "#2a2c33" },
  DNK: { taxi: "#2a2c33", sign: "#3ad27a", bus: "#f0c419", stripe: "#c8281e" },
  POL: { taxi: "#e6e1d6", sign: "#f0c419", bus: "#c8281e", stripe: "#f0c419" },
  CZE: { taxi: "#f0c419", sign: "#2a2c33", bus: "#c8281e", stripe: "#e6e1d6" },
  JPN: { taxi: "#2f7d5a", sign: "#f0c419", bus: "#e6e1d6", stripe: "#2f7d5a", amb: "#f4f1ea", ambStripe: "#c8281e" },
  KOR: { taxi: "#e8913a", sign: "#e6e1d6", bus: "#1f4fa0", stripe: "#e6e1d6" },
  CHN: {
    taxi: "#f0c419",
    sign: "#2a2c33",
    bus: "#3a8a5a",
    stripe: "#e6e1d6",
    rick: "#c8281e",
    canopy: "#3a3d44",
    amb: "#f4f1ea",
    ambStripe: "#1f4fa0",
  },
  IND: {
    taxi: "#2a2c33",
    sign: "#f0c419",
    bus: "#c8281e",
    stripe: "#e6e1d6",
    rick: "#3f8a3a",
    canopy: "#f0c419",
    mini: "#e6e1d6",
    band: "#c8281e",
  },
  AUS: { taxi: "#e6e1d6", sign: "#f0c419", bus: "#1f4fa0", stripe: "#e6e1d6" },
  NZL: { taxi: "#2a2c33", sign: "#e6e1d6", bus: "#f0c419", stripe: "#2a2c33" },
  MEX: { taxi: "#d94f8a", sign: "#e6e1d6", bus: "#3a8a5a", stripe: "#e6e1d6", mini: "#3a8a5a", band: "#e6e1d6" },
  BRA: { taxi: "#e6e1d6", sign: "#c8281e", bus: "#1f4fa0", stripe: "#f0c419" },
  ARG: { taxi: "#2a2c33", sign: "#f0c419", bus: "#c8281e", stripe: "#1f4fa0" },
  RUS: {
    taxi: "#f0c419",
    sign: "#2a2c33",
    bus: "#e6e1d6",
    stripe: "#1f4fa0",
    mini: "#f0c419",
    band: "#e6e1d6",
    fire: "#c8281e",
    amb: "#f4f1ea",
    ambStripe: "#c8281e",
  },
  TUR: { taxi: "#f0c419", sign: "#2a2c33", bus: "#e6e1d6", stripe: "#c8281e" },
  EGY: { taxi: "#e6e1d6", sign: "#2a2c33", bus: "#1f4fa0", stripe: "#e6e1d6" },
  PAK: { taxi: "#f0c419", sign: "#2a2c33", bus: "#3a8a5a", stripe: "#e6e1d6", rick: "#3f8a3a", canopy: "#f0c419" },
  BGD: { taxi: "#2a2c33", sign: "#f0c419", bus: "#c8281e", stripe: "#e6e1d6", rick: "#3f8a3a", canopy: "#3a8a5a" },
  LKA: { rick: "#c8281e", canopy: "#2a2c33", bus: "#c8281e", stripe: "#f0c419" },
  THA: {
    taxi: "#d94f8a",
    sign: "#e6e1d6",
    bus: "#e8913a",
    stripe: "#e6e1d6",
    rick: "#1f4fa0",
    canopy: "#f0c419",
    mini: "#c8281e",
    band: "#e6e1d6",
  },
  VNM: { taxi: "#3a8a5a", sign: "#e6e1d6", bus: "#3a8a5a", stripe: "#f0c419" },
  IDN: {
    taxi: "#2f7fb8",
    sign: "#e6e1d6",
    bus: "#c8281e",
    stripe: "#e6e1d6",
    rick: "#e8502a",
    canopy: "#2a2c33",
    mini: "#2f7fb8",
    band: "#f0c419",
  },
  MYS: { taxi: "#c8281e", sign: "#e6e1d6", bus: "#e6e1d6", stripe: "#c8281e" },
  PHL: {
    taxi: "#e6e1d6",
    sign: "#f0c419",
    bus: "#2f7fb8",
    stripe: "#e6e1d6",
    rick: "#c8281e",
    canopy: "#2f7fb8",
    mini: "#c9ccd2",
    band: "#c8281e",
  },
  KEN: { mini: "#f0c419", band: "#d94f8a", rick: "#f0c419", canopy: "#2a2c33" },
  UGA: { mini: "#e6e1d6", band: "#1f4fa0" },
  NGA: {
    taxi: "#f0c419",
    sign: "#2a2c33",
    bus: "#f0c419",
    stripe: "#2a2c33",
    rick: "#f0c419",
    canopy: "#3a8a5a",
    mini: "#f0c419",
    band: "#2a2c33",
  },
  ARE: { taxi: "#efe6c8", sign: "#c8281e" },
  ZAF: { taxi: "#e6e1d6", sign: "#c8281e", bus: "#f0c419", stripe: "#3a8a5a", mini: "#f4f1ea", band: "#8a8f96" },
};

/** How the taxis and buses of a country (ISO alpha-3) look. */
export function roadStyle(a3: string): RoadStyle {
  return { ...BASE, ...STYLES[a3] };
}

/** Van bodies, lorry trailers and curtains. */
export const VANS = ["#e6e1d6", "#f4f6f8", "#8a8f96", "#1f4fa0", "#c8281e", "#2f6b3a"];
export const TRAILERS = ["#e6e1d6", "#f4f6f8", "#8a8f96", "#2f7d9a", "#c8502e", "#d9a82a", "#5c8a3e", "#3a3d44"];

/**
 * Which kind of vehicle for a road of class `cls` (OSM_ROAD), `r` a random number: lorries on the
 * motorways and trunk roads, buses and taxis in town, vans everywhere.
 */
export function pickVehicle(cls: number, r: number, t: Traffic = TRAFFIC_BASE, zone: number = ZONE.Town): Vehicle {
  const motorway = cls === OSM_ROAD.Motorway || cls === OSM_ROAD.Trunk;
  // First the region's own kinds: bicycles and three-wheelers keep off the motorways, fewer
  // scooters on them; whatever is left is shared out as before
  const shares = motorway ? [0, t.moto * 0.4, 0, t.mini * 0.6] : [t.bike, t.moto, t.rick, t.mini];
  const kinds = [VEHICLE.Bike, VEHICLE.Moto, VEHICLE.Rickshaw, VEHICLE.Minibus];
  let acc = 0;
  for (let k = 0; k < 4; k++) {
    acc += shares[k];
    if (r < acc) return kinds[k];
  }
  r = (r - acc) / (1 - acc);
  // A fire engine or an ambulance now and then in town
  const town0 = cls !== OSM_ROAD.Service && cls !== OSM_ROAD.Track && !motorway;
  if (town0 && r < 0.004) return VEHICLE.FireEngine;
  if (town0 && r < 0.01) return VEHICLE.Ambulance;
  // A police car on patrol; bin lorries on their rounds down the side streets
  if (town0 && r < 0.017) return VEHICLE.Police;
  if ((cls === OSM_ROAD.Minor || cls === OSM_ROAD.Tertiary) && zone !== ZONE.Farm && r < 0.03) return VEHICLE.Refuse;
  const town = cls === OSM_ROAD.Primary || cls === OSM_ROAD.Secondary || cls === OSM_ROAD.Tertiary;
  // The freight corridors: about three in ten on a motorway are lorries
  if (motorway) return r < 0.3 ? VEHICLE.Truck : r < 0.42 ? VEHICLE.Van : r < 0.45 ? VEHICLE.Bus : VEHICLE.Car;
  // Factories, warehouses and docks: lorries and vans coming and going
  if (zone === ZONE.Industry) return r < 0.32 ? VEHICLE.Truck : r < 0.58 ? VEHICLE.Van : VEHICLE.Car;
  // Shops and offices: deliveries all day
  if (zone === ZONE.Commerce)
    return r < 0.08 ? VEHICLE.Truck : r < 0.3 ? VEHICLE.Van : r < 0.36 ? VEHICLE.Taxi : VEHICLE.Car;
  // Out among the fields: tractors, the odd lorry from the farms
  if (zone === ZONE.Farm && !town)
    return r < 0.14 ? VEHICLE.Tractor : r < 0.22 ? VEHICLE.Truck : r < 0.34 ? VEHICLE.Van : VEHICLE.Car;
  if (town)
    return r < 0.06
      ? VEHICLE.Truck
      : r < 0.17
        ? VEHICLE.Van
        : r < 0.24
          ? VEHICLE.Bus
          : r < 0.32
            ? VEHICLE.Taxi
            : VEHICLE.Car;
  return r < 0.03 ? VEHICLE.Truck : r < 0.12 ? VEHICLE.Van : r < 0.15 ? VEHICLE.Taxi : VEHICLE.Car;
}

/** Handling of each kind when the player drives it: top speed (m/s), acceleration, steering, toughness. */
export const HANDLING: { top: number; accel: number; steer: number; tough: number }[] = [
  { top: 110, accel: 17, steer: 2.7, tough: 1 },
  { top: 100, accel: 16, steer: 2.7, tough: 1 },
  { top: 80, accel: 12, steer: 2.3, tough: 1.4 },
  { top: 62, accel: 8, steer: 1.5, tough: 3 },
  { top: 58, accel: 8, steer: 1.6, tough: 2.5 },
  { top: 90, accel: 22, steer: 3.4, tough: 0.6 },
  { top: 40, accel: 9, steer: 3, tough: 0.8 },
  { top: 70, accel: 11, steer: 2.3, tough: 1.4 },
  { top: 25, accel: 7, steer: 3.6, tough: 0.4 },
  { top: 65, accel: 9, steer: 1.8, tough: 3.5 },
  { top: 90, accel: 14, steer: 2.5, tough: 1.6 },
  { top: 12, accel: 3, steer: 1.8, tough: 3 },
  { top: 55, accel: 7, steer: 1.6, tough: 3.2 },
  { top: 120, accel: 18, steer: 2.8, tough: 1.3 },
];

/** What goes on where a road runs: town, factories and docks, shops and offices, or farmland. */
export const ZONE = { Town: 0, Industry: 1, Commerce: 2, Farm: 3 } as const;

/**
 * Street life of a region, from fleet and trip statistics (rough shares of the moving traffic in
 * town, tuned by eye): how many motor vehicles a km of road carries next to the Netherlands
 * (`motor`), how many people walk (`people`), the shares of bicycles, scooters, three-wheelers and
 * shared minibuses, and how many private cars are white.
 */
export interface Traffic {
  motor: number;
  people: number;
  bike: number;
  moto: number;
  rick: number;
  mini: number;
  white: number;
}
const T = (motor: number, people: number, bike: number, moto: number, rick: number, mini: number, white: number) => ({
  motor,
  people,
  bike,
  moto,
  rick,
  mini,
  white,
});
export const TRAFFIC_BASE: Traffic = T(1.2, 1.3, 0.02, 0.08, 0, 0.02, 0.25);
const WEST = T(1.3, 1.5, 0.05, 0.06, 0, 0, 0.18);
const NORTH_AM = T(1.2, 0.8, 0.01, 0.01, 0, 0, 0.25);
const EAST_EU = T(1.5, 1.3, 0.01, 0.01, 0, 0.05, 0.2);
const LATIN = T(1.7, 1.8, 0.01, 0.15, 0.01, 0.08, 0.3);
const AFRICA = T(1.5, 2.5, 0, 0.22, 0.05, 0.15, 0.4);
const GULF = T(1.3, 0.5, 0, 0.01, 0, 0.02, 0.55);
const SOUTH_ASIA = T(2, 4, 0.02, 0.45, 0.15, 0.02, 0.4);
const SE_ASIA = T(1.8, 2.2, 0, 0.45, 0.02, 0.04, 0.5);
const TRAFFIC: Record<string, Traffic> = {
  NLD: T(1, 1, 0.45, 0.05, 0, 0, 0.18),
  DNK: T(1.1, 1.2, 0.3, 0.03, 0, 0, 0.18),
  ITA: T(1.4, 1.8, 0.03, 0.14, 0, 0, 0.2),
  GBR: T(1.5, 1.8, 0.03, 0.03, 0, 0, 0.18),
  FRA: T(1.4, 2, 0.04, 0.07, 0, 0, 0.18),
  CHN: T(1.6, 2, 0.06, 0.3, 0.02, 0, 0.5),
  HKG: T(1.5, 3.5, 0, 0.02, 0, 0.05, 0.45),
  TWN: T(1.8, 2.5, 0.02, 0.45, 0, 0, 0.45),
  JPN: T(1.2, 2.5, 0.04, 0.05, 0, 0, 0.45),
  KOR: T(1.2, 2.5, 0.02, 0.05, 0, 0, 0.45),
  VNM: T(2.5, 2.5, 0.01, 0.82, 0, 0.01, 0.5),
  IDN: T(2.2, 2.5, 0, 0.65, 0.01, 0.04, 0.5),
  THA: T(1.8, 2, 0, 0.35, 0.02, 0.05, 0.5),
  MYS: T(1.4, 1.2, 0, 0.3, 0, 0.01, 0.5),
  PHL: T(2, 3.5, 0, 0.25, 0.05, 0.12, 0.45),
  RUS: T(1.6, 1.3, 0.01, 0.01, 0, 0.05, 0.2),
  TUR: T(1.6, 2, 0.01, 0.03, 0, 0.05, 0.4),
  EGY: T(2, 3, 0.01, 0.05, 0.05, 0.1, 0.4),
  MEX: T(2, 1.8, 0.01, 0.08, 0, 0.08, 0.3),
  NGA: T(2, 3, 0, 0.2, 0.08, 0.15, 0.4),
  KEN: T(1.6, 2.5, 0, 0.15, 0.03, 0.2, 0.45),
  UGA: T(1.6, 2.5, 0, 0.4, 0, 0.12, 0.45),
  ZAF: T(1.3, 1.2, 0, 0.02, 0, 0.12, 0.4),
};
const GROUPS: [Traffic, string][] = [
  [WEST, "DEU BEL AUT CHE ESP PRT IRL SWE NOR FIN LUX ISL GRC MLT CYP AUS NZL ISR"],
  [NORTH_AM, "USA CAN"],
  [EAST_EU, "POL CZE SVK HUN ROU BGR SRB HRV SVN BIH MNE MKD ALB UKR BLR MDA LTU LVA EST KAZ GEO ARM AZE UZB"],
  [LATIN, "BRA ARG COL PER CHL ECU BOL VEN URY PRY GTM HND SLV NIC CRI PAN CUB DOM HTI JAM"],
  [
    AFRICA,
    "TZA GHA ETH RWA CMR CIV SEN MLI BFA NER TCD SDN SSD COD COG AGO ZMB ZWE MOZ MWI MDG BEN TGO SLE LBR GIN SOM",
  ],
  [GULF, "ARE SAU QAT KWT BHR OMN"],
  [SOUTH_ASIA, "IND PAK BGD NPL LKA"],
  [SE_ASIA, "KHM LAO MMR"],
];
for (const [t, list] of GROUPS) for (const a3 of list.split(" ")) TRAFFIC[a3] ??= t;
/** The street life of a country (ISO alpha-3). */
export const trafficOf = (a3: string): Traffic => TRAFFIC[a3] ?? TRAFFIC_BASE;

/**
 * Countries that drive on the left (ISO 3166 alpha-3): Britain and Ireland, Japan, most of South
 * and South-East Asia, southern and eastern Africa, Australia and New Zealand, parts of the
 * Caribbean.
 */
export const DRIVE_LEFT = new Set([
  "GBR",
  "IRL",
  "IMN",
  "JEY",
  "GGY",
  "MLT",
  "CYP",
  "JPN",
  "IND",
  "PAK",
  "BGD",
  "LKA",
  "NPL",
  "BTN",
  "MDV",
  "THA",
  "MYS",
  "SGP",
  "BRN",
  "IDN",
  "TLS",
  "HKG",
  "MAC",
  "AUS",
  "NZL",
  "PNG",
  "FJI",
  "SLB",
  "WSM",
  "TON",
  "ZAF",
  "NAM",
  "BWA",
  "ZWE",
  "ZMB",
  "MWI",
  "MOZ",
  "TZA",
  "KEN",
  "UGA",
  "LSO",
  "SWZ",
  "MUS",
  "SYC",
  "JAM",
  "TTO",
  "BRB",
  "BHS",
  "GUY",
  "SUR",
  "LCA",
  "VCT",
  "GRD",
  "DMA",
  "KNA",
  "ATG",
  "VGB",
  "VIR",
  "AIA",
  "MSR",
  "TCA",
  "CYM",
  "BMU",
  "FLK",
  "SHN",
  "NRU",
  "KIR",
  "TUV",
]);

/** Bin lorries' bodies: municipal green, white, orange, grey. */
export const REFUSE = ["#3f7d3a", "#e9ebe6", "#e07a2a", "#8a8f96"];

/** A country's police cars (body, stripe along the side): black and white in North America, else white and blue. */
export function policeLook(a3: string): [string, string] {
  if (a3 === "USA" || a3 === "CAN") return ["#1d1f24", "#f4f6f8"];
  if (a3 === "DEU" || a3 === "AUT") return ["#e9ebe6", "#2f6b8a"];
  if (a3 === "ITA") return ["#1f3a6a", "#e9ebe6"];
  return ["#f4f6f8", "#1f4fa0"];
}
