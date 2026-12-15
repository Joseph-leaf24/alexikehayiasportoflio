/**
 * The road traffic's kinds of vehicle (cars, taxis, vans, lorries and buses) and how they look in
 * each country: black cabs and red double-deckers in Britain, yellow cabs and school buses in North
 * America, cream taxis in Germany and so on (pixel-art approximations, nobody's livery). The
 * country is looked up once for a whole section of the map (about 80 km square) and kept, not for
 * every vehicle.
 */
import { OSM_ROAD } from "./osmCodes";

export const VEHICLE = { Car: 0, Taxi: 1, Van: 2, Truck: 3, Bus: 4 } as const;
export type Vehicle = (typeof VEHICLE)[keyof typeof VEHICLE];

/** Length and width (metres) of each kind. */
export const VEHICLE_SIZE: [number, number][] = [
  [4.5, 1.9],
  [4.7, 1.9],
  [5.6, 2.1],
  [16.5, 2.55],
  [12, 2.55],
];

export interface RoadStyle {
  /** Taxi body and roof sign. */
  taxi: string;
  sign: string;
  /** Bus body and stripe; double-deckers. */
  bus: string;
  stripe: string;
  double: boolean;
}

const BASE: RoadStyle = { taxi: "#f0c419", sign: "#2a2c33", bus: "#e6e1d6", stripe: "#1f4fa0", double: false };

const STYLES: Record<string, Partial<RoadStyle>> = {
  GBR: { taxi: "#1a1a1e", sign: "#f0c419", bus: "#c8281e", stripe: "#f0c419", double: true },
  IRL: { taxi: "#e6e1d6", sign: "#f0c419", bus: "#f0c419", stripe: "#1f4fa0" },
  HKG: { taxi: "#c8281e", sign: "#e6e1d6", bus: "#e6e1d6", stripe: "#c8281e", double: true },
  USA: { taxi: "#f5c400", sign: "#2a2c33", bus: "#f0b400", stripe: "#2a2c33" },
  CAN: { taxi: "#f5c400", sign: "#2a2c33", bus: "#f0b400", stripe: "#2a2c33" },
  DEU: { taxi: "#efe6c8", sign: "#f0c419", bus: "#f0c419", stripe: "#2a2c33" },
  AUT: { taxi: "#2a2c33", sign: "#f0c419", bus: "#c8281e", stripe: "#e6e1d6" },
  CHE: { taxi: "#2a2c33", sign: "#f0c419", bus: "#1f4fa0", stripe: "#e6e1d6" },
  NLD: { taxi: "#2a2c33", sign: "#1f4fa0", bus: "#e6e1d6", stripe: "#c8281e" },
  BEL: { taxi: "#2a2c33", sign: "#e6e1d6", bus: "#f0c419", stripe: "#c8281e" },
  FRA: { taxi: "#2a2c33", sign: "#3ad27a", bus: "#e6e1d6", stripe: "#3a8a5a" },
  ITA: { taxi: "#e6e1d6", sign: "#2a2c33", bus: "#f0942a", stripe: "#e6e1d6" },
  ESP: { taxi: "#e6e1d6", sign: "#c8281e", bus: "#c8281e", stripe: "#e6e1d6" },
  PRT: { taxi: "#2a2c33", sign: "#3ad27a", bus: "#f0c419", stripe: "#2a2c33" },
  SWE: { taxi: "#e6e1d6", sign: "#f0c419", bus: "#c8281e", stripe: "#e6e1d6" },
  NOR: { taxi: "#2a2c33", sign: "#e6e1d6", bus: "#c8281e", stripe: "#2a2c33" },
  DNK: { taxi: "#2a2c33", sign: "#3ad27a", bus: "#f0c419", stripe: "#c8281e" },
  POL: { taxi: "#e6e1d6", sign: "#f0c419", bus: "#c8281e", stripe: "#f0c419" },
  CZE: { taxi: "#f0c419", sign: "#2a2c33", bus: "#c8281e", stripe: "#e6e1d6" },
  JPN: { taxi: "#2f7d5a", sign: "#f0c419", bus: "#e6e1d6", stripe: "#2f7d5a" },
  KOR: { taxi: "#e8913a", sign: "#e6e1d6", bus: "#1f4fa0", stripe: "#e6e1d6" },
  CHN: { taxi: "#f0c419", sign: "#2a2c33", bus: "#3a8a5a", stripe: "#e6e1d6" },
  IND: { taxi: "#2a2c33", sign: "#f0c419", bus: "#c8281e", stripe: "#e6e1d6" },
  AUS: { taxi: "#e6e1d6", sign: "#f0c419", bus: "#1f4fa0", stripe: "#e6e1d6" },
  NZL: { taxi: "#2a2c33", sign: "#e6e1d6", bus: "#f0c419", stripe: "#2a2c33" },
  MEX: { taxi: "#d94f8a", sign: "#e6e1d6", bus: "#3a8a5a", stripe: "#e6e1d6" },
  BRA: { taxi: "#e6e1d6", sign: "#c8281e", bus: "#1f4fa0", stripe: "#f0c419" },
  ARG: { taxi: "#2a2c33", sign: "#f0c419", bus: "#c8281e", stripe: "#1f4fa0" },
  RUS: { taxi: "#f0c419", sign: "#2a2c33", bus: "#e6e1d6", stripe: "#1f4fa0" },
  TUR: { taxi: "#f0c419", sign: "#2a2c33", bus: "#e6e1d6", stripe: "#c8281e" },
  EGY: { taxi: "#e6e1d6", sign: "#2a2c33", bus: "#1f4fa0", stripe: "#e6e1d6" },
  ZAF: { taxi: "#e6e1d6", sign: "#c8281e", bus: "#f0c419", stripe: "#3a8a5a" },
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
export function pickVehicle(cls: number, r: number): Vehicle {
  const motorway = cls === OSM_ROAD.Motorway || cls === OSM_ROAD.Trunk;
  const town = cls === OSM_ROAD.Primary || cls === OSM_ROAD.Secondary || cls === OSM_ROAD.Tertiary;
  if (motorway) return r < 0.24 ? VEHICLE.Truck : r < 0.36 ? VEHICLE.Van : r < 0.39 ? VEHICLE.Bus : VEHICLE.Car;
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
];
