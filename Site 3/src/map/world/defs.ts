/**
 * Building blocks for the trains and ferries of the world beyond Europe: each region's file lists
 * its countries' fleets (liveries as in trains.ts), its timetabled services and its ferry lines.
 */
import type { Service, TrainType } from "../trains";

/** A train type: id, name, operator, home country (ISO alpha-3), service, [front, body, stripe], cars, countries it also runs in. */
export const T = (
  id: string,
  name: string,
  operator: string,
  country: string,
  service: Service,
  colours: [string, string, string],
  cars: number,
  abroad?: string[]
): TrainType => ({ id, name, operator, country, service, colours, cars, abroad });

/** A stop: [name, lat, lon]; a name starting with "~" is only passed through (a waypoint). */
export type Stop = [string, number, number];

/** A timetabled service: [name, train id, average speed km/h, minutes between departures each way, stops]. */
export type RouteSpec = [string, string, number, number, Stop[]];

/** A ferry line: [name, operator, [hull, superstructure, funnel], speed km/h, minutes between sailings, ports and waypoints]. */
export type FerrySpec = [string, string, [string, string, string], number, number, Stop[]];

/** A waypoint at sea (keeps a ferry to open water). */
export const wp = (lat: number, lon: number): Stop => ["~", lat, lon];

export interface Region {
  name: string;
  /** Countries (ISO alpha-3) with a railway that this region gives a fleet. */
  countries: string[];
  trains: TrainType[];
  routes: RouteSpec[];
  ferries: FerrySpec[];
}
