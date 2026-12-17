/**
 * Life on the map: trains run along the real railways, cars along the streets of the city in view,
 * barges up the rivers, ferries on their routes, ships across the open sea and planes between the
 * airports, each drawn as a few pixels on a canvas over the tiles. The tracks come from the map's
 * own data (OpenStreetMap close up, Natural Earth further out), so everything moves where it would.
 */
import { clipSegment, type Layer } from "./geometry";
import { Atmosphere, type Frame as SkyFrame } from "./atmosphere";
import { pavementM, ROAD_LEVEL } from "./render";
import { drawPlant, PLANT_REACH_M, plantReachM, plantsIn, plumeOf, stackOf } from "./plants";
import { GANGS, Play, type Ped, type PlayHud, type PlayWorld, type Ride, type TrafficCar } from "./play";
import { inBuilding, landAt, nearestOnLine, nearestRoad, type OnLine } from "./solid";
import { angle, Extras, laneAt, ROUTE_SAMPLES, routesThrough, slerp, unit } from "./extras";
import { kmPerUnit, latToY, lonToX, visibleTiles, worldPx, wrapDx, yToLat, type View } from "./mercator";
import type { OsmLabel, OsmStore, OsmTile } from "./osm";
import {
  AERIAL,
  LAND,
  OSM_LABEL,
  OSM_ROAD,
  RAIL,
  STATION,
  ROAD_ONEWAY,
  ROAD_REVERSE,
  roadLayer,
  ROAD_BUILD,
  ropeGap,
  WATERWAY,
} from "./osmCodes";
import type { FerryLine } from "./ferries";
import {
  isHidden,
  poseAt,
  runningAt,
  timetableNow,
  trainsAt,
  type LaidRoute,
  type Route,
  type Running,
  type Timetabled,
} from "./railways";
import { layNets, type Laying } from "./railFeed";
import type { MapData } from "./store";
import { countryAt, pickTrain, WAGONS, type TrainType } from "./trains";
import { LabelKind } from "./types";
import {
  DRIVE_LEFT,
  policeLook,
  REFUSE,
  ZONE,
  isEmergency,
  isTwoWheel,
  pickVehicle,
  roadStyle,
  trafficOf,
  TRAILERS,
  VANS,
  VEHICLE,
  VEHICLE_SIZE,
  type RoadStyle,
  type Traffic,
} from "./vehicles";
import {
  barge,
  bus,
  cabin,
  canalBoat,
  car,
  carriage,
  drawSprite,
  ferry,
  heli,
  locomotive,
  plane,
  ship,
  taxi,
  tram,
  truck,
  van,
  wagon,
  yacht,
  shade,
  rider,
  rickshaw,
  lorry,
  tractor,
  minibus,
  fireEngine,
  ambulance,
  refuseTruck,
  policeCar,
  drawFigure,
  figureOf,
  ROLE,
  type Sprite,
} from "./sprites";
import { Errands, HOSPITAL, localTime } from "./errands";

/** What the moving things need from the map. */
export interface LifeHost {
  readonly view: View;
  readonly tilePx: number;
  /** The tile zoom the map draws from. */
  readonly tileZoom: number;
  readonly data: MapData;
  readonly osm: OsmStore | null;
  /** 0 by day – 1 at night, at a Mercator point. */
  darkAt(x: number, y: number): number;
  /** Whether the map shows open water at a point (null when that part is not drawn yet). */
  waterAt(x: number, y: number): boolean | null;
  /** Move the view (play mode's camera follows the player). */
  setView?(v: Partial<View>): void;
  /** Draw the map now, in this frame. */
  renderNow?(): void;
  /** Draw no finer than this tile zoom (null: as fine as the view wants), while moving very fast. */
  setDetailCap?(z: number | null): void;
  /** Whether a tree's crown is drawn at a point (people pass unseen beneath). */
  treeAt?(x: number, y: number): boolean;
  /** Whether a raised roof or a wall is drawn there (close up, where buildings stand up). */
  behindBuildingAt?(x: number, y: number): boolean;
  /** The level of a raised deck drawn at a point (0: none). */
  deckAt?(x: number, y: number): number;
  /** Whether an underground station is drawn cut open at a point (its track or platforms). */
  stationAt?(x: number, y: number): boolean;
  /** The people of the town or city a point lies in (0 in the country). */
  populationAt?(x: number, y: number): number;
}

// ---------------------------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------------------------

export interface Pose {
  x: number;
  y: number;
  /** Unit direction of travel. */
  dx: number;
  dy: number;
}

/** A polyline in Mercator units with its length measured, to move along. */
export class Path {
  readonly cum: Float64Array;
  readonly length: number;

  /** The road class it belongs to (-1 for none), and whether traffic runs one way along it (1 or -1). */
  cls = -1;
  oneway = 0;
  /** A bridge's level (OpenStreetMap's layer; 0 on the ground). */
  layer = 0;
  /** Stations along a railway (distances along it), once looked up. */
  stops?: number[];

  constructor(readonly pts: Float64Array) {
    const n = pts.length / 2;
    this.cum = new Float64Array(n);
    for (let i = 1; i < n; i++)
      this.cum[i] = this.cum[i - 1] + Math.hypot(pts[i * 2] - pts[i * 2 - 2], pts[i * 2 + 1] - pts[i * 2 - 1]);
    this.length = this.cum[n - 1] ?? 0;
  }

  /** Where distance `s` along the path is, heading forwards (dir 1) or backwards (-1). */
  at(s: number, dir: 1 | -1, out: Pose = { x: 0, y: 0, dx: 1, dy: 0 }): Pose {
    const { cum, pts } = this;
    const n = cum.length;
    const t = Math.max(0, Math.min(this.length, s));
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (cum[mid] <= t) lo = mid;
      else hi = mid;
    }
    const seg = cum[hi] - cum[lo] || 1;
    const k = (t - cum[lo]) / seg;
    const ax = pts[lo * 2];
    const ay = pts[lo * 2 + 1];
    const bx = pts[hi * 2];
    const by = pts[hi * 2 + 1];
    out.x = ax + (bx - ax) * k;
    out.y = ay + (by - ay) * k;
    const len = Math.hypot(bx - ax, by - ay) || 1;
    out.dx = ((bx - ax) / len) * dir;
    out.dy = ((by - ay) / len) * dir;
    return out;
  }
}

/**
 * Segments of many paths in a grid, to find where a track carries on: across a tile edge (where
 * the vector tiles cut it) or at a junction.
 */
export class Network {
  private cells = new Map<number, number[]>();
  private refs: { path: Path; i: number }[] = [];

  constructor(
    readonly paths: Path[],
    private cell: number
  ) {
    for (const path of paths) {
      const p = path.pts;
      for (let i = 0; i + 3 < p.length; i += 2) {
        const r = this.refs.push({ path, i: i / 2 }) - 1;
        const c0 = Math.floor(Math.min(p[i], p[i + 2]) / cell);
        const c1 = Math.floor(Math.max(p[i], p[i + 2]) / cell);
        const r0 = Math.floor(Math.min(p[i + 1], p[i + 3]) / cell);
        const r1 = Math.floor(Math.max(p[i + 1], p[i + 3]) / cell);
        const add = (k: number) => {
          const list = this.cells.get(k);
          if (!list) this.cells.set(k, [r]);
          else if (list[list.length - 1] !== r) list.push(r);
        };
        if ((c1 - c0 + 1) * (r1 - r0 + 1) <= 64) {
          for (let cy = r0; cy <= r1; cy++) for (let cx = c0; cx <= c1; cx++) add(cy * 1048576 + cx);
          continue;
        }
        // A long segment (close up, vertices far apart): the cells along it, every half cell
        const n = Math.ceil((Math.hypot(p[i + 2] - p[i], p[i + 3] - p[i + 1]) / cell) * 2);
        if (n > 8192) continue;
        for (let q = 0; q <= n; q++) {
          const x = p[i] + ((p[i + 2] - p[i]) * q) / n;
          const y = p[i + 1] + ((p[i + 3] - p[i + 1]) * q) / n;
          add(Math.floor(y / cell) * 1048576 + Math.floor(x / cell));
        }
      }
    }
  }

  /** The other paths passing within `tol` of (x, y): the roads meeting at a junction there. */
  near(x: number, y: number, tol: number, not: Path) {
    const cx = Math.floor(x / this.cell);
    const cy = Math.floor(y / this.cell);
    const out = new Set<Path>();
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++)
        for (const r of this.cells.get((cy + dy) * 1048576 + cx + dx) ?? []) {
          const { path, i } = this.refs[r];
          if (path === not || out.has(path)) continue;
          const p = path.pts;
          const ax = p[i * 2];
          const ay = p[i * 2 + 1];
          const vx = p[i * 2 + 2] - ax;
          const vy = p[i * 2 + 3] - ay;
          const l2 = vx * vx + vy * vy || 1;
          const t = Math.max(0, Math.min(1, ((x - ax) * vx + (y - ay) * vy) / l2));
          if (Math.hypot(ax + vx * t - x, ay + vy * t - y) <= tol) out.add(path);
        }
    return out;
  }

  /**
   * A path that passes within `tol` of (x, y), other than `not`, and the distance along it and the
   * direction that best keep heading (hx, hy); null when the track ends here.
   */
  continueFrom(
    x: number,
    y: number,
    hx: number,
    hy: number,
    tol: number,
    not: Path,
    keep?: (p: Path) => boolean,
    ok?: (p: Path, dir: 1 | -1) => boolean,
    /** How straight on it must carry (the cosine of the sharpest turn allowed). */
    minAlong = 0,
    /** Only onto a path that begins (or ends) here, not one passing by. */
    endsOnly = false
  ) {
    const cx = Math.floor(x / this.cell);
    const cy = Math.floor(y / this.cell);
    let best: { path: Path; s: number; dir: 1 | -1 } | null = null;
    let bestScore = -Infinity;
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++)
        for (const r of this.cells.get((cy + dy) * 1048576 + cx + dx) ?? []) {
          const { path, i } = this.refs[r];
          if (path === not || (keep && !keep(path))) continue;
          const p = path.pts;
          const ax = p[i * 2];
          const ay = p[i * 2 + 1];
          const bx = p[i * 2 + 2];
          const by = p[i * 2 + 3];
          const vx = bx - ax;
          const vy = by - ay;
          const l2 = vx * vx + vy * vy || 1;
          const t = Math.max(0, Math.min(1, ((x - ax) * vx + (y - ay) * vy) / l2));
          const d = Math.hypot(ax + vx * t - x, ay + vy * t - y);
          if (d > tol) continue;
          const l = Math.sqrt(l2);
          const along = (vx * hx + vy * hy) / l;
          if (Math.abs(along) < minAlong) continue;
          const dir: 1 | -1 = along >= 0 ? 1 : -1;
          const s = path.cum[i] + t * l;
          if (endsOnly && s > tol && path.length - s > tol) continue;
          // Room left to run in that direction counts too: no turning into a stub
          const room = dir === 1 ? path.length - s : s;
          if (room < tol * 2 || (ok && !ok(path, dir))) continue;
          const score = Math.abs(along) - d / tol;
          if (score > bestScore) {
            bestScore = score;
            best = { path, s, dir };
          }
        }
    return best;
  }
}

/** The 8 directions sprites are drawn in: the nearest to (dx, dy), as whole-pixel steps. */
export function dir8(dx: number, dy: number): [number, number] {
  const a = Math.round((Math.atan2(dy, dx) / Math.PI) * 4);
  const DIRS: [number, number][] = [
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1],
  ];
  return DIRS[(a + 8) % 8];
}

// ---------------------------------------------------------------------------------------------
// Movers
// ---------------------------------------------------------------------------------------------

export type Kind = "train" | "tram" | "car" | "barge" | "ferry" | "ship" | "plane" | "walker" | "sail" | "cabin";

/** The filters for what moves: each hides some kinds. */
export type Filter = "trains" | "ships" | "planes" | "traffic" | "people";
export const FILTER_KINDS: Record<Filter, Kind[]> = {
  trains: ["train", "tram", "cabin"],
  ships: ["ship", "ferry", "barge", "sail"],
  planes: ["plane"],
  traffic: ["car"],
  people: ["walker"],
};

interface Mover {
  kind: Kind;
  /** Standing still until this time (ms, performance.now): hit by the player's car. */
  stunUntil?: number;
  /** Along a path… */
  path: Path | null;
  s: number;
  dir: 1 | -1;
  /** …or free (ships, planes): position and heading. */
  x: number;
  y: number;
  hx: number;
  hy: number;
  /** Planes fly to here. */
  tx: number;
  ty: number;
  /** Its own pace: a factor on its kind's speed. */
  speed: number;
  /** Livery and length (cars of a train, size of a ship). */
  look: number;
  size: number;
  /** A train's type: its operator's livery. */
  train?: TrainType;
  /** A road vehicle's kind (VEHICLE): car, taxi, van, lorry or bus. */
  vt?: number;
  /** The station (distance along its path) a train last stopped at, so it stops there once. */
  served?: number;
  /** A plane on a real route: the great circle between its airports (unit vectors, `ang` apart) and how far along. */
  gc?: { a: number[]; b: number[]; ang: number; t: number };
  /** A ship on a shipping lane: the heading it is turning towards (radians), chosen now and then. */
  steer?: number;
  /** The path it came off at its last junction (where `join` on its own path is), for the carriages still on it. */
  back?: { path: Path; dir: 1 | -1; s: number; join: number };
  /** Trail of recent positions (planes' contrails, ships' wakes). */
  trail: number[];
  age: number;
  /** A pedestrian: metres right of the path's line (its pavement), and the side it is crossing to. */
  side?: number;
  sideTo?: number;
  /** A pedestrian walking beside another (a friend, a parent): kept alongside them. */
  lead?: Mover;
  /** A road vehicle held up behind another this long (ms), so a jam at a junction clears. */
  held?: number;
  /** A road vehicle in a country that drives on the left. */
  left?: boolean;
  /** Pulled in at the kerb (a delivery, a fare): hazard lights on, others pass. */
  deliver?: boolean;
  /** The shop it last delivered to, so it moves on to the next. */
  shop?: number;
  /** Waiting at a red light (`red`), or in the queue behind something that is (`queued`). */
  red?: boolean;
  queued?: boolean;
  /** What controls the junction at the end of the road it is on: lights, give way, or none. */
  ctl?: { path: Path; kind: "light" | "yield" | "none"; stop: number; j: Junction | null; done?: boolean };
}

/** A junction with traffic lights: where, the axis of its first phase, its own timing. */
interface Junction {
  x: number;
  y: number;
  base: number;
  offset: number;
  /** Where its approaches stop (Mercator) and their heading, for the painted stop lines. */
  stops: { x: number; y: number; dx: number; dy: number; side: number }[];
  seen: number;
}

/** A helicopter over the city: an air ambulance to a hospital, the police circling, others passing over. */
interface Heli {
  x: number;
  y: number;
  /** Heading (radians) and where it is making for. */
  a: number;
  tx: number;
  ty: number;
  mode: "fly" | "orbit" | "descend" | "ground" | "climb" | "leave";
  /** When the circling or the wait on the ground ends (ms). */
  until: number;
  /** Height, 0 on the ground – 1 cruising. */
  alt: number;
  colour: string;
  role: "medic" | "police" | "other";
  look: number;
  /** The circle the police fly round. */
  r: number;
  turn: 1 | -1;
  /** When it touched down (ms). */
  since?: number;
}

const HELI_COLOURS = ["#e6e1d6", "#2a2c33", "#c8281e", "#3a6b4a", "#5a6e8a"];

/** A traffic light's cycle (ms): green one way, amber, then green the other way, amber. */
const CYCLE = 32000;
/** The light for traffic heading `a` (radians) at junction `j` at time `t`: 0 green, 1 amber, 2 red. */
function lightFor(j: Junction, a: number, t: number) {
  const axis = Math.abs(Math.cos(a - j.base)) >= Math.SQRT1_2 ? 0 : 1;
  const p = (((t + j.offset) % CYCLE) + CYCLE) % CYCLE;
  const half = CYCLE / 2;
  const mine = axis === 0 ? p : (p + half) % CYCLE;
  return mine < half - 3500 ? 0 : mine < half ? 1 : 2;
}

/** Real speeds (metres a second): everything moves at its true pace at every zoom (an airliner at
 * about 830 km/h crosses a city in a minute and a country in an hour, as it does). */
const REAL: Record<Kind, number> = {
  plane: 230,
  train: 33,
  tram: 9,
  car: 11,
  ferry: 9,
  barge: 3,
  ship: 7,
  walker: 1.4,
  sail: 3,
  cabin: 5,
};
/** Real sizes (metres): length and width. */
const SIZE: Record<Kind, [number, number]> = {
  plane: [45, 40],
  train: [26, 3],
  tram: [10, 2.6],
  car: [4.5, 1.9],
  ferry: [60, 14],
  barge: [85, 10],
  ship: [180, 28],
  walker: [0.6, 0.6],
  sail: [10, 3.4],
  cabin: [2.6, 2.2],
};
/** How much faster than town traffic a car goes on its road: motorways quick, side streets slow. */
function classPace(mv: { kind: string; path: Path | null }) {
  // Shunting in the yards: walking pace
  if (mv.kind === "train" && mv.path?.cls === RAIL.Siding) return 0.18;
  if (mv.kind !== "car" || !mv.path) return 1;
  const c = mv.path.cls;
  return c === OSM_ROAD.Motorway
    ? 2.6
    : c === OSM_ROAD.Trunk
      ? 2
      : c === OSM_ROAD.Primary
        ? 1.3
        : c === OSM_ROAD.Minor
          ? 0.8
          : 1;
}

const onSiding = (p: Path) => p.cls === RAIL.Siding;
const offSiding = (p: Path) => p.cls !== RAIL.Siding;

/** A canal boat (a glass-roofed tour boat), or the kind's usual size. */
const CANAL_BOAT: [number, number] = [22, 4.4];
function sizeOf(mv: { kind: string; path: Path | null; vt?: number }): [number, number] {
  if (mv.kind === "car") return VEHICLE_SIZE[mv.vt ?? 0];
  if (mv.kind === "barge" && mv.path?.cls === WATERWAY.Canal) return CANAL_BOAT;
  if (mv.kind === "cabin" && mv.path?.cls === AERIAL.CableCar) return [9, 4];
  if (mv.kind === "cabin" && mv.path?.cls === AERIAL.Chair) return [1, 2.6];
  return SIZE[mv.kind as Kind];
}

/** Screen pixels a second for a kind, `mPerCss` metres to the CSS pixel: its real speed. */
export const speedFor = (kind: Kind, mPerCss: number) => Math.min(320, REAL[kind] / mPerCss);

const LIVERIES = {
  car: ["#e6e1d6", "#2a2c33", "#c8281e", "#1f4fa0", "#8a8f96", "#f0c419", "#5c7a52", "#b8bcc4"],
  hull: ["#7a2620", "#22283a", "#2f4f7a", "#3a3d44"],
  cargo: ["#c8502e", "#2f7d9a", "#d9a82a", "#5c8a3e", "#a33a5a"],
};

const TRAM: [string, string, string] = ["#c8281e", "#e6e1d6", "#c8281e"];
/** A harbour or river ferry: dark blue hull, white decks, a red funnel. */
const LOCAL_FERRY: [string, string, string] = ["#2f4f7a", "#f4f1ea", "#c8281e"];
const PLAIN: [string, string, string] = ["#1f4fa0", "#d9dde4", "#1f4fa0"];
/** Front, body and stripe colours of a train or tram. */
const coloursOf = (mv: { kind: string; train?: TrainType }) =>
  mv.kind === "tram" ? TRAM : (mv.train?.colours ?? PLAIN);
/** The railways trains run on, as the map draws them: main lines, and light rail closer in. */
const keepMain = (a: number) => a === RAIL.Main;
const keepLight = (a: number) => a === RAIL.Main || a === RAIL.Light;

/**
 * Metres to the right of a road's line a vehicle drives: the right-hand lane (either lane of a
 * one-way road); scooters and bicycles spread across the kerb half of it, side by side where there
 * are many; blue-light vehicles out by the middle, passing.
 */
function laneSide(mv: Mover) {
  // (the kerb is on the left where traffic keeps left; pulled in, right up against it)
  const pulled = mv.deliver ? (mv.path?.oneway ? 1.6 : 1.4) * Math.sign(rightSide(mv) || 1) : 0;
  return (mv.left ? -1 : 1) * (rightSide(mv) + pulled);
}

function rightSide(mv: Mover) {
  const vt = mv.vt ?? 0;
  const oneway = !!mv.path?.oneway;
  const lane = oneway ? (mv.look & 1 ? 1 : -1) * 1.75 : 1.8;
  if (isTwoWheel(vt) || vt === VEHICLE.Rickshaw) {
    const spread = 1 + ((mv.look >>> 2) % 5) * 0.6;
    return oneway ? Math.sign(lane) * spread * 1.2 : spread + 0.4;
  }
  if (isEmergency(vt)) return oneway ? lane * 0.3 : 0.7;
  return lane;
}

/** Half a road's width in metres by class (where its junction's stop lines stand back to). */
const ROAD_M_HALF: Record<number, number> = { 0: 5.75, 1: 5, 2: 5, 3: 3, 5: 4.25, 6: 3.5, 7: 2.1 };

/** Tractors' paint: green, red, blue, orange, yellow. */
const TRACTORS = ["#3f7a3a", "#c8281e", "#1f4fa0", "#e8862a", "#e0b020"];

/** A way onto a road that is not against its one-way traffic. */
const oneWayOk = (p: Path, dir: 1 | -1) => !p.oneway || dir === p.oneway;

/** Metres right of a path's line a pedestrian walks: on its pavement, each at their own distance. */
function walkerSide(cls: number, z: number, look: number, right: boolean) {
  const spread = (((look >>> 3) % 5) - 2) * 0.18;
  const m = pavementM(cls, z);
  return (right ? 1 : -1) * (m ? m + spread : 0.5 + Math.abs(spread));
}

/** CSS pixels per sprite pixel: the size of the map's own art pixels (384 px tiles of 128). */
const SPRITE_PX = 3;

/** Where a train's carriage `d` behind its head is: along its path, or back on the one it came off. */
/** A metro train: silver cars striped in one of the line colours, a darker cab. */
const LINE_COLOURS = ["#c8281e", "#1f4fa0", "#f0c419", "#3a8a5a", "#e8913a", "#6a4c93", "#2f9a9a", "#d94f8a"];
function metroOf(a3: string, look: number): TrainType {
  const line = LINE_COLOURS[look % LINE_COLOURS.length];
  return {
    id: `metro-${line}`,
    name: "Metro",
    operator: "",
    country: a3,
    service: "regional",
    colours: [line, "#cdd2d8", line],
    cars: 6,
  };
}

/** How far (m) either side of a station underground a train shows: along its platform (METRO_HALF in render.ts). */
const PLATFORM_M = 80;

/**
 * Whether a train's point `d` behind its head is in a tunnel, out of sight: the map draws no track
 * there, so nor that part of the train (it runs on unseen, and comes out at the far end). At an
 * underground station it shows, standing at its platform and pulling in and out.
 */
/** Whether a train's carriage `d` behind its head is on an underground line. */
function underground(mv: Mover, d: number) {
  if (mv.kind !== "train") return false;
  const b = mv.back;
  const onIt = b ? mv.dir * (mv.s - b.join) : Infinity;
  return (b && d > onIt ? b.path : mv.path)?.cls === RAIL.Subway;
}

function inTunnel(mv: Mover, d: number) {
  if (!underground(mv, d)) return false;
  const b = mv.back;
  const onIt = b ? mv.dir * (mv.s - b.join) : Infinity;
  const onBack = !!b && d > onIt;
  const path = onBack ? b.path : mv.path;
  if (!path) return false;
  if (!path.stops) return true;
  const s = onBack ? b.s - b.dir * (d - onIt) : mv.s - mv.dir * d;
  const reach = PLATFORM_M / (kmPerUnit(yToLat(path.pts[1])) * 1000);
  return !path.stops.some((st) => Math.abs(st - s) < reach);
}

function behind(mv: Mover, d: number, p: Pose) {
  const b = mv.back;
  const onIt = b ? mv.dir * (mv.s - b.join) : Infinity;
  if (b && d > onIt) {
    const s = b.s - b.dir * (d - onIt);
    if (s < 0 || s > b.path.length) return false;
    b.path.at(s, b.dir, p);
    return true;
  }
  const s = mv.s - mv.dir * d;
  if (s < 0 || s > mv.path!.length) return false;
  mv.path!.at(s, mv.dir, p);
  return true;
}

const rand = (a: number, b: number) => a + Math.random() * (b - a);
const pick = <T>(list: T[]) => list[Math.floor(Math.random() * list.length)];
/** Whether x lies in [x0, x1] round the world (the span may start west of 0 or end past 1). */
const inSpan = (x: number, x0: number, x1: number) => Math.abs(wrapDx(x - (x0 + x1) / 2)) <= (x1 - x0) / 2;
/** How close two track ends must be to join: a few screen pixels, but never under the data's own grain. */
const joinTol = (W: number, y: number) => Math.max(6 / W, 1.5 / (kmPerUnit(yToLat(y)) * 1000));

/** How many of each kind fit the view: by screen area, and only from the zoom they make sense. */
function wanted(kind: Kind, zoom: number, area: number, walkFrom = 17) {
  const per = area / 250000;
  switch (kind) {
    case "plane":
      return Math.round(per * 0.8 + 1);
    case "ship":
      // Past zoom 18 a container ship would fill the screen: only barges and ferries come that close
      return zoom >= 3 && zoom < 18 ? Math.round(per * (zoom < 6 ? 7 : zoom < 10 ? 5 : zoom < 16 ? 2 : 1)) : 0;
    case "ferry":
      return zoom >= 5 ? Math.round(per * 3) : 0;
    case "train":
      return zoom >= 5 ? Math.round(per * (zoom < 8 ? 10 : zoom < 12 ? 8 : 5)) : 0;
    case "tram":
      return zoom >= 13 ? Math.round(per * 6) : 0;
    case "barge":
      return zoom >= 9 ? Math.round(per * 4) : 0;
    case "car":
      return zoom >= 12 ? Math.round(per * (zoom < 14 ? 40 : zoom < 17 ? 70 : zoom < 19 ? 40 : 22)) : 0;
    case "walker":
      return zoom >= walkFrom ? Math.round(per * (zoom < 17 ? 25 : 45)) : 0;
    case "sail":
      return zoom >= 9 ? Math.round(per * (zoom < 13 ? 8 : 5)) : 0;
    case "cabin":
      return zoom >= 14 ? Math.round(per * 25) : 0;
  }
}

/** Zooms the timetabled trains show at (beyond, the local trains on the detailed tracks take over). */
const TIMETABLE_MIN = 5;
const TIMETABLE_MAX = 10;
/** Zoom up to which the timetabled ferries show (beyond, the map's own ferry routes carry the boats). */
const FERRY_MAX = 12;
/** A timetabled ferry's length and beam (metres): a cruise ferry of the Baltic or the Channel. */
const FERRY_M: [number, number] = [150, 26];
/** Times as many timetabled trains as the timetables list (daily ones stay daily): a busy network. */
const DENSITY = 1.5;
/** The railway data the timetabled trains run on (Natural Earth main lines, level of detail 2). */
const RAIL_LOD = 2;

/** Each laid route's bounding box (Mercator), worked out once. */
const boxes = new WeakMap<LaidRoute<Timetabled>, [number, number, number, number]>();
function boxOf(l: LaidRoute<Timetabled>) {
  let b = boxes.get(l);
  if (!b) {
    b = [Infinity, Infinity, -Infinity, -Infinity];
    for (let i = 0; i < l.pts.length; i += 2) {
      b[0] = Math.min(b[0], l.pts[i]);
      b[1] = Math.min(b[1], l.pts[i + 1]);
      b[2] = Math.max(b[2], l.pts[i]);
      b[3] = Math.max(b[3], l.pts[i + 1]);
    }
    boxes.set(l, b);
  }
  return b;
}
/** The routes passing through a box: only their trains are worked out each frame. */
const through = <R extends Timetabled>(laid: LaidRoute<R>[], x0: number, y0: number, x1: number, y1: number) =>
  laid.filter((l) => {
    const b = boxOf(l);
    return b[2] >= x0 && b[0] <= x1 && b[3] >= y0 && b[1] <= y1;
  });

/** What there is to say about a train under the pointer. */
export interface TrainInfo {
  name: string;
  operator: string;
  service: string;
  /** For a timetabled train: its service, where it is heading and its next stop. */
  route?: string;
  to?: string;
  next?: string;
  standing?: boolean;
  colours: [string, string, string];
}

/** The train being followed, every frame: where it is, what it is and how far along its run. */
export interface FollowState {
  x: number;
  y: number;
  info: TrainInfo;
  /** 0 at its first stop, 1 at its last. */
  progress: number;
  /** In a tunnel or on a train ferry: out of sight for now. */
  inTunnel: boolean;
}

/** West, north, east and south edges of a part of the world. */
type Box = [number, number, number, number];
/** The ring round the view where traffic lives on out of sight: the view this many times as wide. */
const KEEP = 1.6;

const KINDS: Kind[] = ["plane", "ship", "ferry", "train", "tram", "barge", "car", "walker", "sail", "cabin"];
const PEOPLE = ["#c8281e", "#1f4fa0", "#f0c419", "#2a2c33", "#e6e1d6", "#5c7a52", "#d94f8a", "#e8913a"];
const HAIR = ["#2a1f18", "#5a3a22", "#c89a4a", "#1a1a1e", "#8a8f96"];
const TROUSERS = ["#2a3a5c", "#3a3d44", "#5c4a3a"];
/** How someone on foot is drawn: walking, standing, aiming or lying down. */
const pedPose = (q: Ped) =>
  q.state === "down" || q.state === "out"
    ? "down"
    : q.state === "walk" || q.state === "flee"
      ? "walk"
      : q.state === "fight"
        ? "aim"
        : "stand";

/** Puts one sprite pixel (u × u device pixels) on the life canvas, with a dark outline if asked. */
type Px = (x: number, y: number, c: string, outline?: boolean, size?: number) => void;

const OUTLINE = "rgba(13,11,20,0.82)";

/** The sprite pixels of one layer, kept in typed arrays that are reused from frame to frame. */
class SpriteBatch {
  private xy = new Float32Array(4096);
  /** Size of each square in device pixels (0: one sprite pixel). */
  private size = new Float32Array(2048);
  private colour: string[] = [];
  private lined = new Uint8Array(2048);
  private n = 0;
  private anyLined = false;

  add(x: number, y: number, c: string, outline: boolean, size = 0) {
    const i = this.n++;
    if (i >= this.lined.length) {
      const xy = new Float32Array(this.xy.length * 2);
      xy.set(this.xy);
      this.xy = xy;
      const sz = new Float32Array(this.size.length * 2);
      sz.set(this.size);
      this.size = sz;
      const lined = new Uint8Array(this.lined.length * 2);
      lined.set(this.lined);
      this.lined = lined;
    }
    this.xy[i * 2] = x;
    this.xy[i * 2 + 1] = y;
    this.size[i] = size;
    this.colour[i] = c;
    this.lined[i] = outline ? 1 : 0;
    if (outline) this.anyLined = true;
  }

  flush(ctx: CanvasRenderingContext2D, u: number, halo: number) {
    const { n, xy, size, colour, lined } = this;
    if (!n) return;
    if (this.anyLined) {
      ctx.fillStyle = OUTLINE;
      // One path for every outline: a single fill instead of one per pixel. Rectangles of one path
      // fill as their union under the nonzero rule, so overlaps don't darken
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        if (!lined[i]) continue;
        const s = (size[i] || u) + 2 * halo;
        ctx.rect(xy[i * 2] - halo, xy[i * 2 + 1] - halo, s, s);
      }
      ctx.fill();
    }
    let last = "";
    for (let i = 0; i < n; i++) {
      const c = colour[i];
      if (c !== last) {
        ctx.fillStyle = c;
        last = c;
      }
      const s = size[i] || u;
      ctx.fillRect(xy[i * 2], xy[i * 2 + 1], s, s);
    }
    this.n = 0;
    this.anyLined = false;
  }
}

export class Life {
  enabled = true;
  /** Whether the sky (clouds, birds, glints, smoke, aurora) is drawn. */
  skyOn = true;
  private movers: Mover[] = [];
  /** Real flight routes, shipping lanes and volcanoes, fetched when first wanted. */
  readonly extras: Extras | null;
  /** Play mode: the game on the streets (see play.ts), and its HUD a few times a second. */
  readonly play: Play;
  onPlay: ((hud: PlayHud | null) => void) | null = null;
  private hudAt = 0;
  /** The play camera: where it looks (ahead of the car) and its zoom, eased. */
  private cam = { x: 0, y: 0, zoom: 18.8 };
  /** The camera's look-ahead (Mercator units), eased. */
  private camLead = { x: 0, y: 0 };
  /** The flight routes through the view at the last census (and the box they were found for). */
  private flightsKey = "";
  private flightsIn: { r: number; k0: number; k1: number }[] = [];
  private flightsWeight = 0;
  /** CSS pixels per sprite pixel this frame. */
  private spritePx = SPRITE_PX;
  private nets: Partial<Record<Kind, Network>> = {};
  /** People going in and out of the buildings in view. */
  private errands = new Errands();
  /** The timetabled trains' network (built once the railway data is in), and those running now. */
  private rail: Laying<Route> | null = null;
  private running: Running[] = [];
  /** The ferry lines (laid across the water once the coastline is in), and the ferries sailing now. */
  private sea: Laying<FerryLine> | null = null;
  private sailing: Running<FerryLine>[] = [];
  /** Kinds the filters hide. */
  private hidden = new Set<Kind>();
  /** The timetabled train the camera follows; asked for one not picked yet (near a point, maybe). */
  private followed: Running | null = null;
  private followAsked = false;
  private followNear: { x: number; y: number } | null = null;
  /** The train left by "change train", never picked again straight away. */
  private followNot: Running | null = null;
  /** Called every frame while a train is followed, and with null when following stops. */
  onFollow: ((f: FollowState | null) => void) | null = null;
  private census = 0;
  private censusKey = "";
  /** When the zoom last changed, and to what: no census mid-zoom (see frame). */
  private zoomedAt = 0;
  private lastZoom = 0;
  private raf = 0;
  private last = 0;
  private ctx: CanvasRenderingContext2D | null;
  private batch = new SpriteBatch();
  private pose: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
  /** Clouds, glints, birds, smoke and the northern lights. */
  readonly sky: Atmosphere;
  private skyFrame: SkyFrame = { W: 1, dpr: 1, ox: 0, oy: 0, width: 1, height: 1, t: 0 };

  constructor(
    private canvas: HTMLCanvasElement,
    private host: LifeHost
  ) {
    this.ctx = canvas.getContext("2d");
    const d = host.data;
    this.extras = typeof d.file === "function" ? new Extras((name) => d.file(name)) : null;
    this.play = new Play(this.playWorld());
    this.play.onExit = () => {
      this.host.setDetailCap?.(null);
      this.onPlay?.(null);
    };
    // Small files, all local: in before the first planes and ships are placed (and if not, the
    // stand-ins placed before them make way at the next census)
    if (this.extras)
      this.extras.onLoad = (name) => {
        const plane = name === "flights.bin";
        if (!plane && name !== "lanes.bin") return;
        const kind = plane ? "plane" : "ship";
        this.movers = this.movers.filter((mv) => mv.kind !== kind || (plane ? !!mv.gc : mv.steer !== undefined));
        this.flightsKey = "";
        this.censusKey = "";
      };
    this.extras?.wantFlights();
    this.extras?.wantLanes();
    this.sky = new Atmosphere({
      get view() {
        return host.view;
      },
      darkAt: (x, y) => host.darkAt(x, y),
      waterAt: (x, y) => host.waterAt(x, y),
      osmTiles: () => this.osmInView(host.view),
      plumes: () => this.plumes,
      volcanoes: () => {
        this.extras?.wantVolcanoes();
        return this.extras?.volcanoes ?? null;
      },
    });
  }

  start() {
    if (this.raf || typeof requestAnimationFrame !== "function") return;
    const loop = (t: number) => {
      this.raf = requestAnimationFrame(loop);
      // 30 frames a second is plenty for pixels on the move, and kinder to the battery
      // (the game runs every frame, so driving stays smooth)
      if (t - this.last < 30 && !this.play.active) return;
      const dt = this.last ? Math.min(100, t - this.last) : 16;
      this.last = t;
      this.frame(t, dt);
    };
    this.raf = requestAnimationFrame(loop);
  }

  stop() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.last = 0;
  }

  setEnabled(on: boolean) {
    this.enabled = on;
    if (on) this.start();
    else {
      this.stop();
      this.movers = [];
      this.helis = [];
      this.running = [];
      this.sailing = [];
      // A followed train stops being followed (its card would freeze, the tour stay paused)
      if (this.following) this.follow(false);
      this.ctx?.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  /** Move everything by `dt` milliseconds and draw it. */
  frame(t: number, dt: number) {
    if (this.play.active) this.playCamera(dt, t);
    const v = this.host.view;
    const dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
    const w = Math.round(v.width * dpr);
    const h = Math.round(v.height * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    const W = worldPx(v.zoom, this.host.tilePx);
    // Who should be here: a new census when the view has moved on, or every few seconds
    const key = `${Math.round(v.zoom * 4)}/${Math.round((v.cx * W) / 200)}/${Math.round((v.cy * W) / 200)}`;
    if (v.zoom !== this.lastZoom) {
      this.lastZoom = v.zoom;
      this.zoomedAt = t;
    }
    const zooming = t - this.zoomedAt < 250 && t - this.census < 1500;
    if (!zooming && (key !== this.censusKey || t - this.census > 2500)) {
      this.censusKey = key;
      this.census = t;
      this.takeCensus(v, W);
    }
    // Metres to the CSS pixel at the centre of the view: real sizes and speeds close up
    const mPerCss = (kmPerUnit(yToLat(v.cy)) * 1000) / W;
    this.updateRail(v);
    this.move(dt, W, mPerCss);
    this.moveHelis(dt, W, mPerCss);
    const darkHere = this.host.darkAt(v.cx, v.cy) > 0.5;
    this.errands.step(
      dt,
      performance.now(),
      this.trafficAt(v.cx, v.cy).people,
      (lon) => localTime(lon, darkHere),
      (x, y, vt) => this.pullOut(x, y, vt)
    );
    this.skyFrame = { W, dpr, ox: v.width / 2 - v.cx * W, oy: v.height / 2 - v.cy * W, width: w, height: h, t };
    this.sky.update(this.skyFrame, dt);
    this.draw(v, W, dpr, mPerCss);
  }

  /** The power plants in view (worked out again when the view moves on), and where each smokes. */
  private plantsKey = "";
  private plantsShown: { i: number; x: number }[] = [];
  private plumes: { x: number; y: number; kind: number; big: boolean }[] = [];

  private drawPlants(
    v: View,
    W: number,
    u: number,
    sx: (x: number) => number,
    sy: (y: number) => number,
    px: Px,
    mPerCss: number
  ) {
    const p = this.extras?.plants;
    if (v.zoom >= 4) this.extras?.wantPlants();
    if (!p || v.zoom < 4) {
      this.plantsShown = [];
      this.plumes = [];
      return;
    }
    const halfW = v.width / 2 / W;
    const halfH = v.height / 2 / W;
    const key = `${Math.round(v.zoom * 2)}/${Math.round((v.cx * W) / 100)}/${Math.round((v.cy * W) / 100)}`;
    if (key !== this.plantsKey) {
      this.plantsKey = key;
      // A margin round the view, so a wind farm or plume just off screen still shows (close up a
      // farm's turbines stand kilometres from its point: the margin reaches the furthest of them)
      const m = Math.max(Math.max(halfW, halfH) * 0.25, PLANT_REACH_M / (kmPerUnit(yToLat(v.cy)) * 1000));
      this.plantsShown = plantsIn(
        p,
        v.zoom,
        v.cx,
        v.cx - halfW - m,
        v.cy - halfH - m,
        v.cx + halfW + m,
        v.cy + halfH + m
      );
      // Smoke from the biggest smoking plants (a sprite pixel is `spritePx` CSS pixels)
      const k = this.spritePx / W;
      this.plumes = this.plantsShown
        .filter(({ i }) => plumeOf(p.fuel[i]))
        .slice(0, 16)
        .map(({ i, x }) => {
          const big = p.mw[i] >= 1000;
          const [a, b] = v.zoom >= 15 ? [0, 0] : stackOf(p.fuel[i], big);
          return { x: x + a * k, y: p.y[i] + b * k, kind: plumeOf(p.fuel[i]), big };
        });
    }
    const o = { u, mPerSprite: this.spritePx * mPerCss, zoom: v.zoom, t: performance.now() };
    for (const { i, x } of this.plantsShown) {
      const X = sx(x);
      const Y = sy(p.y[i]);
      const reach = Math.max(400, (plantReachM(p.fuel[i], p.mw[i], v.zoom) / mPerCss) * (u / this.spritePx));
      if (X < -reach || Y < -reach || X > this.canvas.width + reach || Y > this.canvas.height + reach) continue;
      const dark = this.host.darkAt(x, p.y[i]) > 0.5;
      drawPlant((a, b, c) => px(X + a * u, Y + b * u, c, dark), p.fuel[i], p.mw[i], i, o, dark);
    }
  }

  /** Start the game at the centre of the view (or leave it). */
  startPlay(inPlane = false) {
    const v = this.host.view;
    this.camLead = { x: 0, y: 0 };
    this.play.start(v.cx, v.cy, inPlane);
    this.cam = { x: this.play.x, y: this.play.y, zoom: Math.max(18, Math.min(18.9, v.zoom)) };
    this.onPlay?.(this.play.hud());
  }

  stopPlay() {
    this.play.stop();
    this.host.setDetailCap?.(null);
    this.onPlay?.(null);
  }

  /** What the game asks of the map: solid ground, streets, the traffic. */
  private playWorld(): PlayWorld {
    const host = this.host;
    const tileAt = (x: number, y: number) => {
      const osm = host.osm;
      if (!osm) return null;
      const n = 2 ** host.tileZoom;
      return osm.get(host.tileZoom, Math.floor((x - Math.floor(x)) * n), Math.floor(y * n));
    };
    const pose: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
    const buildingAt = (x: number, y: number) => {
      const t = tileAt(x, y);
      return !!t && inBuilding(t.building, x - Math.floor(x), y);
    };
    let airports: { x: number; y: number; name: string }[] | null = null;
    return {
      solidAt: (x, y) => host.waterAt(x, y) === true || buildingAt(x, y),
      buildingAt,
      waterAt: (x, y) => host.waterAt(x, y) === true,
      airports: () =>
        (airports ??= host.data.labels
          .filter((l) => l[3] === LabelKind.Airport)
          .map((l) => ({ x: l[1], y: l[2], name: String(l[0]) }))),
      roadNear: (x, y, maxM) => {
        const max = maxM / (kmPerUnit(yToLat(y)) * 1000);
        const tiles = new Set<OsmTile>();
        for (const [ox, oy] of [
          [0, 0],
          [-max, -max],
          [max, -max],
          [-max, max],
          [max, max],
        ]) {
          const t = tileAt(x + ox, y + oy);
          if (t) tiles.add(t);
        }
        const xw = x - Math.floor(x);
        const r = nearestRoad(
          [...tiles].map((t) => t.road),
          xw,
          y,
          max
        );
        // Back next to where it was asked for (not wrapped into [0, 1))
        return r && { ...r, x: r.x + (x - xw) };
      },
      transit: (x, y, rM) => {
        const mpu = kmPerUnit(yToLat(y)) * 1000;
        const now = performance.now();
        const out: Ride[] = [];
        const p: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
        for (const mv of this.movers) {
          if (!mv.path) continue;
          const bus = mv.kind === "car" && (mv.vt === VEHICLE.Bus || mv.vt === VEHICLE.Minibus);
          if (!(mv.kind === "train" || mv.kind === "tram" || bus)) continue;
          if (mv.kind === "train" && (!mv.train || mv.train.service === "freight" || mv.path.cls === RAIL.Siding))
            continue;
          const head = mv.path.at(mv.s, mv.dir, pose);
          if (Math.abs(wrapDx(head.x - x)) * mpu > rM + 300 || Math.abs(head.y - y) * mpu > rM + 300) continue;
          // The nearest of its carriages (one body for a bus)
          let d = Math.hypot(wrapDx(head.x - x), head.y - y) * mpu;
          const len = mv.kind === "tram" ? 10 : 26;
          if (!bus)
            for (let k = 1; k < mv.size; k++) {
              if (!behind(mv, (k * (len + 0.8)) / mpu, p)) break;
              d = Math.min(d, Math.hypot(wrapDx(p.x - x), p.y - y) * mpu);
            }
          if (d > rM || this.unseen(mv, 0, mv.path.at(mv.s, mv.dir, pose))) continue;
          const under = mv.kind === "train" && mv.path.cls === RAIL.Subway;
          out.push({
            ref: mv,
            what: under
              ? "metro"
              : mv.kind === "tram"
                ? "tram"
                : bus
                  ? mv.vt === VEHICLE.Bus
                    ? "bus"
                    : "minibus"
                  : "train",
            d,
            // A metro is boarded from its station above (it stands under the street)
            reach: under ? 60 : bus ? 6 : 8,
            standing: (mv.stunUntil ?? 0) > now,
          });
        }
        return out;
      },
      rideAt: (ref) => {
        const mv = ref as Mover;
        if (!mv.path || !this.movers.includes(mv)) return null;
        const at = mv.path.at(mv.s, mv.dir, pose);
        const side = mv.kind === "car" ? laneSide(mv) / (kmPerUnit(yToLat(at.y)) * 1000) : 0;
        return {
          x: at.x - at.dy * side,
          y: at.y + at.dx * side,
          a: Math.atan2(at.dy, at.dx),
          standing: (mv.stunUntil ?? 0) > performance.now(),
        };
      },
      traffic: (x, y, rM) => {
        const r = rM / (kmPerUnit(yToLat(y)) * 1000);
        const out: TrafficCar[] = [];
        for (const mv of this.movers) {
          if (mv.kind !== "car" || !mv.path) continue;
          const at = mv.path.at(mv.s, mv.dir, pose);
          // Where it is drawn: in its lane, beside the middle of the road
          const side = laneSide(mv) / (kmPerUnit(yToLat(at.y)) * 1000);
          const cx = x + wrapDx(at.x - at.dy * side - x);
          const cy = at.y + at.dx * side;
          if (Math.abs(cx - x) < r && Math.abs(cy - y) < r)
            out.push({ ref: mv, x: cx, y: cy, hx: at.dx, hy: at.dy, look: mv.look, vt: mv.vt ?? 0 });
        }
        return out;
      },
      stun: (ref, ms) => {
        (ref as Mover).stunUntil = performance.now() + ms;
      },
      take: (ref) => {
        this.movers = this.movers.filter((mv) => mv !== ref);
      },
    };
  }

  /** One step of the game, and the camera after it: a little ahead of the car, further out at speed. */
  private playCamera(dt: number, t: number) {
    const p = this.play;
    p.update(dt);
    if (!p.active) return;
    const m = kmPerUnit(yToLat(p.y)) * 1000;
    const k = 1 - Math.exp(-dt / 350);
    const c = this.cam;
    // The camera stays on the player and looks ahead 0.9 s, but never more than about a quarter of
    // the screen; only the look-ahead eases (were the camera itself to ease after the player, at
    // thousands of km/h it would trail kilometres behind, off the screen when zoomed in)
    const vLen = Math.hypot(p.vx, p.vy);
    const hv = this.host.view;
    const most = (0.25 * Math.min(hv.width, hv.height)) / worldPx(c.zoom, this.host.tilePx);
    const lead = Math.min((vLen * 0.9) / m, most) / Math.max(1e-9, vLen);
    this.camLead.x += (p.vx * lead - this.camLead.x) * k;
    this.camLead.y += (p.vy * lead - this.camLead.y) * k;
    c.x = p.x + this.camLead.x;
    c.y = p.y + this.camLead.y;
    // Further out at speed, and much further up in a plane
    const want =
      p.vehicle === "plane"
        ? Math.max(7, 18.4 - Math.log2(1 + p.alt / 45) - Math.min(3, p.speed / 180))
        : 18.9 - Math.min(2.6, p.speed / 40);
    // Unless the player has chosen a zoom with the wheel (or + and -): that holds at any speed
    const aim = p.zoomHold ?? Math.max(6, Math.min(19.9, want));
    c.zoom += (aim - c.zoom) * (1 - Math.exp(-dt / (p.zoomHold !== null ? 250 : 900)));
    p.camZoom = c.zoom;
    // Too fast for the finest tiles to be drawn before they leave the screen: coarser ones, scaled
    // up, so the ground still shows (a tile at least 0.8 s of travel across)
    const across = (40075016 * Math.cos((yToLat(p.y) * Math.PI) / 180)) / Math.max(1, p.speed * 0.8);
    this.host.setDetailCap?.(p.speed > 20 ? Math.max(3, Math.floor(Math.log2(across))) : null);
    const jolt = (p.shake * 1.2) / m;
    this.host.setView?.({
      cx: c.x + (Math.random() - 0.5) * jolt,
      cy: c.y + (Math.random() - 0.5) * jolt,
      zoom: c.zoom,
    });
    this.host.renderNow?.();
    if (t - this.hudAt > 200) {
      this.hudAt = t;
      this.onPlay?.(p.hud());
    }
  }

  /** Device pixels of a Mercator point, for the game's drawing. */
  private playXY(v: View, W: number, dpr: number) {
    const ox = v.width / 2 - v.cx * W;
    const oy = v.height / 2 - v.cy * W;
    return {
      X: (x: number) => ((v.cx + wrapDx(x - v.cx)) * W + ox) * dpr,
      Y: (y: number) => (y * W + oy) * dpr,
    };
  }

  /**
   * Someone on foot, `s` device pixels a pixel, turned to `a`: shoulders in their shirt, their head,
   * feet stepping as they walk; lying down when knocked over.
   */
  private drawPerson(
    x: number,
    y: number,
    a: number,
    s: number,
    shirt: string,
    hair: string,
    legs: string,
    pose: "walk" | "stand" | "aim" | "down",
    step: number,
    px: Px,
    outline: boolean
  ) {
    const [fx, fy] = dir8(Math.cos(a), Math.sin(a));
    const P = (i: number, j: number, c: string) =>
      px(x + (fx * i - fy * j) * s, y + (fy * i + fx * j) * s, c, outline, s);
    if (pose === "down") {
      P(-2, 0, legs);
      P(-1, 0, shirt);
      P(0, 0, shirt);
      P(1, 0, hair);
      return;
    }
    if (pose === "walk") {
      const k = Math.floor(step / 0.45) & 1;
      P(1, k ? -1 : 1, legs);
      P(-1, k ? 1 : -1, legs);
    }
    P(0, -1, shirt);
    P(0, 1, shirt);
    P(0, 0, hair);
    if (pose === "aim") P(1, 1, "#1a1a1e");
  }

  /**
   * The game on the ground: pickups, paint shops, the people, the planes standing at the airports,
   * the police and gang cars, the car left standing and the player; explosions and tracers on top.
   */
  private drawPlay(
    ctx: CanvasRenderingContext2D,
    v: View,
    W: number,
    u: number,
    dev: (m: number) => number,
    px: Px,
    flush: () => void
  ) {
    const p = this.play;
    const dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
    const { X, Y } = this.playXY(v, W, dpr);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const scale = dev(1);
    const dark = this.host.darkAt(p.x, p.y) > 0.5;
    const shadow = Math.max(u * 0.5, dev(0.35));
    const on = (x: number, y: number, r: number) => {
      const sx = X(x);
      const sy = Y(y);
      return sx > -r && sy > -r && sx < cw + r && sy < ch + r;
    };
    const snap = (n: number) => Math.round(n / u) * u;
    const now = performance.now();
    const blink = Math.floor(now / 160) & 1;
    const pulse = Math.floor(now / 300) & 1;
    const s1 = Math.max(u, Math.round(dev(0.5) / u) * u);
    // Cash and first-aid kits
    for (const k of p.pickups) {
      if (!on(k.x, k.y, 40)) continue;
      const x = snap(X(k.x));
      const y = snap(Y(k.y));
      if (k.kind === "cash") {
        px(x - s1, y - s1, "#2e8b3d", true, s1 * 2);
        px(x - s1 / 2, y - s1 / 2, pulse ? "#9be37a" : "#e8f5c8", false, s1);
      } else {
        px(x - s1 * 1.5, y - s1 * 1.5, "#f4f6f8", true, s1 * 3);
        for (const [i, j] of [
          [0, -1],
          [0, 0],
          [0, 1],
          [-1, 0],
          [1, 0],
        ])
          px(x - s1 / 2 + i * s1, y - s1 / 2 + j * s1, "#d32f2f", false, s1);
      }
    }
    // Paint shops: a blue square on the street
    for (const k of p.shops) {
      if (!on(k.x, k.y, 60)) continue;
      const x = snap(X(k.x));
      const y = snap(Y(k.y));
      const r = Math.max(4 * s1, snap(dev(5)));
      const c = pulse && p.heat > 0 ? "#9cc8ff" : "#2a7fff";
      for (let d = -r; d < r; d += s1) {
        px(x + d, y - r, c, true, s1);
        px(x + d, y + r - s1, c, true, s1);
        px(x - r, y + d, c, true, s1);
        px(x + r - s1, y + d, c, true, s1);
      }
      px(x - s1, y - s1, "#ff3a8a", false, s1);
      px(x, y - s1, "#ffd23a", false, s1);
      px(x - s1, y, "#3ad27a", false, s1);
      px(x, y, "#2a7fff", false, s1);
    }
    // People on foot
    const ps = Math.max(u, Math.round(dev(0.7) / u) * u);
    for (const q of p.peds) {
      if (!on(q.x, q.y, 30)) continue;
      const shirt = q.gang >= 0 ? GANGS[q.gang].colour : PEOPLE[q.look % PEOPLE.length];
      const hair = HAIR[(q.look >>> 3) % HAIR.length];
      const legs = q.gang >= 0 ? "#22242a" : TROUSERS[(q.look >>> 5) % TROUSERS.length];
      const pose = pedPose(q);
      if (pose === "down") {
        this.drawPerson(snap(X(q.x)), snap(Y(q.y)), q.a, ps, shirt, hair, legs, pose, q.step, px, q.gang >= 0 && dark);
        continue;
      }
      // Standing, walking, running or aiming: the little figure in their own clothes
      const f = { ...figureOf(q.look, ROLE.Folk), shirt, hair, legs };
      const step = pose === "walk" ? Math.floor(q.step / 0.3) & 3 : -1;
      const a = q.a;
      this.drawFolk(
        X(q.x),
        Y(q.y),
        Math.cos(a),
        Math.sin(a),
        q.look,
        ROLE.Folk,
        step,
        dev,
        px,
        q.gang >= 0 && dark,
        pose === "aim",
        f
      );
    }
    // Planes standing at the airports
    for (const k of p.planes) {
      const L = k.big ? 38 : 9;
      if (!on(k.x, k.y, dev(L))) continue;
      const sp = plane(LIVERIES.cargo[k.look % LIVERIES.cargo.length], dark, L, k.big ? 34 : 11);
      drawSprite(sp, X(k.x), Y(k.y), Math.cos(k.a), Math.sin(k.a), scale, u, px, false, cw, ch, shadow);
    }
    // The police (SWAT vans, army trucks) and the gangs' cars
    for (const c of p.units) {
      if (!on(c.x, c.y, 80)) continue;
      const colour =
        c.kind === "police"
          ? "#f4f6f8"
          : c.kind === "swat"
            ? "#23262e"
            : c.kind === "army"
              ? "#4a5a32"
              : GANGS[c.gang].colour;
      const [L, B] = c.kind === "swat" ? [5.8, 2.3] : c.kind === "army" ? [7, 2.6] : [4.5, 1.9];
      const dx = Math.cos(c.a);
      const dy = Math.sin(c.a);
      drawSprite(car(colour, dark, L, B), X(c.x), Y(c.y), dx, dy, scale, u, px, c.kind === "gang", cw, ch, shadow);
      const bx = X(c.x);
      const by = Y(c.y);
      const bar = Math.max(u, Math.round(dev(0.5) / u) * u);
      const at = (k: number) => [snap(bx - dy * dev(0.5) * k), snap(by + dx * dev(0.5) * k)] as const;
      if (c.kind === "police" || c.kind === "swat") {
        // The light bar across the roof, flashing red and blue (SWAT: blue only)
        const [ax, ay] = at(-1);
        const [ex, ey] = at(1);
        const red = c.kind === "swat" ? "#2a5cff" : "#ff3a2a";
        px(ax, ay, blink ? red : "#2a5cff", false, bar);
        px(ex, ey, blink ? "#2a5cff" : red, false, bar);
      } else if (c.kind === "army") px(snap(bx), snap(by), "#e6e1d6", false, bar);
      // Smoking when badly hit
      if (c.hp < 50 && pulse) px(snap(bx), snap(by - dev(1.5)), "#6a6e74", false, bar * 2);
    }
    const parked = p.parked;
    if (parked) {
      const sp =
        parked.health > 0
          ? this.vehicleSprite(parked.ride, parked.look, parked.x, parked.y, dark)
          : car("#3a3533", dark);
      drawSprite(
        sp,
        X(parked.x),
        Y(parked.y),
        Math.cos(parked.a),
        Math.sin(parked.a),
        scale,
        u,
        px,
        false,
        cw,
        ch,
        shadow
      );
    }
    const fx = Math.cos(p.a);
    const fy = Math.sin(p.a);
    if (p.vehicle === "car") {
      // Outlined, so the player's car stands out from the traffic
      drawSprite(
        this.vehicleSprite(p.ride, p.look, p.x, p.y, dark),
        X(p.x),
        Y(p.y),
        fx,
        fy,
        scale,
        u,
        px,
        true,
        cw,
        ch,
        shadow
      );
      if (p.health < 30 && pulse) px(snap(X(p.x)), snap(Y(p.y) - dev(1.5)), "#4a4c52", false, s1 * 2);
    } else if (p.vehicle === "plane" && p.alt <= 0.5) {
      const L = p.big ? 38 : 9;
      const sp = plane(LIVERIES.cargo[p.look % LIVERIES.cargo.length], dark, L, p.big ? 34 : 11);
      drawSprite(sp, X(p.x), Y(p.y), fx, fy, scale, u, px, true, cw, ch, shadow);
    } else if (p.vehicle === null && !p.riding) {
      // On foot: a bright jacket, outlined, easy to find
      const walking = p.speed > 0.1;
      const f = {
        ...figureOf(7, ROLE.Folk),
        shirt: "#ffd23a",
        hair: "#3a2a20",
        legs: "#2a3a5c",
        carry: 0,
        child: false,
      };
      const step = walking ? Math.floor(now / 160) & 3 : -1;
      this.drawFolk(X(p.x), Y(p.y), fx, fy, 7, ROLE.Folk, step, dev, px, true, !walking, f);
    }
    flush();
    // Explosions: a ball of fire, then smoke
    for (const b of p.booms) {
      const k = (p.t - b.t) / 2.5;
      const x = X(b.x);
      const y = Y(b.y);
      const r = dev(4 + 9 * Math.min(1, k * 4));
      const cell = Math.max(u, Math.round(dev(0.9) / u) * u);
      for (let j = -r; j <= r; j += cell)
        for (let i = -r; i <= r; i += cell) {
          const n = Math.sin(i * 12.9898 + j * 78.233 + b.t * 3.7) * 43758.5453;
          const d = Math.hypot(i, j) / r + (n - Math.floor(n)) * 0.3;
          if (d > 1) continue;
          ctx.globalAlpha = k < 0.35 ? 1 : Math.max(0, (1 - k) * 0.85);
          ctx.fillStyle =
            k < 0.12
              ? d < 0.5
                ? "#fff8d6"
                : "#ffd23a"
              : k < 0.35
                ? d < 0.4
                  ? "#ffd23a"
                  : d < 0.75
                    ? "#ff7a2a"
                    : "#c8281e"
                : d < 0.5
                  ? "#5a5650"
                  : "#7a766e";
          ctx.fillRect(Math.round(x + i), Math.round(y + j), cell, cell);
        }
      ctx.globalAlpha = 1;
    }
    // Tracers
    ctx.lineWidth = Math.max(1, u * 0.6);
    for (const b of p.shots) {
      const x = X(b.x);
      const y = Y(b.y);
      const v = Math.hypot(b.vx, b.vy) || 1;
      ctx.strokeStyle = b.from === "player" ? "#fff3a0" : b.from === "jet" ? "#ff5a3a" : "#ffb03a";
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x - (b.vx / v) * dev(3), y - (b.vy / v) * dev(3));
      ctx.stroke();
    }
  }

  /** The game in the air: searchlights, helicopters, jets, and the player's plane once it is up. */
  private drawPlayAir(
    ctx: CanvasRenderingContext2D,
    v: View,
    W: number,
    u: number,
    dev: (m: number) => number,
    px: Px
  ) {
    const p = this.play;
    const dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
    const { X, Y } = this.playXY(v, W, dpr);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const dark = this.host.darkAt(p.x, p.y) > 0.5;
    const snap = (n: number) => Math.round(n / u) * u;
    const now = performance.now();
    for (const h of p.air) {
      if (h.kind !== "heli") continue;
      // The searchlight on the ground beneath
      const r = dev(13);
      const g = ctx.createRadialGradient(X(h.x), Y(h.y), 0, X(h.x), Y(h.y), r);
      g.addColorStop(0, `rgba(255,248,200,${dark ? 0.4 : 0.16})`);
      g.addColorStop(1, "rgba(255,248,200,0)");
      ctx.fillStyle = g;
      ctx.fillRect(X(h.x) - r, Y(h.y) - r, r * 2, r * 2);
    }
    for (const h of p.air) {
      const x = X(h.x);
      const y = Y(h.y);
      const hx = Math.cos(h.a);
      const hy = Math.sin(h.a);
      if (h.kind === "jet") {
        drawSprite(plane("#6a6e74", dark, 17, 11), x, y, hx, hy, dev(1) * 2, u, px, true, cw, ch, 30 * dpr);
        continue;
      }
      const k = dev(1) * 1.5;
      drawSprite(heli("#1f3a8a", dark), x, y, hx, hy, k, u, px, true, cw, ch, 18 * dpr);
      // The rotor, turning
      const R = 6 * k;
      const a0 = now / 40;
      for (const a of [a0, a0 + Math.PI / 2])
        for (let d = -R; d <= R; d += u) px(snap(x + Math.cos(a) * d), snap(y + Math.sin(a) * d), "#2a2c33");
      if (Math.floor(now / 400) & 1) px(snap(x - hx * 6 * k), snap(y - hy * 6 * k), "#ff3a2a");
    }
    if (p.vehicle === "plane" && p.alt > 0.5) {
      // Bigger the higher it flies (and its shadow further off), so it stays easy to follow
      const L = p.big ? 38 : 9;
      const sp = plane(LIVERIES.cargo[p.look % LIVERIES.cargo.length], dark, L, p.big ? 34 : 11);
      const k = dev(1) * (1 + p.alt / 120) * (p.big ? 1 : 2.2);
      drawSprite(
        sp,
        X(p.x),
        Y(p.y),
        Math.cos(p.a),
        Math.sin(p.a),
        k,
        u,
        px,
        true,
        cw,
        ch,
        Math.min(40, p.alt * 0.12) * dpr
      );
    }
  }

  /** Where the job is (and, with the police after you, the nearest paint shop): a ring, or an arrow at the edge. */
  private drawMarker(ctx: CanvasRenderingContext2D, v: View, W: number, dpr: number) {
    const p = this.play;
    const j = p.job;
    if (j) {
      const colour = j.kind === "hit" ? GANGS[j.boss].colour : j.stage === "pickup" ? "#ffd23a" : "#3ad27a";
      this.mark(ctx, v, W, dpr, j.x, j.y, colour, true);
    }
    if (p.heat > 0 && p.vehicle === "car" && p.shops.length) {
      let best = p.shops[0];
      let bd = Infinity;
      for (const s of p.shops) {
        const d = Math.hypot(wrapDx(s.x - p.x), s.y - p.y);
        if (d < bd) [bd, best] = [d, s];
      }
      this.mark(ctx, v, W, dpr, best.x, best.y, "#2a7fff", false);
    }
  }

  private mark(
    ctx: CanvasRenderingContext2D,
    v: View,
    W: number,
    dpr: number,
    x: number,
    y: number,
    colour: string,
    ring: boolean
  ) {
    const { X: toX, Y: toY } = this.playXY(v, W, dpr);
    const X = toX(x);
    const Y = toY(y);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const u = Math.max(2, Math.round(2 * dpr));
    const pulse = 0.5 + 0.5 * Math.sin(performance.now() / 220);
    ctx.fillStyle = colour;
    const m = 24 * dpr;
    if (X > m && Y > m && X < cw - m && Y < ch - m) {
      if (!ring) return;
      // A square ring of pixels, breathing
      const r = Math.round((10 + pulse * 6) * dpr);
      ctx.globalAlpha = 0.85;
      ctx.fillRect(X - r, Y - r, r * 2, u);
      ctx.fillRect(X - r, Y + r - u, r * 2, u);
      ctx.fillRect(X - r, Y - r, u, r * 2);
      ctx.fillRect(X + r - u, Y - r, u, r * 2);
      ctx.fillRect(X - u, Y - u, u * 2, u * 2);
      ctx.globalAlpha = 1;
      return;
    }
    // Off screen: an arrow on the edge, pointing the way
    const cx = cw / 2;
    const cy = ch / 2;
    const a = Math.atan2(Y - cy, X - cx);
    const t = Math.min((cw / 2 - m) / Math.abs(Math.cos(a) || 1e-9), (ch / 2 - m) / Math.abs(Math.sin(a) || 1e-9));
    const ax = cx + Math.cos(a) * t;
    const ay = cy + Math.sin(a) * t;
    const s = 4 * dpr;
    for (let k = 0; k < 5; k++)
      for (let w = -k; w <= k; w++) {
        const bx = ax + Math.cos(a) * (2 - k) * s * 1.2 - Math.sin(a) * w * s;
        const by = ay + Math.sin(a) * (2 - k) * s * 1.2 + Math.cos(a) * w * s;
        ctx.fillRect(Math.round(bx - s / 2), Math.round(by - s / 2), Math.ceil(s), Math.ceil(s));
      }
  }

  /** Hide the kinds of the filters that are off (and send those already moving away). */
  setFilters(off: Filter[]) {
    this.hidden = new Set(off.flatMap((f) => FILTER_KINDS[f]));
    this.movers = this.movers.filter((mv) => !this.hidden.has(mv.kind));
    this.censusKey = "";
  }

  /** Whether a train is followed (or about to be). */
  get following() {
    return this.followed !== null || this.followAsked;
  }

  /** Follow some train on a long run (the network is built first if need be), or stop following. */
  follow(on: boolean) {
    this.followed = null;
    this.followNear = null;
    this.followAsked = on;
    if (!on) this.onFollow?.(null);
  }

  /** Change trains: follow one leaving from close to where the current one is. */
  nextTrain() {
    const f = this.followed;
    this.followNear = f ? poseAt(f.laid, f.s, { x: 0, y: 0, dx: 1, dy: 0 }) : null;
    this.followNot = f;
    this.followed = null;
    this.followAsked = true;
  }

  /** Follow the timetabled train at a point of the map (CSS pixels): true if there was one. */
  followAt(x: number, y: number) {
    if (!this.enabled) return false;
    const r = this.timetabledAt(x, y);
    if (!r) return false;
    this.followed = r;
    this.followAsked = false;
    return true;
  }

  /**
   * A train worth following: with a long way still to go, near `near` (the station the last one
   * reached) when given; otherwise one of the longest runs in view, or any long run in the world.
   */
  private pickTrain(now: number, near: { x: number; y: number } | null, not: Running | null = null) {
    if (!this.rail) return null;
    const nowMin = timetableNow(now);
    const all = trainsAt(this.rail.laid, now, DENSITY).filter(
      (r) =>
        r.laid.minutes - (nowMin - r.dep) > 90 &&
        !isHidden(r.laid, r.s) &&
        !(not && r.laid === not.laid && r.dir === not.dir && r.dep === not.dep)
    );
    if (!all.length) return null;
    const p = { x: 0, y: 0, dx: 1, dy: 0 };
    const left = (r: Running) => r.laid.minutes - (nowMin - r.dep);
    const any = <T>(list: T[]) => list[Math.floor(Math.random() * list.length)];
    if (near) {
      const d = (r: Running) => {
        poseAt(r.laid, r.s, p);
        return wrapDx(p.x - near.x) ** 2 + (p.y - near.y) ** 2;
      };
      return any(
        all
          .map((r) => ({ r, k: d(r) }))
          .sort((a, b) => a.k - b.k)
          .slice(0, 3)
      ).r;
    }
    const v = this.host.view;
    const W = worldPx(v.zoom, this.host.tilePx);
    const seen = all.filter((r) => {
      poseAt(r.laid, r.s, p);
      return Math.abs(wrapDx(p.x - v.cx)) * W < v.width / 2 && Math.abs(p.y - v.cy) * W < v.height / 2;
    });
    if (seen.length) return any(seen.sort((a, b) => left(b) - left(a)).slice(0, 6));
    // None in view: one of the long runs nearest to it (the whole world has trains now)
    const long = all.filter((r) => left(r) > 180);
    const d = (r: Running) => {
      poseAt(r.laid, r.s, p);
      return wrapDx(p.x - v.cx) ** 2 + (p.y - v.cy) ** 2;
    };
    return any(
      (long.length ? long : all)
        .map((r) => ({ r, k: d(r) }))
        .sort((a, b) => a.k - b.k)
        .slice(0, 3)
    ).r;
  }

  /** Keep the followed train moving with the timetable, hop to another at the end of its run. */
  private updateFollow(now: number) {
    if (!this.rail?.ready) return;
    if (this.followAsked) {
      this.followed = this.pickTrain(now, this.followNear, this.followNot);
      this.followAsked = false;
      this.followNear = null;
      this.followNot = null;
      if (!this.followed) return this.onFollow?.(null);
    }
    const f = this.followed;
    if (!f) return;
    let r = runningAt(f.laid, f.dir, f.dep, timetableNow(now));
    if (!r) {
      // Arrived: carry on with a train leaving from near the terminus
      const total = f.laid.cum[f.laid.cum.length - 1];
      const end = poseAt(f.laid, f.dir === 1 ? total : 0, { x: 0, y: 0, dx: 1, dy: 0 });
      r = this.pickTrain(now, end);
      if (!r) {
        this.followed = null;
        return this.onFollow?.(null);
      }
    }
    this.followed = r;
    const same = (x: Running) => x.laid === r.laid && x.dir === r.dir && x.dep === r.dep;
    // Drawn whatever the zoom, and even with the other trains filtered out
    if (!this.running.some(same)) this.running.push(r);
    const at = poseAt(r.laid, r.s, { x: 0, y: 0, dx: 1, dy: 0 });
    const total = r.laid.cum[r.laid.cum.length - 1];
    this.onFollow?.({
      x: at.x,
      y: at.y,
      info: this.infoOf(r),
      progress: r.dir === 1 ? r.s / total : 1 - r.s / total,
      inTunnel: isHidden(r.laid, r.s),
    });
  }

  /** What to say about a timetabled train. */
  private infoOf(r: Running): TrainInfo {
    const t = r.laid.route.train;
    const stops = r.laid.stops;
    return {
      name: t.name,
      operator: t.operator,
      service: t.service,
      route: r.laid.route.name,
      to: r.dir === 1 ? stops[stops.length - 1] : stops[0],
      next: stops[r.next],
      standing: r.standing,
      colours: t.colours,
    };
  }

  /** The timetabled train nearest a point of the map (CSS pixels), within reach of the pointer. */
  private timetabledAt(x: number, y: number) {
    const v = this.host.view;
    const W = worldPx(v.zoom, this.host.tilePx);
    const mx = v.cx + (x - v.width / 2) / W;
    const my = v.cy + (y - v.height / 2) / W;
    let best: Running | null = null;
    let bestD = (12 / W) ** 2;
    const p = { x: 0, y: 0, dx: 1, dy: 0 };
    for (const r of this.running) {
      if (isHidden(r.laid, r.s)) continue;
      poseAt(r.laid, r.s, p);
      const d = wrapDx(p.x - mx) ** 2 + (p.y - my) ** 2;
      if (d < bestD) {
        bestD = d;
        best = r;
      }
    }
    return best;
  }

  /** Build the timetabled trains' network once the railway data is in, then keep their timetable running. */
  private updateRail(v: View) {
    if (!this.rail) {
      if (v.zoom < TIMETABLE_MIN - 0.5 && !this.following) return;
      const d = this.host.data;
      // The whole world's railways (and coasts, for the ferries), in their own files, laid by a
      // worker where there is one
      if (typeof d.net !== "function") return;
      const at = d.base && d.meta.chunks ? new URL(d.base, location.href).href : null;
      const nets = layNets(
        at ? { rails: `${at}net/rails-${RAIL_LOD}.bin`, land: `${at}net/countries-${RAIL_LOD}.bin` } : null,
        () => Promise.all([d.net("rails", RAIL_LOD), d.net("countries", RAIL_LOD)])
      );
      this.rail = nets.rail;
      nets.sea.then((s) => (this.sea = s)).catch(() => {});
      return;
    }
    // Where laying on this thread: a few routes a frame, then the ferry lines
    if (!this.rail.ready) this.rail.step(3);
    else if (this.sea && !this.sea.ready) this.sea.step(3);
    const now = Date.now();
    const trains = v.zoom >= TIMETABLE_MIN && v.zoom < TIMETABLE_MAX && !this.hidden.has("train");
    // The view and as much again around it
    const W = worldPx(v.zoom, this.host.tilePx);
    const hx = v.width / W;
    const hy = v.height / W;
    const [x0, y0, x1, y1] = [v.cx - hx, v.cy - hy, v.cx + hx, v.cy + hy];
    this.running = trains ? trainsAt(through(this.rail.laid, x0, y0, x1, y1), now, DENSITY) : [];
    const ferries = this.sea && v.zoom >= TIMETABLE_MIN && v.zoom < FERRY_MAX && !this.hidden.has("ferry");
    this.sailing = ferries ? trainsAt(through(this.sea!.laid, x0, y0, x1, y1), now) : [];
    this.updateFollow(now);
  }

  /**
   * The train under a point of the map (CSS pixels from its top left), if any: a timetabled one
   * with its route and next stop, or a local one with its operator.
   */
  trainAt(x: number, y: number): TrainInfo | null {
    const v = this.host.view;
    const W = worldPx(v.zoom, this.host.tilePx);
    const mx = v.cx + (x - v.width / 2) / W;
    const my = v.cy + (y - v.height / 2) / W;
    const reach = 10 / W;
    let best: TrainInfo | null = null;
    let bestD = reach * reach;
    const p = { x: 0, y: 0, dx: 1, dy: 0 };
    for (const r of this.running) {
      if (isHidden(r.laid, r.s)) continue;
      poseAt(r.laid, r.s, p);
      const d = wrapDx(p.x - mx) ** 2 + (p.y - my) ** 2;
      if (d >= bestD) continue;
      bestD = d;
      best = this.infoOf(r);
    }
    for (const r of this.sailing) {
      poseAt(r.laid, r.s, p);
      const d = wrapDx(p.x - mx) ** 2 + (p.y - my) ** 2;
      if (d >= bestD) continue;
      bestD = d;
      const f = r.laid.route;
      const stops = r.laid.stops;
      best = {
        name: f.name,
        operator: f.operator,
        service: "ferry",
        route: f.name,
        to: r.dir === 1 ? stops[stops.length - 1] : stops[0],
        next: stops[r.next],
        standing: r.standing,
        colours: f.colours,
      };
    }
    for (const mv of this.movers) {
      if (mv.kind !== "train" || !mv.path || !mv.train) continue;
      const at = mv.path.at(mv.s, mv.dir, p);
      const d = wrapDx(at.x - mx) ** 2 + (at.y - my) ** 2;
      if (d >= bestD) continue;
      bestD = d;
      best = { name: mv.train.name, operator: mv.train.operator, service: mv.train.service, colours: mv.train.colours };
    }
    return best;
  }

  /** Where a mover is now (on its path, or free). */
  private posOf(mv: Mover) {
    return mv.path ? mv.path.at(mv.s, mv.dir, this.pose) : { x: mv.x, y: mv.y };
  }

  /** The part of the world that was on screen at the last census (new traffic never appears in it). */
  private seenBox: Box | null = null;
  private seenZoom = 0;
  /** How many paths of each kind the last census gathered (more now: new streets arrived). */
  private trackCounts: Partial<Record<Kind, number>> = {};

  /**
   * Gather the tracks in and around the view, let go of what has driven well away, and bring in
   * what is missing. Everything keeps going while it is on screen or near it (a train runs its
   * whole way through, a car turns the corner off screen and may come back), and newcomers start
   * out of sight, so nothing pops up or vanishes while you look, however you zoom.
   */
  private takeCensus(v: View, W: number) {
    const m = 0.15;
    const hw = v.width / 2 / W;
    const hh = v.height / 2 / W;
    const view: Box = [v.cx - hw * (1 + m), v.cy - hh * (1 + m), v.cx + hw * (1 + m), v.cy + hh * (1 + m)];
    const [x0, y0, x1, y1] = view;
    // Around the view a ring as wide again as a third of it: traffic lives on there out of sight
    const K = KEEP;
    const keep: Box = [v.cx - hw * K, v.cy - hh * K, v.cx + hw * K, v.cy + hh * K];
    const vKeep: View = { ...v, width: v.width * K, height: v.height * K };
    const inBox = (b: Box, x: number, y: number) => inSpan(x, b[0], b[2]) && y >= b[1] && y <= b[3];
    this.cityPop = this.host.populationAt?.(v.cx, v.cy) ?? 0;
    this.cityBusy = this.cityPop > 0 ? Math.max(0.85, 0.9 + 0.55 * Math.log10(this.cityPop / 10000)) : 0.85;
    const tracks = this.gatherTracks(vKeep, keep[0], keep[1], keep[2], keep[3]);
    const tol = joinTol(W, v.cy);
    for (const k of Object.keys(tracks) as Kind[]) this.nets[k] = new Network(tracks[k]!, tol * 4);

    // New ones start where nobody has been watching: anywhere after a jump, otherwise outside what
    // was on screen last time and still is (zooming out, the ground newly in view may fill in)
    const screen: Box = [v.cx - hw, v.cy - hh, v.cx + hw, v.cy + hh];
    const last = this.seenBox;
    let avoid: Box | null = null;
    // (a jump in zoom is a new place too: what was there before was far smaller or larger)
    if (last && Math.abs(v.zoom - this.seenZoom) < 1.25) {
      // (the last screen brought next to this one, round the world)
      const lx = v.cx + wrapDx((last[0] + last[2]) / 2 - v.cx);
      const lw = (last[2] - last[0]) / 2;
      const b: Box = [
        Math.max(lx - lw, screen[0]),
        Math.max(last[1], screen[1]),
        Math.min(lx + lw, screen[2]),
        Math.min(last[3], screen[3]),
      ];
      if (b[2] > b[0] && b[3] > b[1]) avoid = b;
    }
    this.seenBox = screen;
    this.seenZoom = v.zoom;

    const riding = this.play.riding?.ref;
    this.movers = this.movers.filter((mv) => {
      // (the train or bus the player rides stays, whatever the view)
      if (mv === riding) return true;
      if (this.hidden.has(mv.kind)) return false;
      const at = this.posOf(mv);
      if (mv.kind === "plane" && !mv.gc && mv.age > 120000 && !inBox(screen, at.x, at.y)) return false;
      if (inBox(screen, at.x, at.y)) return wanted(mv.kind, v.zoom, v.width * v.height, this.walkFrom) > 0;
      // Out of sight: on its way while near, gone once well away (or no longer at home at this zoom)
      return (
        (inBox(keep, at.x, at.y) || (mv.kind === "plane" && inBox(keep, mv.tx, mv.ty))) &&
        wanted(mv.kind, v.zoom, v.width * v.height, this.walkFrom) > 0
      );
    });
    // A friend whose companion left walks on alone
    const alive = new Set(this.movers);
    for (const mv of this.movers) if (mv.lead && !alive.has(mv.lead)) mv.lead = undefined;

    if (v.zoom >= 15) this.gatherShops(this.osmInView(vKeep), keep);
    // The buildings at work, close up
    if (v.zoom >= 16.5 && !this.hidden.has("walker"))
      this.errands.refresh(this.osmInView(v), x0, y0, x1, y1, performance.now());
    else this.errands.clear();

    const area = vKeep.width * vKeep.height;
    this.findFlights(x0, y0, x1, y1);
    if (!this.hidden.has("ship") && v.zoom >= 3 && v.zoom < 16) this.extras?.wantLanes();
    // As many as real life has on and around the screen
    const counts = this.realisticCounts(vKeep, W, keep[0], keep[1], keep[2], keep[3], tracks);
    for (const kind of KINDS) {
      const mine = this.movers.filter((mv) => mv.kind === kind && !mv.lead);
      let have = mine.length;
      const want = this.hidden.has(kind) ? 0 : (counts[kind] ?? wanted(kind, v.zoom, area, this.walkFrom));
      // Newcomers come in from out of sight, except where the screen has hardly any yet and could
      // not have: a kind just come into its own (zoomed in to where people show, a filter back on),
      // or streets and tracks just arrived
      const nTracks = tracks[kind]?.length ?? 0;
      const grew = nTracks > (this.trackCounts[kind] ?? 0) * 1.25 + 2;
      this.trackCounts[kind] = nTracks;
      let out = avoid;
      if (!have) out = null;
      else if (out) {
        let onScreen = 0;
        for (const mv of mine) {
          const at = this.posOf(mv);
          if (inBox(screen, at.x, at.y)) onScreen++;
        }
        // (and a screen left quite empty where several belong is filled too)
        const share = want / (K * K);
        if ((grew && onScreen < share * 0.5) || (!onScreen && share >= 4)) out = null;
      }
      if (have > want * 1.25 + 1) {
        // Too many now (zoomed in, or night fell): those out of sight leave first; on screen only
        // when far too many (zoomed well out, where they are specks)
        let drop = have - want;
        const gone = new Set<Mover>();
        for (const mv of mine)
          if (drop > 0 && mv !== riding) {
            const at = this.posOf(mv);
            if (!inBox(screen, at.x, at.y)) {
              gone.add(mv);
              drop--;
            }
          }
        if (have - gone.size > want * 2 + 2)
          for (const mv of mine)
            if (drop > 0 && mv !== riding && !gone.has(mv)) {
              gone.add(mv);
              drop--;
            }
        this.movers = this.movers.filter((mv) => !gone.has(mv) && !(mv.lead && gone.has(mv.lead)));
        have -= gone.size;
      }
      // Boats near the coast are hard to place at random: they get more tries
      const tries0 = want * (kind === "sail" || kind === "ship" ? 12 : 3);
      for (let tries = 0; have < want && tries < tries0; tries++) {
        const mv = this.spawn(kind, vKeep, W, keep[0], keep[1], keep[2], keep[3], tracks[kind]);
        if (!mv) continue;
        const at = this.posOf(mv);
        if (out && inBox(out, at.x, at.y)) continue;
        this.movers.push(mv);
        have++;
        // Some people walk in twos: a friend, a partner, a child beside a parent
        if (kind === "walker" && mv.look % 4 === 1) this.movers.push(this.companion(mv));
      }
    }
    this.heliCensus(v, keep, screen, counts.car ?? 0);
  }

  /**
   * How busy the place in view is for its size (0.85 out in the country, 1.45 in a town of
   * 100 000, 2 in a city of a million, 2.6 in a megacity like Mumbai): more traffic, more people.
   */
  private cityBusy = 1;
  private cityPop = 0;

  /** The zone a road runs through at (x, y): factories and docks, shops and offices, farmland or town. */
  private zoneAt(x: number, y: number): number {
    const osm = this.host.osm;
    if (osm) {
      const n = 2 ** this.host.tileZoom;
      const t = osm.get(this.host.tileZoom, Math.floor((x - Math.floor(x)) * n), Math.floor(y * n));
      const land = t?.land;
      if (land) {
        const off = 25 / (kmPerUnit(yToLat(y)) * 1000);
        for (const [ox, oy] of [
          [0, 0],
          [off, 0],
          [-off, 0],
          [0, off],
          [0, -off],
        ]) {
          const c = landAt(land, x + ox, y + oy, (k) => k !== LAND.Grass && k !== LAND.Park && k !== LAND.Wood);
          if (c === LAND.Industrial || c === LAND.Quarry || c === LAND.Railway) return ZONE.Industry;
          if (c === LAND.Commercial) return ZONE.Commerce;
          if (c === LAND.Farmland || c === LAND.Orchard || c === LAND.Vineyard || c === LAND.Greenhouse)
            return ZONE.Farm;
          if (c === LAND.Residential) return ZONE.Town;
        }
      }
    }
    // Nothing mapped: farmland out in the country
    return this.cityPop < 20000 ? ZONE.Farm : ZONE.Town;
  }

  /** The helicopters around the view: fewer far out and over the country, a few over a city. */
  private helis: Heli[] = [];

  private heliCensus(v: View, keep: Box, screen: Box, cars: number) {
    const inBox = (b: Box, x: number, y: number) => inSpan(x, b[0], b[2]) && y >= b[1] && y <= b[3];
    this.helis = this.helis.filter((h) => h.mode === "ground" || inBox(keep, h.x, h.y));
    if (this.hidden.has("plane") || v.zoom < 11 || v.zoom > 20.5) {
      this.helis = [];
      return;
    }
    const hospitals: { x: number; y: number }[] = [];
    for (const t of this.osmInView({ ...v, width: v.width * KEEP, height: v.height * KEEP }))
      for (const l of t.labels ?? [])
        if (l.kind === OSM_LABEL.Health && HOSPITAL.test(l.name) && inBox(keep, l.x, l.y)) hospitals.push(l);
    const want = Math.min(3, Math.round(Math.min(hospitals.length, 2) * 0.5 + cars / 45 + 0.3));
    const mPer = kmPerUnit(yToLat(v.cy)) * 1000;
    // In from somewhere on the edge of the ring round the view, out of sight
    const edge = () => {
      const k = Math.random() * 4;
      const t = k % 1;
      const [x0, y0, x1, y1] = keep;
      return k < 1
        ? [x0 + (x1 - x0) * t, y0]
        : k < 2
          ? [x1, y0 + (y1 - y0) * t]
          : k < 3
            ? [x0 + (x1 - x0) * t, y1]
            : [x0, y0 + (y1 - y0) * t];
    };
    for (let n = this.helis.length; n < want; n++) {
      const [x, y] = edge();
      const r = Math.random();
      const look = Math.floor(Math.random() * 1000);
      let h: Heli;
      if (hospitals.length && r < 0.45) {
        const to = pick(hospitals);
        h = {
          x,
          y,
          a: 0,
          tx: to.x,
          ty: to.y,
          mode: "fly",
          until: 0,
          alt: 1,
          colour: "#f0c419",
          role: "medic",
          look,
          r: 0,
          turn: 1,
        };
      } else if (r < 0.75) {
        // Circling over somewhere in view
        const tx = screen[0] + (screen[2] - screen[0]) * (0.2 + Math.random() * 0.6);
        const ty = screen[1] + (screen[3] - screen[1]) * (0.2 + Math.random() * 0.6);
        h = {
          x,
          y,
          a: 0,
          tx,
          ty,
          mode: "fly",
          until: 0,
          alt: 1,
          colour: "#1f3a8a",
          role: "police",
          look,
          r: Math.min(260 / mPer, (screen[2] - screen[0]) * 0.25),
          turn: Math.random() < 0.5 ? 1 : -1,
        };
      } else {
        const [tx, ty] = edge();
        h = {
          x,
          y,
          a: 0,
          tx,
          ty,
          mode: "leave",
          until: 0,
          alt: 1,
          colour: pick(HELI_COLOURS),
          role: "other",
          look,
          r: 0,
          turn: 1,
        };
      }
      h.a = Math.atan2(h.ty - h.y, wrapDx(h.tx - h.x));
      this.helis.push(h);
    }
  }

  /** Fly the helicopters on by `dt` ms. */
  private moveHelis(dt: number, W: number, mPerCss: number) {
    if (!this.helis.length) return;
    const now = performance.now();
    const v = this.host.view;
    const mPer = kmPerUnit(yToLat(v.cy)) * 1000;
    const keep: Box = [
      v.cx - (v.width / 2 / W) * KEEP,
      v.cy - (v.height / 2 / W) * KEEP,
      v.cx + (v.width / 2 / W) * KEEP,
      v.cy + (v.height / 2 / W) * KEEP,
    ];
    for (const h of this.helis) {
      if (h.mode === "ground") {
        if (now > h.until) h.mode = "climb";
        continue;
      }
      // About 230 km/h cruising, slower near the ground: its real speed at every zoom
      const ms = h.mode === "descend" || h.mode === "climb" ? 8 : 65;
      const step = (Math.min(320, ms / mPerCss) * dt) / 1000 / W;
      let want = Math.atan2(h.ty - h.y, wrapDx(h.tx - h.x));
      const dist = Math.hypot(wrapDx(h.tx - h.x), h.ty - h.y);
      if (h.mode === "orbit") {
        // Round the circle: along it, steering back onto it
        const out = Math.max(-1, Math.min(1, (dist - h.r) / h.r));
        want += h.turn * (Math.PI / 2) * (1 - out);
        if (now > h.until) {
          h.mode = "leave";
          [h.tx, h.ty] = [keep[0] + (keep[2] - keep[0]) * Math.random(), Math.random() < 0.5 ? keep[1] : keep[3]];
        }
      } else if (h.mode === "descend") {
        h.alt = Math.max(0, h.alt - dt / 7000);
        if (h.alt === 0) {
          h.mode = "ground";
          h.since = now;
          h.until = now + 20000 + Math.random() * 25000;
          continue;
        }
      } else if (h.mode === "climb") {
        h.alt = Math.min(1, h.alt + dt / 6000);
        if (h.alt === 1) {
          h.mode = "leave";
          [h.tx, h.ty] = [Math.random() < 0.5 ? keep[0] : keep[2], keep[1] + (keep[3] - keep[1]) * Math.random()];
        }
      } else if (dist < Math.max(30 / mPer, step * 3)) {
        if (h.mode === "leave") {
          h.until = -1;
          continue;
        }
        if (h.role === "medic") h.mode = "descend";
        else if (h.role === "police") {
          h.mode = "orbit";
          h.until = now + 40000 + Math.random() * 50000;
        } else h.mode = "leave";
      }
      // Turn towards it at a helicopter's rate; hovering down onto the pad, it holds its place
      const d = Math.atan2(Math.sin(want - h.a), Math.cos(want - h.a));
      const max = (dt / 1000) * 0.9;
      h.a += Math.max(-max, Math.min(max, d));
      if (h.mode === "descend" || h.mode === "climb") {
        if (dist > step) {
          h.x += (wrapDx(h.tx - h.x) / dist) * step;
          h.y += ((h.ty - h.y) / dist) * step;
        }
        continue;
      }
      h.x += Math.cos(h.a) * step;
      h.y += Math.sin(h.a) * step;
    }
    this.helis = this.helis.filter((h) => h.until !== -1);
  }

  /** Each helicopter with its rotor turning, its shadow on the ground, its lights by night. */
  private drawHelis(
    v: View,
    W: number,
    dpr: number,
    u: number,
    dev: (m: number) => number,
    px: Px,
    ox: number,
    oy: number,
    flush: () => void
  ) {
    if (!this.helis.length) return;
    const ctx = this.ctx!;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const now = performance.now();
    const snap = (n: number) => Math.round(n / u) * u;
    for (const h of this.helis) {
      const X = ((v.cx + wrapDx(h.x - v.cx)) * W + ox) * dpr;
      const Y = (h.y * W + oy) * dpr;
      if (X < -300 || Y < -300 || X > cw + 300 || Y > ch + 300) continue;
      const dark = this.host.darkAt(h.x, h.y) > 0.5;
      // Real size close up, never smaller than a few sprite pixels far out; a little bigger up high
      const k = Math.max(dev(1) * (1 + h.alt * 0.4), u * 1.1);
      if (h.role === "police" && h.mode === "orbit" && dark) {
        // The searchlight on the street below
        flush();
        const r = dev(14);
        const g = ctx.createRadialGradient(X, Y, 0, X, Y, r);
        g.addColorStop(0, "rgba(255,248,200,0.35)");
        g.addColorStop(1, "rgba(255,248,200,0)");
        ctx.fillStyle = g;
        ctx.fillRect(X - r, Y - r, r * 2, r * 2);
      }
      const hx = Math.cos(h.a);
      const hy = Math.sin(h.a);
      drawSprite(heli(h.colour, dark), X, Y, hx, hy, k, u, px, dark, cw, ch, (3 + h.alt * 15) * dpr);
      // The rotor: a blur of two blades, slowing to a stop on the ground
      const R = 5.4 * k;
      const still = h.mode === "ground" && now - (h.since ?? now) > 6000;
      const a0 = still ? h.look : now / 45;
      for (const a of [a0, a0 + Math.PI / 2])
        for (let d = -R; d <= R; d += u) px(snap(X + Math.cos(a) * d), snap(Y + Math.sin(a) * d), "#2a2c33");
      if (Math.floor(now / 450 + h.look) & 1) px(snap(X - hx * 6 * k), snap(Y - hy * 6 * k), "#ff3a2a");
      if (dark && Math.floor(now / 900 + h.look) % 3 === 0) px(snap(X), snap(Y), "#ffffff");
    }
  }

  /**
   * A pedestrian reaching a junction onto `mv.path`: onto the new street's pavement on the same
   * side, or (at a real corner, about one in three) across to the other side after a moment at the
   * kerb.
   */
  private atCorner(mv: Mover, z: number, now: number, turn: boolean) {
    const right = (mv.side ?? 1) >= 0;
    const m = pavementM(mv.path!.cls, z);
    // (never across one carriageway of a dual road, into its middle)
    const cross = turn && m > 0 && !mv.path!.oneway && Math.random() < 0.3;
    mv.sideTo = walkerSide(mv.path!.cls, z, mv.look, cross ? !right : right);
    if (mv.side === undefined) mv.side = mv.sideTo;
    if (cross) mv.stunUntil = now + 400 + Math.random() * 2600;
  }

  /** Someone walking beside `lead`, on its other side, at its pace. */
  private companion(lead: Mover): Mover {
    return { ...lead, look: (lead.look * 7 + 3) % 1000, lead, trail: [], side: undefined, sideTo: undefined };
  }

  /**
   * How many of each kind there would be in view in real life: traffic from the length of each
   * kind of road, track and waterway on screen times a real density (fewer by night), ships from
   * the ports in view, each capped so they never crowd the screen.
   */
  private realisticCounts(
    v: View,
    W: number,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    tracks: Partial<Record<Kind, Path[]>>
  ): Partial<Record<Kind, number>> {
    const kmPer = kmPerUnit(yToLat(v.cy));
    const dark = this.host.darkAt(v.cx, v.cy) > 0.5;
    // How busy the region is: Hanoi's scooter swarms and Mumbai's crowds, Gulf roads with nobody
    // walking (two-wheelers and bicycles come on top of the cars, so the roads hold more)
    const tr = this.trafficAt(v.cx, v.cy);
    const roadMul = tr.motor * (1 + tr.bike + tr.moto * 0.6);
    /** Kilometres and screen pixels of a path that lie in view. */
    const visible = (path: Path) => {
      const p = path.pts;
      let len = 0;
      // Each segment clipped to the view (a lift's rope may be one segment longer than the screen),
      // in a frame where the view is the unit square: the share of the segment inside stays the same
      const sx = 1 / (x1 - x0);
      const sy = 1 / (y1 - y0);
      for (let i = 2; i < p.length; i += 2) {
        const ax = v.cx + wrapDx(p[i - 2] - v.cx);
        const bx = ax + p[i] - p[i - 2];
        const ay = p[i - 1];
        const by = p[i + 1];
        const full = Math.hypot((bx - ax) * sx, (by - ay) * sy);
        if (!full) continue;
        const c = clipSegment((ax - x0) * sx, (ay - y0) * sy, (bx - x0) * sx, (by - y0) * sy, 0, 1);
        if (c) len += (Math.hypot(c[2] - c[0], c[3] - c[1]) / full) * Math.hypot(bx - ax, by - ay);
      }
      return len;
    };
    // Hard limits per screen (per half a million CSS pixels): the map must never look flooded
    const screens = (v.width * v.height) / 500000;
    const CAP: Partial<Record<Kind, number>> = {
      car: 110,
      walker: 70,
      tram: 8,
      train: 26,
      barge: 8,
      ferry: 4,
      cabin: 40,
    };
    const total = (kind: Kind, perKm: (path: Path) => number, spacingPx: number, night: number) => {
      const list = tracks[kind];
      if (!list?.length) return 0;
      let real = 0;
      let px = 0;
      for (const path of list) {
        const len = visible(path);
        real += len * kmPer * perKm(path);
        px += len * W;
      }
      // Busier the bigger the city (Mumbai's roads jammed, a village's quiet); fewer by night,
      // whichever limit applied
      const city = this.cityBusy;
      const mul = kind === "car" ? roadMul * city : kind === "walker" ? tr.people * Math.sqrt(city) : 1;
      const big = Math.max(1, kind === "car" ? city : Math.sqrt(city));
      return Math.round(
        Math.min(
          real * mul,
          (px / spacingPx) * Math.min(3 * big, mul),
          (CAP[kind] ?? Infinity) * screens * Math.min(2.5 * big, mul)
        ) * (dark ? night : 1)
      );
    };
    const out: Partial<Record<Kind, number>> = {};
    const z = v.zoom;
    // Planes: as many as the routes over the view carry (busy over Europe, few over the Pacific)
    if (this.extras?.flights)
      out.plane = this.flightsIn.length
        ? Math.round(
            wanted("plane", z, v.width * v.height) * Math.min(1.6, Math.max(0.25, Math.sqrt(this.flightsWeight) / 25))
          )
        : 0;
    out.car =
      z >= 12
        ? total(
            "car",
            (p) =>
              p.cls === OSM_ROAD.Motorway
                ? 16
                : p.cls === OSM_ROAD.Trunk
                  ? 12
                  : p.cls === OSM_ROAD.Primary
                    ? 9
                    : p.cls === OSM_ROAD.Secondary
                      ? 6
                      : p.cls === OSM_ROAD.Tertiary
                        ? 4.5
                        : 2.5,
            60,
            0.35
          )
        : 0;
    // Every village has a few about: a car, a van, a tractor on whatever streets show close up
    if (z >= 15 && tracks.car?.length) {
      let km = 0;
      for (const p of tracks.car) km += visible(p) * kmPer;
      out.car = Math.max(out.car, Math.min(8, Math.round(km * 3 * (dark ? 0.4 : 1))));
    }
    // Most people where the shops are, on the main streets' pavements (both sides) and footpaths
    out.walker =
      z >= this.walkFrom
        ? total(
            "walker",
            (p) =>
              p.cls === OSM_ROAD.Primary || p.cls === OSM_ROAD.Secondary
                ? 10
                : p.cls === OSM_ROAD.Path
                  ? 8
                  : p.cls === OSM_ROAD.Tertiary
                    ? 6
                    : p.cls === OSM_ROAD.Service
                      ? 1.5
                      : 4,
            30,
            0.2
          )
        : 0;
    out.tram = z >= 13 ? total("tram", () => 0.7, 90, 0.5) : 0;
    // Close in only a little track shows: at least one train or metro on it, so one comes by to
    // ride (metros only on lines whose stations are known: they show at those)
    const passengerTrack = (p: Path) =>
      p.cls === RAIL.Main || p.cls === RAIL.Light || (p.cls === RAIL.Subway && !!p.stops);
    const minTrains = z >= 15 && tracks.train?.some(passengerTrack) ? 1 : 0;
    // Out where the timetabled trains run on the main lines, fewer others
    out.train =
      z >= 5
        ? Math.round(
            total(
              "train",
              (p) => (p.cls === RAIL.Siding ? 1 : p.cls === RAIL.Subway ? (p.stops ? 0.8 : 0) : 0.12),
              120,
              0.6
            ) * (this.rail && z < TIMETABLE_MAX ? 0.4 : 1)
          )
        : 0;
    out.train = Math.max(out.train, minTrains);
    // Lifts: a cabin every 80 m or so (a chair every 20), only the two big cabins on a cable car
    out.cabin =
      z >= 14 ? total("cabin", (p) => (p.cls === AERIAL.CableCar ? 1 : p.cls === AERIAL.Chair ? 50 : 12), 22, 0.3) : 0;
    out.barge = z >= 9 ? total("barge", (p) => (p.cls === WATERWAY.Canal ? 0.8 : 0.25), 110, 0.4) : 0;
    // Fewer of the map's own ferries where the timetabled lines sail
    out.ferry =
      z >= 5
        ? Math.round(
            Math.min(
              tracks.ferry?.length ?? 0,
              total("ferry", () => 0.06, 160, 0.6)
            ) * (this.sea && z < FERRY_MAX ? 0.5 : 1)
          )
        : 0;
    // Ships: around the ports in view, and a few in transit; never more than a handful on screen
    // (a port counts while its quays, within 4 km of its point, reach into the box)
    const pr = 4 / kmPerUnit(yToLat((y0 + y1) / 2));
    const ports = this.host.data.labels.filter(
      (l) => l[3] === LabelKind.Port && inSpan(l[1], x0 - pr, x1 + pr) && l[2] >= y0 - pr && l[2] <= y1 + pr
    ).length;
    let water = 0;
    // How busy the shipping lanes in view are (0 – 1), once the lanes are in
    const lanes = this.extras?.lanes ?? null;
    let busy = 0;
    if (lanes)
      for (let i = 0; i < 6; i++)
        for (let j = 0; j < 6; j++)
          busy += (laneAt(lanes, x0 + ((i + 0.5) / 6) * (x1 - x0), y0 + ((j + 0.5) / 6) * (y1 - y0)) / 255) ** 2 / 36;
    for (let i = 0; i < 6; i++)
      for (let j = 0; j < 6; j++)
        if (this.host.waterAt(x0 + ((i + 0.5) / 6) * (x1 - x0), y0 + ((j + 0.5) / 6) * (y1 - y0)) === true) water++;
    const seaKm2 = (water / 36) * (x1 - x0) * (y1 - y0) * kmPer * kmPer;
    // (more in and around a port: ships at the quays, coming and going)
    const shipCap =
      (z < 6 ? 9 : z < 10 ? 6 : z < 16 ? 3 : z < 18 ? 1 : 0) + (z >= 10 && z < 18 ? Math.min(6, ports * 3) : 0);
    out.ship = lanes
      ? Math.min(shipCap, Math.round(ports + busy * shipCap * 1.6 + seaKm2 / 150000))
      : Math.min(shipCap, Math.round(ports * 1.5 + seaKm2 / 25000));
    out.sail = z >= 9 && water > 2 ? Math.min(z < 13 ? 6 : 3, Math.round((water / 36) * 6)) : 0;
    return out;
  }

  /** Railways, streets, rivers and ferry routes in view, as paths. */
  private gatherTracks(v: View, x0: number, y0: number, x1: number, y1: number) {
    const out: Partial<Record<Kind, Path[]>> = {
      train: [],
      tram: [],
      car: [],
      barge: [],
      ferry: [],
      walker: [],
      cabin: [],
    };
    // Round the world: a box also meets the view as its copy a world east or west
    const hits = (l: Layer, f: number) =>
      l.featBox[f * 4 + 1] <= y1 &&
      l.featBox[f * 4 + 3] >= y0 &&
      [0, 1, -1].some((k) => l.featBox[f * 4] + k <= x1 && l.featBox[f * 4 + 2] + k >= x0);
    const take = (l: Layer, f: number, into: Path[], cls = -1, oneway = 0, layer = 0) => {
      for (let r = l.featRing[f]; r < l.featRing[f] + l.featRings[f]; r++) {
        const n = l.ringPoints[r];
        if (n < 2) continue;
        const o = l.ringOffset[r];
        const pts = new Float64Array(n * 2);
        let bx0 = Infinity;
        let by0 = Infinity;
        let bx1 = -Infinity;
        let by1 = -Infinity;
        for (let i = 0; i < n * 2; i += 2) {
          const x = (pts[i] = l.ox + l.coords[o + i] * l.k);
          const y = (pts[i + 1] = l.oy + l.coords[o + i + 1] * l.k);
          if (x < bx0) bx0 = x;
          if (x > bx1) bx1 = x;
          if (y < by0) by0 = y;
          if (y > by1) by1 = y;
        }
        // (a feature's box may be wide while this line of it is nowhere near)
        if (by0 > y1 || by1 < y0 || ![0, 1, -1].some((k) => bx0 + k <= x1 && bx1 + k >= x0)) continue;
        const path = new Path(pts);
        path.cls = cls;
        path.oneway = oneway;
        path.layer = layer;
        if (path.length > 0) into.push(path);
      }
    };
    const z = v.zoom;
    const osmTiles = this.osmInView(v);
    if (osmTiles.length && z >= 7) {
      for (const t of osmTiles) {
        const { rail, road, waterway } = t;
        for (let f = 0; f < rail.attrs.length; f++) {
          const a = rail.attrs[f];
          if (!hits(rail, f)) continue;
          if (a === RAIL.Main || (a === RAIL.Light && z >= 11) || (a === RAIL.Siding && z >= 14))
            take(rail, f, out.train!, a);
          else if (a === RAIL.Tram && z >= 13) take(rail, f, out.tram!);
          else if (a === RAIL.Subway && z >= 13) take(rail, f, out.train!, a);
        }
        for (let f = 0; f < road.attrs.length; f++) {
          const cls = road.attrs[f] & 255;
          // (nothing drives or walks along a road still being built)
          if (!hits(road, f) || road.attrs[f] & ROAD_BUILD) continue;
          if (cls === OSM_ROAD.Ferry) take(road, f, out.ferry!);
          else if (z >= 12) {
            const busy =
              cls === OSM_ROAD.Motorway ||
              cls === OSM_ROAD.Trunk ||
              cls === OSM_ROAD.Primary ||
              cls === OSM_ROAD.Secondary ||
              (cls === OSM_ROAD.Tertiary && z >= 13) ||
              (cls === OSM_ROAD.Minor && z >= 14);
            const a = road.attrs[f];
            const oneway = a & ROAD_ONEWAY ? (a & ROAD_REVERSE ? -1 : 1) : 0;
            if (busy) take(road, f, out.car!, cls, oneway, roadLayer(a));
            // People on the footpaths and the pavements of every town street (not motorways, nor
            // one half of a dual main road, whose inner side is its middle)
            const dual = oneway !== 0 && (cls === OSM_ROAD.Primary || cls === OSM_ROAD.Secondary);
            if (
              z >= this.walkFrom &&
              !dual &&
              cls !== OSM_ROAD.Motorway &&
              cls !== OSM_ROAD.Trunk &&
              cls !== OSM_ROAD.Track
            )
              take(road, f, out.walker!, cls, 0, roadLayer(road.attrs[f]));
          }
        }
        const aerial = t.aerial;
        if (z >= 14 && aerial)
          for (let f = 0; f < aerial.attrs.length; f++)
            if (aerial.attrs[f] !== AERIAL.Drag && hits(aerial, f)) take(aerial, f, out.cabin!, aerial.attrs[f]);
        if (z >= 9)
          for (let f = 0; f < waterway.attrs.length; f++)
            if ((waterway.attrs[f] === WATERWAY.River || waterway.attrs[f] === WATERWAY.Canal) && hits(waterway, f))
              take(waterway, f, out.barge!, waterway.attrs[f]);
      }
    }
    if (z >= 13 && out.train!.length) {
      // Main-line trains call at railway stations and halts, metros at metro stations (one out in
      // the open, or a light railway, at either), never at a tram stop or a ferry pier
      const T = [OSM_LABEL.Transit];
      this.findStops(out.train!, osmTiles, T, 60, (c) => c === RAIL.Main, [STATION.Rail, STATION.Halt]);
      this.findStops(out.train!, osmTiles, T, 60, (c) => c === RAIL.Light, [STATION.Rail, STATION.Halt, STATION.Metro]);
      this.findStops(out.train!, osmTiles, T, 60, (c) => c === RAIL.Subway, [STATION.Metro, STATION.Rail]);
    }
    // Trams stop at their stops, buses at theirs
    if (z >= 14 && out.tram?.length)
      this.findStops(out.tram, osmTiles, [OSM_LABEL.Transit, OSM_LABEL.BusStop], 30, undefined, [STATION.Tram]);
    if (z >= 15 && out.car?.length) this.findStops(out.car, osmTiles, [OSM_LABEL.BusStop], 20);
    if (!out.train!.length || !out.ferry!.length) {
      // Further out (or before the streets arrive): Natural Earth's railways and ferry routes
      const d = this.host.data;
      const lod = d.readyLod(d.lodFor(z), v.cx, v.cy);
      const rails = d.layer("rails", lod, v.cx, v.cy);
      if (rails && !out.train!.length)
        for (let f = 0; f < rails.attrs.length; f++)
          if (rails.attrs[f] / 10 <= z + 1 && hits(rails, f)) take(rails, f, out.train!);
      const roads = d.layer("roads", lod, v.cx, v.cy);
      if (roads && !out.ferry!.length)
        for (let f = 0; f < roads.attrs.length; f++)
          if ((roads.attrs[f] & 255) === OSM_ROAD.Ferry && hits(roads, f)) take(roads, f, out.ferry!);
    }
    return out;
  }

  /** The OpenStreetMap tiles that have arrived for the view. */
  private osmInView(v: View) {
    const osm = this.host.osm;
    if (!osm) return [];
    const tz = this.host.tileZoom;
    const r = visibleTiles(v, this.host.tilePx, tz);
    const n = 2 ** tz;
    const seen = new Set<OsmTile>();
    for (let x = r.x0; x <= r.x1; x++)
      for (let y = r.y0; y <= r.y1; y++) {
        const t = osm.get(tz, ((x % n) + n) % n, y);
        if (t) seen.add(t);
      }
    return [...seen];
  }

  /** The flight routes crossing the view (once the routes are in; again only when the view has moved on). */
  private findFlights(x0: number, y0: number, x1: number, y1: number) {
    const ex = this.extras;
    if (!ex || this.hidden.has("plane")) return;
    ex.wantFlights();
    const f = ex.flights;
    if (!f) return;
    // A route's sample points are hundreds of km apart: look a little wider than the view
    const mx = Math.max((x1 - x0) * 0.5, 0.004);
    const my = Math.max((y1 - y0) * 0.5, 0.004);
    const key = [x0 - mx, y0 - my, x1 + mx, y1 + my].map((n) => n.toFixed(4)).join("/");
    if (key === this.flightsKey) return;
    this.flightsKey = key;
    this.flightsIn = routesThrough(f, x0 - mx, y0 - my, x1 + mx, y1 + my);
    this.flightsWeight = this.flightsIn.reduce((s, c) => s + f.weight[c.r], 0);
  }

  /** A plane somewhere in view on a real route (busier routes more often), heading either way. */
  private spawnFlight(base: Mover, W: number, x0: number, y0: number, x1: number, y1: number) {
    const f = this.extras!.flights!;
    const list = this.flightsIn;
    if (!list.length) return null;
    let x = Math.random() * this.flightsWeight;
    let c = list[list.length - 1];
    for (const it of list) {
      x -= f.weight[it.r];
      if (x < 0) {
        c = it;
        break;
      }
    }
    const back = Math.random() < 0.5;
    const i = f.ends[c.r * 2 + (back ? 1 : 0)];
    const j = f.ends[c.r * 2 + (back ? 0 : 1)];
    const a = unit(f.pos[i * 2], f.pos[i * 2 + 1]);
    const b = unit(f.pos[j * 2], f.pos[j * 2 + 1]);
    const ang = angle(a, b);
    // Long enough to cross a good part of the screen
    if (ang * 6371 * W < 240 * kmPerUnit(yToLat((y0 + y1) / 2))) return null;
    // Where along the route it is in view, found finely between the samples either side
    const n = ROUTE_SAMPLES - 1;
    const s0 = Math.max(0, (back ? n - c.k1 : c.k0) - 1) / n;
    const s1 = Math.min(n, (back ? n - c.k0 : c.k1) + 1) / n;
    const inside: number[] = [];
    for (let q = 0; q <= 48; q++) {
      const t = s0 + ((s1 - s0) * q) / 48;
      const [lon, lat] = slerp(a, b, ang, t);
      const px = lonToX(lon);
      const py = latToY(Math.max(-85, Math.min(85, lat)));
      if (inSpan(px, x0, x1) && py >= y0 && py <= y1) inside.push(t);
    }
    if (!inside.length) return null;
    const t = pick(inside);
    const [lon, lat] = slerp(a, b, ang, t);
    const [lon2, lat2] = slerp(a, b, ang, Math.min(1, t + 0.001));
    const px = lonToX(lon);
    const py = latToY(Math.max(-85, Math.min(85, lat)));
    const dx = wrapDx(lonToX(lon2) - px);
    const dy = latToY(Math.max(-85, Math.min(85, lat2))) - py;
    const d = Math.hypot(dx, dy) || 1;
    Object.assign(base, {
      x: px,
      y: py,
      hx: dx / d,
      hy: dy / d,
      tx: lonToX(f.pos[j * 2]),
      ty: latToY(Math.max(-85, Math.min(85, f.pos[j * 2 + 1]))),
      gc: { a, b, ang, t },
    });
    return base;
  }

  /**
   * The way along the shipping lane from a point: of the headings within `spread` of `from`, the
   * one where the lane a little way ahead is busiest (straight on wins a near tie).
   */
  /** A ship's half length and half beam in world units, a margin of water round it included
   *  (never less than a few screen pixels, for the ship drawn zoomed out). */
  private hullReach(y: number, size: number, W: number, extra: number): [number, number] {
    const [L, B] = SIZE.ship;
    const mPer = kmPerUnit(yToLat(y)) * 1000;
    const len = size === 2 ? L : L * 0.6;
    return [Math.max((len / 2 + 15 + extra * 15) / mPer, 8 / W), Math.max((B / 2 + 6 + extra * 6) / mPer, 3 / W)];
  }

  /** Whether a hull at (x, y), heading (hx, hy), reaching hl ahead and astern and hb abeam, is
   *  clear of land; `sure` (when placing one) asks for water known to be water at its middle. */
  private hullClear(x: number, y: number, hx: number, hy: number, hl: number, hb: number, sure: number) {
    for (const t of [1, 0.5, 0, -0.5, -1])
      for (const w of [-1, 0, 1]) {
        const q = this.host.waterAt(x + hx * t * hl - hy * w * hb, y + hy * t * hl + hx * w * hb);
        if (q === false || (sure && t === 0 && w === 0 && q !== true)) return false;
      }
    return true;
  }

  private laneHeading(x: number, y: number, from: number, spread: number) {
    const lanes = this.extras!.lanes!;
    const r = 1.4 / lanes.size;
    let best = from;
    let bestV = -1;
    const n = spread >= Math.PI ? 16 : 6;
    for (let k = -n; k <= n; k++) {
      const a = from + (k / n) * spread;
      const v = laneAt(lanes, x + Math.cos(a) * r, y + Math.sin(a) * r) - Math.abs(k / n) * 12;
      if (v > bestV) [bestV, best] = [v, a];
    }
    return best;
  }

  private spawn(
    kind: Kind,
    v: View,
    W: number,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    tracks: Path[] | undefined
  ): Mover | null {
    const base: Mover = {
      kind,
      path: null,
      s: 0,
      dir: 1,
      x: 0,
      y: 0,
      hx: 1,
      hy: 0,
      tx: 0,
      ty: 0,
      speed: rand(0.8, 1.2),
      look: Math.floor(Math.random() * 1000),
      size: 1,
      trail: [],
      age: 0,
    };
    if (kind === "plane") {
      // On a real airline route, once the routes are in
      if (this.extras?.flights) return this.spawnFlight(base, W, x0, y0, x1, y1);
      // Until then between two airports, at least one of them near the view, or across it
      const ports = this.host.data.labels.filter((l) => l[3] === LabelKind.Airport && l[4] <= 8.5);
      if (ports.length < 2) return null;
      const a = pick(ports);
      const b = pick(ports);
      if (a === b) return null;
      const near = (x: number, y: number) =>
        inSpan(x, x0 - (x1 - x0), x1 + (x1 - x0)) && y > y0 - (y1 - y0) && y < y1 + (y1 - y0);
      if (!near(a[1], a[2]) && !near(b[1], b[2])) return null;
      // The short way, across the Pacific if that is nearer
      const ddx = wrapDx(b[1] - a[1]);
      const d = Math.hypot(ddx, b[2] - a[2]);
      if (d < (4 / W) * 60) return null;
      // Start part-way, so the sky is busy from the first frame
      const k = Math.random() * 0.7;
      Object.assign(base, {
        x: a[1] + ddx * k,
        y: a[2] + (b[2] - a[2]) * k,
        hx: ddx / d,
        hy: (b[2] - a[2]) / d,
        tx: a[1] + ddx,
        ty: b[2],
      });
      return base;
    }
    if (kind === "sail") {
      // Sailing boats stay near the coast: water here, land within a stone's throw on screen
      const x = rand(x0, x1);
      const y = rand(y0, y1);
      if (this.host.waterAt(x, y) !== true) return null;
      const near = [
        [110, 0],
        [-110, 0],
        [0, 110],
        [0, -110],
        [55, 55],
        [-55, -55],
        [55, -55],
        [-55, 55],
      ].some(([ox, oy]) => this.host.waterAt(x + ox / W, y + oy / W) === false);
      const clear = [
        [8, 0],
        [-8, 0],
        [0, 8],
        [0, -8],
      ].every(([ox, oy]) => this.host.waterAt(x + ox / W, y + oy / W) !== false);
      // Out on open water, not a park pond: water a good way off in several directions
      const open = [
        [170, 0],
        [-170, 0],
        [0, 170],
        [0, -170],
        [120, 120],
        [-120, -120],
        [120, -120],
        [-120, 120],
      ].filter(([ox, oy]) => this.host.waterAt(x + ox / W, y + oy / W) === true).length;
      if (!near || !clear || open < 3) return null;
      // Sailing across the wind, from the west-south-west
      const a = (Math.random() < 0.5 ? -1 : 1) * rand(0.9, 1.9) + 0.35;
      Object.assign(base, { x, y, hx: Math.cos(a), hy: Math.sin(a) });
      return base;
    }
    if (kind === "ship") {
      // Most ships are coming and going from a port; the rest are out at sea
      const ports = this.host.data.labels.filter(
        (l) => l[3] === LabelKind.Port && inSpan(l[1], x0, x1) && l[2] >= y0 && l[2] <= y1
      );
      // Alongside a quay in port, loading and unloading (close in, where the quays show)
      const mPer = kmPerUnit(yToLat((y0 + y1) / 2)) * 1000;
      const reach = 4000 / mPer;
      // (a port's point may lie off the box while its quays reach into it)
      const docks =
        v.zoom >= 12
          ? this.host.data.labels.filter(
              (l) =>
                l[3] === LabelKind.Port &&
                inSpan(l[1], x0 - reach, x1 + reach) &&
                l[2] >= y0 - reach &&
                l[2] <= y1 + reach
            )
          : [];
      if (docks.length && Math.random() < 0.5) {
        const port = pick(docks);
        const size = Math.random() < 0.6 ? 2 : 1;
        for (let k = 0; k < 24; k++) {
          // (somewhere in the port's reach that is also in the box)
          const px0 = Math.max(port[1] - reach, x0);
          const px1 = Math.min(port[1] + reach, x1);
          const py0 = Math.max(port[2] - reach, y0);
          const py1 = Math.min(port[2] + reach, y1);
          if (px0 >= px1 || py0 >= py1) break;
          const qx = rand(px0, px1);
          const qy = rand(py0, py1);
          if (this.host.waterAt(qx, qy) !== true) continue;
          // The quay: which way the land lies (the sum of the directions that meet land within
          // 80 m), so the ship lies along it whatever its angle
          const d = 80 / mPer;
          let nx = 0;
          let ny = 0;
          for (let a = 0; a < 16; a++) {
            const c = Math.cos((a * Math.PI) / 8);
            const sn = Math.sin((a * Math.PI) / 8);
            if (this.host.waterAt(qx + c * d, qy + sn * d) === false) {
              nx += c;
              ny += sn;
            }
          }
          const nl = Math.hypot(nx, ny);
          if (nl < 1.5) continue;
          nx /= nl;
          ny /= nl;
          // Up against it: the ship's side a few metres off the quay's edge
          let edge = -1;
          for (let m = 0; m <= 120; m += 3)
            if (this.host.waterAt(qx + (nx * m) / mPer, qy + (ny * m) / mPer) === false) {
              edge = m;
              break;
            }
          if (edge < 0) continue;
          // Solid land past the edge (not a seam between two tiles): the quay itself, and the
          // ground beside it fore and aft where the cranes stand
          let solid = true;
          for (const m of [8, 16, 28])
            for (const f of [-40, 0, 40])
              if (
                this.host.waterAt(qx + (nx * (edge + m) - ny * f) / mPer, qy + (ny * (edge + m) + nx * f) / mPer) !==
                false
              )
                solid = false;
          if (!solid) continue;
          const [shipL, shipB] = SIZE.ship;
          const L2 = ((size === 2 ? 1 : 0.6) * shipL) / 2;
          const off = (edge - shipB / 2 - 5) / mPer;
          const sx0 = qx + nx * off;
          const sy0 = qy + ny * off;
          const ax = -ny;
          const ay = nx;
          // Water under the whole hull, bow to stern, and out on its open side
          let clear = true;
          for (const t of [-1, -0.5, 0.5, 1])
            for (const w of [-0.5, 0.5])
              if (
                this.host.waterAt(
                  sx0 + (ax * t * L2 - nx * w * shipB) / mPer,
                  sy0 + (ay * t * L2 - ny * w * shipB) / mPer
                ) !== true
              )
                clear = false;
          if (!clear) continue;
          // Clear of the ships already alongside, berth by berth
          const gap = (2 * L2 + 30) / mPer;
          if (this.movers.some((o) => o.kind === "ship" && Math.hypot(o.x - sx0, o.y - sy0) < gap)) continue;
          Object.assign(base, {
            x: sx0,
            y: sy0,
            hx: ax,
            hy: ay,
            size,
            speed: 0,
            tx: Math.atan2(ny, nx),
          });
          return base;
        }
      }
      let x = rand(x0, x1);
      let y = rand(y0, y1);
      const lanes = this.extras?.lanes;
      let laneShip = false;
      if (lanes && Math.random() < 0.75) {
        // On a shipping lane: the busiest of a few spots in view
        let best = 0;
        for (let k = 0; k < 8; k++) {
          const qx = rand(x0, x1);
          const qy = rand(y0, y1);
          const q = laneAt(lanes, qx, qy);
          if (q > best) [best, x, y] = [q, qx, qy];
        }
        if (best < 40) return null;
        laneShip = true;
      } else if (ports.length && Math.random() < 0.7) {
        const port = pick(ports);
        const reach = 25 / (kmPerUnit(yToLat(port[2])) || 1);
        x = port[1] + rand(-reach, reach);
        y = port[2] + rand(-reach, reach);
        // Close up most of that is off screen: those would only be culled at the next census
        if (!inSpan(x, x0, x1) || y < y0 || y > y1) return null;
      }
      if (this.host.waterAt(x, y) !== true) return null;
      // Along the lane (either way), or anywhere for a ship off the lanes
      const a = laneShip
        ? this.laneHeading(x, y, rand(0, Math.PI * 2), Math.PI) + (Math.random() < 0.5 ? Math.PI : 0)
        : rand(0, Math.PI * 2);
      const size = Math.random() < 0.3 ? 2 : 1;
      // Ships keep off the shore: the whole hull, and a margin round it, on water (so none
      // starts out wedged in a dock too narrow for it)
      const [hl, hb] = this.hullReach(y, size, W, 1);
      if (!this.hullClear(x, y, Math.cos(a), Math.sin(a), hl, hb, 1)) return null;
      Object.assign(base, { x, y, hx: Math.cos(a), hy: Math.sin(a), size });
      if (laneShip) base.steer = a;
      return base;
    }
    if (!tracks?.length) return null;
    const path = pick(tracks);
    // (a metro on a line whose stations are not known would never show)
    if (kind === "train" && path.cls === RAIL.Subway && !path.stops) return null;
    const minLen = (kind === "train" ? 30 : 10) / W;
    if (path.length < minLen) return null;
    // A spot on it inside the box (a street may run on far beyond it: a few tries along it)
    let s = 0;
    let at: Pose | null = null;
    for (let k = 0; k < 8 && !at; k++) {
      s = rand(0, path.length);
      const p = path.at(s, 1, this.pose);
      if (inSpan(p.x, x0, x1) && p.y >= y0 && p.y <= y1) at = p;
    }
    if (!at) return null;
    if (kind === "car") {
      // Room to drive: no other car within a few car lengths
      const room = Math.max(10 / W, 14 / this.trafficAt(at.x, at.y).motor / (kmPerUnit(yToLat(at.y)) * 1000));
      for (const other of this.movers)
        if (other.kind === "car" && other.path) {
          const o = other.path.at(other.s, other.dir, { x: 0, y: 0, dx: 1, dy: 0 });
          if (Math.abs(wrapDx(o.x - at.x)) < room && Math.abs(o.y - at.y) < room) return null;
        }
      // Traffic on a road moves at much the same pace, so cars don't drive through each other
      base.speed = rand(0.95, 1.05);
      base.left = DRIVE_LEFT.has(this.countryOf(at.x, at.y));
      base.vt = pickVehicle(path.cls, Math.random(), this.trafficAt(at.x, at.y), this.zoneAt(at.x, at.y));
      // Bicycles and three-wheelers are slower, emergencies faster (they pass on the outside)
      if (base.vt === VEHICLE.Bike) base.speed = rand(0.3, 0.4);
      else if (base.vt === VEHICLE.Rickshaw) base.speed = rand(0.6, 0.7);
      else if (base.vt === VEHICLE.Tractor) base.speed = rand(0.35, 0.45);
      // (a bin lorry creeps from house to house on its round)
      else if (base.vt === VEHICLE.Refuse) base.speed = rand(0.3, 0.4);
      else if (base.vt === VEHICLE.Truck) base.speed = rand(0.85, 0.95);
      else if (isEmergency(base.vt)) base.speed = 1.5;
    }
    base.path = path;
    base.s = s;
    base.dir = path.oneway ? (path.oneway as 1 | -1) : Math.random() < 0.5 ? 1 : -1;
    base.size = kind === "tram" ? 3 : 1;
    if (kind === "walker") base.side = base.sideTo = walkerSide(path.cls, v.zoom, base.look, Math.random() < 0.5);
    if (kind === "train") {
      // One of the trains of the country it is in
      const a3 = this.countryOf(at.x, at.y);
      if (path.cls === RAIL.Siding) {
        // Shunting in a yard: a freight engine and a few wagons (or an empty set of coaches), slowly
        let t = pickTrain(a3, true, false);
        for (let i = 0; i < 12 && t.service !== "freight"; i++) t = pickTrain(a3, true, false);
        base.train = t;
        base.size = Math.min(t.cars, t.service === "freight" ? 3 + Math.floor(Math.random() * 6) : 4);
        return base;
      }
      if (path.cls === RAIL.Subway) {
        // A metro under the city: silver cars with its line's colour, six of them
        base.train = metroOf(a3, base.look);
        base.size = base.train.cars;
        return base;
      }
      base.train = pickTrain(a3, v.zoom >= 11, this.host.darkAt(at.x, at.y) > 0.5);
      // Far out a pixel a carriage, a few of them; close up every carriage at its real size
      base.size =
        v.zoom >= 11
          ? base.train.cars
          : Math.min(base.train.cars, (v.zoom < 9 ? 4 : 6) + Math.floor(Math.random() * 4));
    }
    return base;
  }

  /** Players see the people in the street from further out while they play. */
  private get walkFrom() {
    return this.play.active ? 15 : 17;
  }

  /** The stations along each main line in view: OSM's stations within 60 m of the track. */
  /**
   * The stops along each path (distances along it): the labels of `kinds` within `nearM` metres
   * of it (stations by the railways, stops by the tram lines, bus stops by the streets).
   */
  private findStops(
    paths: Path[],
    tiles: OsmTile[],
    kinds: number[],
    nearM: number,
    only?: (cls: number) => boolean,
    /** The station types (STATION) stopped at, of the transit labels. */
    subs?: number[]
  ) {
    const stations: OsmLabel[] = [];
    for (const t of tiles)
      for (const l of t.labels ?? [])
        if (kinds.includes(l.kind) && (!subs || l.kind !== OSM_LABEL.Transit || subs.includes(l.sub ?? 0)))
          stations.push(l);
    for (const path of paths) {
      if (only && !only(path.cls)) continue;
      const pts = path.pts;
      const near = nearM / (kmPerUnit(yToLat(pts[1])) * 1000);
      let x0 = Infinity;
      let y0 = Infinity;
      let x1 = -Infinity;
      let y1 = -Infinity;
      for (let i = 0; i < pts.length; i += 2) {
        x0 = Math.min(x0, pts[i]);
        x1 = Math.max(x1, pts[i]);
        y0 = Math.min(y0, pts[i + 1]);
        y1 = Math.max(y1, pts[i + 1]);
      }
      const stops: number[] = [];
      for (const l of stations) {
        if (l.x < x0 - near || l.x > x1 + near || l.y < y0 - near || l.y > y1 + near) continue;
        let best = near;
        let at = -1;
        for (let i = 0; i + 3 < pts.length; i += 2) {
          const ax = pts[i];
          const ay = pts[i + 1];
          const vx = pts[i + 2] - ax;
          const vy = pts[i + 3] - ay;
          const l2 = vx * vx + vy * vy || 1;
          const t = Math.max(0, Math.min(1, ((l.x - ax) * vx + (l.y - ay) * vy) / l2));
          const d = Math.hypot(ax + vx * t - l.x, ay + vy * t - l.y);
          if (d < best) {
            best = d;
            at = path.cum[i / 2] + t * Math.sqrt(l2);
          }
        }
        if (at >= 0) stops.push(at);
      }
      path.stops = stops.length ? stops : undefined;
    }
  }

  /**
   * A passenger train coming into a station: it brakes over the last 300 m, stops at the platform
   * and waits there 12 – 25 s. True while it is standing (it does not move this step).
   */
  private station(mv: Mover, step: number) {
    const path = mv.path!;
    // Brakes over this far (m), stands this long (ms) plus up to as long again
    const [brake, dwell] = mv.kind === "train" ? [300, 12000] : mv.kind === "tram" ? [80, 9000] : [40, 7000];
    const mPer = kmPerUnit(yToLat(path.pts[1])) * 1000;
    // The middle of the train draws up at the station, not its nose: the head goes on half its
    // length (as far as the track goes)
    const carM = mv.kind === "tram" ? 10.8 : mv.kind === "train" ? 26.8 : 0;
    const half = (mv.size * carM) / 2 / mPer;
    let ahead = Infinity;
    let stop = -1;
    let to = 0;
    for (const st of path.stops!) {
      const target = Math.max(0, Math.min(path.length, st + mv.dir * half));
      const d = (target - mv.s) * mv.dir;
      if (d >= 0 && d < ahead && st !== mv.served) {
        ahead = d;
        stop = st;
        to = target;
      }
    }
    if (stop < 0) return false;
    const dm = ahead * mPer;
    if (dm > brake) return false;
    const slow = step * Math.max(0.08, Math.sqrt(dm / brake));
    if (slow < ahead) {
      mv.s += slow * mv.dir;
      return true;
    }
    mv.s = to;
    mv.served = stop;
    mv.stunUntil = performance.now() + dwell * (1 + Math.random());
    return true;
  }

  /**
   * How freely each road vehicle may drive on this step (0 – 1): slowing behind the one ahead in
   * its lane and stopping a car length back, so traffic queues at junctions and behind a bus at
   * its stop instead of driving through. A car stuck behind crossing traffic goes on after a few
   * seconds (anything after a while), so a junction never locks up.
   */
  private carHolds(dt: number): Map<Mover, number> | null {
    const v = this.host.view;
    if (v.zoom < 14.5) return null;
    const mPer = kmPerUnit(yToLat(v.cy)) * 1000;
    const cars: Mover[] = [];
    const X: number[] = [];
    const Y: number[] = [];
    const DX: number[] = [];
    const DY: number[] = [];
    const p: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
    const CELL = 24;
    const grid = new Map<number, number[]>();
    for (const mv of this.movers) {
      if (mv.kind !== "car" || !mv.path) continue;
      mv.path.at(mv.s, mv.dir, p);
      const side = laneSide(mv);
      const x = wrapDx(p.x - v.cx) * mPer - p.dy * side;
      const y = (p.y - v.cy) * mPer + p.dx * side;
      const i = cars.push(mv) - 1;
      X.push(x);
      Y.push(y);
      DX.push(p.dx);
      DY.push(p.dy);
      const k = Math.floor(y / CELL) * 65536 + Math.floor(x / CELL);
      const list = grid.get(k);
      if (list) list.push(i);
      else grid.set(k, [i]);
    }
    const out = new Map<Mover, number>();
    const now = performance.now();
    for (let i = 0; i < cars.length; i++) {
      const mv = cars[i];
      const [L, B] = sizeOf(mv);
      const blue = isEmergency(mv.vt ?? 0);
      let gap = Infinity;
      let dot = 1;
      let by: Mover | null = null;
      const cx = Math.floor(X[i] / CELL);
      const cy = Math.floor(Y[i] / CELL);
      for (let gy = cy - 1; gy <= cy + 1; gy++)
        for (let gx = cx - 1; gx <= cx + 1; gx++)
          for (const j of grid.get(gy * 65536 + gx) ?? []) {
            if (j === i) continue;
            const o = cars[j];
            // Blue lights pass the rest; a taxi or three-wheeler pulled in at the kerb is passed
            if (blue && !isEmergency(o.vt ?? 0)) continue;
            if (o.vt !== VEHICLE.Bus && (o.stunUntil ?? 0) > now) continue;
            const rx = X[j] - X[i];
            const ry = Y[j] - Y[i];
            const ahead = rx * DX[i] + ry * DY[i];
            if (ahead <= 0 || ahead > 22) continue;
            const [Lo, Bo] = sizeOf(o);
            if (Math.abs(rx * DY[i] - ry * DX[i]) > (B + Bo) / 2 + 0.2) continue;
            const d = DX[i] * DX[j] + DY[i] * DY[j];
            // (oncoming in the same lane only at a turning circle: no waiting for each other)
            if (d < -0.5) continue;
            const g = ahead - (L + Lo) / 2;
            if (g < gap) [gap, dot, by] = [g, d, o];
          }
      let k = Math.max(0, Math.min(1, (gap - 1.5) / 7));
      // In the queue at a red light or behind a bus at its stop: waits as long as that takes
      mv.queued =
        k < 1 &&
        dot >= 0.7 &&
        !!by &&
        (!!by.red || !!by.queued || (by.vt === VEHICLE.Bus && (by.stunUntil ?? 0) > now));
      if (mv.queued) mv.held = 0;
      else if (k === 0) {
        mv.held = (mv.held ?? 0) + dt;
        if ((mv.held > 3000 && dot < 0.7) || mv.held > 9000) k = 1;
      } else mv.held = 0;
      if (k < 1) out.set(mv, k);
    }
    return out;
  }

  /** Shops, cafés and businesses in and around the view (Mercator x, y pairs), on a grid of cells. */
  private shops: number[] = [];
  private shopGrid = new Map<number, number[]>();
  private static SHOP_CELL = 0.000002;

  /** Gather the places deliveries go to (labels of shops, food, hotels, offices in the tiles). */
  private gatherShops(tiles: OsmTile[], keep: Box) {
    this.shops = [];
    this.shopGrid.clear();
    const C = Life.SHOP_CELL;
    for (const t of tiles)
      for (const l of t.labels ?? []) {
        if (l.kind !== OSM_LABEL.Shop && l.kind !== OSM_LABEL.Food && l.kind !== OSM_LABEL.Hotel) continue;
        if (!inSpan(l.x, keep[0], keep[2]) || l.y < keep[1] || l.y > keep[3]) continue;
        const i = this.shops.push(l.x, l.y) - 2;
        const k = Math.floor(l.y / C) * 1e7 + Math.floor(l.x / C);
        const list = this.shopGrid.get(k);
        if (list) list.push(i);
        else this.shopGrid.set(k, [i]);
      }
  }

  /**
   * A van or lorry in town passing a shop it serves: it pulls in at the kerb and unloads for a
   * while, hazard lights blinking (every so often, not at every shop). True while it stops.
   */
  private delivery(mv: Mover, now: number) {
    const vt = mv.vt ?? 0;
    if ((vt !== VEHICLE.Van && vt !== VEHICLE.Truck) || !mv.path || this.host.view.zoom < 15) return false;
    const c = mv.path.cls;
    if (c === OSM_ROAD.Motorway || c === OSM_ROAD.Trunk) return false;
    // Looked at about once a second
    if (Math.floor(mv.age / 900) === Math.floor((mv.age - 34) / 900)) return false;
    const p = mv.path.at(mv.s, mv.dir, this.pose);
    const C = Life.SHOP_CELL;
    const cx = Math.floor(p.x / C);
    const cy = Math.floor(p.y / C);
    const near = 16 / (kmPerUnit(yToLat(p.y)) * 1000);
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++)
        for (const i of this.shopGrid.get((cy + dy) * 1e7 + cx + dx) ?? []) {
          if (i === mv.shop) continue;
          if (Math.abs(this.shops[i] - p.x) > near || Math.abs(this.shops[i + 1] - p.y) > near) continue;
          mv.shop = i;
          // Not every one: a van serves a few shops along its round
          if ((mv.look + i) % 3 !== 0) return false;
          mv.deliver = true;
          mv.stunUntil = now + (vt === VEHICLE.Truck ? 25000 : 12000) * (1 + Math.random());
          return true;
        }
    return false;
  }

  /** Junctions with traffic lights met by the traffic lately, by where they are. */
  private junctions: Junction[] = [];

  /**
   * How freely a car may go on towards the junction ahead (0 – 1; below 0: it stops this step
   * altogether). Close in, the junction at the end of its road is worked out once: lights where
   * two main roads meet, giving way where a smaller road meets a bigger one. At a red or amber
   * light it brakes to the stop line and waits; at a give-way line it stops a moment first.
   */
  private junctionPace(mv: Mover, W: number, now: number, zoom: number) {
    const path = mv.path!;
    mv.red = false;
    if (zoom < 15 || isEmergency(mv.vt ?? 0)) return 1;
    const mPer = kmPerUnit(yToLat(path.pts[1])) * 1000;
    const left = (mv.dir === 1 ? path.length - mv.s : mv.s) * mPer;
    if (left > 45) return 1;
    let c = mv.ctl;
    if (!c || c.path !== path) {
      c = mv.ctl = { path, kind: "none", stop: 0, j: null };
      const end = path.at(mv.dir === 1 ? path.length : 0, mv.dir, { x: 0, y: 0, dx: 1, dy: 0 });
      const net = this.nets.car;
      const meet = net ? net.near(end.x, end.y, joinTol(W, end.y) * 1.5, path) : new Set<Path>();
      const mine = ROAD_LEVEL[path.cls] ?? 0;
      let most = -1;
      for (const p of meet) most = Math.max(most, ROAD_LEVEL[p.cls] ?? 0);
      // (a road carrying straight on into one other is no junction)
      if (meet.size >= 2 && mine >= 2 && most >= 2) {
        c.kind = "light";
        c.stop = Math.max(6, Math.max(...[...meet].map((p) => ROAD_M_HALF[p.cls] ?? 4)) + 2.5) / mPer;
        // One set of lights for the whole junction, whichever way in it is met from
        const r = 18 / mPer;
        let j: Junction | null = null;
        for (const q of this.junctions)
          if (Math.abs(wrapDx(q.x - end.x)) < r && Math.abs(q.y - end.y) < r) {
            j = q;
            break;
          }
        if (!j) {
          const h = (Math.round(end.x * 1e6) * 73856093) ^ (Math.round(end.y * 1e6) * 19349663);
          j = {
            x: end.x,
            y: end.y,
            base: Math.atan2(end.dy, end.dx),
            offset: Math.abs(h) % CYCLE,
            stops: [],
            seen: now,
          };
          this.junctions.push(j);
          if (this.junctions.length > 400) this.junctions = this.junctions.filter((q) => now - q.seen < 60000);
        }
        c.j = j;
        // Its stop line, once for each way in
        const a = Math.atan2(end.dy, end.dx);
        if (j.stops.length < 8 && !j.stops.some((s) => Math.cos(Math.atan2(s.dy, s.dx) - a) > 0.9)) {
          const at = path.at(mv.dir === 1 ? path.length - c.stop : c.stop, mv.dir, {
            x: 0,
            y: 0,
            dx: 1,
            dy: 0,
          });
          j.stops.push({ x: at.x, y: at.y, dx: at.dx, dy: at.dy, side: mv.left ? -1 : 1 });
        }
      } else if (meet.size >= 1 && most > mine && mine <= 1) {
        c.kind = "yield";
        c.stop = (Math.max(...[...meet].map((p) => ROAD_M_HALF[p.cls] ?? 4)) + 1.5) / mPer;
      }
    }
    if (c.kind === "none" || c.done) return 1;
    // Metres to its stop line
    const d = left - c.stop * mPer;
    if (d < -1) {
      c.done = true;
      return 1;
    }
    if (c.kind === "yield") {
      if (d > 0.4) return Math.max(0.25, Math.min(1, d / 15));
      // A look both ways, then on
      c.done = true;
      mv.stunUntil = now + 800 + Math.random() * 1500;
      return -1;
    }
    const j = c.j!;
    j.seen = now;
    const a = Math.atan2(path.at(mv.s, mv.dir, this.pose).dy, this.pose.dx);
    const light = lightFor(j, a, now);
    // Green: on; amber: on if too close to stop; red: brake to the line
    if (light === 0 || (light === 1 && d < 6)) return 1;
    mv.red = d < 20;
    if (d <= 0.3) return -1;
    return Math.max(0, Math.min(1, (d - 0.3) / 14));
  }

  private move(dt: number, W: number, mPerCss: number) {
    const host = this.host;
    const now = performance.now();
    const holds = this.carHolds(dt);
    const v = host.view;
    // What is on screen (with a little margin): what reaches a dead end out of sight has driven on
    const hw = (v.width / 2 + 60) / W;
    const hh = (v.height / 2 + 60) / W;
    const seen = (x: number, y: number) => Math.abs(wrapDx(x - v.cx)) < hw && Math.abs(y - v.cy) < hh;
    for (const mv of this.movers) {
      mv.age += dt;
      const lead = mv.lead;
      if (lead) {
        // Beside the one they walk with, on the kerb side, at the same pace
        mv.path = lead.path;
        mv.s = lead.s;
        mv.dir = lead.dir;
        mv.stunUntil = lead.stunUntil;
        const ls = lead.side ?? 0;
        mv.side = ls + (ls > 0.5 ? -0.6 : 0.6);
        continue;
      }
      if (mv.stunUntil && now < mv.stunUntil) continue;
      const step = (speedFor(mv.kind, mPerCss) * mv.speed * classPace(mv) * dt) / 1000 / W;
      if (mv.path) {
        const stopper =
          mv.kind === "train"
            ? !!mv.train && mv.train.service !== "freight"
            : mv.kind === "tram" || (mv.kind === "car" && mv.vt === VEHICLE.Bus);
        if (mv.path.stops && stopper && this.station(mv, step)) continue;
        // Shared minibuses, taxis and three-wheelers pull in wherever someone waves them down
        if (
          mv.kind === "car" &&
          (mv.vt === VEHICLE.Minibus || mv.vt === VEHICLE.Taxi || mv.vt === VEHICLE.Rickshaw) &&
          Math.random() < dt / (mv.vt === VEHICLE.Minibus ? 20000 : 60000)
        ) {
          mv.stunUntil = performance.now() + 3000 + Math.random() * 6000;
          mv.deliver = true;
          continue;
        }
        if (mv.deliver) mv.deliver = false;
        // Vans and lorries stop at the shops, cafés and businesses they serve
        if (mv.kind === "car" && this.delivery(mv, now)) continue;
        let pace = 1;
        if (mv.kind === "walker") {
          // Crossing the street (no further along meanwhile), or easing onto the pavement
          if (mv.side !== undefined && mv.sideTo !== undefined && mv.side !== mv.sideTo) {
            const d = mv.sideTo - mv.side;
            const st = (1.3 * mv.speed * dt) / 1000;
            const crossing = Math.sign(mv.side) !== Math.sign(mv.sideTo);
            mv.side = Math.abs(d) <= st ? mv.sideTo : mv.side + Math.sign(d) * st;
            if (crossing) continue;
          }
          // Now and then a stop: a shop window, a word with someone, a look at the phone
          if (Math.random() < dt / 45000) {
            mv.stunUntil = now + 1500 + Math.random() * 6000;
            continue;
          }
        } else if (mv.kind === "car") {
          if (holds) pace = holds.get(mv) ?? 1;
          pace = Math.min(pace, this.junctionPace(mv, W, now, v.zoom));
          if (pace < 0) continue;
        }
        mv.s += step * pace * mv.dir;
        const end = mv.dir === 1 ? mv.s >= mv.path.length : mv.s <= 0;
        if (end) {
          const at = mv.path.at(mv.s, mv.dir, this.pose);
          // Trains keep to their own tracks: the main line's off the sidings, the shunters on them
          const keep = mv.kind === "train" ? (mv.path.cls === RAIL.Siding ? onSiding : offSiding) : undefined;
          // Never the wrong way down a one-way road
          const ok = mv.kind === "car" ? oneWayOk : undefined;
          const net = this.nets[mv.kind];
          const tol = joinTol(W, at.y);
          // A train or tram goes on along the track that starts where its own ends (a few metres,
          // the data's grain), nearly straight on; only failing that one a little further off,
          // still no sharper than points allow: never across onto a line alongside, nor round a
          // right angle onto one that crosses it
          const rails = mv.kind === "train" || mv.kind === "tram";
          const exact = Math.min(tol, 3 / (kmPerUnit(yToLat(at.y)) * 1000));
          const next =
            (rails
              ? (net?.continueFrom(at.x, at.y, at.dx, at.dy, exact, mv.path, keep, ok, 0.82) ??
                net?.continueFrom(at.x, at.y, at.dx, at.dy, tol, mv.path, keep, ok, 0.94, true))
              : net?.continueFrom(at.x, at.y, at.dx, at.dy, tol, mv.path, keep, ok)) ?? null;
          if (!next && !seen(at.x, at.y) && mv.kind !== "cabin" && mv.path.cls !== RAIL.Siding) {
            // Out of sight where the streets and tracks gathered end: it has gone on its way
            mv.age = Infinity;
            continue;
          }
          if (!next && mv.kind === "car" && mv.path.oneway) {
            // Nowhere to go on a one-way road: this car leaves (another arrives elsewhere)
            mv.age = Infinity;
            continue;
          }
          if (next) {
            const s = Math.max(0, Math.min(mv.path.length, mv.s));
            mv.back = { path: mv.path, dir: mv.dir, s, join: next.s };
            mv.path = next.path;
            mv.s = next.s;
            mv.dir = next.dir;
            if (mv.kind === "walker") {
              // A real corner (not the same street carrying on past a side turning)
              const p = next.path.at(next.s, next.dir, { x: 0, y: 0, dx: 1, dy: 0 });
              this.atCorner(mv, v.zoom, now, p.dx * at.dx + p.dy * at.dy < 0.85);
            }
          } else {
            // The end of the line: back the way it came (a shunter waits a while for the points first)
            mv.back = undefined;
            mv.dir = mv.dir === 1 ? -1 : 1;
            // (a walker turning round keeps to the pavement it was on)
            if (mv.side !== undefined) mv.side = mv.sideTo = -mv.side;
            if (mv.path.cls === RAIL.Siding) mv.stunUntil = performance.now() + 6000 + Math.random() * 9000;
            // A train at its terminus waits at the buffers before heading back out
            else if (mv.kind === "train" || mv.kind === "tram") mv.stunUntil = now + 15000 + Math.random() * 15000;
            mv.s = Math.max(0, Math.min(mv.path.length, mv.s));
          }
        }
        continue;
      }
      if (mv.gc) {
        // Along the great circle: the step in km, as a share of the route's arc
        const g = mv.gc;
        g.t += (step * kmPerUnit(yToLat(mv.y))) / 6371 / (g.ang || 1);
        if (g.t >= 1) {
          mv.age = Infinity;
          continue;
        }
        const [lon, lat] = slerp(g.a, g.b, g.ang, g.t);
        // Kept next to where it was (not wrapped back into [0, 1)), so it never jumps round the world
        const nx = mv.x + wrapDx(lonToX(lon) - mv.x);
        const ny = latToY(Math.max(-85, Math.min(85, lat)));
        const dx = nx - mv.x;
        const dy = ny - mv.y;
        const d = Math.hypot(dx, dy);
        if (d > 0) {
          mv.hx = dx / d;
          mv.hy = dy / d;
        }
        mv.trail.push(mv.x, mv.y);
        if (mv.trail.length > 40) mv.trail.splice(0, 2);
        mv.x = nx;
        mv.y = ny;
        continue;
      }
      if (mv.kind === "plane") {
        const dx = mv.tx - mv.x;
        const dy = mv.ty - mv.y;
        const d = Math.hypot(dx, dy);
        if (d < step * 2) mv.age = Infinity;
        mv.trail.push(mv.x, mv.y);
        if (mv.trail.length > 40) mv.trail.splice(0, 2);
        mv.x += mv.hx * step;
        mv.y += mv.hy * step;
        continue;
      }
      // Moored at a quay: stays put while the cranes work
      if (mv.speed === 0) continue;
      // Ships: keep going while the water ahead takes the whole hull, turn away from land (the
      // bow half a ship's length on, and both sides), wander a little
      const [hl, hb] = this.hullReach(mv.y, mv.size, W, 0);
      const ahead = (a: number) =>
        this.hullClear(
          mv.x + Math.cos(a) * hl * 0.5,
          mv.y + Math.sin(a) * hl * 0.5,
          Math.cos(a),
          Math.sin(a),
          hl,
          hb,
          0
        );
      const a0 = Math.atan2(mv.hy, mv.hx);
      if (!ahead(a0)) {
        let turned = false;
        for (const da of [0.3, -0.3, 0.6, -0.6, 1, -1, 1.5, -1.5, 2.2, -2.2, Math.PI]) {
          if (ahead(a0 + da)) {
            mv.hx = Math.cos(a0 + da);
            mv.hy = Math.sin(a0 + da);
            turned = true;
            break;
          }
        }
        if (!turned) {
          // Boxed in (a basin too tight for it): it waits there, and out of sight leaves for good
          if (!seen(mv.x, mv.y)) mv.age = Infinity;
          continue;
        }
      } else if (mv.steer !== undefined && this.extras?.lanes) {
        // Following the lane: now and then look ahead for where it runs, and turn gently that way
        const a0 = Math.atan2(mv.hy, mv.hx);
        if (Math.floor(mv.age / 800) !== Math.floor((mv.age - dt) / 800))
          mv.steer = this.laneHeading(mv.x, mv.y, a0, 0.7);
        const turn = Math.atan2(Math.sin(mv.steer - a0), Math.cos(mv.steer - a0));
        const max = (dt / 1000) * 0.5;
        const a = a0 + Math.max(-max, Math.min(max, turn));
        mv.hx = Math.cos(a);
        mv.hy = Math.sin(a);
      } else if (Math.random() < dt / 4000) {
        const a = Math.atan2(mv.hy, mv.hx) + rand(-0.25, 0.25);
        mv.hx = Math.cos(a);
        mv.hy = Math.sin(a);
      }
      mv.trail.push(mv.x, mv.y);
      if (mv.trail.length > 16) mv.trail.splice(0, 2);
      mv.x += mv.hx * step;
      mv.y += mv.hy * step;
    }
    this.movers = this.movers.filter((mv) => mv.age !== Infinity);
  }

  private draw(v: View, W: number, dpr: number, mPerCss: number) {
    const ctx = this.ctx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    // One sprite pixel: one art pixel of the map at a whole zoom (the tiles' zoom, a level ahead
    // of the view's from 11.5 to 15 on a fine enough screen)
    this.spritePx = SPRITE_PX * 2 ** (Math.floor(v.zoom + 1e-6) - this.host.tileZoom);
    const u = Math.max(1, Math.round(this.spritePx * dpr));
    const ox = v.width / 2 - v.cx * W;
    const oy = v.height / 2 - v.cy * W;
    // Of a point's copies east and west round the world, the one nearest the middle of the view
    const sx = (x: number) => Math.round((((v.cx + wrapDx(x - v.cx)) * W + ox) * dpr) / u) * u;
    const sy = (y: number) => Math.round(((y * W + oy) * dpr) / u) * u;
    // Sprite pixels are gathered and drawn a layer at a time: at night first a dark outline under
    // every pixel of the outlined sprites (so a train or plane reads over a lit city), then the
    // pixels in order, the fill colour set only when it changes
    const batch = this.batch;
    const halo = Math.max(1, Math.round(u / 3));
    const px: Px = (x, y, c, outline = false, size = 0) => batch.add(x, y, c, outline, size);
    const flush = () => batch.flush(ctx, u, halo);
    const host = this.host;
    // Low things first: boats, then trains and traffic, then planes over everything
    const order: Kind[] = ["sail", "barge", "ferry", "ship", "walker", "car", "tram", "train", "cabin", "plane"];
    /** Device pixels for a length in metres. */
    const dev = (m: number) => (m / mPerCss) * dpr;
    const sky = this.skyOn ? this.sky : null;
    sky?.drawWater(ctx, this.skyFrame);
    this.drawPlants(v, W, u, sx, sy, px, mPerCss);
    flush();
    for (const kind of order) {
      // The timetabled ferries with the other boats, the timetabled trains over the local ones
      if (kind === "walker") this.drawFerries(v, W, u, sx, sy, px, dev);
      if (kind === "plane") {
        this.drawTimetabled(v, W, u, sx, sy, px, mPerCss);
        this.drawHelis(v, W, dpr, u, dev, px, ox, oy, flush);
      }
      if (kind === "plane" && this.play.active) {
        this.drawPlay(ctx, v, W, u, dev, px, flush);
        flush();
      }
      // Smoke, birds and clouds over the ground traffic; planes fly above the clouds (not over the
      // game on the ground)
      if (kind === "plane" && sky) {
        flush();
        sky.drawLow(ctx, this.skyFrame);
        if (!this.play.active || this.play.alt > 150) sky.drawHigh(ctx, this.skyFrame);
      }
      if (kind === "plane" && this.play.active) {
        this.drawPlayAir(ctx, v, W, u, dev, px);
        flush();
        this.drawMarker(ctx, v, W, dpr);
      }
      if (kind === "car") {
        this.drawJunctions(v, W, dpr, dev, px, ox, oy);
        this.drawErrands(v, W, dpr, dev, px, ox, oy);
      }
      for (const mv of this.movers) {
        if (mv.kind !== kind) continue;
        const at = mv.path ? mv.path.at(mv.s, mv.dir, this.pose) : { x: mv.x, y: mv.y, dx: mv.hx, dy: mv.hy };
        // A ferry keeps to the water (its line may cut across the drawn shore, away from its quays)
        if (kind === "ferry" && !this.toWater(at, 10 / W)) continue;
        // Cars keep to the right of their road, people to the pavements
        // One-way carriageways: a lane either side of the middle; two-way roads: the right-hand lane
        const side =
          kind === "car"
            ? laneSide(mv)
            : kind === "walker"
              ? (mv.side ?? (mv.look & 1 ? 1 : -1) * 4.6)
              : kind === "cabin"
                ? // Up one rope, down the other (to the right, like the traffic)
                  ropeGap(mv.path?.cls ?? AERIAL.Gondola)
                : 0;
        const fxs = ((v.cx + wrapDx(at.x - v.cx)) * W + ox) * dpr - at.dy * dev(side);
        const fys = (at.y * W + oy) * dpr + at.dx * dev(side);
        const X = Math.round(fxs / u) * u;
        const Y = Math.round(fys / u) * u;
        const reach = Math.max(40 * u, dev(sizeOf(mv)[0]) * (kind === "train" ? mv.size : 1));
        if (X < -reach || Y < -reach || X > this.canvas.width + reach || Y > this.canvas.height + reach) continue;
        // Under a tree's crown a pedestrian is out of sight, and behind a building a car on the street
        if (kind === "walker" && this.underTree(fxs / dpr, fys / dpr, v, W)) continue;
        if (kind === "car" && this.behind(fxs / dpr, fys / dpr, v, W)) continue;
        // Under a raised deck (a flyover above its road) it is out of sight too
        if (mv.path && this.underDeck(fxs / dpr, fys / dpr, v, W, mv.path.layer)) continue;
        const dark = host.darkAt(at.x, at.y) > 0.5;
        // At night everything but the street traffic gets its dark outline
        const outline = dark && kind !== "car" && kind !== "walker";
        // Close up, drawn to its real size and turned to its exact heading
        const L = dev(sizeOf(mv)[0]);
        // (boats keep their little hand-drawn sprite until they are big enough to show their decks)
        const boat = kind === "ship" || kind === "ferry" || kind === "barge";
        if (L >= (kind === "walker" ? 3 * dpr : kind === "plane" ? 9 * u : boat ? 6 * u : 3 * u)) {
          this.drawLife(mv, at, fxs, fys, dev, dark, W, mPerCss, u, px);
          continue;
        }
        const [fx, fy] = dir8(at.dx, at.dy);
        // Pixel (a ahead, b to the right) of the sprite's anchor
        const P = (a: number, b: number, c: string) =>
          px(X + (fx * a - fy * b) * u, Y + (fy * a + fx * b) * u, c, outline);
        if (kind === "train" || kind === "tram") this.drawTrain(mv, at, W, u, dark, sx, sy, px, mPerCss, v.zoom);
        else if (kind === "walker")
          this.drawFolk(fxs, fys, at.dx, at.dy, mv.look, mv.look % 5 === 0 ? ROLE.Shopper : ROLE.Folk, 0, dev, px);
        else if (kind === "car" && (mv.vt ?? 0) >= VEHICLE.Moto) {
          // From afar: a two-wheeler is a speck in its rider's shirt, the rest a pixel or two in
          // their colour; blue lights blink
          const vt = mv.vt!;
          const st = this.styleAt(at.x, at.y);
          const blink = isEmergency(vt) && ((performance.now() / 160 + mv.look) | 0) % 2 === 0;
          const c =
            vt === VEHICLE.FireEngine
              ? st.fire
              : vt === VEHICLE.Ambulance
                ? st.amb
                : vt === VEHICLE.Rickshaw
                  ? st.rick
                  : vt === VEHICLE.Minibus
                    ? st.mini
                    : vt === VEHICLE.Tractor
                      ? TRACTORS[mv.look % TRACTORS.length]
                      : vt === VEHICLE.Refuse
                        ? REFUSE[mv.look % REFUSE.length]
                        : vt === VEHICLE.Police
                          ? policeLook(this.countryOf(at.x, at.y))[0]
                          : PEOPLE[(mv.look >>> 3) % PEOPLE.length];
          if (blink) P(0, 0, "#5aa8ff");
          else if (dark) P(0, 0, mv.dir === 1 ? "#ffe9a0" : "#ff4a33");
          else P(0, 0, c);
          if ((vt === VEHICLE.FireEngine || vt === VEHICLE.Minibus) && v.zoom >= 13) P(-1, 0, dark ? "#3a3d44" : c);
        } else if (kind === "car") {
          const vt = mv.vt ?? 0;
          const style = vt === VEHICLE.Taxi || vt === VEHICLE.Bus ? this.styleAt(at.x, at.y) : null;
          const c =
            vt === VEHICLE.Taxi
              ? style!.taxi
              : vt === VEHICLE.Bus
                ? style!.bus
                : vt === VEHICLE.Van
                  ? VANS[mv.look % VANS.length]
                  : this.carColour(mv.look, at.x, at.y);
          if (dark) {
            P(0, 0, mv.dir === 1 ? "#ffe9a0" : "#ff4a33");
            if (vt >= VEHICLE.Truck) P(-1, 0, "#3a3d44");
          } else if (vt >= VEHICLE.Truck) {
            // A lorry: cab and a long trailer; a bus: one long body (three pixels each, from far)
            const body = vt === VEHICLE.Truck ? TRAILERS[(mv.look >>> 3) % TRAILERS.length] : c;
            P(1, 0, c);
            P(0, 0, body);
            P(-1, 0, body);
          } else {
            P(0, 0, c);
            if (v.zoom >= 13) P(-1, 0, c);
          }
        } else if (kind === "barge") {
          P(1, 0, "#3a3d44");
          P(0, 0, LIVERIES.cargo[mv.look % 5]);
          P(-1, 0, "#3a3d44");
          if (dark) P(-1, 0, "#ffd36a");
        } else if (kind === "ferry") {
          this.wake(mv, sx, sy, u, ctx);
          P(2, 0, "#e6e1d6");
          P(1, 0, "#f4f1ea");
          P(0, 0, "#f4f1ea");
          P(-1, 0, "#e6e1d6");
          P(0, -1, "#1f4fa0");
          P(0, 1, "#1f4fa0");
          if (dark) {
            P(1, 0, "#ffd36a");
            P(-1, 0, "#ffd36a");
          }
        } else if (kind === "ship") {
          this.wake(mv, sx, sy, u, ctx);
          const hull = LIVERIES.hull[mv.look % 4];
          const L = mv.size === 2 ? 4 : 2;
          P(L + 1, 0, hull);
          for (let a = -L; a <= L; a++) {
            P(a, -1, hull);
            P(a, 1, hull);
            P(a, 0, a === -L ? "#f4f1ea" : mv.size === 2 ? LIVERIES.cargo[(mv.look + a + 9) % 5] : "#8a8f96");
          }
          if (dark) {
            P(-L, 0, "#ffd36a");
            P(L + 1, 0, "#fff8d6");
          }
        } else if (kind === "sail") {
          this.wake(mv, sx, sy, u, ctx);
          P(1, 0, "#e6e1d6");
          P(0, 0, "#8a5a3a");
          P(-1, 0, "#e6e1d6");
          // The sail, leaning away from the wind
          P(0, mv.look & 1 ? 1 : -1, "#ffffff");
          if (dark) P(0, 0, "#ffd36a");
        } else if (kind === "cabin")
          P(0, 0, mv.path?.cls === AERIAL.Chair ? "#3a3d44" : mv.look & 1 ? "#d9a82a" : "#c8281e");
        else if (kind === "plane") this.drawPlane(mv, dark, sx, sy, u, P, ctx, fx, fy, X, Y);
      }
      flush();
    }
    sky?.drawAurora(ctx, this.skyFrame, latToY);
  }

  /**
   * A vehicle, boat, plane or person at its real size, turned to its heading: a pixel sprite on the
   * map's own art grid (see sprites.ts).
   */
  /** Country sections (about 80 km square) already looked up: ISO alpha-3 by cell. */
  private countries = new Map<number, string>();
  private styles = new Map<string, RoadStyle>();

  /** The country (ISO alpha-3) at (x, y), looked up once for its whole section of the map. */
  countryOf(x: number, y: number) {
    const key = Math.floor(y * 512) * 1024 + Math.floor((((x % 1) + 1) % 1) * 512);
    const known = this.countries.get(key);
    if (known !== undefined) return known;
    const d = this.host.data;
    // The finest outline loaded (coarse ones cut corners off the coast, and the cities on it)
    const cl = [2, 1, 3, 0].map((lod) => d.layer?.("countries", lod)).find(Boolean);
    if (!cl) return "";
    const a3 = d.meta?.countries[countryAt(cl, x, y) - 1]?.a3 ?? "";
    if (this.countries.size > 4096) this.countries.clear();
    this.countries.set(key, a3);
    return a3;
  }

  /** How the taxis and buses look where (x, y) is. */
  styleAt(x: number, y: number) {
    const a3 = this.countryOf(x, y);
    let s = this.styles.get(a3);
    if (!s) this.styles.set(a3, (s = roadStyle(a3)));
    return s;
  }

  /**
   * A fire engine or ambulance pulling out from its station at (x, y): onto the nearest street the
   * traffic drives (within 60 m), heading off one way or the other.
   */
  private pullOut(x: number, y: number, vt: number) {
    const net = this.nets.car;
    if (!net || this.hidden.has("car")) return;
    const max = 60 / (kmPerUnit(yToLat(y)) * 1000);
    let best: Path | null = null;
    let bestS = 0;
    let bestD = max * max;
    for (const path of net.paths) {
      const p = path.pts;
      for (let i = 0; i + 3 < p.length; i += 2) {
        const ex = p[i + 2] - p[i];
        const ey = p[i + 3] - p[i + 1];
        const l2 = ex * ex + ey * ey;
        if (!l2) continue;
        const t = Math.max(0, Math.min(1, ((x - p[i]) * ex + (y - p[i + 1]) * ey) / l2));
        const d = (p[i] + ex * t - x) ** 2 + (p[i + 1] + ey * t - y) ** 2;
        if (d < bestD) {
          bestD = d;
          best = path;
          bestS = path.cum[i / 2] + Math.sqrt(l2) * t;
        }
      }
    }
    if (!best) return;
    // Out only when the street is clear there
    const at = best.at(bestS, 1, { x: 0, y: 0, dx: 1, dy: 0 });
    const room = 12 / (kmPerUnit(yToLat(y)) * 1000);
    for (const o of this.movers)
      if (o.kind === "car" && o.path) {
        const q = o.path.at(o.s, o.dir, this.pose);
        if (Math.abs(wrapDx(q.x - at.x)) < room && Math.abs(q.y - at.y) < room) return;
      }
    this.movers.push({
      kind: "car",
      path: best,
      s: bestS,
      dir: best.oneway ? (best.oneway as 1 | -1) : Math.random() < 0.5 ? 1 : -1,
      x: 0,
      y: 0,
      hx: 1,
      hy: 0,
      tx: 0,
      ty: 0,
      speed: vt === VEHICLE.Police ? 1.3 : 1.5,
      // (a police car out of its station is on a call: its lights on)
      look: vt === VEHICLE.Police ? Math.floor(Math.random() * 125) * 8 : Math.floor(Math.random() * 1000),
      size: 1,
      vt,
      trail: [],
      age: 0,
      left: DRIVE_LEFT.has(this.countryOf(x, y)),
    });
  }

  private traffics = new Map<string, Traffic>();
  /** The street life where (x, y) is: how busy the roads and pavements are, what drives on them. */
  trafficAt(x: number, y: number) {
    const a3 = this.countryOf(x, y);
    let t = this.traffics.get(a3);
    if (!t) this.traffics.set(a3, (t = trafficOf(a3)));
    return t;
  }

  /** A private car's colour: white as often as the region's cars are, otherwise the usual mix. */
  carColour(look: number, x: number, y: number) {
    return (look % 100) / 100 < this.trafficAt(x, y).white ? "#efeee8" : LIVERIES.car[look % LIVERIES.car.length];
  }

  /** A road vehicle's sprite: kind `vt`, livery `look`, in the style of the country at (x, y). */
  vehicleSprite(vt: number, look: number, x: number, y: number, dark: boolean): Sprite {
    const c = this.carColour(look, x, y);
    if (vt >= VEHICLE.Moto) {
      const s = this.styleAt(x, y);
      // Blue lights flash about three times a second, each vehicle in its own beat
      const flash = ((performance.now() / 160 + look) | 0) % 2 === 0;
      if (vt === VEHICLE.FireEngine) return fireEngine(s.fire, flash, dark);
      if (vt === VEHICLE.Ambulance) return ambulance(s.amb, s.ambStripe, flash, dark);
      if (vt === VEHICLE.Rickshaw) return rickshaw(s.rick, s.canopy, dark);
      if (vt === VEHICLE.Minibus) return minibus(s.mini, s.band, look, dark);
      if (vt === VEHICLE.Tractor) return tractor(TRACTORS[look % TRACTORS.length], (look & 2) > 0, dark);
      if (vt === VEHICLE.Refuse) return refuseTruck(REFUSE[look % REFUSE.length], flash, dark);
      if (vt === VEHICLE.Police) {
        const [body, stripe] = policeLook(this.countryOf(x, y));
        // (one patrol in eight is out on a call, its lights on)
        return policeCar(body, stripe, flash, (look & 7) === 0, dark);
      }
      const motor = vt === VEHICLE.Moto;
      const helmet = ["#2a2c33", "#e6e1d6", "#c8281e", "#1f4fa0", "#f0c419"][(look >>> 4) % 5];
      return rider(
        motor,
        motor ? c : ["#2a2c33", "#1f4fa0", "#c8281e", "#5c7a52"][(look >> 2) & 3],
        PEOPLE[(look >>> 3) % PEOPLE.length],
        motor ? helmet : HAIR[(look >>> 5) % HAIR.length],
        dark
      );
    }
    if (vt === VEHICLE.Taxi) {
      const s = this.styleAt(x, y);
      return taxi(s.taxi, s.sign, dark);
    }
    if (vt === VEHICLE.Van) return van(VANS[look % VANS.length], dark);
    if (vt === VEHICLE.Truck) {
      // Box trailers most, then tankers, containers, flatbeds and tippers
      const kind = [0, 0, 1, 2, 2, 3, 4][(look >>> 5) % 7];
      if (!kind) return truck(c, TRAILERS[(look >>> 3) % TRAILERS.length], (look & 4) > 0, dark);
      const body =
        kind === 1
          ? ["#c9ccd2", "#e6e1d6", "#f0c419"][look % 3]
          : kind === 2
            ? LIVERIES.cargo[look % LIVERIES.cargo.length]
            : kind === 3
              ? ["#b08a5a", "#8a8f96", "#5c7a52"][look % 3]
              : ["#c9b48a", "#8a8478", "#6a5e52"][look % 3];
      return lorry(c, body, kind, dark);
    }
    if (vt === VEHICLE.Bus) {
      const s = this.styleAt(x, y);
      return bus(s.bus, s.stripe, s.double, dark);
    }
    return car(c, dark);
  }

  /**
   * Someone on foot with their feet at device pixel (X, Y), heading (dx, dy): a little figure (head
   * and face, shirt and arms, legs stepping, shoes, bag, a job's hat) wherever one fits without
   * standing more than about three times their height; further out a figure three pixels tall
   * (hair, shirt, legs); furthest out a speck in their shirt's colour.
   */
  private drawFolk(
    X: number,
    Y: number,
    dx: number,
    dy: number,
    look: number,
    role: number,
    step: number,
    dev: (m: number) => number,
    px: Px,
    outline = false,
    aim = false,
    f = figureOf(look, role)
  ) {
    const dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
    const tall = dev(1.7);
    const q0 = Math.max(1, Math.round(dpr));
    const q = Math.max(q0, Math.round(tall / 9));
    const snap = (n: number, k: number) => Math.round(n / k) * k;
    // (in the game people may stand a little taller, to be read at a glance)
    if (9 * q <= tall * (this.play.active ? 5 : 3.5))
      drawFigure(px, snap(X, q), snap(Y, q), q, dx, dy, f, step, outline, aim);
    else if (3 * q0 <= tall * 7) {
      const x = snap(X, q0);
      const y = snap(Y, q0);
      px(x, y - 3 * q0, f.hat ?? f.hair, outline, q0);
      px(x, y - 2 * q0, f.shirt, outline, q0);
      px(x, y - q0, step >= 0 && step & 1 ? f.shoes : f.legs, outline, q0);
    } else px(snap(X, q0), snap(Y, q0), f.shirt, outline, Math.max(q0, 2));
  }

  /**
   * The container cranes on the quay beside a moored ship (its centre at device pixel X, Y): each
   * on its legs on the quay, its boom out over the ship, the trolley running out and back with a
   * box in turn.
   */
  private drawCranes(mv: Mover, X: number, Y: number, dev: (m: number) => number, u: number, px: Px, dark: boolean) {
    const [L, B] = SIZE.ship;
    const len = mv.size === 2 ? L : L * 0.6;
    const qx = Math.cos(mv.tx);
    const qy = Math.sin(mv.tx);
    const ax = -qy;
    const ay = qx;
    const snap = (n: number) => Math.round(n / u) * u;
    const line = (x0: number, y0: number, x1: number, y1: number, c: string) => {
      const n = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / u));
      for (let i = 0; i <= n; i++) px(snap(x0 + ((x1 - x0) * i) / n), snap(y0 + ((y1 - y0) * i) / n), c, dark);
    };
    const now = performance.now();
    const n = mv.size === 2 ? 3 : 2;
    const paint = mv.look & 1 ? "#e8862a" : "#3a6fb0";
    for (let k = 0; k < n; k++) {
      // Along the quay at its own place, landward of the ship's side
      const a = ((k + 0.5) / n - 0.5) * len * 0.8;
      const cx = X + dev(a) * ax + dev(B / 2 + 12) * qx;
      const cy = Y + dev(a) * ay + dev(B / 2 + 12) * qy;
      // Four legs on the quay
      for (const [p, r] of [
        [-7, -6],
        [-7, 6],
        [7, -6],
        [7, 6],
      ])
        px(
          snap(cx + dev(p) * ax + dev(r) * qx),
          snap(cy + dev(p) * ay + dev(r) * qy),
          "#3a3d44",
          dark,
          Math.max(u, snap(dev(1.2)))
        );
      // The boom, from behind the legs out over the ship
      const back = 18;
      const out = B + 18;
      line(cx + dev(back) * qx, cy + dev(back) * qy, cx - dev(out) * qx, cy - dev(out) * qy, paint);
      line(
        cx + dev(back) * qx + dev(1.5) * ax,
        cy + dev(back) * qy + dev(1.5) * ay,
        cx - dev(out) * qx + dev(1.5) * ax,
        cy - dev(out) * qy + dev(1.5) * ay,
        paint
      );
      // The trolley going out and back, a container under it on the way in
      const t = 0.5 + 0.5 * Math.sin(now / 3500 + mv.look + k * 2.1);
      const s = back - (back + out) * t;
      const tx = cx + dev(s) * qx + dev(0.75) * ax;
      const ty = cy + dev(s) * qy + dev(0.75) * ay;
      const box = Math.cos(now / 3500 + mv.look + k * 2.1) < 0;
      const w = Math.max(u, snap(dev(box ? 2.4 : 1.5)));
      px(snap(tx), snap(ty), box ? LIVERIES.cargo[(mv.look + k) % LIVERIES.cargo.length] : "#23252b", dark, w);
    }
  }

  /** A dog out for a walk a step ahead of its owner (feet at X, Y, heading dx, dy), close up only. */
  private drawDog(
    X: number,
    Y: number,
    dx: number,
    dy: number,
    look: number,
    step: number,
    dev: (m: number) => number,
    px: Px
  ) {
    const dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
    const tall = dev(1.7);
    const q = Math.max(Math.max(1, Math.round(dpr)), Math.round(tall / 9));
    if (9 * q > tall * 3.5) return;
    const coat = ["#6b4a2e", "#2a2620", "#d9c9a8", "#a8743e"][(look >> 2) & 3];
    const snap = (n: number) => Math.round(n / q) * q;
    // Out ahead on its lead, to one side
    const x = snap(X + dx * dev(0.8) - dy * dev(0.35));
    const y = snap(Y + dy * dev(0.8) + dx * dev(0.35));
    // From the side when going across the screen, otherwise end on
    const side = Math.abs(dx) >= Math.abs(dy);
    const f = dx >= 0 ? 1 : -1;
    if (side) {
      for (let a = -1; a <= 1; a++) px(x + a * q * f, y - 2 * q, coat, false, q);
      px(x + 2 * q * f, y - 3 * q, coat, false, q);
      px(x - 2 * q * f, y - 3 * q, coat, false, q);
      px(x + (step & 1 ? 1 : -1) * q * f, y - q, coat, false, q);
      px(x + (step & 1 ? -1 : 1) * q * f, y - q, coat, false, q);
    } else {
      px(x, y - 3 * q, coat, false, q);
      px(x, y - 2 * q, coat, false, q);
      px(x + (step & 1 ? q : -q), y - q, coat, false, q);
    }
  }

  /** The people going in and out of the buildings (drawn under the traffic, over the street walkers). */
  private drawErrands(v: View, W: number, dpr: number, dev: (m: number) => number, px: Px, ox: number, oy: number) {
    const list = this.errands.people;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    // Waiting at the stops, standing still and facing the street
    for (const w of this.errands.waiters()) {
      const X = ((v.cx + wrapDx(w.x - v.cx)) * W + ox) * dpr;
      const Y = (w.y * W + oy) * dpr;
      if (X < -20 || Y < -20 || X > cw + 20 || Y > ch + 20 || this.underTree(X / dpr, Y / dpr, v, W)) continue;
      this.drawFolk(X, Y, w.dx, w.dy, w.look, w.look % 4 === 0 ? ROLE.Office : ROLE.Folk, -1, dev, px);
    }
    for (const e of list) {
      const at = Errands.at(e);
      const X = ((v.cx + wrapDx(at.x - v.cx)) * W + ox) * dpr;
      const Y = (at.y * W + oy) * dpr;
      if (X < -20 || Y < -20 || X > cw + 20 || Y > ch + 20 || this.underTree(X / dpr, Y / dpr, v, W)) continue;
      this.drawFolk(X, Y, at.dx, at.dy, e.look, e.role, Math.floor(e.s / 0.5) & 3, dev, px);
    }
  }

  /**
   * The traffic lights at the junctions the traffic has met lately: a white stop line across each
   * way in and, at its kerb, the signal showing red, amber or green to that way.
   */
  private drawJunctions(v: View, W: number, dpr: number, dev: (m: number) => number, px: Px, ox: number, oy: number) {
    if (v.zoom < 17 || this.hidden.has("car")) return;
    const now = performance.now();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const q = Math.max(Math.round(dpr), Math.round(dev(0.35)));
    const snap = (n: number) => Math.round(n / q) * q;
    const at = (x: number, y: number) => [((v.cx + wrapDx(x - v.cx)) * W + ox) * dpr, (y * W + oy) * dpr] as const;
    for (const j of this.junctions) {
      if (now - j.seen > 45000) continue;
      const [JX, JY] = at(j.x, j.y);
      if (JX < -200 || JY < -200 || JX > cw + 200 || JY > ch + 200) continue;
      for (const st of j.stops) {
        const [X, Y] = at(st.x, st.y);
        // Right (or left) of the road's line: the lane coming in
        const rx = -st.dy * st.side;
        const ry = st.dx * st.side;
        for (let m = 0.2; m <= 3.6; m += Math.max(0.15, q / dev(1)))
          px(snap(X + rx * dev(m)), snap(Y + ry * dev(m)), "#f4f1ea", false, q);
        // The signal on its post at the kerb, lit for this way in
        const light = lightFor(j, Math.atan2(st.dy, st.dx), now);
        const sx = snap(X + rx * dev(4.4));
        const sy = snap(Y + ry * dev(4.4));
        px(sx, sy, "#23252b", false, q * 2);
        px(
          sx + Math.round(q / 2),
          sy + Math.round(q / 2),
          light === 0 ? "#3ddc5a" : light === 1 ? "#ffb020" : "#ff3a2a",
          false,
          q
        );
      }
    }
  }

  /** Whether the map draws a tree's crown at CSS pixel (X, Y) of the view: who walks there is beneath it. */
  private underTree(X: number, Y: number, v: View, W: number) {
    if (!this.host.treeAt || v.zoom < 16) return false;
    const x = v.cx + (X - v.width / 2) / W;
    const y = v.cy + (Y - v.height / 2) / W;
    return this.host.treeAt(x, y) || (this.host.behindBuildingAt?.(x, y) ?? false);
  }

  /** Whether CSS pixel (X, Y) of the view is behind a raised roof or a wall. */
  private underDeck(X: number, Y: number, v: View, W: number, layer: number) {
    if (!this.host.deckAt || v.zoom < 15) return false;
    return this.host.deckAt(v.cx + (X - v.width / 2) / W, v.cy + (Y - v.height / 2) / W) > layer;
  }

  private behind(X: number, Y: number, v: View, W: number) {
    if (!this.host.behindBuildingAt || v.zoom < 15) return false;
    return this.host.behindBuildingAt(v.cx + (X - v.width / 2) / W, v.cy + (Y - v.height / 2) / W);
  }

  private drawLife(
    mv: Mover,
    at: Pose,
    X: number,
    Y: number,
    dev: (m: number) => number,
    dark: boolean,
    W: number,
    mPerCss: number,
    u: number,
    px: Px
  ) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const scale = dev(1);
    const kind = mv.kind;
    // At night everything but the street traffic gets its dark outline
    const outline = dark && kind !== "car" && kind !== "walker";
    if (kind === "train" || kind === "tram") {
      // Carriages one behind the other along the track, with a gap at each coupling
      const perM = 1 / (W * mPerCss);
      const colours = coloursOf(mv);
      const freight = mv.train?.service === "freight";
      const service = kind === "tram" ? "regional" : (mv.train?.service ?? "regional");
      const p: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
      // Device pixels per Mercator unit
      const k2d = W * scale * mPerCss;
      let back = 0;
      for (let k = 0; k < mv.size; k++) {
        const len = kind === "tram" ? 10 : freight ? (k === 0 ? 20 : 18) : 26;
        const d = (back + len / 2) * perM;
        back += len + 0.8;
        if (!behind(mv, d, p)) break;
        if (this.unseen(mv, d, p)) continue;
        // An underground carriage shows only whole, both its ends in the station cut open
        if (underground(mv, d)) {
          const e: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
          const half = (len / 2) * perM;
          const ends = [d - half, d + half];
          if (ends.some((de) => !behind(mv, Math.max(0, de), e) || this.unseen(mv, Math.max(0, de), e))) continue;
        }
        const cx = X + wrapDx(p.x - at.x) * k2d;
        const cy = Y + (p.y - at.y) * k2d;
        const sp =
          kind === "tram"
            ? tram(colours, dark)
            : freight
              ? k === 0
                ? locomotive(colours[0], colours[2], dark)
                : wagon(mv.look + k * 7, dark)
              : carriage(colours, k === 0, k === mv.size - 1, service, dark);
        drawSprite(sp, cx, cy, p.dx, p.dy, scale, u, px, outline, cw, ch, Math.max(u * 0.6, dev(0.5)));
      }
      return;
    }
    if (kind === "walker") {
      // Big enough to see: a person stepping along; smaller, a speck in their shirt's colour
      const stood = (mv.stunUntil ?? 0) > performance.now();
      // Crossing the street: facing across it, stepping as they go
      const across = mv.side !== undefined && mv.sideTo !== undefined && Math.sign(mv.side) !== Math.sign(mv.sideTo);
      const k = across ? Math.sign(mv.sideTo! - mv.side!) : 0;
      const step = stood
        ? -1
        : (Math.floor(((across ? mv.side! : mv.s * kmPerUnit(yToLat(at.y)) * 1000) * (across ? k : 1)) / 0.4) +
            mv.look) &
          3;
      const [hx, hy] = across ? [-at.dy * k, at.dx * k] : [at.dx, at.dy];
      this.drawFolk(X, Y, hx, hy, mv.look, mv.look % 5 === 0 ? ROLE.Shopper : ROLE.Folk, step, dev, px);
      if (mv.look % 11 === 4 && !mv.lead) this.drawDog(X, Y, hx, hy, mv.look, step, dev, px);
      return;
    }
    let sp: Sprite;
    let shadow = 0;
    let k = scale;
    if (kind === "car") {
      sp = this.vehicleSprite(mv.vt ?? 0, mv.look, at.x, at.y, dark);
      shadow = Math.max(u * 0.5, dev(0.35));
    } else if (kind === "sail") sp = yacht(mv.look & 1 ? 1 : -1, dark, true);
    else if (kind === "ship") sp = ship(mv.look, mv.size === 2, dark, mv.speed > 0);
    else if (kind === "ferry") sp = ferry(LOCAL_FERRY, dark, true);
    else if (kind === "cabin") sp = cabin(mv.path?.cls ?? AERIAL.Gondola, mv.look, dark);
    else if (kind === "barge")
      sp = mv.path?.cls === WATERWAY.Canal ? canalBoat(dark, true) : barge(mv.look, dark, true);
    else {
      // A plane, capped so it never fills the screen, its shadow far below
      const dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
      k = Math.min(scale, (260 * dpr) / SIZE.plane[0]);
      sp = plane(LIVERIES.cargo[mv.look % LIVERIES.cargo.length], dark);
      shadow = dark ? 0 : 18 * dpr;
    }
    drawSprite(sp, X, Y, at.dx, at.dy, k, u, px, outline, cw, ch, shadow);
    if (kind === "ship" && mv.speed === 0) this.drawCranes(mv, X, Y, dev, u, px, dark);
    if (kind === "car" && mv.deliver && ((performance.now() / 420) | 0) % 2 === 0) {
      // Hazard lights: amber at each corner
      const [L, B] = sizeOf(mv);
      const q = Math.max(u, Math.round(dev(0.35) / u) * u);
      for (const a of [L / 2 - 0.2, -L / 2 + 0.2])
        for (const b of [B / 2 - 0.15, -B / 2 + 0.15])
          px(
            Math.round((X + dev(a) * at.dx - dev(b) * at.dy) / u) * u,
            Math.round((Y + dev(a) * at.dy + dev(b) * at.dx) / u) * u,
            "#ffb020",
            false,
            q
          );
    }
  }

  private drawTrain(
    mv: Mover,
    head: Pose,
    W: number,
    u: number,
    dark: boolean,
    sx: (x: number) => number,
    sy: (y: number) => number,
    px: Px,
    mPerCss: number,
    zoom: number
  ) {
    const carM = mv.kind === "tram" ? 10 : mv.train?.service === "freight" ? 18 : 26;
    this.drawConsist(
      (d, p) => (behind(mv, d, p) ? !this.unseen(mv, d, p) || null : false),
      mv.train,
      mv.kind,
      mv.size,
      mv.look,
      carM,
      W,
      u,
      dark,
      sx,
      sy,
      px,
      mPerCss,
      zoom,
      false
    );
    if (dark && !this.unseen(mv, 0, head)) {
      const [fx, fy] = dir8(head.dx, head.dy);
      px(sx(head.x) + fx * u, sy(head.y) + fy * u, "#fff8d6", true);
    }
  }

  /**
   * Whether a carriage (`d` behind the head, at `p`) is out of sight: an underground train shows
   * only along a platform, and only where the map draws that station cut open (not under the
   * buildings above it, nor too far out for the platforms to be drawn).
   */
  private unseen(mv: Mover, d: number, p: Pose) {
    if (!underground(mv, d)) return false;
    return inTunnel(mv, d) || !(this.host.stationAt?.(p.x, p.y) ?? false);
  }

  private snapPose: OnLine = { x: 0, y: 0, dx: 1, dy: 0 };

  /**
   * Moves a boat drawn over land (its route cuts a corner the map draws as shore) to the nearest
   * water within `max`: false if there is none, true if it is on water (or no tile is drawn there).
   */
  private toWater(p: { x: number; y: number }, max: number) {
    const w = this.host.waterAt(p.x, p.y);
    if (w !== false) return true;
    for (let r = 1; r <= 6; r++) {
      const d = (max * r) / 6;
      for (let a = 0; a < 12; a++) {
        const x = p.x + Math.cos((a * Math.PI) / 6) * d;
        const y = p.y + Math.sin((a * Math.PI) / 6) * d;
        if (this.host.waterAt(x, y) === true) {
          p.x = x;
          p.y = y;
          return true;
        }
      }
    }
    return false;
  }

  /**
   * Moves a point onto the nearest railway the map draws there (main lines; light rail too from
   * zoom 11), keeping its heading's sense: 1 when it did, 0 where no street data is in (left as it
   * is), -1 when no railway is that close (so not drawn, rather than off the tracks).
   */
  private snapRail(p: Pose, max: number, zoom: number) {
    const osm = this.host.osm;
    if (!osm) return 0;
    const tz = this.host.tileZoom;
    const n = 2 ** tz;
    const x = p.x - Math.floor(p.x);
    const keep = zoom >= 11 ? keepLight : keepMain;
    const tx = Math.floor(x * n);
    const ty = Math.floor(p.y * n);
    let any = false;
    let found = false;
    const tried = new Set<number>();
    for (const [ox, oy] of [
      [0, 0],
      [max, 0],
      [-max, 0],
      [0, max],
      [0, -max],
    ]) {
      const i = Math.floor((x + ox) * n);
      const j = Math.floor((p.y + oy) * n);
      if (tried.has(j * n + i) || (ox && i === tx) || (oy && j === ty && i === tx)) continue;
      tried.add(j * n + i);
      const t = osm.get(tz, ((i % n) + n) % n, j);
      if (!t) continue;
      any = true;
      // A nearer line in a neighbouring tile replaces one found further off
      const was = found ? { ...this.snapPose } : null;
      const d0 = was ? Math.hypot(was.x - x, was.y - p.y) : max;
      if (nearestOnLine(t.rail, x + (i - (((i % n) + n) % n)) / n, p.y, d0, keep, this.snapPose)) found = true;
      else if (was) Object.assign(this.snapPose, was);
    }
    if (!any) return 0;
    if (!found) return -1;
    const q = this.snapPose;
    const same = q.dx * p.dx + q.dy * p.dy >= 0 ? 1 : -1;
    p.x += q.x - x;
    p.y = q.y;
    p.dx = q.dx * same;
    p.dy = q.dy * same;
    return 1;
  }

  /**
   * A train or tram along its track: a sprite pixel at a time back from its head, from far out at
   * least two pixels a carriage (three from zoom 8, and two pixels wide from zoom 7), so the kinds
   * read: a high-speed train's long white power cars at both ends, an intercity's locomotive and
   * coaches, a short regional unit with a cab at each end, a freight locomotive and its wagons of
   * every colour. Closer in each carriage is as long as it really is. False if it could not be
   * placed on a drawn track.
   */
  private drawConsist(
    /** The pose `d` back from the head: false past the end, null where it is out of sight. */
    sample: (d: number, p: Pose) => boolean | null,
    t: TrainType | undefined,
    kind: Kind,
    cars: number,
    look: number,
    carM: number,
    W: number,
    u: number,
    dark: boolean,
    sx: (x: number) => number,
    sy: (y: number) => number,
    px: Px,
    mPerCss: number,
    zoom: number,
    snap: boolean
  ) {
    const gap = this.spritePx / W; // one sprite pixel along the track
    const real = carM / (mPerCss * this.spritePx);
    const least = zoom < 8 ? 2 : 3;
    const carPx = Math.max(least, real);
    // Drawn longer than it is, a train shows fewer carriages (a long one still the longest)
    const most = Math.max(3, Math.round(zoom - 1));
    const shown = real >= least ? cars : Math.max(2, Math.min(most, Math.round(cars * 0.5)));
    const n = Math.ceil(shown * carPx);
    const wide = zoom >= 7;
    const service = kind === "tram" ? "tram" : (t?.service ?? "regional");
    const colours = kind === "tram" ? TRAM : (t?.colours ?? PLAIN);
    const [front, body, stripe] = colours;
    const multiple = service === "high-speed" || service === "regional" || service === "tram";
    const max = Math.max(0.6 / kmPerUnit(yToLat(this.host.view.cy)), 14 / W);
    const p: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
    let lastX = NaN;
    let lastY = NaN;
    let prevX = NaN;
    let prevY = NaN;
    for (let q = 0; q < n; q++) {
      const ok = sample(q * gap, p);
      if (ok === false) break;
      if (ok === null) continue;
      if (snap) {
        if (this.snapRail(p, max, zoom) < 0) {
          if (q === 0) return false;
          break;
        }
        // Each pixel goes to the nearest railway drawn: one that leaps from the last (to another
        // line alongside, or across a junction) ends the train there, rather than zigzag between
        if (!Number.isNaN(prevX) && Math.hypot(wrapDx(p.x - prevX), p.y - prevY) > 3 * gap) break;
        prevX = p.x;
        prevY = p.y;
      }
      const X = sx(p.x);
      const Y = sy(p.y);
      if (X === lastX && Y === lastY) continue;
      lastX = X;
      lastY = Y;
      const k = Math.floor(q / carPx);
      const j = q - Math.floor(k * carPx);
      const end = q === 0 || (multiple && q >= n - (service === "high-speed" ? 2 : 1));
      const coupling = carPx >= 3 && j >= Math.floor(carPx) - 1 && q < n - 1 && q > 0;
      let c: string;
      let side: string;
      if (service === "freight") {
        if (k === 0) {
          c = front;
          side = shade(front, -0.25);
        } else {
          // A gap between wagons; containers, tanks and hoppers of every colour
          if (coupling) continue;
          c = dark ? (k % 2 ? "#8a8478" : "#6a655c") : WAGONS[(look + k * 7) % WAGONS.length];
          side = shade(c, -0.3);
        }
      } else if (end || (service === "high-speed" && q === 1)) {
        // Cabs and power cars, the nose in the stripe colour
        c = q === 0 && service === "high-speed" ? stripe : front;
        side = shade(front, -0.25);
      } else {
        c = coupling
          ? shade(body, -0.45)
          : dark
            ? j % 2
              ? "#f4f6ff"
              : body
            : service === "night"
              ? body
              : j % 2
                ? body
                : shade(body, 0.08);
        side = coupling ? shade(body, -0.45) : stripe;
      }
      px(X, Y, c, dark);
      if (wide) {
        const [fx, fy] = dir8(p.dx, p.dy);
        px(X - fy * u, Y + fx * u, side, dark);
      }
    }
    return true;
  }

  /** The timetabled trains: a pixel a carriage along their route, in their livery, lit by night. */
  private drawTimetabled(
    v: View,
    W: number,
    u: number,
    sx: (x: number) => number,
    sy: (y: number) => number,
    px: Px,
    mPerCss: number
  ) {
    if (!this.running.length) return;
    // Far out every other one, to keep the map calm
    const thin = v.zoom < 6 ? 2 : 1;
    const head = { x: 0, y: 0, dx: 1, dy: 0 };
    const margin = 40 * u;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const f = this.followed;
    this.running.forEach((r, i) => {
      const followed = !!f && r.laid === f.laid && r.dir === f.dir && r.dep === f.dep;
      if ((i % thin && !followed) || isHidden(r.laid, r.s)) return;
      poseAt(r.laid, r.s, head);
      // On the railway the map draws (the route is laid on coarser lines)
      if (this.snapRail(head, Math.max(0.6 / kmPerUnit(yToLat(head.y)), 14 / W), v.zoom) < 0 && !followed) return;
      const X = sx(head.x);
      const Y = sy(head.y);
      if (X < -margin || Y < -margin || X > cw + margin || Y > ch + margin) return;
      const t = r.laid.route.train;
      const total = r.laid.cum[r.laid.cum.length - 1];
      const dark = this.host.darkAt(head.x, head.y) > 0.5;
      const sample = (d: number, p: Pose) => {
        const s = r.s - r.dir * d;
        if (s < 0 || s > total || isHidden(r.laid, s)) return false;
        poseAt(r.laid, s, p);
        p.dx *= r.dir;
        p.dy *= r.dir;
        return true;
      };
      const carM = t.service === "freight" ? 18 : 26;
      this.drawConsist(sample, t, "train", t.cars, r.laid.seed, carM, W, u, dark, sx, sy, px, mPerCss, v.zoom, true);
      if (dark && !r.standing) {
        // The headlamp, a pixel ahead
        const [fx, fy] = dir8(head.dx * r.dir, head.dy * r.dir);
        px(X + fx * u, Y + fy * u, "#fff8d6", true);
      }
      if (followed) {
        // The followed train: gold corner brackets around its head, outlined dark so they read on
        // any ground, breathing gently in and out
        const ctx = this.ctx!;
        const d = (6 + Math.round((Math.sin(performance.now() / 300) + 1) * 0.75)) * u;
        const corner: [number, number][] = [];
        for (const ax of [-1, 1])
          for (const ay of [-1, 1])
            for (let k = 0; k < 3; k++)
              corner.push([X + ax * (d - k * u), Y + ay * d], [X + ax * d, Y + ay * (d - k * u)]);
        ctx.fillStyle = "#14121f";
        for (const [cx, cy] of corner) ctx.fillRect(cx - 1, cy - 1, u + 2, u + 2);
        for (const [cx, cy] of corner) px(cx, cy, "#ffcc33");
      }
    });
  }

  /** The timetabled ferries: a small ship in its line's colours, its wake behind, lit by night. */
  private drawFerries(
    v: View,
    W: number,
    u: number,
    sx: (x: number) => number,
    sy: (y: number) => number,
    px: Px,
    dev: (m: number) => number
  ) {
    if (!this.sailing.length) return;
    const ctx = this.ctx!;
    const p = { x: 0, y: 0, dx: 1, dy: 0 };
    const margin = 40 * u;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    // Longer and broader closer in
    const len = v.zoom < 6 ? 2 : v.zoom < 8 ? 3 : v.zoom < 10 ? 4 : 5;
    const broad = v.zoom >= 9;
    const gap = this.spritePx / W;
    for (const r of this.sailing) {
      const at = poseAt(r.laid, r.s, p);
      // On the water the map draws; in port it may lie at the quay
      if (!this.toWater(at, 14 / W) && !r.standing) continue;
      const X = sx(at.x);
      const Y = sy(at.y);
      if (X < -margin || Y < -margin || X > cw + margin || Y > ch + margin) continue;
      const [hull, upper, funnel] = r.laid.route.colours;
      const dark = this.host.darkAt(at.x, at.y) > 0.5;
      // Close in, the ship itself (a 150 m ferry), decks, windows and funnels, as a pixel sprite
      if (dev(FERRY_M[0]) >= 12 * u) {
        const sp = ferry(r.laid.route.colours, dark, !r.standing, FERRY_M[0], FERRY_M[1]);
        drawSprite(sp, X + u / 2, Y + u / 2, at.dx * r.dir, at.dy * r.dir, dev(1), u, px, dark, cw, ch);
        continue;
      }
      const [fx, fy] = dir8(at.dx * r.dir, at.dy * r.dir);
      const P = (a: number, b: number, c: string) => px(X + (fx * a - fy * b) * u, Y + (fy * a + fx * b) * u, c, dark);
      // The wake, fading behind (none while it lies in port)
      if (!r.standing) {
        const total = r.laid.cum[r.laid.cum.length - 1];
        for (let k = 1; k <= 4; k++) {
          const s = r.s - r.dir * (len + k) * gap;
          if (s < 0 || s > total) break;
          poseAt(r.laid, s, p);
          ctx.fillStyle = `rgba(238,247,242,${(0.5 - k * 0.1).toFixed(2)})`;
          ctx.fillRect(sx(p.x), sy(p.y), u, u);
        }
      }
      // Bow to stern along its heading: hull at the ends, the superstructure between, its funnel aft
      for (let a = 0; a < len; a++) {
        const c = a === 0 || a === len - 1 ? hull : a === len - 2 ? funnel : upper;
        P(-a, 0, dark && c === upper ? "#ffd36a" : c);
        if (broad && a > 0 && a < len - 1) {
          P(-a, -1, hull);
          P(-a, 1, hull);
        }
      }
      if (dark) P(1, 0, "#fff8d6");
    }
  }

  private wake(
    mv: Mover,
    sx: (x: number) => number,
    sy: (y: number) => number,
    u: number,
    ctx: CanvasRenderingContext2D
  ) {
    const t = mv.trail;
    for (let i = 0; i + 1 < t.length; i += 4) {
      const a = (i / t.length) * 0.45;
      ctx.fillStyle = `rgba(238,247,242,${a.toFixed(2)})`;
      ctx.fillRect(sx(t[i]), sy(t[i + 1]), u, u);
    }
  }

  private drawPlane(
    mv: Mover,
    dark: boolean,
    sx: (x: number) => number,
    sy: (y: number) => number,
    u: number,
    P: (a: number, b: number, c: string) => void,
    ctx: CanvasRenderingContext2D,
    fx: number,
    fy: number,
    X: number,
    Y: number
  ) {
    // Contrail, fading behind
    const t = mv.trail;
    for (let i = 0; i + 1 < t.length; i += 2) {
      const a = (i / t.length) * (dark ? 0.12 : 0.35);
      ctx.fillStyle = `rgba(255,255,255,${a.toFixed(3)})`;
      ctx.fillRect(sx(t[i]), sy(t[i + 1]), u, u);
    }
    // Shadow on the ground, down and to the right
    const shape: [number, number][] = [
      [2, 0],
      [1, 0],
      [0, 0],
      [-1, 0],
      [-2, 0],
      [0, -1],
      [0, -2],
      [0, 1],
      [0, 2],
      [-2, -1],
      [-2, 1],
    ];
    if (!dark) {
      ctx.fillStyle = "rgba(10,12,20,0.28)";
      for (const [a, b] of shape)
        ctx.fillRect(X + (fx * a - fy * b) * u + 5 * u, Y + (fy * a + fx * b) * u + 6 * u, u, u);
    }
    for (const [a, b] of shape) P(a, b, a === 2 ? "#cfd4dc" : "#f7f5ef");
    // Steady navigation lights (blinking pulls the eye more than anything else on a map)
    {
      // Navigation lights: red to port (left), green to starboard, blinking white at the tail
      P(0, -2, "#ff3a2a");
      P(0, 2, "#3aff6a");
    }
  }
}
