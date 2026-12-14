/**
 * Life on the map: trains run along the real railways, cars along the streets of the city in view,
 * barges up the rivers, ferries on their routes, ships across the open sea and planes between the
 * airports, each drawn as a few pixels on a canvas over the tiles. The tracks come from the map's
 * own data (OpenStreetMap close up, Natural Earth further out), so everything moves where it would.
 */
import type { Layer } from "./geometry";
import { Atmosphere, type Frame as SkyFrame } from "./atmosphere";
import { kmPerUnit, latToY, visibleTiles, worldPx, wrapDx, yToLat, type View } from "./mercator";
import type { OsmStore, OsmTile } from "./osm";
import { OSM_ROAD, RAIL, ROAD_ONEWAY, ROAD_REVERSE, WATERWAY } from "./osmCodes";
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

/** What the moving things need from the map. */
export interface LifeHost {
  readonly view: View;
  readonly tilePx: number;
  readonly data: MapData;
  readonly osm: OsmStore | null;
  /** 0 by day – 1 at night, at a Mercator point. */
  darkAt(x: number, y: number): number;
  /** Whether the map shows open water at a point (null when that part is not drawn yet). */
  waterAt(x: number, y: number): boolean | null;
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
        if ((c1 - c0 + 1) * (r1 - r0 + 1) > 64) continue;
        for (let cy = r0; cy <= r1; cy++)
          for (let cx = c0; cx <= c1; cx++) {
            const k = cy * 1048576 + cx;
            const list = this.cells.get(k);
            if (list) list.push(r);
            else this.cells.set(k, [r]);
          }
      }
    }
  }

  /**
   * A path that passes within `tol` of (x, y), other than `not`, and the distance along it and the
   * direction that best keep heading (hx, hy); null when the track ends here.
   */
  continueFrom(x: number, y: number, hx: number, hy: number, tol: number, not: Path) {
    const cx = Math.floor(x / this.cell);
    const cy = Math.floor(y / this.cell);
    let best: { path: Path; s: number; dir: 1 | -1 } | null = null;
    let bestScore = -Infinity;
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++)
        for (const r of this.cells.get((cy + dy) * 1048576 + cx + dx) ?? []) {
          const { path, i } = this.refs[r];
          if (path === not) continue;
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
          const dir: 1 | -1 = along >= 0 ? 1 : -1;
          const s = path.cum[i] + t * l;
          // Room left to run in that direction counts too: no turning into a stub
          const room = dir === 1 ? path.length - s : s;
          if (room < tol * 2) continue;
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

export type Kind = "train" | "tram" | "car" | "barge" | "ferry" | "ship" | "plane" | "walker" | "sail";

/** The filters for what moves: each hides some kinds. */
export type Filter = "trains" | "ships" | "planes" | "traffic" | "people";
export const FILTER_KINDS: Record<Filter, Kind[]> = {
  trains: ["train", "tram"],
  ships: ["ship", "ferry", "barge", "sail"],
  planes: ["plane"],
  traffic: ["car"],
  people: ["walker"],
};

interface Mover {
  kind: Kind;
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
  /** Trail of recent positions (planes' contrails, ships' wakes). */
  trail: number[];
  age: number;
}

/** Screen pixels a second at least, so things visibly move however far out you are. */
const SPEED: Record<Kind, number> = {
  plane: 34,
  train: 24,
  tram: 9,
  car: 13,
  ferry: 7,
  barge: 4,
  ship: 5,
  walker: 2,
  sail: 3,
};
/** Real speeds (metres a second), which take over close up. */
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
};
/** How much faster than town traffic a car goes on its road: motorways quick, side streets slow. */
function classPace(mv: { kind: string; path: Path | null }) {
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

/** A canal boat (a glass-roofed tour boat), or the kind's usual size. */
const CANAL_BOAT: [number, number] = [22, 4.4];
function sizeOf(mv: { kind: string; path: Path | null }): [number, number] {
  if (mv.kind === "barge" && mv.path?.cls === WATERWAY.Canal) return CANAL_BOAT;
  return SIZE[mv.kind as Kind];
}

/** Screen pixels a second for a kind, `mPerCss` metres to the CSS pixel. */
export const speedFor = (kind: Kind, mPerCss: number) => Math.min(320, Math.max(SPEED[kind], REAL[kind] / mPerCss));

const LIVERIES = {
  car: ["#e6e1d6", "#2a2c33", "#c8281e", "#1f4fa0", "#8a8f96", "#f0c419", "#5c7a52", "#b8bcc4"],
  hull: ["#7a2620", "#22283a", "#2f4f7a", "#3a3d44"],
  cargo: ["#c8502e", "#2f7d9a", "#d9a82a", "#5c8a3e", "#a33a5a"],
};

const TRAM: [string, string, string] = ["#c8281e", "#e6e1d6", "#c8281e"];
const PLAIN: [string, string, string] = ["#1f4fa0", "#d9dde4", "#1f4fa0"];
/** Front, body and stripe colours of a train or tram. */
const coloursOf = (mv: { kind: string; train?: TrainType }) =>
  mv.kind === "tram" ? TRAM : (mv.train?.colours ?? PLAIN);
/** The colour of carriage `k` of a train seen from far out (one pixel a carriage). */
function carColour(
  t: TrainType | undefined,
  colours: [string, string, string],
  k: number,
  look: number,
  dark: boolean
) {
  if (k === 0) return colours[0];
  // At night a freight train is a string of grey wagons, a passenger train's windows a cool white
  // (LED light, not the sodium amber of the streets), with its livery between; the dark outline
  // drawn under them carries both over a lit city
  if (t?.service === "freight") return dark ? (k % 2 ? "#8a8478" : "#6a655c") : WAGONS[(look + k * 7) % WAGONS.length];
  if (dark) return k % 2 ? "#f4f6ff" : colours[1];
  return k % 3 === 2 ? colours[2] : colours[1];
}

/** CSS pixels per sprite pixel: the size of the map's own art pixels (384 px tiles of 128). */
const SPRITE_PX = 3;

const rand = (a: number, b: number) => a + Math.random() * (b - a);
const pick = <T>(list: T[]) => list[Math.floor(Math.random() * list.length)];

/** How many of each kind fit the view: by screen area, and only from the zoom they make sense. */
function wanted(kind: Kind, zoom: number, area: number) {
  const per = area / 250000;
  switch (kind) {
    case "plane":
      return Math.round(per * 0.8 + 1);
    case "ship":
      // Past zoom 16 a container ship would fill the screen: only barges and ferries come that close
      return zoom >= 3 && zoom < 16 ? Math.round(per * (zoom < 6 ? 7 : zoom < 10 ? 5 : 2)) : 0;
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
      return zoom >= 17 ? Math.round(per * 45) : 0;
    case "sail":
      return zoom >= 9 ? Math.round(per * (zoom < 13 ? 8 : 5)) : 0;
  }
}

/** Zooms the timetabled trains show at (beyond, the local trains on the detailed tracks take over). */
const TIMETABLE_MIN = 5;
const TIMETABLE_MAX = 10;
/** Zoom up to which the timetabled ferries show (beyond, the map's own ferry routes carry the boats). */
const FERRY_MAX = 12;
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

const KINDS: Kind[] = ["plane", "ship", "ferry", "train", "tram", "barge", "car", "walker", "sail"];
const PEOPLE = ["#c8281e", "#1f4fa0", "#f0c419", "#2a2c33", "#e6e1d6", "#5c7a52", "#d94f8a", "#e8913a"];

/** Puts one sprite pixel (u × u device pixels) on the life canvas, with a dark outline if asked. */
type Px = (x: number, y: number, c: string, outline?: boolean) => void;

const OUTLINE = "rgba(13,11,20,0.82)";

/** The sprite pixels of one layer, kept in typed arrays that are reused from frame to frame. */
class SpriteBatch {
  private xy = new Float32Array(4096);
  private colour: string[] = [];
  private lined = new Uint8Array(2048);
  private n = 0;
  private anyLined = false;

  add(x: number, y: number, c: string, outline: boolean) {
    const i = this.n++;
    if (i >= this.lined.length) {
      const xy = new Float32Array(this.xy.length * 2);
      xy.set(this.xy);
      this.xy = xy;
      const lined = new Uint8Array(this.lined.length * 2);
      lined.set(this.lined);
      this.lined = lined;
    }
    this.xy[i * 2] = x;
    this.xy[i * 2 + 1] = y;
    this.colour[i] = c;
    this.lined[i] = outline ? 1 : 0;
    if (outline) this.anyLined = true;
  }

  flush(ctx: CanvasRenderingContext2D, u: number, halo: number) {
    const { n, xy, colour, lined } = this;
    if (!n) return;
    if (this.anyLined) {
      ctx.fillStyle = OUTLINE;
      // One path for every outline: a single fill instead of one per pixel. Rectangles of one path
      // fill as their union under the nonzero rule, so overlaps don't darken
      ctx.beginPath();
      const s = u + 2 * halo;
      for (let i = 0; i < n; i++) if (lined[i]) ctx.rect(xy[i * 2] - halo, xy[i * 2 + 1] - halo, s, s);
      ctx.fill();
    }
    let last = "";
    for (let i = 0; i < n; i++) {
      const c = colour[i];
      if (c !== last) {
        ctx.fillStyle = c;
        last = c;
      }
      ctx.fillRect(xy[i * 2], xy[i * 2 + 1], u, u);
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
  private nets: Partial<Record<Kind, Network>> = {};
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
    this.sky = new Atmosphere({
      get view() {
        return host.view;
      },
      darkAt: (x, y) => host.darkAt(x, y),
      waterAt: (x, y) => host.waterAt(x, y),
      osmTiles: () => this.osmInView(host.view),
    });
  }

  start() {
    if (this.raf || typeof requestAnimationFrame !== "function") return;
    const loop = (t: number) => {
      this.raf = requestAnimationFrame(loop);
      // 30 frames a second is plenty for pixels on the move, and kinder to the battery
      if (t - this.last < 30) return;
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
      this.ctx?.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  /** Move everything by `dt` milliseconds and draw it. */
  frame(t: number, dt: number) {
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
    this.skyFrame = { W, dpr, ox: v.width / 2 - v.cx * W, oy: v.height / 2 - v.cy * W, width: w, height: h, t };
    this.sky.update(this.skyFrame, dt);
    this.draw(v, W, dpr, mPerCss);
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
    this.followed = null;
    this.followAsked = true;
  }

  /** Follow the timetabled train at a point of the map (CSS pixels): true if there was one. */
  followAt(x: number, y: number) {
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
  private pickTrain(now: number, near: { x: number; y: number } | null) {
    if (!this.rail) return null;
    const nowMin = timetableNow(now);
    const all = trainsAt(this.rail.laid, now, DENSITY).filter(
      (r) => r.laid.minutes - (nowMin - r.dep) > 90 && !isHidden(r.laid, r.s)
    );
    if (!all.length) return null;
    const p = { x: 0, y: 0, dx: 1, dy: 0 };
    const left = (r: Running) => r.laid.minutes - (nowMin - r.dep);
    const any = <T>(list: T[]) => list[Math.floor(Math.random() * list.length)];
    if (near) {
      const d = (r: Running) => {
        poseAt(r.laid, r.s, p);
        return (p.x - near.x) ** 2 + (p.y - near.y) ** 2;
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
      this.followed = this.pickTrain(now, this.followNear);
      this.followAsked = false;
      this.followNear = null;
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
      const d = (at.x - mx) ** 2 + (at.y - my) ** 2;
      if (d >= bestD) continue;
      bestD = d;
      best = { name: mv.train.name, operator: mv.train.operator, service: mv.train.service, colours: mv.train.colours };
    }
    return best;
  }

  /** Gather the tracks in view, drop what has left it, and bring in what is missing. */
  private takeCensus(v: View, W: number) {
    const m = 0.15;
    const x0 = v.cx - (v.width / 2 / W) * (1 + m);
    const x1 = v.cx + (v.width / 2 / W) * (1 + m);
    const y0 = v.cy - (v.height / 2 / W) * (1 + m);
    const y1 = v.cy + (v.height / 2 / W) * (1 + m);
    const inView = (x: number, y: number) => x >= x0 && x <= x1 && y >= y0 && y <= y1;
    const tracks = this.gatherTracks(v, x0, y0, x1, y1);
    const tol = 6 / W;
    for (const k of Object.keys(tracks) as Kind[]) this.nets[k] = new Network(tracks[k]!, tol * 4);

    this.movers = this.movers.filter((mv) => {
      if (this.hidden.has(mv.kind)) return false;
      const at = mv.path ? mv.path.at(mv.s, mv.dir, this.pose) : { x: mv.x, y: mv.y };
      if (mv.kind === "plane") return mv.age < 120000 && (inView(at.x, at.y) || inView(mv.tx, mv.ty));
      // Gone when out of view, or when its kind no longer belongs at this zoom
      return inView(at.x, at.y) && wanted(mv.kind, v.zoom, v.width * v.height) > 0;
    });

    const area = v.width * v.height;
    const counts = this.realisticCounts(v, W, x0, y0, x1, y1, tracks);
    for (const kind of KINDS) {
      let have = this.movers.filter((mv) => mv.kind === kind).length;
      const want = this.hidden.has(kind) ? 0 : (counts[kind] ?? wanted(kind, v.zoom, area));
      if (have > want * 1.25 + 1) {
        // Too many for the view now (zoomed in, or night fell): some leave
        let drop = have - want;
        this.movers = this.movers.filter((mv) => mv.kind !== kind || drop-- <= 0);
        have = want;
      }
      // Boats near the coast are hard to place at random: they get more tries
      const tries0 = want * (kind === "sail" || kind === "ship" ? 12 : 3);
      for (let tries = 0; have < want && tries < tries0; tries++) {
        const mv = this.spawn(kind, v, W, x0, y0, x1, y1, tracks[kind]);
        if (mv) {
          this.movers.push(mv);
          have++;
        }
      }
    }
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
    /** Kilometres and screen pixels of a path that lie in view. */
    const visible = (path: Path) => {
      const p = path.pts;
      let len = 0;
      for (let i = 2; i < p.length; i += 2) {
        const mx = (p[i] + p[i - 2]) / 2;
        const my = (p[i + 1] + p[i - 1]) / 2;
        if (mx >= x0 && mx <= x1 && my >= y0 && my <= y1) len += Math.hypot(p[i] - p[i - 2], p[i + 1] - p[i - 1]);
      }
      return len;
    };
    // Hard limits per screen (per half a million CSS pixels): the map must never look flooded
    const screens = (v.width * v.height) / 500000;
    const CAP: Partial<Record<Kind, number>> = { car: 110, walker: 70, tram: 8, train: 18, barge: 8, ferry: 4 };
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
      // Fewer by night, whichever limit applied
      return Math.round(Math.min(real, px / spacingPx, (CAP[kind] ?? Infinity) * screens) * (dark ? night : 1));
    };
    const out: Partial<Record<Kind, number>> = {};
    const z = v.zoom;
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
                        ? 3.5
                        : 1.2,
            60,
            0.35
          )
        : 0;
    out.walker = z >= 17 ? total("walker", (p) => (p.cls === OSM_ROAD.Path ? 8 : 4), 30, 0.2) : 0;
    out.tram = z >= 13 ? total("tram", () => 0.7, 90, 0.5) : 0;
    // Out where the timetabled trains run on the main lines, fewer others
    out.train =
      z >= 5 ? Math.round(total("train", () => 0.12, 120, 0.6) * (this.rail && z < TIMETABLE_MAX ? 0.4 : 1)) : 0;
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
    const ports = this.host.data.labels.filter(
      (l) => l[3] === LabelKind.Port && l[1] >= x0 && l[1] <= x1 && l[2] >= y0 && l[2] <= y1
    ).length;
    let water = 0;
    for (let i = 0; i < 6; i++)
      for (let j = 0; j < 6; j++)
        if (this.host.waterAt(x0 + ((i + 0.5) / 6) * (x1 - x0), y0 + ((j + 0.5) / 6) * (y1 - y0)) === true) water++;
    const seaKm2 = (water / 36) * (x1 - x0) * (y1 - y0) * kmPer * kmPer;
    const shipCap = z < 6 ? 9 : z < 10 ? 6 : z < 16 ? 3 : 0;
    out.ship = Math.min(shipCap, Math.round(ports * 1.5 + seaKm2 / 25000));
    out.sail = z >= 9 && water > 2 ? Math.min(z < 13 ? 6 : 3, Math.round((water / 36) * 6)) : 0;
    return out;
  }

  /** Railways, streets, rivers and ferry routes in view, as paths. */
  private gatherTracks(v: View, x0: number, y0: number, x1: number, y1: number) {
    const out: Partial<Record<Kind, Path[]>> = { train: [], tram: [], car: [], barge: [], ferry: [], walker: [] };
    const hits = (l: Layer, f: number) =>
      l.featBox[f * 4] <= x1 && l.featBox[f * 4 + 2] >= x0 && l.featBox[f * 4 + 1] <= y1 && l.featBox[f * 4 + 3] >= y0;
    const take = (l: Layer, f: number, into: Path[], cls = -1, oneway = 0) => {
      for (let r = l.featRing[f]; r < l.featRing[f] + l.featRings[f]; r++) {
        const n = l.ringPoints[r];
        if (n < 2) continue;
        const o = l.ringOffset[r];
        const pts = new Float64Array(n * 2);
        for (let i = 0; i < n * 2; i += 2) {
          pts[i] = l.ox + l.coords[o + i] * l.k;
          pts[i + 1] = l.oy + l.coords[o + i + 1] * l.k;
        }
        const path = new Path(pts);
        path.cls = cls;
        path.oneway = oneway;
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
          if (a === RAIL.Main || (a === RAIL.Light && z >= 11)) take(rail, f, out.train!);
          else if (a === RAIL.Tram && z >= 13) take(rail, f, out.tram!);
        }
        for (let f = 0; f < road.attrs.length; f++) {
          const cls = road.attrs[f] & 255;
          if (!hits(road, f)) continue;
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
            if (busy) take(road, f, out.car!, cls, oneway);
            if (z >= 17 && (cls === OSM_ROAD.Path || cls === OSM_ROAD.Minor || cls === OSM_ROAD.Tertiary))
              take(road, f, out.walker!);
          }
        }
        if (z >= 9)
          for (let f = 0; f < waterway.attrs.length; f++)
            if ((waterway.attrs[f] === WATERWAY.River || waterway.attrs[f] === WATERWAY.Canal) && hits(waterway, f))
              take(waterway, f, out.barge!, waterway.attrs[f]);
      }
    }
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
    const tz = Math.max(0, Math.min(22, Math.floor(v.zoom + 1e-6)));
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
      // Between two airports, at least one of them near the view, or across it
      const ports = this.host.data.labels.filter((l) => l[3] === LabelKind.Airport && l[4] <= 8.5);
      if (ports.length < 2) return null;
      const a = pick(ports);
      const b = pick(ports);
      if (a === b) return null;
      const near = (x: number, y: number) =>
        x > x0 - (x1 - x0) && x < x1 + (x1 - x0) && y > y0 - (y1 - y0) && y < y1 + (y1 - y0);
      if (!near(a[1], a[2]) && !near(b[1], b[2])) return null;
      const d = Math.hypot(b[1] - a[1], b[2] - a[2]);
      if (d < (4 / W) * 60) return null;
      // Start part-way, so the sky is busy from the first frame
      const k = Math.random() * 0.7;
      Object.assign(base, {
        x: a[1] + (b[1] - a[1]) * k,
        y: a[2] + (b[2] - a[2]) * k,
        hx: (b[1] - a[1]) / d,
        hy: (b[2] - a[2]) / d,
        tx: b[1],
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
        (l) => l[3] === LabelKind.Port && l[1] >= x0 && l[1] <= x1 && l[2] >= y0 && l[2] <= y1
      );
      let x = rand(x0, x1);
      let y = rand(y0, y1);
      if (ports.length && Math.random() < 0.7) {
        const port = pick(ports);
        const reach = 25 / (kmPerUnit(yToLat(port[2])) || 1);
        x = port[1] + rand(-reach, reach);
        y = port[2] + rand(-reach, reach);
      }
      if (this.host.waterAt(x, y) !== true) return null;
      // Ships keep off the shore: the next few pixels around must be water too
      for (const [ox, oy] of [
        [10, 0],
        [-10, 0],
        [0, 10],
        [0, -10],
      ])
        if (this.host.waterAt(x + ox / W, y + oy / W) === false) return null;
      const a = rand(0, Math.PI * 2);
      Object.assign(base, { x, y, hx: Math.cos(a), hy: Math.sin(a), size: Math.random() < 0.3 ? 2 : 1 });
      return base;
    }
    if (!tracks?.length) return null;
    const path = pick(tracks);
    const minLen = (kind === "train" ? 30 : 10) / W;
    if (path.length < minLen) return null;
    const s = rand(0, path.length);
    const at = path.at(s, 1, this.pose);
    if (at.x < x0 || at.x > x1 || at.y < y0 || at.y > y1) return null;
    if (kind === "car") {
      // Room to drive: no other car within a few car lengths
      const room = Math.max(10 / W, (14 / (kmPerUnit(yToLat(at.y)) * 1000)) * 1);
      for (const other of this.movers)
        if (other.kind === "car" && other.path) {
          const o = other.path.at(other.s, other.dir, { x: 0, y: 0, dx: 1, dy: 0 });
          if (Math.abs(o.x - at.x) < room && Math.abs(o.y - at.y) < room) return null;
        }
      // Traffic on a road moves at much the same pace, so cars don't drive through each other
      base.speed = rand(0.95, 1.05);
    }
    base.path = path;
    base.s = s;
    base.dir = path.oneway ? (path.oneway as 1 | -1) : Math.random() < 0.5 ? 1 : -1;
    base.size = kind === "tram" ? 3 : 1;
    if (kind === "train") {
      // One of the trains of the country it is in
      const d = this.host.data;
      // The finest outline loaded (coarse ones cut corners off the coast, and the cities on it)
      const cl = [2, 1, 3, 0].map((lod) => d.layer?.("countries", lod)).find(Boolean);
      const id = cl ? countryAt(cl, at.x, at.y) : 0;
      const a3 = d.meta?.countries[id - 1]?.a3 ?? "";
      base.train = pickTrain(a3, v.zoom >= 11, this.host.darkAt(at.x, at.y) > 0.5);
      // Far out a pixel a carriage, a few of them; close up every carriage at its real size
      base.size =
        v.zoom >= 11
          ? base.train.cars
          : Math.min(base.train.cars, (v.zoom < 9 ? 4 : 6) + Math.floor(Math.random() * 4));
    }
    return base;
  }

  private move(dt: number, W: number, mPerCss: number) {
    const host = this.host;
    for (const mv of this.movers) {
      mv.age += dt;
      const step = (speedFor(mv.kind, mPerCss) * mv.speed * classPace(mv) * dt) / 1000 / W;
      if (mv.path) {
        mv.s += step * mv.dir;
        const end = mv.dir === 1 ? mv.s >= mv.path.length : mv.s <= 0;
        if (end) {
          const at = mv.path.at(mv.s, mv.dir, this.pose);
          let next = this.nets[mv.kind]?.continueFrom(at.x, at.y, at.dx, at.dy, 6 / W, mv.path) ?? null;
          // Never the wrong way down a one-way road
          if (next && next.path.oneway && next.dir !== next.path.oneway) next = null;
          if (!next && mv.path.oneway) {
            // Nowhere to go on a one-way road: this car leaves (another arrives elsewhere)
            mv.age = Infinity;
            continue;
          }
          if (next) {
            mv.path = next.path;
            mv.s = next.s;
            mv.dir = next.dir;
          } else {
            // The end of the line: back the way it came
            mv.dir = mv.dir === 1 ? -1 : 1;
            mv.s = Math.max(0, Math.min(mv.path.length, mv.s));
          }
        }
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
      // Ships: keep going while there is water ahead, turn away from land, wander a little
      const look = 12 / W;
      if (host.waterAt(mv.x + mv.hx * look, mv.y + mv.hy * look) === false) {
        const a0 = Math.atan2(mv.hy, mv.hx);
        let turned = false;
        for (const da of [0.4, -0.4, 0.8, -0.8, 1.3, -1.3, 2, -2, Math.PI]) {
          const a = a0 + da;
          if (host.waterAt(mv.x + Math.cos(a) * look, mv.y + Math.sin(a) * look) !== false) {
            mv.hx = Math.cos(a);
            mv.hy = Math.sin(a);
            turned = true;
            break;
          }
        }
        if (!turned) continue;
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
    // One sprite pixel: one art pixel of the map at a whole zoom
    const u = Math.max(1, Math.round(SPRITE_PX * dpr));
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
    const px: Px = (x, y, c, outline = false) => batch.add(x, y, c, outline);
    const flush = () => batch.flush(ctx, u, halo);
    const host = this.host;
    // Low things first: boats, then trains and traffic, then planes over everything
    const order: Kind[] = ["sail", "barge", "ferry", "ship", "walker", "car", "tram", "train", "plane"];
    /** Device pixels for a length in metres. */
    const dev = (m: number) => (m / mPerCss) * dpr;
    const sky = this.skyOn ? this.sky : null;
    sky?.drawWater(ctx, this.skyFrame);
    for (const kind of order) {
      // The timetabled ferries with the other boats, the timetabled trains over the local ones
      if (kind === "walker") this.drawFerries(v, W, u, sx, sy, px);
      if (kind === "plane") this.drawTimetabled(v, W, u, sx, sy, px);
      // Smoke, birds and clouds over the ground traffic; planes fly above the clouds
      if (kind === "plane" && sky) {
        flush();
        sky.drawLow(ctx, this.skyFrame);
        sky.drawHigh(ctx, this.skyFrame);
      }
      for (const mv of this.movers) {
        if (mv.kind !== kind) continue;
        const at = mv.path ? mv.path.at(mv.s, mv.dir, this.pose) : { x: mv.x, y: mv.y, dx: mv.hx, dy: mv.hy };
        // Cars keep to the right of their road, people to the pavements
        // One-way carriageways: a lane either side of the middle; two-way roads: the right-hand lane
        const side =
          kind === "car"
            ? mv.path?.oneway
              ? (mv.look & 1 ? 1 : -1) * 1.75
              : 1.8
            : kind === "walker"
              ? (mv.look & 1 ? 1 : -1) * (mv.look & 2 ? 4.6 : 1)
              : 0;
        const fxs = (at.x * W + ox) * dpr - at.dy * dev(side);
        const fys = (at.y * W + oy) * dpr + at.dx * dev(side);
        const X = Math.round(fxs / u) * u;
        const Y = Math.round(fys / u) * u;
        const reach = Math.max(40 * u, dev(sizeOf(mv)[0]) * (kind === "train" ? mv.size : 1));
        if (X < -reach || Y < -reach || X > this.canvas.width + reach || Y > this.canvas.height + reach) continue;
        const dark = host.darkAt(at.x, at.y) > 0.5;
        // At night everything but the street traffic gets its dark outline
        const outline = dark && kind !== "car" && kind !== "walker";
        // Close up, drawn to its real size and turned to its exact heading
        const L = dev(sizeOf(mv)[0]);
        if (L >= (kind === "walker" ? 3 * dpr : kind === "plane" ? 9 * u : 3 * u)) {
          this.drawLife(ctx, mv, at, fxs, fys, dev, dark, W, mPerCss);
          continue;
        }
        const [fx, fy] = dir8(at.dx, at.dy);
        // Pixel (a ahead, b to the right) of the sprite's anchor
        const P = (a: number, b: number, c: string) =>
          px(X + (fx * a - fy * b) * u, Y + (fy * a + fx * b) * u, c, outline);
        if (kind === "train" || kind === "tram") this.drawTrain(mv, at, W, u, dark, sx, sy, px);
        else if (kind === "walker") P(0, 0, PEOPLE[mv.look % PEOPLE.length]);
        else if (kind === "car") {
          const c = LIVERIES.car[mv.look % LIVERIES.car.length];
          if (dark) P(0, 0, mv.dir === 1 ? "#ffe9a0" : "#ff4a33");
          else {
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
        } else if (kind === "plane") this.drawPlane(mv, dark, sx, sy, u, P, ctx, fx, fy, X, Y);
      }
      flush();
    }
    sky?.drawAurora(ctx, this.skyFrame, latToY);
  }

  /** A vehicle, boat, plane or person at its real size, turned to its heading. */
  private drawLife(
    ctx: CanvasRenderingContext2D,
    mv: Mover,
    at: Pose,
    X: number,
    Y: number,
    dev: (m: number) => number,
    dark: boolean,
    W: number,
    mPerCss: number
  ) {
    const [lm, wm] = sizeOf(mv);
    const box = (x0: number, y0: number, x1: number, y1: number, c: string) => {
      ctx.fillStyle = c;
      ctx.fillRect(dev(x0), dev(y0), dev(x1 - x0), dev(y1 - y0));
    };
    const turned = (x: number, y: number, dx: number, dy: number, fn: () => void) => {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(Math.atan2(dy, dx));
      fn();
      ctx.restore();
    };
    const kind = mv.kind;
    if (kind === "train" || kind === "tram") {
      // Carriages one behind the other along the track, with a gap at each coupling
      const path = mv.path!;
      const perM = 1 / (W * mPerCss);
      const [front, body, stripe] = coloursOf(mv);
      const freight = mv.train?.service === "freight";
      const p: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
      // Device pixels per Mercator unit
      const k2d = W * dev(mPerCss);
      for (let k = 0; k < mv.size; k++) {
        const s = mv.s - mv.dir * (k * (lm + 0.8) + lm / 2) * perM;
        if (s < 0 || s > path.length) break;
        path.at(s, mv.dir, p);
        const cx = X + (p.x - at.x) * k2d;
        const cy = Y + (p.y - at.y) * k2d;
        turned(cx, cy, p.dx, p.dy, () => {
          box(-lm / 2 + 0.4, -wm / 2 + 0.4, lm / 2 + 0.4, wm / 2 + 0.4, "rgba(10,12,20,0.3)");
          if (freight && k > 0) {
            // A wagon: a container, a tank or an open wagon of ore or timber, on a dark frame
            const c = WAGONS[(mv.look + k * 7) % WAGONS.length];
            box(-lm / 2, -wm / 2, lm / 2, wm / 2, "#2a2c30");
            const kindOf = (mv.look + k) % 3;
            if (kindOf === 0) box(-lm / 2 + 0.5, -wm / 2 + 0.15, lm / 2 - 0.5, wm / 2 - 0.15, c);
            else if (kindOf === 1) {
              box(-lm / 2 + 1, -wm / 2 + 0.3, lm / 2 - 1, wm / 2 - 0.3, "#8a8f96");
              box(-lm / 2 + 1, -0.25, lm / 2 - 1, 0.25, "#b9bcc2");
            } else {
              box(-lm / 2 + 0.6, -wm / 2 + 0.2, lm / 2 - 0.6, wm / 2 - 0.2, "#3a3530");
              box(-lm / 2 + 1, -wm / 2 + 0.5, lm / 2 - 1, wm / 2 - 0.5, c);
            }
            return;
          }
          box(-lm / 2, -wm / 2, lm / 2, wm / 2, k === 0 ? front : body);
          box(-lm / 2 + 0.6, -wm / 2 + 0.5, lm / 2 - 0.6, wm / 2 - 0.5, k === 0 ? front : "#b9bcc2");
          // The livery's stripe along each side, and a stripe of windows, lit at night
          box(-lm / 2, -wm / 2, lm / 2, -wm / 2 + 0.25, stripe);
          box(-lm / 2, wm / 2 - 0.25, lm / 2, wm / 2, stripe);
          const win = dark ? "#ffd36a" : "#2b3440";
          if (!(freight && k === 0)) {
            box(-lm / 2 + 1, -wm / 2 + 0.25, lm / 2 - 1, -wm / 2 + 0.55, win);
            box(-lm / 2 + 1, wm / 2 - 0.55, lm / 2 - 1, wm / 2 - 0.25, win);
          }
          if (k === 0) {
            box(lm / 2 - 1.2, -wm / 2 + 0.3, lm / 2 - 0.4, wm / 2 - 0.3, "#2b3440");
            if (dark) box(lm / 2, -0.4, lm / 2 + 6, 0.4, "rgba(255,240,190,0.35)");
          }
        });
      }
      return;
    }
    turned(X, Y, at.dx, at.dy, () => {
      if (kind === "car") {
        const c = LIVERIES.car[mv.look % LIVERIES.car.length];
        box(-lm / 2 + 0.3, -wm / 2 + 0.3, lm / 2 + 0.3, wm / 2 + 0.3, "rgba(10,12,20,0.35)");
        box(-lm / 2, -wm / 2, lm / 2, wm / 2, c);
        box(lm * 0.08, -wm / 2 + 0.15, lm * 0.28, wm / 2 - 0.15, "#22303d");
        box(-lm * 0.42, -wm / 2 + 0.2, -lm * 0.3, wm / 2 - 0.2, "#22303d");
        if (dark) {
          box(lm / 2 - 0.25, -wm / 2 + 0.15, lm / 2, -wm / 2 + 0.5, "#fff3c0");
          box(lm / 2 - 0.25, wm / 2 - 0.5, lm / 2, wm / 2 - 0.15, "#fff3c0");
          ctx.fillStyle = "rgba(255,236,170,0.16)";
          ctx.beginPath();
          ctx.moveTo(dev(lm / 2), dev(-wm / 2));
          ctx.lineTo(dev(lm / 2 + 14), dev(-wm * 1.6));
          ctx.lineTo(dev(lm / 2 + 14), dev(wm * 1.6));
          ctx.lineTo(dev(lm / 2), dev(wm / 2));
          ctx.fill();
          box(-lm / 2, -wm / 2 + 0.15, -lm / 2 + 0.25, -wm / 2 + 0.5, "#ff3a2a");
          box(-lm / 2, wm / 2 - 0.5, -lm / 2 + 0.25, wm / 2 - 0.15, "#ff3a2a");
        }
      } else if (kind === "walker") {
        const r = Math.max(dev(0.3), 1);
        ctx.fillStyle = PEOPLE[mv.look % PEOPLE.length];
        ctx.fillRect(-r * 1.2, -r * 1.4, r * 2.4, r * 2.8);
        ctx.fillStyle = mv.look & 4 ? "#3b2a20" : "#e8c39e";
        ctx.fillRect(-r * 0.7, -r * 0.7, r * 1.4, r * 1.4);
      } else if (kind === "sail") {
        // A yacht from above: a white hull, the boom and a sail filled by the wind
        const tack = mv.look & 1 ? 1 : -1;
        ctx.fillStyle = "rgba(238,247,242,0.35)";
        ctx.fillRect(dev(-lm * 1.6), dev(-0.3), dev(lm * 1.1), dev(0.6));
        ctx.fillStyle = "#f4f1ea";
        ctx.beginPath();
        ctx.moveTo(dev(lm / 2), 0);
        ctx.lineTo(dev(lm * 0.1), dev(-wm / 2));
        ctx.lineTo(dev(-lm / 2), dev(-wm * 0.4));
        ctx.lineTo(dev(-lm / 2), dev(wm * 0.4));
        ctx.lineTo(dev(lm * 0.1), dev(wm / 2));
        ctx.fill();
        box(-lm * 0.3, -wm * 0.25, lm * 0.05, wm * 0.25, "#b88a5a");
        ctx.fillStyle = "rgba(255,255,255,0.92)";
        ctx.beginPath();
        ctx.moveTo(dev(lm * 0.12), 0);
        ctx.quadraticCurveTo(dev(-lm * 0.1), dev(tack * wm * 1.3), dev(-lm * 0.42), dev(tack * wm * 0.9));
        ctx.lineTo(dev(-lm * 0.42), dev(tack * wm * 0.1));
        ctx.fill();
        if (dark) box(-lm * 0.05, -0.15, lm * 0.05, 0.15, "#ffd36a");
      } else if (kind === "ship" || kind === "ferry" || kind === "barge") {
        const big = kind === "ship" && mv.size === 2 ? 1.6 : 1;
        const L = lm * big;
        const B = wm * big;
        const hull = kind === "ferry" ? "#f4f1ea" : kind === "barge" ? "#2e3238" : LIVERIES.hull[mv.look % 4];
        // A short, faint wake (canals are narrow: it must not spill over the banks)
        ctx.fillStyle = "rgba(238,247,242,0.2)";
        ctx.beginPath();
        ctx.moveTo(dev(-L / 2), dev(-B / 2));
        ctx.lineTo(dev(-L * 0.95), dev(-B * 0.95));
        ctx.lineTo(dev(-L * 0.95), dev(B * 0.95));
        ctx.lineTo(dev(-L / 2), dev(B / 2));
        ctx.fill();
        ctx.fillStyle = hull;
        ctx.beginPath();
        ctx.moveTo(dev(-L / 2), dev(-B / 2));
        ctx.lineTo(dev(L * 0.36), dev(-B / 2));
        ctx.lineTo(dev(L / 2), dev(0));
        ctx.lineTo(dev(L * 0.36), dev(B / 2));
        ctx.lineTo(dev(-L / 2), dev(B / 2));
        ctx.fill();
        if (kind === "ship") {
          // Containers in rows, the bridge near the stern
          for (let k = 0; k < 8; k++)
            box(
              -L * 0.28 + (k * L * 0.6) / 8,
              -B * 0.38,
              -L * 0.28 + ((k + 0.9) * L * 0.6) / 8,
              B * 0.38,
              LIVERIES.cargo[(mv.look + k) % 5]
            );
          box(-L * 0.44, -B * 0.42, -L * 0.33, B * 0.42, "#f4f1ea");
        } else if (kind === "ferry") {
          box(-L * 0.4, -B * 0.4, L * 0.25, B * 0.4, "#e6e1d6");
          box(-L * 0.4, -B * 0.4, L * 0.25, -B * 0.32, "#1f4fa0");
          box(-L * 0.4, B * 0.32, L * 0.25, B * 0.4, "#1f4fa0");
          box(-L * 0.05, -B * 0.12, L * 0.05, B * 0.12, "#c8281e");
        } else if (mv.path?.cls === WATERWAY.Canal) {
          // A canal tour boat: a long glass roof over the seats
          box(-L * 0.4, -B * 0.32, L * 0.32, B * 0.32, "#3b4b5c");
          box(-L * 0.38, -B * 0.06, L * 0.3, B * 0.06, "#8fb0c8");
        } else {
          box(-L * 0.3, -B * 0.36, L * 0.3, B * 0.36, LIVERIES.cargo[mv.look % 5]);
          box(-L * 0.46, -B * 0.3, -L * 0.36, B * 0.3, "#e6e1d6");
        }
        if (dark) {
          box(L * 0.45, -0.6, L / 2, 0.6, "#fff8d6");
          box(-L * 0.44, -B * 0.42, -L * 0.33, B * 0.42, "rgba(255,211,106,0.8)");
        }
      } else if (kind === "plane") {
        // Seen from above: fuselage, swept wings, tailplane; capped so it never fills the screen
        const k = Math.min(1, (260 * (typeof devicePixelRatio === "number" ? devicePixelRatio : 1)) / dev(lm));
        const L = lm * k;
        const S = wm * k;
        ctx.fillStyle = "rgba(10,12,20,0.22)";
        ctx.fillRect(dev(-L / 2) + 18, dev(-L * 0.05) + 18, dev(L), dev(L * 0.1));
        ctx.fillStyle = "#f7f5ef";
        ctx.beginPath();
        ctx.moveTo(dev(L * 0.06), dev(-L * 0.05));
        ctx.lineTo(dev(-L * 0.12), dev(-S / 2));
        ctx.lineTo(dev(-L * 0.22), dev(-S / 2));
        ctx.lineTo(dev(-L * 0.12), dev(-L * 0.05));
        ctx.lineTo(dev(-L * 0.12), dev(L * 0.05));
        ctx.lineTo(dev(-L * 0.22), dev(S / 2));
        ctx.lineTo(dev(-L * 0.12), dev(S / 2));
        ctx.lineTo(dev(L * 0.06), dev(L * 0.05));
        ctx.fill();
        ctx.beginPath();
        ctx.moveTo(dev(-L * 0.38), dev(-L * 0.04));
        ctx.lineTo(dev(-L * 0.47), dev(-S * 0.18));
        ctx.lineTo(dev(-L * 0.5), dev(-S * 0.18));
        ctx.lineTo(dev(-L * 0.5), dev(S * 0.18));
        ctx.lineTo(dev(-L * 0.47), dev(S * 0.18));
        ctx.lineTo(dev(-L * 0.38), dev(L * 0.04));
        ctx.fill();
        box(-L / 2, -L * 0.05, L / 2, L * 0.05, "#e9e6de");
        box(L * 0.42, -L * 0.035, L * 0.47, L * 0.035, "#2b3440");
        if (dark) {
          box(-L * 0.2, -S / 2, -L * 0.17, -S / 2 + 0.6, "#ff3a2a");
          box(-L * 0.2, S / 2 - 0.6, -L * 0.17, S / 2, "#3aff6a");
        }
      }
    });
  }

  private drawTrain(
    mv: Mover,
    head: Pose,
    W: number,
    u: number,
    dark: boolean,
    sx: (x: number) => number,
    sy: (y: number) => number,
    px: Px
  ) {
    const path = mv.path!;
    const colours = coloursOf(mv);
    const gap = SPRITE_PX / W; // one carriage per sprite pixel
    const p: Pose = { x: 0, y: 0, dx: 1, dy: 0 };
    let lastX = NaN;
    let lastY = NaN;
    for (let k = 0; k < mv.size; k++) {
      const s = mv.s - mv.dir * k * gap;
      if (s < 0 || s > path.length) break;
      path.at(s, mv.dir, p);
      const X = sx(p.x);
      const Y = sy(p.y);
      if (X === lastX && Y === lastY) continue;
      lastX = X;
      lastY = Y;
      // Lit windows by night, the locomotive's lamp ahead
      px(X, Y, carColour(mv.train, colours, k, mv.look, dark), dark);
    }
    if (dark) {
      const [fx, fy] = dir8(head.dx, head.dy);
      px(sx(head.x) + fx * u, sy(head.y) + fy * u, "#fff8d6", true);
    }
  }

  /** The timetabled trains: a pixel a carriage along their route, in their livery, lit by night. */
  private drawTimetabled(v: View, W: number, u: number, sx: (x: number) => number, sy: (y: number) => number, px: Px) {
    if (!this.running.length) return;
    const gap = SPRITE_PX / W;
    // Longer trains the closer you are; far out every other one, to keep the map calm
    const most = Math.max(3, Math.round(v.zoom - 2));
    const thin = v.zoom < 6 ? 2 : 1;
    const head = { x: 0, y: 0, dx: 1, dy: 0 };
    const p = { x: 0, y: 0, dx: 1, dy: 0 };
    const margin = 40 * u;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const f = this.followed;
    this.running.forEach((r, i) => {
      const followed = !!f && r.laid === f.laid && r.dir === f.dir && r.dep === f.dep;
      if ((i % thin && !followed) || isHidden(r.laid, r.s)) return;
      poseAt(r.laid, r.s, head);
      const X = sx(head.x);
      const Y = sy(head.y);
      if (X < -margin || Y < -margin || X > cw + margin || Y > ch + margin) return;
      const t = r.laid.route.train;
      const total = r.laid.cum[r.laid.cum.length - 1];
      const dark = this.host.darkAt(head.x, head.y) > 0.5;
      const n = Math.min(t.cars, most);
      let lastX = NaN;
      let lastY = NaN;
      for (let k = 0; k < n; k++) {
        const s = r.s - r.dir * k * gap;
        if (s < 0 || s > total || isHidden(r.laid, s)) break;
        poseAt(r.laid, s, p);
        const x = sx(p.x);
        const y = sy(p.y);
        if (x === lastX && y === lastY) continue;
        lastX = x;
        lastY = y;
        px(x, y, carColour(t, t.colours, k, r.laid.seed, dark), dark);
      }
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
  private drawFerries(v: View, W: number, u: number, sx: (x: number) => number, sy: (y: number) => number, px: Px) {
    if (!this.sailing.length) return;
    const ctx = this.ctx!;
    const p = { x: 0, y: 0, dx: 1, dy: 0 };
    const margin = 40 * u;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    // Longer and broader closer in
    const len = v.zoom < 6 ? 2 : v.zoom < 8 ? 3 : v.zoom < 10 ? 4 : 5;
    const broad = v.zoom >= 9;
    const gap = SPRITE_PX / W;
    for (const r of this.sailing) {
      const at = poseAt(r.laid, r.s, p);
      const X = sx(at.x);
      const Y = sy(at.y);
      if (X < -margin || Y < -margin || X > cw + margin || Y > ch + margin) continue;
      const [hull, upper, funnel] = r.laid.route.colours;
      const dark = this.host.darkAt(at.x, at.y) > 0.5;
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
