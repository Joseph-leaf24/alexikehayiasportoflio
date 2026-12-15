/**
 * The data behind the planes, ships, volcanoes and power stations (scripts/build-extras.mjs): real
 * flight routes, how busy the shipping lanes are, the volcanoes active lately and the world's power
 * plants. Each file is fetched once, when
 * first wanted; until it arrives (or if it never does) the traffic carries on as before.
 */
import { latToY, lonToX, wrapDx } from "./mercator";
import { parsePlants, type Plants } from "./plants";
import { inflate } from "./terrain";

/** Points sampled along each route's great circle, to find the routes that cross a view. */
const SAMPLES = 16;

export interface Flights {
  /** Airports: lon, lat in degrees. */
  pos: Float32Array;
  /** Routes: the two airports' indices, and how many airlines fly it (both ways together). */
  ends: Uint16Array;
  weight: Uint8Array;
  /** Each route's great circle as SAMPLES Mercator points (x, y), for the view tests. */
  path: Float32Array;
}

export interface Volcano {
  x: number;
  y: number;
  /** Summit height in metres. */
  h: number;
  /** 2: erupting lately (an ash plume, a glow by night); 1: steaming. */
  level: 1 | 2;
  name: string;
}

/** Unit vector of a point on the sphere. */
export function unit(lon: number, lat: number): [number, number, number] {
  const a = (lon * Math.PI) / 180;
  const b = (lat * Math.PI) / 180;
  return [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)];
}

/** The point a fraction `t` along the great circle from unit vector a to b (`ang` apart), as lon, lat. */
export function slerp(a: number[], b: number[], ang: number, t: number): [number, number] {
  const s = Math.sin(ang) || 1;
  const p = Math.sin((1 - t) * ang) / s;
  const q = Math.sin(t * ang) / s;
  const x = a[0] * p + b[0] * q;
  const y = a[1] * p + b[1] * q;
  const z = a[2] * p + b[2] * q;
  return [(Math.atan2(y, x) * 180) / Math.PI, (Math.atan2(z, Math.hypot(x, y)) * 180) / Math.PI];
}

/** Angle (radians) between two unit vectors. */
export const angle = (a: number[], b: number[]) =>
  Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])));

export function parseFlights(buf: Uint8Array): Flights {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const nA = dv.getUint32(0, true);
  const nR = dv.getUint32(4, true);
  // Copied out so each array starts aligned
  const pos = new Float32Array(buf.slice(8, 8 + nA * 8).buffer);
  const ends = new Uint16Array(buf.slice(8 + nA * 8, 8 + nA * 8 + nR * 4).buffer);
  const weight = buf.slice(8 + nA * 8 + nR * 4, 8 + nA * 8 + nR * 5);
  const path = new Float32Array(nR * SAMPLES * 2);
  for (let r = 0; r < nR; r++) {
    const i = ends[r * 2];
    const j = ends[r * 2 + 1];
    const a = unit(pos[i * 2], pos[i * 2 + 1]);
    const b = unit(pos[j * 2], pos[j * 2 + 1]);
    const ang = angle(a, b);
    for (let k = 0; k < SAMPLES; k++) {
      const [lon, lat] = slerp(a, b, ang, k / (SAMPLES - 1));
      path[(r * SAMPLES + k) * 2] = lonToX(lon);
      path[(r * SAMPLES + k) * 2 + 1] = latToY(Math.max(-85, Math.min(85, lat)));
    }
  }
  return { pos, ends, weight, path };
}

/**
 * The routes whose great circle passes through a box (x may run past 0 or 1, round the world),
 * with the first and last of their sample points inside it.
 */
export function routesThrough(f: Flights, x0: number, y0: number, x1: number, y1: number) {
  const out: { r: number; k0: number; k1: number }[] = [];
  const cx = (x0 + x1) / 2;
  const hw = (x1 - x0) / 2;
  const n = f.weight.length;
  for (let r = 0; r < n; r++) {
    let k0 = -1;
    let k1 = -1;
    for (let k = 0; k < SAMPLES; k++) {
      const o = (r * SAMPLES + k) * 2;
      const y = f.path[o + 1];
      if (y < y0 || y > y1 || Math.abs(wrapDx(f.path[o] - cx)) > hw) continue;
      if (k0 < 0) k0 = k;
      k1 = k;
    }
    if (k0 >= 0) out.push({ r, k0, k1 });
  }
  return out;
}

export const ROUTE_SAMPLES = SAMPLES;

/** How busy the shipping is over the world (LANES × LANES over the Mercator square, 0 – 255). */
export interface Lanes {
  size: number;
  grid: Uint8Array;
}

/** Lane busyness at a Mercator point (0 – 255), round the world east and west. */
export function laneAt(l: Lanes, x: number, y: number) {
  const n = l.size;
  const i = Math.floor((x - Math.floor(x)) * n);
  const j = Math.floor(y * n);
  if (j < 0 || j >= n) return 0;
  return l.grid[j * n + i];
}

/** Fetched on first use; each field stays null until its file is in. */
export class Extras {
  flights: Flights | null = null;
  lanes: Lanes | null = null;
  volcanoes: Volcano[] | null = null;
  plants: Plants | null = null;
  /** Called with the file's name when one arrives. */
  onLoad: (name: string) => void = () => {};
  private asked = new Set<string>();

  constructor(private file: (name: string) => Promise<Response>) {}

  private once(name: string, take: (r: Response) => Promise<void>) {
    if (this.asked.has(name)) return;
    this.asked.add(name);
    this.file(`extras/${name}`)
      .then((r) => (r.ok ? take(r) : undefined))
      .then(() => this.onLoad(name))
      .catch(() => {});
  }

  wantFlights() {
    this.once("flights.bin", async (r) => {
      this.flights = parseFlights(await inflate(await r.arrayBuffer()));
    });
  }

  wantPlants() {
    this.once("plants.bin", async (r) => {
      this.plants = parsePlants(await inflate(await r.arrayBuffer()));
    });
  }

  wantLanes() {
    this.once("lanes.bin", async (r) => {
      const grid = await inflate(await r.arrayBuffer());
      const size = Math.round(Math.sqrt(grid.length));
      if (size * size === grid.length) this.lanes = { size, grid };
    });
  }

  wantVolcanoes() {
    this.once("volcanoes.json", async (r) => {
      const list = (await r.json()) as [number, number, number, number, string][];
      this.volcanoes = list.map(([lon, lat, h, level, name]) => ({
        x: lonToX(lon),
        y: latToY(lat),
        h,
        level: level === 2 ? 2 : 1,
        name,
      }));
    });
  }
}
