/**
 * Play mode: a top-down city game on the real streets of the map. Drive (with a handbrake to slide
 * round corners), get out and take another car, steal a plane at an airport and fly it, run courier
 * jobs and gang jobs for cash, fight the gangs on their turf, and shake off the police: a wanted
 * level of six stars, from a patrol car or two up to SWAT vans, army trucks, helicopters with
 * searchlights and jets. Out of their sight they search where you were last seen; stay hidden long
 * enough and they give up. Buildings and water are solid, from OpenStreetMap's footprints and the
 * map's own coastline; people walk the pavements.
 *
 * Everything here is game logic in metres and seconds; life.ts draws it and answers the questions
 * about the world (what is solid, where the nearest road is, which cars are driving by).
 */
import { kmPerUnit, wrapDx, yToLat } from "./mercator";
import { HANDLING, VEHICLE, VEHICLE_NAMES, VEHICLE_SIZE } from "./vehicles";

/** A point on a road and the road's direction there. */
export interface Spot {
  x: number;
  y: number;
  dx: number;
  dy: number;
}

/** A car of the traffic, as the game sees it. */
export interface TrafficCar {
  ref: object;
  x: number;
  y: number;
  hx: number;
  hy: number;
  look: number;
  /** Its kind (VEHICLE): car, taxi, van, lorry, bus. */
  vt: number;
}

/** What the game asks of the map. Positions are Mercator; distances metres. */
export interface PlayWorld {
  /** A building or open water at a point. */
  solidAt(x: number, y: number): boolean;
  /** A building at a point (what blocks the view and the bullets). */
  buildingAt(x: number, y: number): boolean;
  /** Open water at a point. */
  waterAt(x: number, y: number): boolean;
  /** The nearest point on a street a car may drive, within `maxM`, or null (or not loaded yet). */
  roadNear(x: number, y: number, maxM: number): Spot | null;
  /** The traffic within `rM` of a point. */
  traffic(x: number, y: number, rM: number): TrafficCar[];
  /** Stop a traffic car for a while (it was hit). */
  stun(ref: object, ms: number): void;
  /** Take a traffic car out of the traffic (the player got in). */
  take(ref: object): void;
  /** The airports of the map. */
  airports(): readonly { x: number; y: number; name: string }[];
  /** Trains, metros, trams and buses near a point (`rM` metres): what they are and how far their body is. */
  transit(x: number, y: number, rM: number): Ride[];
  /** Where a ride is now and whether it stands at a stop (null once it has gone). */
  rideAt(ref: object): { x: number; y: number; a: number; standing: boolean } | null;
}

/** Public transport near the player. */
export interface Ride {
  ref: object;
  /** "train", "metro", "tram", "bus" or "minibus". */
  what: string;
  /** Metres from the player to the nearest part of it, and how near one must be to get on. */
  d: number;
  reach: number;
  standing: boolean;
}

/** The gangs of every city (made up), each with its colour. */
export const GANGS = [
  { name: "Neon Vipers", colour: "#e040b0" },
  { name: "Rust Kings", colour: "#e8862a" },
  { name: "Tide Runners", colour: "#2ab8b0" },
] as const;

/** Someone on foot: a passer-by (gang -1) or a gang member. */
export interface Ped {
  x: number;
  y: number;
  a: number;
  /** Shirt colour (an index) and walk. */
  look: number;
  gang: number;
  state: "walk" | "idle" | "flee" | "fight" | "down" | "out";
  /** Game time the state lasts until. */
  until: number;
  hp: number;
  fireAt: number;
  /** Where a gang member hangs out, and the hangout's key. */
  hx: number;
  hy: number;
  cell: string | null;
  /** Metres walked (for the legs). */
  step: number;
}

export type UnitKind = "police" | "swat" | "army" | "gang";

/** A car of the police (or a SWAT van, an army truck) or of a gang, after the player. */
export interface Unit {
  kind: UnitKind;
  gang: number;
  x: number;
  y: number;
  a: number;
  /** Speed, metres a second. */
  v: number;
  hp: number;
  /** Seconds stuck against something. */
  stuck: number;
  /** A way round a wall, held for a moment so the car doesn't dither: heading and until when. */
  detour: number;
  detourUntil: number;
  /** A roadblock, waiting across the road. */
  still: boolean;
  /** Where it is searching, and when it picks another spot. */
  gx: number;
  gy: number;
  goalAt: number;
  fireAt: number;
}

/** A police helicopter, or a fighter jet after a stolen plane. */
export interface Air {
  kind: "heli" | "jet";
  x: number;
  y: number;
  a: number;
  v: number;
  hp: number;
  fireAt: number;
}

/** A bullet in flight (a tracer). */
export interface Shot {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  from: "player" | "police" | "gang" | "jet";
  dmg: number;
}

export interface Boom {
  x: number;
  y: number;
  /** Game time it went off. */
  t: number;
}

export interface Pickup {
  x: number;
  y: number;
  kind: "cash" | "health";
  value: number;
  until: number;
}

/** A plane standing at an airport, to be taken. */
export interface Parked {
  x: number;
  y: number;
  a: number;
  look: number;
  /** An airliner (or a light aircraft). */
  big: boolean;
  health: number;
}

export interface Job {
  kind: "courier" | "hit";
  stage: "pickup" | "deliver" | "hit";
  x: number;
  y: number;
  /** Moved onto the nearest street once the map there has loaded. */
  snapped: boolean;
  /** Seconds of game time the delivery is due by (pickups have no clock). */
  due: number;
  reward: number;
  /** A hit: the gang it is for, the gang it is against, and how many are left. */
  boss: number;
  target: number;
  left: number;
}

/** What the HUD shows, a few times a second. */
export interface PlayHud {
  cash: number;
  heat: number;
  /** The police have lost sight of you and are searching (the stars flash). */
  searching: boolean;
  kmh: number;
  /** The speed a plane is holding (km/h), set with the number keys. */
  cruiseKmh: number | null;
  /** The player's health, and the car's or plane's (null on foot). */
  hp: number;
  health: number | null;
  mode: "car" | "foot" | "plane";
  /** Metres up, flying. */
  alt: number;
  job: { text: string; metres: number; secondsLeft: number | null; colour: string } | null;
  turf: { name: string; colour: string; hostile: boolean } | null;
  hint: string;
  message: string;
}

/** A car's half length and half width (metres), for the collisions. */
const HALF_L = 2.25;
const HALF_W = 0.95;
/** Top speeds, metres a second: forward, reverse; on foot walking and running. */
const TOP_BACK = 9;
const WALK = 4.5;
const RUN = 13;
/** Planes: take-off speed, top speeds (airliner, light aircraft), cruising height (metres). Far
 * faster than real ones (a jet tops out at 100,000 km/h) so a continent goes by in minutes. */
const LIFT = 52;
const TOP_JET = 100000 / 3.6;
const TOP_LIGHT = 7200 / 3.6;
/** The speeds the number keys set a plane to hold (km/h): 1 the slowest, 0 the fastest. */
export const CRUISE_KMH = [500, 1000, 3000, 5000, 10000, 20000, 35000, 50000, 75000, 100000];
const CRUISE = 320;
/** The faster a plane goes, the higher it flies (metres up per metre a second past 150). */
const CLIMB_PER_SPEED = 4;
/** How far the player can zoom the game's camera out and in. */
const ZOOM_MIN = 6;
const ZOOM_MAX = 21;
/** Mercator y of about 80° north (1 − it, 80° south): as far as a plane goes. */
const POLE_Y = 0.11;
/** No higher than this, however fast (metres). */
const CEILING = 40000;
/** Within this many metres of a job's marker, slow enough, the parcel changes hands. */
const REACH = 14;
/** The side of a turf square (metres): a gang holds blocks of two by two. */
const TURF = 600;
/** The most stars. */
export const MAX_HEAT = 6;
/** By stars: police cars, SWAT vans, army trucks, helicopters. */
const FORCE: [number, number, number, number][] = [
  [0, 0, 0, 0],
  [1, 0, 0, 0],
  [3, 0, 0, 0],
  [4, 0, 0, 1],
  [5, 1, 0, 1],
  [5, 3, 0, 2],
  [4, 3, 3, 2],
];
const HP: Record<UnitKind, number> = { police: 140, swat: 260, army: 420, gang: 120 };

const KEYS = new Set([
  "w",
  "a",
  "s",
  "d",
  "arrowup",
  "arrowdown",
  "arrowleft",
  "arrowright",
  " ",
  "shift",
  "f",
  "enter",
  "escape",
  "g",
  "-",
  "_",
  "=",
  "+",
  "z",
  ..."1234567890",
]);

const mPerUnit = (y: number) => kmPerUnit(yToLat(y)) * 1000;
const turn = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
const rand = (a: number, b: number) => a + Math.random() * (b - a);
function hash(i: number, j: number, seed: number) {
  let h = (Math.imul(i, 374761393) + Math.imul(j, 668265263) + Math.imul(seed, 2246822519)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}
const COMPASS = ["east", "south-east", "south", "south-west", "west", "north-west", "north", "north-east"];

export class Play {
  active = false;
  /** Where the player is (in the car, the plane or on foot), heading (radians, 0 east, clockwise). */
  x = 0;
  y = 0;
  a = 0;
  /** Velocity, metres a second (east, south). */
  vx = 0;
  vy = 0;
  vehicle: "car" | "plane" | null = "car";
  /** The car's colour (an index into the traffic's liveries), the plane's size; what it can still take. */
  look = 0;
  /** What kind of road vehicle (VEHICLE) the player drives. */
  ride: number = VEHICLE.Car;
  big = false;
  /** The speed a plane holds (metres a second), set with the number keys; W or S take over again. */
  cruise: number | null = null;
  health = 100;
  /** The player's own health. */
  hp = 100;
  /** Metres up, flying. */
  alt = 0;
  /** The car left standing when the player got out. */
  parked: { x: number; y: number; a: number; look: number; ride: number; health: number } | null = null;
  cash = 0;
  /** 0 – 6: how hard the police are looking. */
  heat = 0;
  units: Unit[] = [];
  air: Air[] = [];
  peds: Ped[] = [];
  shots: Shot[] = [];
  booms: Boom[] = [];
  pickups: Pickup[] = [];
  planes: Parked[] = [];
  /** Paint shops near by (a fresh coat loses the police). */
  shops: { x: number; y: number }[] = [];
  /** How each gang sees the player: below zero they fight. */
  respect = [0, 0, 0];
  job: Job | null = null;
  /** Where the police last saw the player, and for how long they have not. */
  lastX = 0;
  lastY = 0;
  unseen = 0;
  /** Game time, seconds. */
  t = 0;
  /** A jolt of the camera after a crash (0 – 1, dies away). */
  shake = 0;
  /** Called when the player leaves the game (Esc or G). */
  onExit: () => void = () => {};

  private keys = new Set<string>();
  private message = "";
  private messageUntil = 0;
  private seenFor = 0;
  private bustFor = 0;
  private nextJobAt = 0;
  private nextUnitAt = 0;
  private nextAirAt = 0;
  private nextBlockAt = 0;
  private nextPedAt = 0;
  private nextGangAt = 0;
  private nextPickupAt = 0;
  private hitAt = -10;
  private witnessAt = -10;
  private fireAt = 0;
  private snapAt = 0;
  private turfWas = -2;
  private hangouts = new Map<string, { x: number; y: number; gang: number }>();
  private airportsDone = new Set<string>();
  /** Set while the player's own vehicle blows up (its blast must not set it off again). */
  private exploding = false;
  private shopCells = new Set<string>();
  /** Metres a Mercator unit, fixed for the session so the turf squares stay put. */
  private mRef = 1;

  constructor(private world: PlayWorld) {}

  get onFoot() {
    return this.vehicle === null && !this.riding;
  }

  /** Riding a train, metro, tram or bus as a passenger (and getting off at the next stop). */
  riding: { ref: object; what: string; alight: boolean } | null = null;

  /** The ride standing near enough to get on, if any. */
  private rideNear() {
    let best: Ride | null = null;
    for (const r of this.world.transit(this.x, this.y, 70))
      if (r.standing && r.d <= r.reach && (!best || r.d < best.d)) best = r;
    return best;
  }

  /** Ride along: where the ride is, the player is; off at the stop once asked. */
  private rideStep(s: number) {
    const r = this.riding!;
    const at = this.world.rideAt(r.ref);
    if (!at) return this.getOff("The ride ends here");
    const m = mPerUnit(this.y);
    this.vx = (wrapDx(at.x - this.x) * m) / s;
    this.vy = ((at.y - this.y) * m) / s;
    this.x = at.x;
    this.y = at.y;
    this.a = at.a;
    if (r.alight && at.standing) this.getOff(`Off the ${r.what}`);
  }

  private getOff(message: string) {
    this.riding = null;
    this.vx = this.vy = 0;
    // Out onto the platform or pavement beside it, if there is room
    for (const side of [1, -1]) {
      const [x, y] = this.off(this.x, this.y, this.a + (side * Math.PI) / 2, 4);
      if (!this.world.solidAt(x, y)) {
        this.x = x;
        this.y = y;
        break;
      }
    }
    this.say(message, 2);
  }

  get flying() {
    return this.vehicle === "plane" && this.alt > 0.5;
  }

  /**
   * The zoom the player chose with the wheel (or + and -), held whatever the speed, from the whole
   * region down to the kerb stones; null while the camera picks its own (Z goes back to that).
   */
  zoomHold: number | null = null;
  /** The camera's zoom now (the map keeps it up to date), for the wheel to start from. */
  camZoom = 18.9;

  /** Start at a Mercator point: in a car on the nearest street, or in a jet high above it. */
  start(x: number, y: number, inPlane = false) {
    const spot = this.world.roadNear(x, y, 400);
    this.x = spot ? spot.x : x;
    this.y = spot ? spot.y : y;
    this.a = spot ? Math.atan2(spot.dy, spot.dx) : 0;
    this.vx = this.vy = 0;
    this.vehicle = "car";
    this.riding = null;
    this.ride = VEHICLE.Car;
    this.look = Math.floor(Math.random() * 8);
    this.health = 100;
    this.hp = 100;
    this.alt = 0;
    this.parked = null;
    this.heat = 0;
    this.units = [];
    this.air = [];
    this.peds = [];
    this.shots = [];
    this.booms = [];
    this.pickups = [];
    this.planes = [];
    this.shops = [];
    this.respect = [0, 0, 0];
    this.hangouts.clear();
    this.airportsDone.clear();
    this.shopCells.clear();
    this.job = null;
    this.t = 0;
    // Every timer counts from the new start (a second game in the same page would otherwise wait
    // out the first game's clock before anything spawned, fired or snapped to a street)
    this.fireAt = this.snapAt = this.nextUnitAt = this.nextAirAt = this.nextPedAt = 0;
    this.nextGangAt = this.nextPickupAt = this.nextBlockAt = 0;
    this.hitAt = this.witnessAt = -10;
    this.bustFor = 0;
    this.cruise = null;
    this.unseen = 0;
    this.seenFor = 0;
    this.turfWas = -2;
    this.mRef = mPerUnit(this.y);
    this.nextJobAt = 2;
    this.keys.clear();
    this.zoomHold = null;
    this.active = true;
    if (inPlane) {
      // Straight into the air: a jet at cruising height, heading east
      Object.assign(this, { vehicle: "plane", big: true, alt: CRUISE * 0.8, a: 0, x, y, look: 0 });
      this.vx = 120;
      this.say("Flying! A and D to turn, W faster or 1 to 0 for a speed, Space to come down (open ground to land)");
    } else this.say("WASD or arrows to drive, Space to slide, F to get out");
    window.addEventListener("keydown", this.onKey, true);
    window.addEventListener("keyup", this.onKey, true);
    window.addEventListener("blur", this.onBlur);
    window.addEventListener("wheel", this.onWheel, { capture: true, passive: false });
  }

  stop() {
    if (!this.active) return;
    this.active = false;
    this.riding = null;
    this.units = [];
    this.air = [];
    this.peds = [];
    this.shots = [];
    this.keys.clear();
    window.removeEventListener("keydown", this.onKey, true);
    window.removeEventListener("keyup", this.onKey, true);
    window.removeEventListener("blur", this.onBlur);
    window.removeEventListener("wheel", this.onWheel, true);
  }

  /** The keys of the game are the game's while it runs: the map's own shortcuts never see them. */
  private onKey = (e: KeyboardEvent) => {
    const el = e.target as HTMLElement | null;
    if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable)) return;
    const k = e.key.toLowerCase();
    // A key let go always counts, modifiers or not (else W stays down after Ctrl was pressed)
    if (e.type === "keyup") {
      if (this.keys.delete(k)) e.stopImmediatePropagation();
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (!KEYS.has(k)) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (e.repeat) return;
    this.keys.add(k);
    if (k === "escape" || k === "g") {
      this.stop();
      this.onExit();
    } else if (k === "f" || k === "enter") this.door();
    else if (k === "-" || k === "_") this.zoomBy(-0.5);
    else if (k === "=" || k === "+") this.zoomBy(0.5);
    else if (k === "z") {
      this.zoomHold = null;
      this.say("Zoom: the camera picks it again", 2);
    } else if (k >= "0" && k <= "9") this.setCruise(CRUISE_KMH[(Number(k) + 9) % 10]);
  };

  /** Fly at this speed (km/h), as far as the plane can go, until W or S. */
  setCruise(kmh: number) {
    if (!this.flying) return this.say("Take off first: the number keys set a speed in the air", 2);
    const top = (this.big ? TOP_JET : TOP_LIGHT) * 3.6;
    this.cruise = Math.min(kmh, top) / 3.6;
    this.say(`Holding ${Math.round(Math.min(kmh, top)).toLocaleString("en")} km/h (W or S to take over)`, 2);
  }

  private onBlur = () => this.keys.clear();

  /** Zoom out (a minus) or in, from where the camera is now: out to the whole region, in to the kerb stones. */
  zoomBy(d: number) {
    this.zoomHold = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, (this.zoomHold ?? this.camZoom) + d));
  }

  /** The mouse wheel zooms the game's camera, not the map underneath. */
  onWheel = (e: WheelEvent) => {
    if (!this.active) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    this.zoomBy(e.deltaY > 0 ? -0.35 : 0.35);
  };

  private say(text: string, seconds = 4) {
    this.message = text;
    this.messageUntil = this.t + seconds;
  }

  get speed() {
    return Math.hypot(this.vx, this.vy);
  }

  /** Metres from the player to a point, east and south. */
  private toward(x: number, y: number) {
    const m = mPerUnit(this.y);
    return [wrapDx(x - this.x) * m, (y - this.y) * m] as const;
  }

  private dist(x: number, y: number) {
    const [dx, dy] = this.toward(x, y);
    return Math.hypot(dx, dy);
  }

  /** A Mercator point `d` metres from (x, y) at heading `a`. */
  private off(x: number, y: number, a: number, d: number) {
    const m = mPerUnit(y);
    return [x + (Math.cos(a) * d) / m, y + (Math.sin(a) * d) / m] as const;
  }

  /** Whether nothing built stands between two points (looked at every 6 m). */
  private sight(x0: number, y0: number, x1: number, y1: number) {
    const m = mPerUnit(y0);
    const dx = wrapDx(x1 - x0);
    const dy = y1 - y0;
    const n = Math.min(30, Math.ceil((Math.hypot(dx, dy) * m) / 6));
    for (let i = 1; i < n; i++) if (this.world.buildingAt(x0 + (dx * i) / n, y0 + (dy * i) / n)) return false;
    return true;
  }

  // -------------------------------------------------------------------------------------------
  // Getting in and out
  // -------------------------------------------------------------------------------------------

  /** Get out, back into the car left standing, into a plane at an airport, or into the car nearest by. */
  private door() {
    if (this.riding) {
      const at = this.world.rideAt(this.riding.ref);
      if (!at || at.standing) return this.getOff(`Off the ${this.riding.what}`);
      this.riding.alight = true;
      return this.say("Getting off at the next stop", 2);
    }
    if (this.vehicle === "plane") {
      if (this.alt > 0.5 || this.speed > 3) return this.say("Land and stop to get out", 2);
      this.planes.push({ x: this.x, y: this.y, a: this.a, look: this.look, big: this.big, health: this.health });
      this.vehicle = null;
      const [x, y] = this.off(this.x, this.y, this.a + Math.PI / 2, this.big ? 8 : 4);
      if (!this.world.solidAt(x, y)) [this.x, this.y] = [x, y];
      this.vx = this.vy = 0;
      return;
    }
    if (this.vehicle === "car") {
      if (this.speed > 4) return this.say("Slow down to get out", 2);
      this.parked = { x: this.x, y: this.y, a: this.a, look: this.look, ride: this.ride, health: this.health };
      // Out of the driver's door, if there is room
      for (const s of [-1, 1]) {
        const [x, y] = this.off(this.x, this.y, this.a + (s * Math.PI) / 2, 2);
        if (!this.world.solidAt(x, y)) {
          this.x = x;
          this.y = y;
          break;
        }
      }
      this.vehicle = null;
      this.vx = this.vy = 0;
      return;
    }
    const p = this.parked;
    if (p && p.health > 0 && this.dist(p.x, p.y) < 2 + VEHICLE_SIZE[p.ride][0] / 2) {
      Object.assign(this, { x: p.x, y: p.y, a: p.a, look: p.look, ride: p.ride, health: p.health, vehicle: "car" });
      this.parked = null;
      return;
    }
    // A train, metro, tram or bus standing at its stop: on board
    const ride = this.rideNear();
    if (ride) {
      this.riding = { ref: ride.ref, what: ride.what, alight: false };
      return this.say(`On the ${ride.what}: F to get off at the next stop`, 3);
    }
    // A plane: walk up to it
    for (const pl of this.planes) {
      if (this.dist(pl.x, pl.y) > (pl.big ? 16 : 7) || pl.health <= 0) continue;
      this.planes = this.planes.filter((q) => q !== pl);
      Object.assign(this, { x: pl.x, y: pl.y, a: pl.a, look: pl.look, big: pl.big, health: pl.health });
      this.vehicle = "plane";
      this.alt = 0;
      this.vx = this.vy = 0;
      this.a = this.openRun(this.x, this.y, this.a);
      this.raise(3, "Plane stolen! W to speed up, take off past 190 km/h", true);
      return;
    }
    let best: TrafficCar | null = null;
    let bestD = 5;
    for (const c of this.world.traffic(this.x, this.y, 14)) {
      const [dx, dy] = this.toward(c.x, c.y);
      // Long ones (lorries, buses) are reached anywhere along their side
      const d = Math.hypot(dx, dy) - VEHICLE_SIZE[c.vt][0] / 2 + 2.25;
      if (d < bestD) {
        bestD = d;
        best = c;
      }
    }
    if (!best) return this.say("No car close enough: walk up to one", 2);
    this.world.take(best.ref);
    Object.assign(this, { x: best.x, y: best.y, a: Math.atan2(best.hy, best.hx), look: best.look, health: 100 });
    this.vehicle = "car";
    this.ride = best.vt;
    this.vx = this.vy = 0;
    const what = VEHICLE_NAMES[best.vt] ?? "Car";
    if (this.heat < 2) this.raise(1, `${what} taken: the police are looking`);
  }

  /** Of sixteen headings from (x, y), the one with the longest clear run of open ground (a runway). */
  private openRun(x: number, y: number, a0: number) {
    let best = a0;
    let bestRun = -1;
    for (let i = 0; i < 16; i++) {
      const a = a0 + (i * Math.PI) / 8;
      let run = 0;
      while (run < 1200) {
        const [px, py] = this.off(x, y, a, run + 20);
        if (this.carHits(px, py, a, 10, 6)) break;
        run += 20;
      }
      if (run > bestRun) [bestRun, best] = [run, a];
    }
    return best;
  }

  /**
   * More heat. `force` sets at least that many stars; otherwise up by one, and seen: the police
   * know where the player is.
   */
  private raise(by: number, why: string, force = false) {
    const was = this.heat;
    this.heat = Math.min(MAX_HEAT, force ? Math.max(this.heat, by) : this.heat + by);
    this.lastX = this.x;
    this.lastY = this.y;
    this.unseen = 0;
    if (this.heat > was) this.say(why, 3);
  }

  /** Whether a car at (x, y) turned to `a` touches anything solid. */
  private carHits(x: number, y: number, a: number, hl = HALF_L, hw = HALF_W) {
    const m = mPerUnit(y);
    const fx = Math.cos(a) / m;
    const fy = Math.sin(a) / m;
    for (const [l, w] of [
      [hl, hw],
      [hl, -hw],
      [-hl, hw],
      [-hl, -hw],
      [hl, 0],
    ])
      if (this.world.solidAt(x + fx * l - fy * w, y + fy * l + fx * w)) return true;
    return false;
  }

  // -------------------------------------------------------------------------------------------
  // The step
  // -------------------------------------------------------------------------------------------

  /** One step of the game, `dt` milliseconds. */
  update(dt: number) {
    if (!this.active) return;
    const s = Math.min(0.05, dt / 1000);
    this.t += s;
    this.shake = Math.max(0, this.shake - s * 2.5);
    const k = (...names: string[]) => names.some((n) => this.keys.has(n));
    const up = k("w", "arrowup");
    const down = k("s", "arrowdown");
    const left = k("a", "arrowleft");
    const right = k("d", "arrowright");
    const m = mPerUnit(this.y);

    if (this.riding) this.rideStep(s);
    else if (this.vehicle === null) {
      let ix = (right ? 1 : 0) - (left ? 1 : 0);
      let iy = (down ? 1 : 0) - (up ? 1 : 0);
      const len = Math.hypot(ix, iy);
      if (len) {
        ix /= len;
        iy /= len;
        this.a = Math.atan2(iy, ix);
      }
      const v = k("shift") ? RUN : WALK;
      this.vx = ix * v;
      this.vy = iy * v;
      const nx = this.x + (this.vx * s) / m;
      const ny = this.y + (this.vy * s) / m;
      if (!this.world.solidAt(nx, ny)) {
        this.x = nx;
        this.y = ny;
      } else if (!this.world.solidAt(nx, this.y)) this.x = nx;
      else if (!this.world.solidAt(this.x, ny)) this.y = ny;
      if (k(" ")) this.shoot();
    } else if (this.vehicle === "car") this.drive(s, up, down, left, right, k(" "), m);
    else this.fly(s, up, down, left, right, k(" "), m);

    this.pedStep(s);
    this.gangStep();
    this.policeStep(s);
    this.airStep(s);
    this.shotStep(s);
    this.worldStep();
    this.jobStep(s);
    if (this.hp <= 0) this.knockedOut();
  }

  /** Half the length and width of what the player drives. */
  get rideHalf(): [number, number] {
    const [L, B] = VEHICLE_SIZE[this.ride];
    return [L / 2, B / 2];
  }

  private drive(s: number, up: boolean, down: boolean, left: boolean, right: boolean, brake: boolean, m: number) {
    const h = HANDLING[this.ride];
    const [hl, hw] = this.rideHalf;
    let fx = Math.cos(this.a);
    let fy = Math.sin(this.a);
    // Speed along the car and across it (the slide)
    let f = this.vx * fx + this.vy * fy;
    let l = -this.vx * fy + this.vy * fx;
    if (up) f += (f < 0 ? 16 : h.accel) * s;
    if (down) f -= (f > 0 ? 16 : 5) * s;
    if (!up && !down) f -= Math.sign(f) * Math.min(Math.abs(f), (1.5 + Math.abs(f) * 0.18) * s);
    if (brake) f -= Math.sign(f) * Math.min(Math.abs(f), 8 * s);
    f = Math.max(-TOP_BACK, Math.min(h.top, f));
    // Tyres grip and kill the slide; on the handbrake they let go
    l *= Math.exp(-(brake ? 1.1 : 9) * s);
    const steer = (right ? 1 : 0) - (left ? 1 : 0);
    const grip = Math.min(1, Math.abs(f) / 4) * (1 - 0.5 * Math.min(1, Math.abs(f) / h.top));
    this.a += steer * h.steer * grip * (brake ? 1.6 : 1) * Math.sign(f || 1) * s;
    fx = Math.cos(this.a);
    fy = Math.sin(this.a);
    this.vx = f * fx - l * fy;
    this.vy = f * fy + l * fx;
    const nx = this.x + (this.vx * s) / m;
    const ny = this.y + (this.vy * s) / m;
    if (!this.carHits(nx, ny, this.a, hl, hw)) {
      this.x = nx;
      this.y = ny;
    } else this.crash(this.speed, 0.3);

    // The traffic: what the car runs into stops, the car bounces off it (a lorry hardly notices)
    for (const c of this.world.traffic(this.x, this.y, 8 + hl * 2)) {
      const [dx, dy] = this.toward(c.x, c.y);
      if (Math.hypot(dx, dy) > 1.35 + hl + VEHICLE_SIZE[c.vt][0] / 2 - 2.25) continue;
      const v = this.speed;
      this.world.stun(c.ref, 3500);
      // Pushed apart so they don't stay locked together
      const d = Math.max(0.5, Math.hypot(dx, dy));
      this.x -= (dx / d) * (0.6 / m);
      this.y -= (dy / d) * (0.6 / m);
      if (v > 2) this.crash(v, 0.45);
      if (v > 9 && this.t - this.hitAt > 2) {
        this.hitAt = this.t;
        if (this.heat < 1) this.raise(1, "Reckless driving: the police noticed");
      }
    }
    this.runOver(hl);
  }

  /** Flying (or taxiing) a plane: throttle, turn; up past take-off speed, Space to come down. */
  private fly(s: number, up: boolean, down: boolean, left: boolean, right: boolean, dive: boolean, m: number) {
    const top = this.big ? TOP_JET : TOP_LIGHT;
    const lift = this.big ? LIFT : LIFT * 0.6;
    let f = this.speed;
    // The number keys set a speed to hold, in the air: towards it as if on W or S
    if (up || down || this.alt <= 0.5) this.cruise = null;
    else if (this.cruise !== null) {
      const c = this.cruise;
      if (f < c) f = Math.min(c, f + ((this.big ? 9 : 7) + f * 0.3) * s);
      else f = Math.max(c, f - (6 + f * 0.4) * s);
    }
    // Speed builds on itself, and comes off the same way, so full speed and back take seconds
    if (up) f += ((this.big ? 9 : 7) + (this.alt > 0.5 ? f * 0.3 : 0)) * s;
    if (down) f -= (this.alt > 0.5 ? 6 + f * 0.4 : 12) * s;
    if (!up && !down && this.alt <= 0.5) f -= Math.min(f, 2.5 * s);
    // In the air it never drops below a stall
    f = Math.max(this.alt > 0.5 ? lift * 0.8 : 0, Math.min(top, f));
    const steer = (right ? 1 : 0) - (left ? 1 : 0);
    const rate = this.alt > 0.5 ? 0.55 : 0.6 * Math.min(1, f / 6);
    this.a += steer * rate * s;
    this.vx = Math.cos(this.a) * f;
    this.vy = Math.sin(this.a) * f;
    const nx = this.x + (this.vx * s) / m;
    const ny = this.y + (this.vy * s) / m;
    if (this.alt > 0.5) {
      // The map ends about 80° north and south: the plane turns back there rather than fly off it
      if ((ny < POLE_Y && Math.sin(this.a) < 0) || (ny > 1 - POLE_Y && Math.sin(this.a) > 0)) {
        this.a = -this.a;
        this.say("The edge of the map: turning back", 2);
        return;
      }
      // Climb to cruising height while fast enough; Space (or too slow) brings it down
      // (higher when faster, so the view takes in more of the ground going by)
      const cruise = Math.min(CEILING, CRUISE + Math.max(0, f - 150) * CLIMB_PER_SPEED);
      const climb = dive
        ? -Math.max(14, this.alt * 0.5)
        : f <= lift
          ? -6
          : this.alt < cruise
            ? Math.min(14 + f * 0.6, (f - lift) * 0.6)
            : -Math.min(this.alt - cruise, 14 + (this.alt - cruise) * 0.4);
      this.alt = Math.max(0, this.alt + climb * s);
      this.x = nx;
      this.y = ny;
      if (this.alt <= 0.5) {
        // Down: a landing needs open ground and not too much speed
        const hl = this.big ? 18 : 4;
        if (f > (this.big ? 75 : 45) || this.carHits(this.x, this.y, this.a, hl, hl * 0.3)) this.planeCrash();
        else this.say("Landed. Slow down and press F to get out", 3);
      }
      return;
    }
    // On the ground: taxi; past take-off speed, lift off
    const hl = this.big ? 18 : 4;
    if (this.carHits(nx, ny, this.a, hl, this.big ? 2 : 1)) {
      if (f > 25) return this.planeCrash();
      this.vx = this.vy = 0;
      return;
    }
    this.x = nx;
    this.y = ny;
    if (f > lift && up) {
      this.alt = 1;
      this.say("Airborne! A and D to turn, Space to come down", 3);
    }
    this.runOver(this.big ? 10 : 3);
  }

  private planeCrash() {
    this.boom(this.x, this.y);
    this.vehicle = null;
    this.alt = 0;
    this.cruise = null;
    this.vx = this.vy = 0;
    this.hp -= 45;
    this.shake = 1;
    this.toSafeGround();
    this.say("Crashed the plane!", 3);
  }

  /** Down in the sea or inside a building (a crash, a knockout): out onto the nearest street. */
  private toSafeGround() {
    if (!this.world.solidAt(this.x, this.y)) return;
    const spot = this.world.roadNear(this.x, this.y, 5000);
    if (spot) [this.x, this.y] = [spot.x, spot.y];
  }

  /** People the car (or plane) runs into are knocked over. */
  private runOver(r: number) {
    const v = this.speed;
    if (v < 3) return;
    for (const p of this.peds) {
      if (p.state === "down" || p.state === "out") continue;
      if (this.dist(p.x, p.y) > r) continue;
      this.hurt(p, v * 5);
      if (p.gang < 0) this.witness("You ran someone over");
    }
  }

  /** Hit something at `v` m/s: bounce back, dent the car, shake the view. */
  private crash(v: number, bounce: number) {
    this.vx *= -bounce;
    this.vy *= -bounce;
    if (v > 4) {
      const tough = this.vehicle === "car" ? HANDLING[this.ride].tough : 1;
      // (capped, so one wall at full speed hurts but doesn't end the car)
      this.health = Math.max(0, this.health - Math.min(40, (v - 4) * 1.6) / tough);
      this.shake = Math.min(1, v / 18);
    }
    if (this.health <= 0 && this.vehicle === "car") this.wreck();
  }

  /** The car is done for: it goes up, the player gets out with a few bruises. */
  private wreck() {
    this.parked = null;
    this.boom(this.x, this.y);
    const [x, y] = this.off(this.x, this.y, this.a + Math.PI / 2, 3);
    if (!this.world.solidAt(x, y)) [this.x, this.y] = [x, y];
    this.vehicle = null;
    this.vx = this.vy = 0;
    this.toSafeGround();
    this.hp -= 20;
    this.say("Wrecked! Walk up to a car and press F", 4);
  }

  private boom(x: number, y: number) {
    this.booms.push({ x, y, t: this.t });
    this.shake = Math.max(this.shake, Math.max(0, 1 - this.dist(x, y) / 120));
    // Everything close by is caught in it
    const m = mPerUnit(y);
    const near = (px: number, py: number) => Math.hypot(wrapDx(px - x) * m, (py - y) * m);
    const d = near(this.x, this.y);
    if (d < 8 && !this.flying && !this.exploding) {
      if (this.vehicle) {
        this.health -= 50 * (1 - d / 8);
        // Blown up with it (once: wreck and planeCrash set off a blast of their own)
        if (this.health <= 0) {
          this.exploding = true;
          if (this.vehicle === "car") this.wreck();
          else this.planeCrash();
          this.exploding = false;
        }
      } else this.hp -= 45 * (1 - d / 8);
    }
    for (const p of this.peds) {
      const q = near(p.x, p.y);
      if (q < 9) this.hurt(p, 120 * (1 - q / 9));
      else if (q < 40 && p.state !== "down" && p.state !== "out" && p.gang < 0) this.scare(p, x, y);
    }
    for (const u of this.units) {
      const q = near(u.x, u.y);
      if (q < 8 && q > 0.5) u.hp -= 80 * (1 - q / 8);
    }
  }

  private knockedOut() {
    const fee = Math.min(this.cash, 100 + Math.round(this.cash * 0.1));
    this.cash -= fee;
    this.hp = 100;
    this.heat = 0;
    this.units = [];
    this.air = [];
    this.shots = [];
    if (this.vehicle === "plane") this.alt = 0;
    this.vehicle = null;
    this.cruise = null;
    this.vx = this.vy = 0;
    this.toSafeGround();
    this.say(`Knocked out! Patched up at the hospital for $${fee}`, 5);
  }

  // -------------------------------------------------------------------------------------------
  // Shooting
  // -------------------------------------------------------------------------------------------

  /** The player's pistol: at whatever hostile is in front, close enough, or straight ahead. */
  private shoot() {
    if (this.t < this.fireAt) return;
    this.fireAt = this.t + 0.24;
    let aim = this.a;
    let best = 34;
    const consider = (x: number, y: number) => {
      const [dx, dy] = this.toward(x, y);
      const d = Math.hypot(dx, dy);
      const a = Math.atan2(dy, dx);
      if (d < best && Math.abs(turn(a - this.a)) < 0.7 && this.sight(this.x, this.y, x, y)) {
        best = d;
        aim = a;
      }
    };
    for (const p of this.peds) if (p.gang >= 0 && p.state !== "down" && p.state !== "out") consider(p.x, p.y);
    for (const u of this.units) consider(u.x, u.y);
    for (const h of this.air) if (h.kind === "heli") consider(h.x, h.y);
    this.fire(this.x, this.y, aim + rand(-0.04, 0.04), "player", 34);
    // Gunfire scatters the passers-by; the police hear it
    for (const p of this.peds) if (p.gang < 0 && this.dist(p.x, p.y) < 45) this.scare(p, this.x, this.y);
    if (this.units.some((u) => u.kind !== "gang" && this.dist(u.x, u.y) < 120))
      this.witness("Shots fired near the police");
  }

  private fire(x: number, y: number, a: number, from: Shot["from"], dmg: number) {
    const m = mPerUnit(y);
    const [sx, sy] = [x + (Math.cos(a) * 1.4) / m, y + (Math.sin(a) * 1.4) / m];
    this.shots.push({ x: sx, y: sy, vx: Math.cos(a) * 160, vy: Math.sin(a) * 160, life: 0.45, from, dmg });
  }

  /** A crime someone saw: a star (or more) if there are not two already, the police know where. */
  private witness(why: string) {
    if (this.t - this.witnessAt < 3) return;
    this.witnessAt = this.t;
    if (this.heat < 2) this.raise(1, why);
    else {
      this.lastX = this.x;
      this.lastY = this.y;
    }
  }

  private shotStep(s: number) {
    const m = mPerUnit(this.y);
    for (const b of this.shots) {
      const steps = 3;
      for (let i = 0; i < steps && b.life > 0; i++) {
        b.x += (b.vx * s) / steps / m;
        b.y += (b.vy * s) / steps / m;
        if (this.world.buildingAt(b.x, b.y)) {
          b.life = 0;
          break;
        }
        if (b.from === "player") {
          for (const p of this.peds) {
            if (p.state === "down" || p.state === "out" || this.distP(b, p) > 0.9) continue;
            this.hurt(p, b.dmg);
            if (p.gang < 0) this.witness("You shot at people");
            b.life = 0;
            break;
          }
          if (!b.life) break;
          for (const u of this.units) {
            if (this.distP(b, u) > 2.4) continue;
            this.damage(u, b.dmg);
            b.life = 0;
            break;
          }
          if (!b.life) break;
          for (const h of this.air) {
            if (h.kind !== "heli" || this.distP(b, h) > 5) continue;
            h.hp -= b.dmg;
            if (this.t - this.hitAt > 4) {
              this.hitAt = this.t;
              this.raise(1, "You shot at the helicopter!");
            }
            b.life = 0;
            break;
          }
        } else {
          // At the player (from the air only a plane in the air is hit, and only by a jet)
          if ((b.from === "jet") !== this.flying) continue;
          const r = this.vehicle ? (this.vehicle === "plane" ? (this.big ? 14 : 5) : 2.4) : 0.9;
          if (this.distP(b, this) > r) continue;
          if (this.vehicle) {
            this.health -= b.dmg * 0.8;
            if (this.health <= 0 && this.vehicle === "car") this.wreck();
            else if (this.health <= 0) this.planeCrash();
          } else this.hp -= b.dmg;
          b.life = 0;
        }
      }
      b.life -= s;
    }
    this.shots = this.shots.filter((b) => b.life > 0);
  }

  private distP(a: { x: number; y: number }, b: { x: number; y: number }) {
    const m = mPerUnit(a.y);
    return Math.hypot(wrapDx(a.x - b.x) * m, (a.y - b.y) * m);
  }

  // -------------------------------------------------------------------------------------------
  // People and gangs
  // -------------------------------------------------------------------------------------------

  /** Knocked over (and up again in a while), or out for good; gang members drop their cash. */
  private hurt(p: Ped, dmg: number) {
    p.hp -= dmg;
    if (p.gang >= 0) {
      if (this.respect[p.gang] >= 0) this.say(`The ${GANGS[p.gang].name} want you dead`, 3);
      this.respect[p.gang] = Math.min(this.respect[p.gang], 0) - 20;
    }
    if (p.hp <= 0) {
      p.state = "out";
      p.until = this.t + 25;
      if (p.gang >= 0) {
        this.pickups.push({ x: p.x, y: p.y, kind: "cash", value: Math.round(rand(15, 60)), until: this.t + 30 });
        const j = this.job;
        if (j && j.kind === "hit" && p.gang === j.target) {
          j.left--;
          if (j.left > 0) this.say(`${j.left} more to go`, 2);
        }
      }
    } else {
      p.state = "down";
      p.until = this.t + 4;
    }
  }

  private scare(p: Ped, x: number, y: number) {
    if (p.state === "down" || p.state === "out" || p.state === "fight") return;
    p.a = Math.atan2(p.y - y, wrapDx(p.x - x)) + rand(-0.4, 0.4);
    p.state = "flee";
    p.until = this.t + rand(5, 9);
  }

  /** A spot on the pavement beside the nearest street, or null. */
  private pavement(x: number, y: number, reach: number) {
    const r = this.world.roadNear(x, y, reach);
    if (!r) return null;
    const side = Math.random() < 0.5 ? 1 : -1;
    for (const k of [side, -side]) {
      const w = rand(5, 7.5);
      const m = mPerUnit(r.y);
      const px = r.x - (r.dy * k * w) / m;
      const py = r.y + (r.dx * k * w) / m;
      if (!this.world.solidAt(px, py))
        return { x: px, y: py, a: Math.atan2(r.dy, r.dx) + (Math.random() < 0.5 ? Math.PI : 0) };
    }
    return null;
  }

  private newPed(x: number, y: number, a: number, gang: number, cell: string | null): Ped {
    return {
      x,
      y,
      a,
      look: Math.floor(Math.random() * 1000),
      gang,
      state: gang >= 0 ? "idle" : "walk",
      until: this.t + rand(2, 6),
      hp: gang >= 0 ? 90 : 60,
      fireAt: 0,
      hx: x,
      hy: y,
      cell,
      step: 0,
    };
  }

  private pedStep(s: number) {
    const m = mPerUnit(this.y);
    // Passers-by come and go round the player (not when far up in a plane)
    const want = this.flying && this.alt > 60 ? 0 : 28;
    const civ = this.peds.filter((p) => p.gang < 0).length;
    if (civ < want && this.t >= this.nextPedAt) {
      this.nextPedAt = this.t + 0.25;
      const a = rand(0, Math.PI * 2);
      const [x, y] = this.off(this.x, this.y, a, rand(40, 150));
      const spot = this.pavement(x, y, 60);
      if (spot) this.peds.push(this.newPed(spot.x, spot.y, spot.a, -1, null));
    }
    const fast = this.vehicle && this.speed > 14 ? 1 : 0;
    for (const p of this.peds) {
      const d = this.dist(p.x, p.y);
      if (p.state === "out") continue;
      if (p.state === "down") {
        if (this.t > p.until) {
          p.state = p.gang >= 0 ? (this.respect[p.gang] < 0 ? "fight" : "idle") : "flee";
          p.until = this.t + 6;
          p.a = Math.atan2(p.y - this.y, wrapDx(p.x - this.x));
        }
        continue;
      }
      // A car racing at them: out of the way
      if (fast && p.gang < 0 && d < 14 && p.state !== "flee") this.scare(p, this.x, this.y);
      let v = 0;
      if (p.state === "walk") {
        v = 1.3;
        if (this.t > p.until) {
          p.until = this.t + rand(3, 9);
          if (Math.random() < 0.25) p.a += Math.PI;
          else p.a += rand(-0.3, 0.3);
        }
      } else if (p.state === "flee") {
        v = 4.2;
        if (this.t > p.until) {
          p.state = p.gang >= 0 ? "idle" : "walk";
          p.until = this.t + 4;
        }
      } else if (p.state === "idle") {
        // Hanging about the hangout, now and then a few steps
        const [hx, hy] = [wrapDx(p.hx - p.x) * m, (p.hy - p.y) * m];
        if (Math.hypot(hx, hy) > 5) {
          p.a = Math.atan2(hy, hx);
          v = 1.2;
        } else if (this.t > p.until) {
          p.until = this.t + rand(2, 6);
          p.a = rand(0, Math.PI * 2);
        }
      } else if (p.state === "fight") {
        // Face the player and shoot; close in if out of range
        p.a = Math.atan2((this.y - p.y) * m, wrapDx(this.x - p.x) * m);
        if (d > 22) v = 3.4;
        if (d < 40 && this.t > p.fireAt && !this.flying && this.sight(p.x, p.y, this.x, this.y)) {
          p.fireAt = this.t + rand(1.4, 2.6);
          this.fire(p.x, p.y, p.a + rand(-0.2, 0.2), "gang", 4);
        }
        if (d > 90) {
          p.state = "walk";
          p.a += Math.PI;
        }
      }
      if (v) {
        const nx = p.x + (Math.cos(p.a) * v * s) / m;
        const ny = p.y + (Math.sin(p.a) * v * s) / m;
        if (this.world.solidAt(nx, ny)) {
          p.a += Math.PI * rand(0.5, 1.5);
          if (p.state === "walk") p.until = this.t + rand(3, 8);
        } else {
          p.x = nx;
          p.y = ny;
          p.step += v * s;
        }
      }
    }
    // Gone when far, and the fallen after a while
    this.peds = this.peds.filter((p) => {
      if (p.state === "out" && this.t > p.until) return false;
      if (p.cell) return this.hangouts.has(p.cell);
      return this.dist(p.x, p.y) < 230;
    });
  }

  /** The gang of a turf square (by its indices): -1 for nobody's. */
  private turfOf(i: number, j: number) {
    const h = hash(Math.floor(i / 2), Math.floor(j / 2), 7) % 5;
    return h < 3 ? h : -1;
  }

  /** The gang whose turf a point is on, -1 for none. */
  turfAt(x: number, y: number) {
    return this.turfOf(Math.floor((x * this.mRef) / TURF), Math.floor((y * this.mRef) / TURF));
  }

  private gangStep() {
    // Entering a gang's turf
    const turf = this.flying ? -1 : this.turfAt(this.x, this.y);
    if (turf !== this.turfWas) {
      if (turf >= 0 && this.turfWas !== -2)
        this.say(`${GANGS[turf].name} turf${this.respect[turf] < 0 ? ": they are after you" : ""}`, 3);
      this.turfWas = turf;
    }
    if (this.t >= this.nextGangAt) {
      this.nextGangAt = this.t + 1;
      // Hangouts in the turf squares near by: a few members on the pavement; gone again far off
      const ci = Math.floor((this.x * this.mRef) / TURF);
      const cj = Math.floor((this.y * this.mRef) / TURF);
      for (let j = cj - 2; j <= cj + 2; j++)
        for (let i = ci - 2; i <= ci + 2; i++) {
          const key = `${i},${j}`;
          const g = this.turfOf(i, j);
          if (g < 0 || this.hangouts.has(key)) continue;
          const h = hash(i, j, 3);
          const cx = (i + 0.2 + ((h & 255) / 255) * 0.6) * (TURF / this.mRef);
          const cy = (j + 0.2 + (((h >> 8) & 255) / 255) * 0.6) * (TURF / this.mRef);
          if (this.dist(cx, cy) > 420 || this.flying) continue;
          const spot = this.pavement(cx, cy, 160);
          if (!spot) continue;
          this.hangouts.set(key, { x: spot.x, y: spot.y, gang: g });
          const n = 3 + (h % 3);
          for (let k = 0; k < n; k++) {
            const [x, y] = this.off(spot.x, spot.y, rand(0, Math.PI * 2), rand(0.5, 3.5));
            const p = this.newPed(
              this.world.solidAt(x, y) ? spot.x : x,
              this.world.solidAt(x, y) ? spot.y : y,
              rand(0, 6),
              g,
              key
            );
            p.hx = spot.x;
            p.hy = spot.y;
            this.peds.push(p);
          }
        }
      for (const [key, h] of this.hangouts) if (this.dist(h.x, h.y) > 700) this.hangouts.delete(key);
    }
    // Members of a gang at war with the player fight when they see the player
    for (const p of this.peds) {
      if (p.gang < 0 || p.state === "down" || p.state === "out" || p.state === "fight") continue;
      if (this.respect[p.gang] < 0 && this.dist(p.x, p.y) < 55 && this.sight(p.x, p.y, this.x, this.y)) {
        p.state = "fight";
        p.fireAt = this.t + rand(0.3, 1);
      }
    }
  }

  // -------------------------------------------------------------------------------------------
  // The police (and gang cars)
  // -------------------------------------------------------------------------------------------

  private spawnUnit(kind: UnitKind, gang: number, near: { x: number; y: number }, r: number) {
    const a = rand(0, Math.PI * 2);
    const [x, y] = this.off(near.x, near.y, a, r);
    const spot = this.world.roadNear(x, y, 150);
    if (!spot) return null;
    const [dx, dy] = this.toward(spot.x, spot.y);
    const u: Unit = {
      kind,
      gang,
      x: spot.x,
      y: spot.y,
      a: Math.atan2(-dy, -dx),
      v: 0,
      hp: HP[kind],
      stuck: 0,
      detour: 0,
      detourUntil: 0,
      still: false,
      gx: near.x,
      gy: near.y,
      goalAt: this.t + 5,
      fireAt: this.t + rand(1, 3),
    };
    this.units.push(u);
    return u;
  }

  private damage(u: Unit, dmg: number) {
    u.hp -= dmg;
    if (u.kind === "gang") {
      this.respect[u.gang] = Math.min(this.respect[u.gang], 0) - 5;
      return;
    }
    if (this.t - this.hitAt > 5) {
      this.hitAt = this.t;
      this.raise(1, "You attacked the police!");
    }
  }

  private policeStep(s: number) {
    const m = mPerUnit(this.y);
    // Who sees the player: the police keep track of where, and the search starts from there
    let seen = false;
    for (const u of this.units)
      if (u.kind !== "gang" && this.dist(u.x, u.y) < 110 && this.sight(u.x, u.y, this.x, this.y)) seen = true;
    // Helicopters see a good way round them; jets have radar
    // (a jet loses a plane far faster than it is: past about 1,400 km/h it is left behind)
    for (const h of this.air)
      if (this.dist(h.x, h.y) < (h.kind === "jet" ? (this.speed < 400 ? 3000 : 0) : 160)) seen = true;
    if (this.heat > 0) {
      if (seen) {
        this.lastX = this.x;
        this.lastY = this.y;
        this.unseen = 0;
        this.seenFor += s;
        // Seen for a long while: they call in more
        if (this.heat >= 2 && this.heat < MAX_HEAT && this.seenFor > 45) {
          this.seenFor = 0;
          this.raise(1, "More units are on the way");
        }
      } else {
        this.unseen += s;
        this.seenFor = Math.max(0, this.seenFor - s);
        if (this.unseen > 10 + this.heat * 4) {
          this.heat = 0;
          this.say("You lost them", 3);
        }
      }
    } else this.unseen = 0;

    // Gang cars hunt the player across their own turf
    const turf = this.flying ? -1 : this.turfAt(this.x, this.y);
    const gangCars = this.units.filter((u) => u.kind === "gang").length;
    // The force the stars call for
    const [cars, swat, army] = FORCE[this.heat];
    const have = (k: UnitKind) => this.units.filter((u) => u.kind === k && !u.still).length;
    if (this.t >= this.nextUnitAt && !this.flying) {
      this.nextUnitAt = this.t + 1.4;
      const from = this.unseen > 1 ? { x: this.lastX, y: this.lastY } : this;
      if (have("police") < cars) this.spawnUnit("police", -1, from, rand(200, 280));
      else if (have("swat") < swat) this.spawnUnit("swat", -1, from, rand(220, 300));
      else if (have("army") < army) this.spawnUnit("army", -1, from, rand(220, 300));
      else if (turf >= 0 && this.respect[turf] < 0 && gangCars < 2) this.spawnUnit("gang", turf, this, rand(160, 240));
    }
    // Roadblocks ahead of a fast car, from four stars
    if (this.heat >= 4 && this.vehicle === "car" && this.speed > 15 && this.t >= this.nextBlockAt) {
      this.nextBlockAt = this.t + 22;
      const [x, y] = this.off(this.x, this.y, Math.atan2(this.vy, this.vx), 170);
      const spot = this.world.roadNear(x, y, 50);
      if (spot) {
        const across = Math.atan2(spot.dy, spot.dx) + Math.PI / 2;
        for (const k of [-1, 1]) {
          const [bx, by] = [spot.x + (Math.cos(across) * k * 2.6) / m, spot.y + (Math.sin(across) * k * 2.6) / m];
          this.units.push({
            kind: this.heat >= 5 ? "swat" : "police",
            gang: -1,
            x: bx,
            y: by,
            a: across,
            v: 0,
            hp: HP.police,
            stuck: 0,
            detour: 0,
            detourUntil: 0,
            still: true,
            gx: bx,
            gy: by,
            goalAt: 0,
            fireAt: this.t + 1,
          });
        }
        this.say("Roadblock ahead!", 2);
      }
    }

    let close = false;
    for (const u of this.units) {
      const [dx, dy] = this.toward(u.x, u.y);
      const d = Math.hypot(dx, dy);
      const police = u.kind !== "gang";
      const chasing = police ? this.heat > 0 : this.respect[u.gang] < 0;
      if (police && d < (this.onFoot ? 4 : 7) && this.heat > 0) close = true;
      // Shooting from the car: the police from three stars, gangs always
      const sees = d < 45 && !this.flying && this.sight(u.x, u.y, this.x, this.y);
      if (chasing && sees && (!police || this.heat >= 3) && this.t > u.fireAt) {
        u.fireAt = this.t + rand(0.8, 1.5) / (u.kind === "army" ? 2 : 1);
        this.fire(
          u.x,
          u.y,
          Math.atan2(-dy, -dx) + rand(-0.1, 0.1),
          police ? "police" : "gang",
          u.kind === "army" ? 9 : 6
        );
      }
      if (u.still) {
        // A roadblock waits until the player has come and gone
        if (d < 25 || d > 400) u.still = false;
        continue;
      }
      // Head for the player, or (out of sight) search round where the player was seen last
      let tx = this.x;
      let ty = this.y;
      if (police && this.unseen > 1) {
        if (this.t > u.goalAt || this.distP({ x: u.gx, y: u.gy }, u) < 15) {
          u.goalAt = this.t + rand(4, 8);
          const r = Math.min(400, 30 + this.unseen * 12);
          [u.gx, u.gy] = this.off(this.lastX, this.lastY, rand(0, Math.PI * 2), rand(0, r));
        }
        tx = u.gx;
        ty = u.gy;
      }
      if (!chasing) {
        // Called off: drive away and go
        tx = u.x + (u.x - this.x);
        ty = u.y + (u.y - this.y);
      }
      const gdx = wrapDx(tx - u.x) * m;
      const gdy = (ty - u.y) * m;
      const goal = Math.atan2(gdy, gdx);
      const gd = Math.hypot(gdx, gdy);
      let tn = turn(goal - u.a);
      const clear = (h: number) => {
        for (const r of [4, 8, 13])
          if (this.world.solidAt(u.x + (Math.cos(h) * r) / m, u.y + (Math.sin(h) * r) / m)) return false;
        return true;
      };
      // Off screen they cut through the blocks (no one sees it), so a chase never stalls behind a wall
      const ghost = d > 110;
      if (!ghost && this.t < u.detourUntil && !clear(goal)) {
        tn = turn(u.detour - u.a);
      } else if (!ghost && gd > 8 && (!clear(u.a) || u.stuck > 0.3)) {
        // Blocked: of sixteen headings with a clear run, the one that best keeps toward the goal
        let best = -Infinity;
        for (let i = 0; i < 16; i++) {
          const h = u.a + (i * Math.PI) / 8;
          if (!clear(h)) continue;
          const score = Math.cos(h - goal) + Math.cos(h - u.a) * 0.4;
          if (score > best) {
            best = score;
            u.detour = h;
          }
        }
        if (best > -Infinity) {
          u.detourUntil = this.t + 1.2;
          tn = turn(u.detour - u.a);
        }
      }
      u.a += Math.max(-2.6, Math.min(2.6, tn * 3)) * s;
      // Fast enough to keep up with a quick car on a straight
      const top = u.kind === "army" ? 60 : u.kind === "swat" ? 70 : 85;
      const target =
        chasing && d < 12 && this.unseen <= 1
          ? Math.max(0, this.speed - 1)
          : Math.abs(tn) > 1
            ? 9
            : ghost
              ? Math.min(top, Math.max(26, this.speed + 15))
              : this.unseen > 1 && gd < 30
                ? 8
                : top;
      u.v += Math.max(-14, Math.min(8, target - u.v)) * s * 2;
      const nx = u.x + (Math.cos(u.a) * u.v * s) / m;
      const ny = u.y + (Math.sin(u.a) * u.v * s) / m;
      if ((ghost || !this.carHits(nx, ny, u.a)) && d > 3.8) {
        u.x = nx;
        u.y = ny;
        u.stuck = Math.max(0, u.stuck - s);
      } else {
        u.v = -u.v * 0.3;
        u.a += (Math.random() - 0.5) * 1.2;
        u.stuck += s;
      }
      // Rammed by the player, or ramming the player
      if (d < 4.2 && this.vehicle === "car" && this.t - this.hitAt > 1.5) {
        const v = Math.max(this.speed, Math.abs(u.v));
        if (v > 8) {
          this.hitAt = this.t;
          this.crash(v, 0.4);
          u.hp -= (v - 4) * 4;
          if (police && this.speed > Math.abs(u.v)) this.raise(1, "You rammed the police!");
        }
      }
    }
    // Wrecked units go up; stuck or left far behind they come round again from elsewhere
    this.units = this.units.filter((u) => {
      if (u.hp <= 0) {
        this.boom(u.x, u.y);
        if (u.kind !== "gang") this.raise(1, u.kind === "police" ? "A police car down!" : "They will send more");
        return false;
      }
      const d = this.dist(u.x, u.y);
      const wanted = u.kind === "gang" ? this.respect[u.gang] < 0 && d < 500 : this.heat > 0 || d < 160;
      return wanted && u.stuck < 4 && d < 700;
    });
    // Caught standing still beside them: busted
    this.bustFor = close && this.speed < 2 && !this.flying ? this.bustFor + s : 0;
    if (this.bustFor > 1.6) {
      const fine = Math.round(this.cash * 0.2);
      this.cash -= fine;
      this.heat = 0;
      this.units = this.units.filter((u) => u.kind === "gang");
      this.air = [];
      this.bustFor = 0;
      this.say(fine ? `Busted! Fined $${fine}` : "Busted! Let off with a warning", 4);
    }
  }

  /** Helicopters over the search (searchlight down), and jets after a stolen plane. */
  private airStep(s: number) {
    const m = mPerUnit(this.y);
    const helis = FORCE[this.heat][3];
    const jets = this.flying && this.heat >= 5 ? 2 : 0;
    if (this.t >= this.nextAirAt) {
      this.nextAirAt = this.t + 3;
      const count = (k: Air["kind"]) => this.air.filter((h) => h.kind === k).length;
      const kind: Air["kind"] | null = count("jet") < jets ? "jet" : count("heli") < helis ? "heli" : null;
      if (kind) {
        const [x, y] = this.off(this.x, this.y, rand(0, Math.PI * 2), kind === "jet" ? 1400 : 450);
        this.air.push({
          kind,
          x,
          y,
          a: Math.atan2(this.y - y, wrapDx(this.x - x)),
          v: kind === "jet" ? 200 : 0,
          hp: 160,
          fireAt: this.t + 2,
        });
        if (kind === "jet") this.say("Fighter jets are after you!", 3);
      }
    }
    for (const h of this.air) {
      const jet = h.kind === "jet";
      // A helicopter over the player when it can see them, otherwise sweeping the search area
      let [tx, ty] = this.unseen > 1 && !jet ? [this.lastX, this.lastY] : [this.x, this.y];
      if (!jet && this.unseen > 1) {
        const r = Math.min(300, 40 + this.unseen * 10);
        tx += (Math.cos(this.t * 0.4 + h.hp) * r) / m;
        ty += (Math.sin(this.t * 0.3) * r) / m;
      }
      const dx = wrapDx(tx - h.x) * m;
      const dy = (ty - h.y) * m;
      const d = Math.hypot(dx, dy);
      const goal = Math.atan2(dy, dx);
      h.a += Math.max(-1, Math.min(1, turn(goal - h.a) * 2)) * (jet ? 0.7 : 1.6) * s;
      const top = jet ? 240 : 62;
      const want = jet ? top : Math.min(top, d * 0.8);
      h.v += Math.max(-20, Math.min(15, want - h.v)) * s;
      h.x += (Math.cos(h.a) * h.v * s) / m;
      h.y += (Math.sin(h.a) * h.v * s) / m;
      if (jet && d < 300 && Math.abs(turn(goal - h.a)) < 0.25 && this.t > h.fireAt) {
        h.fireAt = this.t + 0.5;
        this.fire(h.x, h.y, goal + rand(-0.05, 0.05), "jet", 9);
        // Jet guns are fast
        this.shots[this.shots.length - 1].vx *= 2.5;
        this.shots[this.shots.length - 1].vy *= 2.5;
        this.shots[this.shots.length - 1].life = 0.5;
      }
    }
    this.air = this.air.filter((h) => {
      if (h.hp <= 0) {
        this.boom(h.x, h.y);
        this.raise(1, "You downed a helicopter!");
        return false;
      }
      if (h.kind === "jet") return this.flying && this.heat >= 5 && this.dist(h.x, h.y) < 4000;
      return this.air.filter((q) => q.kind === "heli").indexOf(h) < FORCE[this.heat][3] && this.dist(h.x, h.y) < 2500;
    });
  }

  // -------------------------------------------------------------------------------------------
  // Pickups, airports, paint shops
  // -------------------------------------------------------------------------------------------

  private worldStep() {
    // Pickups: cash dropped, now and then a first-aid kit somewhere near
    if (this.t >= this.nextPickupAt) {
      this.nextPickupAt = this.t + 25;
      if (!this.pickups.some((p) => p.kind === "health")) {
        const spot = this.pavement(...this.off(this.x, this.y, rand(0, Math.PI * 2), rand(60, 160)), 80);
        if (spot) this.pickups.push({ x: spot.x, y: spot.y, kind: "health", value: 50, until: this.t + 90 });
      }
    }
    this.pickups = this.pickups.filter((p) => {
      if (this.t > p.until) return false;
      if (this.flying || this.dist(p.x, p.y) > (this.vehicle ? 3.5 : 1.6)) return true;
      if (p.kind === "cash") {
        this.cash += p.value;
        this.say(`+$${p.value}`, 1.5);
      } else {
        if (this.hp >= 100) return true;
        this.hp = Math.min(100, this.hp + p.value);
        this.say("First aid: health up", 2);
      }
      return false;
    });
    this.booms = this.booms.filter((b) => this.t - b.t < 2.5);
    // Planes at the airports near by, standing on the open ground round the terminal
    for (const ap of this.world.airports()) {
      const key = `${ap.x.toFixed(5)},${ap.y.toFixed(5)}`;
      // Left behind (its planes are dropped past 4 km): fresh planes next time
      if (this.dist(ap.x, ap.y) > 4000) this.airportsDone.delete(key);
      if (this.airportsDone.has(key) || this.dist(ap.x, ap.y) > 1800) continue;
      this.airportsDone.add(key);
      const n = 5;
      for (let k = 0; k < n * 6 && this.planes.length < 40; k++) {
        const big = k % 3 !== 2;
        const [x, y] = this.off(ap.x, ap.y, rand(0, Math.PI * 2), rand(40, 420));
        const hl = big ? 20 : 5;
        if (this.carHits(x, y, 0, hl, hl) || this.carHits(x, y, Math.PI / 2, hl, hl)) continue;
        if (this.planes.some((p) => this.distP(p, { x, y }) < 50)) continue;
        this.planes.push({ x, y, a: rand(0, Math.PI * 2), look: Math.floor(Math.random() * 5), big, health: 100 });
      }
    }
    this.planes = this.planes.filter((p) => this.dist(p.x, p.y) < 4000);
    // Paint shops: one in every few blocks; a new coat loses the police (while they can't see you)
    const cell = (TURF * 2.5) / this.mRef;
    const ci = Math.floor(this.x / cell);
    const cj = Math.floor(this.y / cell);
    // Cells left behind forget their shop (it comes back on return)
    for (const key of this.shopCells) {
      const [i, j] = key.split(",").map(Number);
      if (Math.abs(i - ci) > 1 || Math.abs(j - cj) > 1) this.shopCells.delete(key);
    }
    for (let j = cj - 1; j <= cj + 1; j++)
      for (let i = ci - 1; i <= ci + 1; i++) {
        const key = `${i},${j}`;
        if (this.shopCells.has(key)) continue;
        const h = hash(i, j, 11);
        const spot = this.world.roadNear(
          (i + 0.25 + ((h & 255) / 255) * 0.5) * cell,
          (j + 0.25 + (((h >> 8) & 255) / 255) * 0.5) * cell,
          200
        );
        if (!spot) continue;
        this.shopCells.add(key);
        if (!this.shops.some((p) => this.distP(p, spot) < 5)) this.shops.push({ x: spot.x, y: spot.y });
      }
    // (wide enough for every shop in the cells around: a corner cell's can be over 4 km off)
    this.shops = this.shops.filter((p) => this.dist(p.x, p.y) < 5000);
    if (this.vehicle === "car" && this.heat > 0 && this.speed < 8)
      for (const p of this.shops) {
        if (this.dist(p.x, p.y) > 9) continue;
        if (this.unseen < 1) {
          this.say("Not while they can see you!", 2);
          break;
        }
        if (this.cash < 100) {
          this.say("A new coat is $100", 2);
          break;
        }
        this.cash -= 100;
        this.heat = 0;
        this.health = 100;
        this.look = (this.look + 1 + Math.floor(Math.random() * 6)) % 8;
        this.say("Fresh paint: the police lost you", 3);
        break;
      }
  }

  // -------------------------------------------------------------------------------------------
  // Jobs
  // -------------------------------------------------------------------------------------------

  private jobStep(_s: number) {
    const m = mPerUnit(this.y);
    if (!this.job && this.t >= this.nextJobAt) {
      // In a friendly gang's turf, now and then they have work: hit a rival's hangout
      const turf = this.turfAt(this.x, this.y);
      const rival = turf >= 0 && this.respect[turf] >= 0 && Math.random() < 0.6 ? this.rivalNear(turf) : null;
      if (rival) {
        this.job = {
          kind: "hit",
          stage: "hit",
          x: rival.x,
          y: rival.y,
          snapped: false,
          due: 0,
          reward: 300,
          boss: turf,
          target: rival.gang,
          left: 3,
        };
        this.say(`The ${GANGS[turf].name} want three ${GANGS[rival.gang].name} taken down`, 5);
      } else {
        // A parcel to pick up a few streets away
        const [x, y] = this.off(this.x, this.y, rand(0, Math.PI * 2), rand(300, 750));
        this.job = {
          kind: "courier",
          stage: "pickup",
          x,
          y,
          snapped: false,
          due: 0,
          reward: 0,
          boss: -1,
          target: -1,
          left: 0,
        };
        this.say("Courier job: pick up the parcel (follow the arrow)", 4);
      }
    }
    const j = this.job;
    if (!j) return;
    // The marker moves onto a street once the map around it has loaded
    if (!j.snapped && this.t >= this.snapAt) {
      this.snapAt = this.t + 1;
      const spot = this.world.roadNear(j.x, j.y, 250);
      if (spot) {
        j.x = spot.x;
        j.y = spot.y;
        j.snapped = true;
      }
    }
    if (j.kind === "hit") {
      if (j.left <= 0) {
        this.cash += j.reward;
        this.respect[j.boss] = Math.max(0, this.respect[j.boss]) + 25;
        this.say(`Job done: $${j.reward} from the ${GANGS[j.boss].name}`, 4);
        this.job = null;
        this.nextJobAt = this.t + 5;
      }
      return;
    }
    const d = this.dist(j.x, j.y);
    if (j.stage === "deliver" && this.t > j.due) {
      this.job = null;
      this.nextJobAt = this.t + 4;
      this.say("Too late: the customer gave up", 3);
      return;
    }
    if (!j.snapped || d > REACH || this.speed > 7 || this.flying) return;
    if (j.stage === "pickup") {
      const a = rand(0, Math.PI * 2);
      const far = rand(600, 1500);
      j.stage = "deliver";
      j.x = this.x + (Math.cos(a) * far) / m;
      j.y = this.y + (Math.sin(a) * far) / m;
      j.snapped = false;
      // Time for the trip at a city pace, and a little more
      j.due = this.t + far / 9 + 25;
      j.reward = Math.round(40 + far * 0.25);
      this.say(`Got it! Deliver it for $${j.reward} before the clock runs out`, 4);
    } else {
      const bonus = Math.round(Math.max(0, j.due - this.t) * 2);
      this.cash += j.reward + bonus;
      this.say(`Delivered: $${j.reward}${bonus ? ` + $${bonus} for speed` : ""}`, 4);
      this.job = null;
      this.nextJobAt = this.t + 3;
    }
  }

  /** The nearest turf square of a gang other than `g` (within a couple of kilometres). */
  private rivalNear(g: number) {
    const ci = Math.floor((this.x * this.mRef) / TURF);
    const cj = Math.floor((this.y * this.mRef) / TURF);
    for (let r = 1; r <= 4; r++)
      for (let j = cj - r; j <= cj + r; j++)
        for (let i = ci - r; i <= ci + r; i++) {
          if (Math.max(Math.abs(i - ci), Math.abs(j - cj)) !== r) continue;
          const t = this.turfOf(i, j);
          if (t < 0 || t === g) continue;
          const h = hash(i, j, 3);
          return {
            gang: t,
            x: (i + 0.2 + ((h & 255) / 255) * 0.6) * (TURF / this.mRef),
            y: (j + 0.2 + (((h >> 8) & 255) / 255) * 0.6) * (TURF / this.mRef),
          };
        }
    return null;
  }

  // -------------------------------------------------------------------------------------------
  // The HUD
  // -------------------------------------------------------------------------------------------

  hud(): PlayHud {
    const j = this.job;
    let job: PlayHud["job"] = null;
    if (j) {
      const metres = Math.round(this.dist(j.x, j.y));
      if (j.kind === "hit")
        job = {
          text: `Take down ${j.left} ${GANGS[j.target].name}`,
          metres,
          secondsLeft: null,
          colour: GANGS[j.boss].colour,
        };
      else
        job = {
          text: j.stage === "pickup" ? "Pick up the parcel" : `Deliver it for $${j.reward}`,
          metres,
          secondsLeft: j.stage === "deliver" ? Math.max(0, Math.ceil(j.due - this.t)) : null,
          colour: j.stage === "pickup" ? "#ffd23a" : "#3ad27a",
        };
    }
    const g = this.flying ? -1 : this.turfAt(this.x, this.y);
    let hint = "";
    const near = this.onFoot ? this.rideNear() : null;
    if (this.riding)
      hint = this.riding.alight
        ? `Getting off the ${this.riding.what} at the next stop`
        : `On the ${this.riding.what}: F to get off`;
    else if (near) hint = `F: get on the ${near.what}`;
    else if (this.onFoot && this.planes.some((p) => this.dist(p.x, p.y) < (p.big ? 16 : 7))) hint = "F: take the plane";
    else if (this.heat > 0 && this.vehicle === "car" && this.shops.length) {
      const p = this.shops.reduce((a, b) => (this.dist(a.x, a.y) < this.dist(b.x, b.y) ? a : b));
      hint = `Paint shop ${this.where(p.x, p.y)} (lose the police for $100)`;
    } else if (this.onFoot || this.vehicle === "car") {
      let best: { x: number; y: number } | null = null;
      let bd = 60000;
      for (const ap of this.world.airports()) {
        const d = this.dist(ap.x, ap.y);
        if (d < bd) [bd, best] = [d, ap];
      }
      if (best && bd > 300) hint = `Airport ${this.where(best.x, best.y)}: planes to steal`;
    }
    return {
      cash: this.cash,
      heat: this.heat,
      searching: this.heat > 0 && this.unseen > 1,
      kmh: Math.round(this.speed * 3.6),
      cruiseKmh: this.vehicle === "plane" && this.cruise !== null ? Math.round(this.cruise * 3.6) : null,
      hp: Math.max(0, Math.round(this.hp)),
      health: this.vehicle ? Math.max(0, Math.round(this.health)) : null,
      mode: this.vehicle ?? "foot",
      alt: Math.round(this.alt),
      job,
      turf: g >= 0 ? { name: GANGS[g].name, colour: GANGS[g].colour, hostile: this.respect[g] < 0 } : null,
      hint,
      message: this.t < this.messageUntil ? this.message : "",
    };
  }

  /** How far and which way a point is, in words. */
  private where(x: number, y: number) {
    const [dx, dy] = this.toward(x, y);
    const d = Math.hypot(dx, dy);
    const dir = COMPASS[(Math.round(Math.atan2(dy, dx) / (Math.PI / 4)) + 8) % 8];
    return `${d >= 1000 ? `${(d / 1000).toFixed(1)} km` : `${Math.round(d / 10) * 10} m`} ${dir}`;
  }
}
