/**
 * The city's buildings at work: people walking along the pavement and in through the door of a
 * shop, café, office tower, school, hospital, hotel, station, fire or police station (and out
 * again), busiest when such a place is: offices fill at the morning rush and empty at the evening
 * one, pupils pour into school at the bell, shops close at night, hospitals never do. The door is
 * found on the map itself, where the way from the nearest street into the building first meets its
 * wall. Fire stations and hospitals send out a fire engine or an ambulance now and then.
 */
import { kmPerUnit, yToLat } from "./mercator";
import type { OsmTile } from "./osm";
import { OSM_LABEL } from "./osmCodes";
import { inBuilding, nearestRoad } from "./solid";
import { ROLE } from "./sprites";
import { VEHICLE } from "./vehicles";

/** What goes on inside: decides who comes and goes, and when. */
export const SITE = {
  Shop: 0,
  Food: 1,
  Office: 2,
  School: 3,
  Health: 4,
  Hospital: 5,
  Hotel: 6,
  Culture: 7,
  Worship: 8,
  Transit: 9,
  Fire: 10,
  Police: 11,
  Other: 12,
  /** Houses and flats: out in the morning, home in the evening (every village has them). */
  Home: 13,
  /** Bus and tram stops: people wait there for the next one. */
  Stop: 14,
} as const;

interface Site {
  kind: number;
  /** Door (on the wall), the pavement outside it, and the street's direction there. */
  dx: number;
  dy: number;
  px: number;
  py: number;
  tx: number;
  ty: number;
  /** Metres to a Mercator unit there. */
  mpu: number;
  /** Next arrival or departure (ms). */
  next: number;
  /** Next fire engine or ambulance out (ms). */
  nextOut: number;
  /** A stop's waiting people: how many, and which way they face (toward the street). */
  waiting?: number;
  fx?: number;
  fy?: number;
  look?: number;
}

export interface Errand {
  /** The way: pavement end → pavement outside → door (or the other way round), Mercator. */
  pts: [number, number, number, number, number, number];
  /** Metres walked, the whole way in metres, metres to a Mercator unit, pace (m/s). */
  s: number;
  len: number;
  mpu: number;
  speed: number;
  look: number;
  role: number;
}

/** People a minute through a door of each kind at a normal hour, before the schedule. */
const RATE = [4, 3, 3, 1, 2, 5, 1.5, 2, 0.6, 6, 0.3, 0.5, 0.6, 0.35, 0];

/**
 * How busy a kind of place is at local hour `h` (0 – 24) on a weekday or not, and the share of
 * its people going in (the rest come out).
 */
export function schedule(kind: number, h: number, weekday: boolean): [number, number] {
  const between = (a: number, b: number) => h >= a && h < b;
  switch (kind) {
    case SITE.Shop:
      return between(9, 20) ? [1, 0.5] : between(8, 9) || between(20, 21) ? [0.4, h < 12 ? 0.8 : 0.15] : [0.04, 0.2];
    case SITE.Food:
      return between(12, 14) || between(19, 21.5) ? [1.4, 0.55] : between(7, 23) ? [0.6, 0.5] : [0.08, 0.2];
    case SITE.Office:
      if (!weekday) return [0.05, 0.5];
      return between(7.5, 9.5)
        ? [3.5, 0.92]
        : between(16.5, 18.5)
          ? [3.5, 0.08]
          : between(12, 13.5)
            ? [1.2, 0.5]
            : between(9.5, 16.5)
              ? [0.4, 0.5]
              : [0.05, 0.3];
    case SITE.School:
      if (!weekday) return [0, 0.5];
      return between(7.5, 8.6)
        ? [14, 0.97]
        : between(14.5, 15.6)
          ? [14, 0.03]
          : between(8.6, 14.5)
            ? [0.3, 0.5]
            : [0, 0.5];
    case SITE.Health:
      return between(8, 18) ? [1, 0.5] : [0.05, 0.3];
    case SITE.Hospital:
      return between(7, 21) ? [1, 0.5] : [0.4, 0.5];
    case SITE.Hotel:
      return between(7, 11) ? [1.2, 0.2] : between(14, 22) ? [1.2, 0.75] : [0.3, 0.6];
    case SITE.Culture:
      return between(10, 18) ? [1, 0.5] : between(18, 23) ? [0.6, 0.4] : [0.02, 0.5];
    case SITE.Worship:
      return between(8, 20) ? [weekday ? 0.6 : 2.5, 0.5] : [0.05, 0.5];
    case SITE.Transit:
      return between(7, 9.5) || between(16.5, 19) ? [2, 0.5] : between(5.5, 24) ? [0.8, 0.5] : [0.05, 0.5];
    case SITE.Home:
      if (!weekday) return between(9, 20) ? [1, 0.5] : between(20, 23.5) ? [0.4, 0.85] : [0.03, 0.6];
      return between(6.5, 9)
        ? [2.5, 0.08]
        : between(16.5, 20)
          ? [2.5, 0.9]
          : between(9, 16.5)
            ? [0.6, 0.5]
            : between(20, 23.5)
              ? [0.4, 0.85]
              : [0.02, 0.6];
    case SITE.Stop:
      return between(7, 9.5) || between(16.5, 19) ? [2, 0.5] : between(6, 23.5) ? [1, 0.5] : [0.1, 0.5];
    case SITE.Fire:
    case SITE.Police:
      return [1, 0.5];
    default:
      return between(8, 20) ? [1, 0.5] : [0.1, 0.4];
  }
}

export const HOSPITAL =
  /hospital|h[oô]pital|klinik|clinic|ziekenhuis|krankenhaus|ospedale|szpital|nemocnice|医院|병원|病院|medical cent/i;

/** The kind of site for a point of interest, or -1 for none. */
function kindOf(kind: number, name: string): number {
  switch (kind) {
    case OSM_LABEL.Shop:
      return SITE.Shop;
    case OSM_LABEL.Food:
      return SITE.Food;
    case OSM_LABEL.School:
      return SITE.School;
    case OSM_LABEL.Health:
      return HOSPITAL.test(name) ? SITE.Hospital : SITE.Health;
    case OSM_LABEL.Hotel:
      return SITE.Hotel;
    case OSM_LABEL.Culture:
      return SITE.Culture;
    case OSM_LABEL.Worship:
      return SITE.Worship;
    case OSM_LABEL.Transit:
      return SITE.Transit;
    case OSM_LABEL.Fire:
      return SITE.Fire;
    case OSM_LABEL.Police:
      return SITE.Police;
    case OSM_LABEL.Poi:
      return SITE.Other;
    default:
      return -1;
  }
}

/** Who comes and goes at a kind of site (`r` random): the job's own people and their visitors. */
function roleFor(kind: number, r: number): number {
  switch (kind) {
    case SITE.Office:
      return r < 0.85 ? ROLE.Office : ROLE.Folk;
    case SITE.School:
      return r < 0.85 ? ROLE.Pupil : r < 0.95 ? ROLE.Folk : ROLE.Office;
    case SITE.Hospital:
    case SITE.Health:
      return r < 0.25 ? ROLE.Nurse : ROLE.Folk;
    case SITE.Fire:
      return r < 0.8 ? ROLE.Fire : ROLE.Folk;
    case SITE.Police:
      return r < 0.6 ? ROLE.Police : ROLE.Folk;
    case SITE.Shop:
      return r < 0.7 ? ROLE.Shopper : ROLE.Folk;
    case SITE.Food:
      return r < 0.06 ? ROLE.Cook : ROLE.Folk;
    case SITE.Home:
      return r < 0.3 ? ROLE.Office : r < 0.5 ? ROLE.Pupil : r < 0.6 ? ROLE.Shopper : ROLE.Folk;
    default:
      return ROLE.Folk;
  }
}

/**
 * Local time at longitude `lon`, as the map shows it: the real clock there, kept to the daytime
 * while the map shows day (and the night while it shows night). Hours (0 – 24) and whether it is a
 * weekday.
 */
export function localTime(lon: number, dark: boolean, now = Date.now()): [number, boolean] {
  const t = now / 3.6e6 + lon / 15;
  let h = ((t % 24) + 24) % 24;
  const day = Math.floor(t / 24);
  // 1 January 1970 was a Thursday
  const dow = (((day + 4) % 7) + 7) % 7;
  const night = h < 6.5 || h >= 20.5;
  if (!dark && night) h = 10 + (h % 1) * 6;
  else if (dark && !night) h = 21 + (h % 1);
  return [h, dow !== 0 && dow !== 6];
}

const MAX_SITES = 90;
const MAX_HOMES = 140;
const MAX_PEOPLE = 320;

export class Errands {
  people: Errand[] = [];
  private sites = new Map<string, Site | null>();
  private active: Site[] = [];

  clear() {
    this.people = [];
    this.active = [];
  }

  /**
   * The sites in view, from the tiles' points of interest and tall buildings (offices), nearest the
   * middle first; doors are found once and kept.
   */
  refresh(tiles: OsmTile[], x0: number, y0: number, x1: number, y1: number, now: number) {
    const cx = (x0 + x1) / 2;
    const cy = (y0 + y1) / 2;
    const found: { key: string; d: number; make: () => Site | null }[] = [];
    const inBox = (x: number, y: number) => x >= x0 && x <= x1 && y >= y0 && y <= y1;
    const homes: typeof found = [];
    for (const t of tiles) {
      for (const l of t.labels ?? []) {
        if (l.kind === OSM_LABEL.BusStop && inBox(l.x, l.y)) {
          const key = `${SITE.Stop}|${l.x.toFixed(7)}|${l.y.toFixed(7)}`;
          found.push({ key, d: Math.hypot(l.x - cx, l.y - cy), make: () => this.stop(t, l.x, l.y, now) });
          continue;
        }
        const kind = kindOf(l.kind, l.name);
        if (kind < 0 || !inBox(l.x, l.y)) continue;
        const key = `${kind}|${l.x.toFixed(7)}|${l.y.toFixed(7)}`;
        found.push({ key, d: Math.hypot(l.x - cx, l.y - cy), make: () => this.door(t, l.x, l.y, kind, now) });
      }
      // Office towers: buildings 30 m and taller (from their height), entered from their street side
      // and homes: the smaller buildings, a house to a flat block (sheds and garages too small)
      const b = t.building;
      const mpu = kmPerUnit(yToLat(cy)) * 1000;
      for (let f = 0; f < b.attrs.length; f++) {
        const bx = (b.featBox[f * 4] + b.featBox[f * 4 + 2]) / 2;
        const by = (b.featBox[f * 4 + 1] + b.featBox[f * 4 + 3]) / 2;
        if (!inBox(bx, by)) continue;
        const tall = (b.attrs[f] & 0xffff) >= 300;
        const area =
          (b.featBox[f * 4 + 2] - b.featBox[f * 4]) * (b.featBox[f * 4 + 3] - b.featBox[f * 4 + 1]) * mpu * mpu;
        if (!tall && (area < 40 || area > 2500)) continue;
        const kind = tall ? SITE.Office : SITE.Home;
        const key = `${kind}|${bx.toFixed(7)}|${by.toFixed(7)}`;
        (tall ? found : homes).push({
          key,
          d: Math.hypot(bx - cx, by - cy),
          make: () => this.door(t, bx, by, kind, now),
        });
      }
    }
    found.sort((a, b) => a.d - b.d);
    homes.sort((a, b) => a.d - b.d);
    const active: Site[] = [];
    // Doors are looked for a few dozen at a time (the rest at the next look), so no frame stalls
    let budget = 60;
    const take = (list: typeof found, max: number) => {
      let n = 0;
      for (const f of list) {
        if (n >= max) break;
        let s = this.sites.get(f.key);
        if (s === undefined) {
          if (budget-- <= 0) continue;
          s = f.make();
          if (this.sites.size > 6000) this.sites.clear();
          this.sites.set(f.key, s);
        }
        if (s) {
          active.push(s);
          n++;
        }
      }
    };
    take(found, MAX_SITES);
    take(homes, MAX_HOMES);
    this.active = active;
    // People heading for a door no longer in view are left to finish their way
  }

  /** A bus or tram stop: where people wait, facing the street. */
  private stop(t: OsmTile, x: number, y: number, now: number): Site | null {
    const mpu = kmPerUnit(yToLat(y)) * 1000;
    const road = nearestRoad([t.road], x, y, 30 / mpu);
    if (!road) return null;
    let fx = road.x - x;
    let fy = road.y - y;
    let d = Math.hypot(fx, fy);
    let px = x;
    let py = y;
    // A stop mapped on the street's line: wait on the pavement to its right
    if (d * mpu < 3) {
      fx = road.dy;
      fy = -road.dx;
      d = 1;
      px = road.x - fx * (4.5 / mpu);
      py = road.y - fy * (4.5 / mpu);
    }
    return {
      kind: SITE.Stop,
      dx: px,
      dy: py,
      px,
      py,
      tx: road.dx,
      ty: road.dy,
      mpu,
      next: now,
      nextOut: Infinity,
      waiting: 0,
      fx: fx / d,
      fy: fy / d,
      look: (Math.abs(x * 1e9) | 0) % 997,
    };
  }

  /** The people waiting at the stops in view: where each stands and which way they face. */
  waiters(): { x: number; y: number; dx: number; dy: number; look: number }[] {
    const out: { x: number; y: number; dx: number; dy: number; look: number }[] = [];
    for (const s of this.active) {
      if (s.kind !== SITE.Stop || !s.waiting) continue;
      for (let k = 0; k < s.waiting; k++) {
        // In a loose row along the kerb, a little back and forth
        const along = ((k - (s.waiting - 1) / 2) * 0.9 + ((k * 7) % 3) * 0.15) / s.mpu;
        const back = (((k * 5) % 3) * 0.35) / s.mpu;
        out.push({
          x: s.px + s.tx * along - s.fx! * back,
          y: s.py + s.ty * along - s.fy! * back,
          dx: s.fx!,
          dy: s.fy!,
          look: (s.look! * 31 + k * 97) % 1000,
        });
      }
    }
    return out;
  }

  /**
   * The door of a building with a point inside it at (x, y): from the nearest street toward that
   * point, the first spot on its wall; the pavement a couple of metres out from it. Null when no
   * street is near or the point is out in the open.
   */
  private door(t: OsmTile, x: number, y: number, kind: number, now: number): Site | null {
    const mpu = kmPerUnit(yToLat(y)) * 1000;
    const road = nearestRoad([t.road], x, y, 90 / mpu);
    if (!road) return null;
    const ux = x - road.x;
    const uy = y - road.y;
    const dist = Math.hypot(ux, uy);
    if (dist * mpu < 3) return null;
    const step = 0.75 / mpu;
    let dx = x;
    let dy = y;
    let hit = false;
    for (let d = 0; d <= dist; d += step) {
      const qx = road.x + (ux / dist) * d;
      const qy = road.y + (uy / dist) * d;
      if (inBuilding(t.building, qx - Math.floor(qx), qy)) {
        dx = qx;
        dy = qy;
        hit = true;
        break;
      }
    }
    // (no wall met on the way: no door to use, rather than walking over a roof)
    if (!hit) return null;
    // The pavement: a couple of metres out from the wall, not out in the street
    const out = Math.min(2.5, (Math.hypot(dx - road.x, dy - road.y) * mpu) / 2) / mpu;
    return {
      kind,
      dx,
      dy,
      px: dx - (ux / dist) * out,
      py: dy - (uy / dist) * out,
      tx: road.dx,
      ty: road.dy,
      mpu,
      next: now + Math.random() * 4000,
      nextOut: now + 20000 + Math.random() * 120000,
    };
  }

  /**
   * Move everyone on by `dt` ms; new arrivals and departures at each site as its schedule has them
   * (`people` the region's pedestrian factor, `timeAt` the local hour and weekday at a longitude).
   * Calls `vehicle(x, y, kind)` when a fire engine or ambulance pulls out.
   */
  step(
    dt: number,
    now: number,
    people: number,
    timeAt: (lon: number) => [number, boolean],
    vehicle: (x: number, y: number, kind: number) => void
  ) {
    const sec = dt / 1000;
    for (const e of this.people) e.s += e.speed * sec;
    this.people = this.people.filter((e) => e.s < e.len);
    if (!this.active.length) return;
    const [h, weekday] = timeAt(this.active[0].dx * 360 - 180);
    const crowd = Math.min(2.5, people);
    for (const site of this.active) {
      if (site.kind === SITE.Fire || site.kind === SITE.Hospital || site.kind === SITE.Police) {
        if (now >= site.nextOut) {
          site.nextOut =
            now + (site.kind === SITE.Fire ? 90000 : site.kind === SITE.Police ? 75000 : 60000) * (0.6 + Math.random());
          vehicle(
            site.px,
            site.py,
            site.kind === SITE.Fire
              ? VEHICLE.FireEngine
              : site.kind === SITE.Police
                ? VEHICLE.Police
                : VEHICLE.Ambulance
          );
        }
      }
      if (now < site.next) continue;
      const [busy, inShare] = schedule(site.kind, h, weekday);
      if (site.kind === SITE.Stop) {
        // One more arrives now and then; a bus or tram takes them all
        site.next = now + 8000 + Math.random() * 12000;
        site.waiting =
          Math.random() < 0.12 ? 0 : Math.min(7, (site.waiting ?? 0) + (Math.random() < busy * crowd * 0.5 ? 1 : 0));
        continue;
      }
      const perMin = RATE[site.kind] * busy * crowd;
      // The next one after an exponential wait (none at all while closed)
      site.next = now + (perMin > 0.001 ? (-Math.log(1 - Math.random()) * 60000) / perMin : 60000);
      if (perMin <= 0.001 || this.people.length >= MAX_PEOPLE) continue;
      this.add(site, Math.random() < inShare);
    }
  }

  private add(site: Site, going: boolean) {
    const mpu = site.mpu;
    // Along the pavement from either way, 6 – 30 m
    const along = ((Math.random() < 0.5 ? 1 : -1) * (6 + Math.random() * 24)) / mpu;
    const ax = site.px + site.tx * along;
    const ay = site.py + site.ty * along;
    const pts: Errand["pts"] = going
      ? [ax, ay, site.px, site.py, site.dx, site.dy]
      : [site.dx, site.dy, site.px, site.py, ax, ay];
    const len = (Math.hypot(pts[2] - pts[0], pts[3] - pts[1]) + Math.hypot(pts[4] - pts[2], pts[5] - pts[3])) * mpu;
    const role = roleFor(site.kind, Math.random());
    this.people.push({
      pts,
      s: 0,
      len,
      mpu,
      speed: (role === ROLE.Pupil ? 1.5 : 1.3) * (0.85 + Math.random() * 0.3),
      look: (Math.random() * 1000) | 0,
      role,
    });
  }

  /** Where a person is and which way they face. */
  static at(e: Errand): { x: number; y: number; dx: number; dy: number } {
    const p = e.pts;
    const l1 = Math.hypot(p[2] - p[0], p[3] - p[1]) * e.mpu;
    const [ax, ay, bx, by, t] =
      e.s < l1 || l1 === e.len
        ? [p[0], p[1], p[2], p[3], l1 ? e.s / l1 : 0]
        : [p[2], p[3], p[4], p[5], (e.s - l1) / (e.len - l1)];
    const len = Math.hypot(bx - ax, by - ay) || 1;
    return { x: ax + (bx - ax) * t, y: ay + (by - ay) * t, dx: (bx - ax) / len, dy: (by - ay) / len };
  }
}
