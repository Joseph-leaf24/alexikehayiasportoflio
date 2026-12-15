// @vitest-environment node
/** The timetabled trains: routes laid on the real railway data, timetables, and each country's fleet. */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { parseLayer } from "../map/geometry";
import { latToY, lonToX } from "../map/mercator";
import { SeaNet } from "../map/ferries";
import {
  DWELL,
  headway,
  positionAt,
  poseAt,
  RailNet,
  ROUTES,
  runningAt,
  TIME_SCALE,
  timetableNow,
  trainsAt,
  type LaidRoute,
} from "../map/railways";
import { countryAt, fleetOf, pickTrain, TRAINS } from "../map/trains";
import type { Meta } from "../map/types";

const DIR = path.resolve(__dirname, "../../public/data");
const read = (f: string) => new Uint8Array(fs.readFileSync(path.join(DIR, f))).buffer;
const meta = JSON.parse(Buffer.from(read("meta.json")).toString()) as Meta;
const rails = parseLayer(read("net/rails-2.bin"));
const countries = parseLayer(read("net/countries-1.bin"));

let laid: LaidRoute[] = [];
const net = () => {
  if (!laid.length) laid = new RailNet(rails).layAll();
  return laid;
};
const hiddenShare = (l: LaidRoute) => l.hidden.reduce((s, [a, b]) => s + b - a, 0) / l.cum[l.cum.length - 1];

describe("railways", () => {
  it("lays every route on the rails, out of sight only where no line joins its stations", () => {
    const all = net();
    expect(all.length).toBe(ROUTES.length);
    const report = all
      .map((l) => [l.route.name, Math.round(hiddenShare(l) * 100)] as const)
      .filter(([, pct]) => pct > 0)
      .sort((a, b) => b[1] - a[1]);
    console.log(`${all.length} routes; partly out of sight:\n` + report.map(([n, p]) => `  ${p}% ${n}`).join("\n"));
    // Nearly all of the network is on real track
    const onTrack = all.filter((l) => hiddenShare(l) < 0.2).length;
    expect(all.filter((l) => hiddenShare(l) > 0.25)).toEqual([]);
    expect(onTrack / all.length).toBeGreaterThan(0.95);
  });

  it("puts the Channel Tunnel and the Marmaray out of sight, and runs the Eurostar from London to Paris", () => {
    const all = net();
    const eurostar = all.find((l) => l.route.name === "Eurostar London–Paris")!;
    expect(eurostar.hidden.length).toBeGreaterThan(0);
    const start = poseAt(eurostar, 0);
    const end = poseAt(eurostar, eurostar.cum[eurostar.cum.length - 1]);
    expect(start.x).toBeCloseTo(lonToX(-0.126), 3);
    expect(end.y).toBeCloseTo(latToY(48.881), 3);
    const yht = all.find((l) => l.route.name === "YHT Istanbul–Ankara")!;
    expect(yht.hidden.length).toBeGreaterThan(0);
  });

  it("runs each train between stops and waits at each", () => {
    const l = net().find((r) => r.route.stops.length > 3)!;
    expect(positionAt(l, 0)).toBe(0);
    expect(positionAt(l, l.minutes + 10)).toBeCloseTo(l.cum[l.cum.length - 1], 9);
    // Standing at the second stop for DWELL minutes after arriving
    const perMin = l.route.speed / 60 / l.kmPer;
    const arrive = l.stopAt[1] / perMin;
    expect(positionAt(l, arrive + DWELL / 2)).toBeCloseTo(l.stopAt[1], 9);
    // Monotonic along the way
    let last = -1;
    for (let t = 0; t <= l.minutes; t += 1) {
      const s = positionAt(l, t);
      expect(s).toBeGreaterThanOrEqual(last - 1e-12);
      last = s;
    }
  });

  it("stops at the stations both ways, and says which one while it waits", () => {
    const l = net().find((r) => r.route.name === "ICE Hamburg–Munich")!;
    const stood = (dir: 1 | -1) => {
      const at = new Set<number>();
      for (let t = 0; t < l.minutes; t += 0.25) {
        const r = runningAt(l, dir, 0, t)!;
        if (!r.standing) continue;
        // Standing only ever at a stop, and the card names that stop
        expect(l.stopAt[r.next]).toBeCloseTo(r.s, 12);
        at.add(r.next);
      }
      return at;
    };
    // Every station between the ends, each way (the ends only at departure)
    for (const dir of [1, -1] as const)
      for (let i = 1; i < l.stopAt.length - 1; i++) expect(stood(dir).has(i)).toBe(true);
  });

  it("runs the busiest lines more often with more trains, never less", () => {
    expect(headway(5, 1.5)).toBe(5);
    expect(headway(10, 1.5)).toBe(10);
    expect(headway(30, 1.5)).toBe(20);
    expect(headway(1440, 1.5)).toBe(1440);
  });

  it("keeps a steady timetable: departures every so often, each way", () => {
    const all = net();
    const now = Date.UTC(2026, 11, 13, 12);
    const running = trainsAt(all, now);
    expect(running.length).toBeGreaterThan(200);
    const ice = all.find((l) => l.route.name === "ICE Hamburg–Munich")!;
    const mine = running.filter((r) => r.laid === ice);
    // About journey time / headway trains each way
    const each = ice.minutes / ice.route.every;
    expect(mine.filter((r) => r.dir === 1).length).toBeGreaterThanOrEqual(Math.floor(each));
    expect(mine.filter((r) => r.dir === -1).length).toBeLessThanOrEqual(Math.ceil(each));
    // A minute of clock moves a train an hour of timetable
    const later = trainsAt([ice], now + 60000 / TIME_SCALE);
    expect(later.length).toBeGreaterThan(0);
  });

  it("runs more trains when asked, but keeps daily ones daily", () => {
    expect(headway(60, 1)).toBe(60);
    expect(headway(60, 1.5)).toBe(40);
    expect(headway(20, 2)).toBe(15);
    expect(headway(1440, 1.5)).toBe(1440);
    const all = net();
    const now = Date.UTC(2026, 11, 13, 12);
    expect(trainsAt(all, now, 1.5).length).toBeGreaterThan(trainsAt(all, now).length * 1.3);
  });

  it("follows one train from departure to arrival", () => {
    const ice = net().find((l) => l.route.name === "ICE Hamburg–Munich")!;
    const dep = Math.floor(timetableNow(Date.UTC(2026, 11, 13, 12)));
    expect(runningAt(ice, 1, dep, dep - 1)).toBeNull();
    const first = runningAt(ice, 1, dep, dep)!;
    expect(first.s).toBe(0);
    expect(first.standing).toBe(true);
    // Halfway there it is between the ends, heading for a later stop; at the end it is gone
    const mid = runningAt(ice, 1, dep, dep + ice.minutes / 2)!;
    expect(mid.s).toBeGreaterThan(0);
    expect(mid.next).toBeGreaterThan(0);
    expect(runningAt(ice, 1, dep, dep + ice.minutes)).toBeNull();
    // The other way it starts at the far end and heads back
    const back = runningAt(ice, -1, dep, dep + 1)!;
    expect(back.s).toBeGreaterThan(mid.s);
    expect(back.next).toBeLessThan(ice.stopAt.length - 1);
  });

  it("crosses the continent: long runs join far-apart cities", () => {
    const names = [
      "Rail Cargo Hamburg–Budapest",
      "European Sleeper Brussels–Prague",
      "TGV Lille–Marseille",
      "AVE Madrid–Seville",
    ];
    for (const n of names) {
      const l = net().find((r) => r.route.name === n);
      expect(l, n).toBeDefined();
      expect(l!.cum[l!.cum.length - 1] * l!.kmPer, n).toBeGreaterThan(400);
    }
  });
});

describe("each country's trains", () => {
  it("names a fleet for every country with a railway", () => {
    const withRail =
      "GBR IRL FRA BEL NLD LUX DEU DNK NOR SWE FIN EST LVA LTU POL CZE SVK AUT CHE HUN ITA ESP PRT SVN HRV SRB BIH MNE MKD KOS ALB GRC BGR ROU MDA UKR BLR RUS KAZ GEO AZE ARM TUR MAR DZA TUN EGY";
    for (const a3 of withRail.split(" ")) {
      expect(meta.countries.some((c) => c.a3 === a3)).toBe(true);
      expect(TRAINS.some((t) => t.country === a3)).toBe(true);
    }
    expect(new Set(TRAINS.map((t) => t.id)).size).toBe(TRAINS.length);
  });

  it("finds the country under a point", () => {
    const at = (lat: number, lon: number) => meta.countries[countryAt(countries, lonToX(lon), latToY(lat)) - 1]?.a3;
    expect(at(52.37, 4.9)).toBe("NLD");
    expect(at(48.2, 16.37)).toBe("AUT");
    expect(at(41.0, 29.1)).toBe("TUR");
    expect(at(45, -20)).toBeUndefined();
  });

  it("picks home trains mostly, a visitor now and then", () => {
    let seed = 1;
    const random = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
    const picks = Array.from({ length: 700 }, () => pickTrain("NLD", true, false, random));
    const home = picks.filter((t) => t.country === "NLD").length;
    expect(home / picks.length).toBeGreaterThan(0.75);
    expect(picks.some((t) => t.country !== "NLD")).toBe(true);
    expect(fleetOf("ISL").home[0].id).toBe("generic-ic");
    // Nowhere in particular: plain trains, never the heritage Orient Express
    expect(fleetOf("").home.map((t) => t.id)).not.toContain("orient");
  });
});

describe("ferries", () => {
  const countries2 = parseLayer(read("net/countries-2.bin"));
  const lakes2 = parseLayer(read("net/lakes-2.bin"));
  it("sail on open water from port to port", () => {
    const bad: string[] = [];
    const t0 = performance.now();
    const laid = new SeaNet(countries2).layAll();
    console.log(`ferries laid in ${Math.round(performance.now() - t0)} ms`);
    for (const l of laid) {
      const f = l.route;
      const ports = f.stops.filter((s) => !s[0].startsWith("~")).map(([, lat, lon]) => [lonToX(lon), latToY(lat)]);
      const total = l.cum[l.cum.length - 1];
      const step = 1 / l.kmPer; // a kilometre
      let run = 0;
      for (let s = 0; s <= total; s += step) {
        const p = poseAt(l, s);
        const nearPort = ports.some(([x, y]) => Math.hypot(x - p.x, y - p.y) * l.kmPer < 5);
        const land = !nearPort && countryAt(countries2, p.x, p.y) > 0 && countryAt(lakes2, p.x, p.y) === 0;
        if (land) run++;
        if (run && (!land || s + step > total)) {
          const lon = p.x * 360 - 180;
          const lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * p.y))) * 180) / Math.PI;
          // Natural Earth's coast fills in estuaries, harbours and skerries: a few kilometres near a port is that
          const nearAPort = ports.some(([x, y]) => Math.hypot(x - p.x, y - p.y) * l.kmPer < 40);
          if (run > (nearAPort ? 4 : 1))
            bad.push(`${f.name}: ${run} km of land before ${lat.toFixed(2)}, ${lon.toFixed(2)}`);
          run = 0;
        }
      }
    }
    expect(bad).toEqual([]);
  });

  it("keep a timetable like the trains", () => {
    const lines = new SeaNet(countries2).layAll();
    const now = Date.UTC(2026, 11, 13, 12);
    const sailing = trainsAt(lines, now);
    expect(sailing.length).toBeGreaterThan(40);
    const dover = lines.find((l) => l.route.name.startsWith("P&O Dover"))!;
    expect(dover.stops).toEqual(["Dover", "Calais"]);
    // About 33 km at 40 km/h: some 50 minutes
    expect(dover.minutes).toBeGreaterThan(35);
    expect(dover.minutes).toBeLessThan(70);
  });
});
