// @vitest-environment node
/**
 * The trains and ferries of each region beyond Europe (src/map/world): every route laid on real
 * track, every ferry on open water, every country with a railway given a fleet. Run one region
 * with \`npx vitest run src/test/world.test.ts -t <region name>\`.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { SeaNet } from "../map/ferries";
import { FERRIES } from "../map/ferries";
import { parseLayer } from "../map/geometry";
import { latToY, lonToX } from "../map/mercator";
import { poseAt, RailNet, ROUTES, type LaidRoute } from "../map/railways";
import { countryAt, TRAIN, TRAINS } from "../map/trains";
import type { Meta } from "../map/types";
import { REGIONS } from "../map/world";

const DIR = path.resolve(__dirname, "../../public/data");
const read = (f: string) => new Uint8Array(fs.readFileSync(path.join(DIR, f))).buffer;
const meta = JSON.parse(Buffer.from(read("meta.json")).toString()) as Meta;
let rails: ReturnType<typeof parseLayer> | null = null;
let land: ReturnType<typeof parseLayer> | null = null;
let lakes: ReturnType<typeof parseLayer> | null = null;
const hiddenShare = (l: LaidRoute) => l.hidden.reduce((s, [a, b]) => s + b - a, 0) / l.cum[l.cum.length - 1];

describe.each(REGIONS)("$name", (region) => {
  it("gives every country with a railway its own fleet, with unique ids and known trains on every route", () => {
    for (const a3 of region.countries) {
      expect(
        meta.countries.some((c) => c.a3 === a3),
        `${a3} is a country on the map`
      ).toBe(true);
      expect(
        TRAINS.some((t) => t.country === a3),
        `${a3} has trains`
      ).toBe(true);
    }
    expect(new Set(TRAINS.map((t) => t.id)).size).toBe(TRAINS.length);
    for (const [name, train] of region.routes) expect(TRAIN[train], `${name}: train ${train}`).toBeDefined();
    expect(new Set(region.routes.map((r) => r[0])).size).toBe(region.routes.length);
  });

  it("lays every route on real track (out of sight only where the data has no line)", () => {
    if (!region.routes.length) return;
    rails ??= parseLayer(read("net/rails-2.bin"));
    const names = new Set(region.routes.map((r) => r[0]));
    const laid = new RailNet(
      rails,
      ROUTES.filter((r) => names.has(r.name))
    ).layAll();
    const report = laid
      .map(
        (l) => [l.route.name, Math.round(hiddenShare(l) * 100), Math.round(l.cum[l.cum.length - 1] * l.kmPer)] as const
      )
      .sort((a, b) => b[1] - a[1]);
    console.log(
      `${region.name}: ${laid.length} routes\n` +
        report.map(([n, p, km]) => `  ${p}% hidden, ${km} km  ${n}`).join("\n")
    );
    expect(laid.filter((l) => hiddenShare(l) > 0.25).map((l) => l.route.name)).toEqual([]);
  });

  it("sails every ferry on open water", () => {
    if (!region.ferries.length) return;
    land ??= parseLayer(read("net/countries-2.bin"));
    lakes ??= parseLayer(read("net/lakes-2.bin"));
    const names = new Set(region.ferries.map((f) => f[0]));
    const laid = new SeaNet(
      land,
      FERRIES.filter((f) => names.has(f.name))
    ).layAll();
    const bad: string[] = [];
    for (const l of laid) {
      const ports = l.route.stops
        .filter((s) => !s[0].startsWith("~"))
        .map(([, lat, lon]) => [lonToX(lon), latToY(lat)]);
      const total = l.cum[l.cum.length - 1];
      const step = 1 / l.kmPer;
      let run = 0;
      for (let s = 0; s <= total; s += step) {
        const p = poseAt(l, s);
        const nearPort = ports.some(([x, y]) => Math.hypot(x - p.x, y - p.y) * l.kmPer < 5);
        const onLand = !nearPort && countryAt(land, p.x, p.y) > 0 && countryAt(lakes, p.x, p.y) === 0;
        if (onLand) run++;
        if (run && (!onLand || s + step > total)) {
          const lon = p.x * 360 - 180;
          const lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * p.y))) * 180) / Math.PI;
          const nearAPort = ports.some(([x, y]) => Math.hypot(x - p.x, y - p.y) * l.kmPer < 40);
          if (run > (nearAPort ? 4 : 1))
            bad.push(`${l.route.name}: ${run} km of land before ${lat.toFixed(2)}, ${lon.toFixed(2)}`);
          run = 0;
        }
      }
    }
    expect(bad).toEqual([]);
  });
});
