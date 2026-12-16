import { describe, expect, it } from "vitest";
import { localTime, schedule, SITE } from "../map/errands";
import { OSM_ROAD } from "../map/osmCodes";
import { pickVehicle, trafficOf, VEHICLE } from "../map/vehicles";

describe("city life", () => {
  it("fills offices in the morning and empties them in the evening, schools only on weekdays", () => {
    const [am, amIn] = schedule(SITE.Office, 8, true);
    const [pm, pmIn] = schedule(SITE.Office, 17.5, true);
    expect(am).toBeGreaterThan(2);
    expect(amIn).toBeGreaterThan(0.8);
    expect(pm).toBeGreaterThan(2);
    expect(pmIn).toBeLessThan(0.2);
    expect(schedule(SITE.School, 8, false)[0]).toBe(0);
    expect(schedule(SITE.Shop, 3, true)[0]).toBeLessThan(0.1);
    expect(schedule(SITE.Hospital, 3, true)[0]).toBeGreaterThan(0.2);
  });

  it("keeps the local time to the daytime while the map shows day", () => {
    // Midnight UTC on a Monday in Greenwich
    const monday = Date.UTC(2026, 11, 14, 0, 0);
    const [h, weekday] = localTime(0, false, monday);
    expect(h).toBeGreaterThanOrEqual(10);
    expect(h).toBeLessThan(16);
    expect(weekday).toBe(true);
    expect(localTime(0, true, monday)[0]).toBe(0);
    expect(localTime(0, true, Date.UTC(2026, 11, 13, 3))[1]).toBe(false);
  });

  it("fills Hanoi's streets with scooters and keeps bicycles off the motorways", () => {
    const vn = trafficOf("VNM");
    const nl = trafficOf("NLD");
    const count = (t: typeof vn, cls: number, vt: number) => {
      let n = 0;
      for (let i = 0; i < 1000; i++) if (pickVehicle(cls, (i + 0.5) / 1000, t) === vt) n++;
      return n;
    };
    expect(count(vn, OSM_ROAD.Minor, VEHICLE.Moto)).toBeGreaterThan(700);
    expect(count(nl, OSM_ROAD.Minor, VEHICLE.Bike)).toBeGreaterThan(350);
    expect(count(nl, OSM_ROAD.Motorway, VEHICLE.Bike)).toBe(0);
    expect(vn.motor).toBeGreaterThan(nl.motor);
    expect(trafficOf("ARE").people).toBeLessThan(trafficOf("IND").people);
  });
});
