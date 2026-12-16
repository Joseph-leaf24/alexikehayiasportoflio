import { describe, expect, it } from "vitest";
import { OSM_ROAD } from "../map/osmCodes";
import { FUEL, PLANT_REACH_M, plantReachM } from "../map/plants";
import { pavementM } from "../map/render";
import { DRIVE_LEFT } from "../map/vehicles";

describe("streets and wind farms", () => {
  it("puts people on the pavement, past the parking strip, and down the middle of footpaths", () => {
    expect(pavementM(OSM_ROAD.Path, 19)).toBe(0);
    // A side street close up: 3 m to the kerb, 2.3 m of parked cars, then the pavement
    expect(pavementM(OSM_ROAD.Minor, 19)).toBeGreaterThan(5.3);
    expect(pavementM(OSM_ROAD.Primary, 19)).toBeGreaterThan(pavementM(OSM_ROAD.Minor, 16));
  });

  it("keeps a wind farm in view while any of its turbines is", () => {
    // A 120 MW farm: 40 turbines 450 m apart, kilometres across
    expect(plantReachM(FUEL.Wind, 120, 15)).toBeGreaterThan(2000);
    expect(plantReachM(FUEL.Wind, 9, 15)).toBeLessThan(plantReachM(FUEL.Wind, 120, 15));
    expect(PLANT_REACH_M).toBeGreaterThanOrEqual(plantReachM(FUEL.Wind, 400, 15));
  });

  it("keeps traffic to the left where the country drives on the left", () => {
    for (const a3 of ["GBR", "JPN", "IND", "AUS", "ZAF", "THA"]) expect(DRIVE_LEFT.has(a3)).toBe(true);
    for (const a3 of ["DEU", "USA", "FRA", "CHN", "BRA", "VNM"]) expect(DRIVE_LEFT.has(a3)).toBe(false);
  });
});
