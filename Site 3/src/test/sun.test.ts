import { describe, expect, it } from "vitest";
import { darkness, subsolarPoint, sunAltitude } from "../map/sun";

describe("sun", () => {
  it("stands over the tropic of Cancer at the June solstice noon UTC", () => {
    const s = subsolarPoint(new Date(Date.UTC(2026, 5, 21, 12, 0)));
    expect(s.lat).toBeCloseTo(23.44, 0);
    expect(Math.abs(s.lon)).toBeLessThan(3);
  });

  it("is up in Brussels at noon and down at midnight", () => {
    const noon = subsolarPoint(new Date(Date.UTC(2026, 2, 20, 11, 0)));
    const midnight = subsolarPoint(new Date(Date.UTC(2026, 2, 20, 23, 0)));
    expect(sunAltitude(noon, 50.85, 4.35)).toBeGreaterThan(30);
    expect(sunAltitude(midnight, 50.85, 4.35)).toBeLessThan(-30);
  });

  it("darkens through twilight", () => {
    expect(darkness(20)).toBe(0);
    expect(darkness(-20)).toBe(1);
    const mid = darkness(-3);
    expect(mid).toBeGreaterThan(0);
    expect(mid).toBeLessThan(1);
  });
});
