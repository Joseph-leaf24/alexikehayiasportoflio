import { describe, expect, it } from "vitest";
import { Collider, byPriority, labelSpots, overlaps } from "../map/labels";
import { PlaceKind, type Place } from "../map/types";

const place = (name: string, kind: PlaceKind, pop: number): Place => ({
  name,
  kind,
  pop,
  x: 0,
  y: 0,
  minZoom: 3,
  cc: "FR",
});

describe("label placement", () => {
  it("detects overlapping boxes", () => {
    expect(overlaps({ x0: 0, y0: 0, x1: 10, y1: 10 }, { x0: 9, y0: 9, x1: 20, y1: 20 })).toBe(true);
    expect(overlaps({ x0: 0, y0: 0, x1: 10, y1: 10 }, { x0: 10, y0: 0, x1: 20, y1: 10 })).toBe(false);
  });

  it("refuses boxes that collide with ones already placed, across grid cells", () => {
    const c = new Collider(16);
    expect(c.tryAdd({ x0: 0, y0: 0, x1: 100, y1: 10 })).toBe(true);
    expect(c.tryAdd({ x0: 90, y0: 5, x1: 120, y1: 20 })).toBe(false);
    expect(c.tryAdd({ x0: 0, y0: 10, x1: 100, y1: 20 })).toBe(true);
    expect(c.fits({ x0: -50, y0: -50, x1: -1, y1: -1 })).toBe(true);
  });

  it("offers spots right, left, above and below a marker", () => {
    const [r, l, a, b] = labelSpots(100, 100, 4, 4, 40, 10, 2);
    expect(r).toEqual({ x0: 106, y0: 95, x1: 146, y1: 105 });
    expect(l.x1).toBe(94);
    expect(a.y1).toBe(94);
    expect(b.y0).toBe(106);
  });

  it("orders capitals, then cities, then by population", () => {
    const list = [
      place("v", PlaceKind.Village, 900),
      place("c", PlaceKind.City, 200000),
      place("k", PlaceKind.Capital, 100000),
      place("t2", PlaceKind.Town, 40000),
      place("t1", PlaceKind.Town, 50000),
    ].sort(byPriority);
    expect(list.map((p) => p.name)).toEqual(["k", "c", "t1", "t2", "v"]);
  });
});
