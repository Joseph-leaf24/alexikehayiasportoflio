import { describe, expect, it } from "vitest";
import { clipSegment, fillFeature, parseLayer, strokeFeature, type Grid } from "../map/geometry";
import { layerBuffer, square } from "./helpers";

// 10 × 10 pixels over Mercator [0, 1]: one pixel is 0.1 units
const grid: Grid = { size: 10, scale: 10, ox: 0, oy: 0 };
const count = (a: Uint8Array, v = 1) => a.reduce((n, x) => n + (x === v ? 1 : 0), 0);

describe("geometry layers", () => {
  it("parses features, rings and boxes", () => {
    const l = parseLayer(
      layerBuffer([
        [7, [square(0.2, 0.2, 0.4), [0.9, 0.9]]],
        [3, [[0.1, 0.1, 0.5, 0.1]]],
      ])
    );
    expect([...l.attrs]).toEqual([7, 3]);
    expect([...l.featRings]).toEqual([2, 1]);
    expect([...l.ringPoints]).toEqual([4, 1, 2]);
    expect(l.featBox[0]).toBeCloseTo(0.2, 6);
    expect(l.featBox[2]).toBeCloseTo(0.9, 6);
  });

  it("fills pixel centres inside a polygon, with even–odd holes and dots", () => {
    const l = parseLayer(
      layerBuffer([
        [1, [square(0.2, 0.2, 0.6), square(0.4, 0.4, 0.2)]],
        [2, [[0.05, 0.95]]],
      ])
    );
    const out = new Uint8Array(100);
    fillFeature(l, 0, grid, out, 1);
    fillFeature(l, 1, grid, out, 2);
    expect(count(out, 1)).toBe(36 - 4);
    expect(out[5 * 10 + 5]).toBe(0);
    expect(out[2 * 10 + 2]).toBe(1);
    expect(out[9 * 10 + 0]).toBe(2);
  });

  it("strokes lines pixel by pixel, clipped to the buffer", () => {
    const l = parseLayer(layerBuffer([[1, [[-5, 0.55, 5, 0.55]]]]));
    const out = new Uint8Array(100);
    strokeFeature(l, 0, grid, out, 4);
    expect(count(out, 4)).toBe(10);
    const wide = new Uint8Array(100);
    strokeFeature(l, 0, grid, wide, 4, 2);
    expect(count(wide, 4)).toBe(20);
  });

  it("clips segments to a square", () => {
    expect(clipSegment(-10, 5, 20, 5, 0, 10)).toEqual([0, 5, 10, 5]);
    expect(clipSegment(-10, -10, -5, -5, 0, 10)).toBeNull();
    expect(clipSegment(1, 1, 2, 2, 0, 10)).toEqual([1, 1, 2, 2]);
  });
});
