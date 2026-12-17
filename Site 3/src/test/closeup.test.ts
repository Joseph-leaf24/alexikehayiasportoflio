// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  featureFrame,
  fillFeature,
  parseLayer,
  strokeFeature,
  strokeOffset,
  walkFeature,
  type Grid,
} from "../map/geometry";
import { speedFor } from "../map/life";
import { layerBuffer, square } from "./helpers";

// 40 × 40 pixels over Mercator [0, 1]
const grid: Grid = { size: 40, scale: 40, ox: 0, oy: 0 };
const count = (a: Uint8Array, v = 1) => a.reduce((n, x) => n + (x === v ? 1 : 0), 0);

describe("street-level geometry", () => {
  it("places tile-local coordinates by the layer's origin", () => {
    // A square in the second quarter of the world, stored local to that tile
    const l = parseLayer(layerBuffer([[1, [square(0.25, 0.25, 0.5)]]]), { ox: 0.5, oy: 0, k: 0.5 });
    expect(l.featBox[0]).toBeCloseTo(0.625, 6);
    const out = new Uint8Array(40 * 40);
    fillFeature(l, 0, grid, out, 1);
    // 0.625 – 0.875 across, 0.125 – 0.375 down: 10 × 10 pixels
    expect(count(out)).toBe(100);
    expect(out[10 * 40 + 30]).toBe(1);
  });

  it("strokes wide lines at their true width", () => {
    const l = parseLayer(layerBuffer([[1, [[0.25, 0.5, 0.75, 0.5]]]]));
    const out = new Uint8Array(40 * 40);
    strokeFeature(l, 0, grid, out, 1, 8);
    // 8 wide, and the round end reaches half the width past the end (x 10 → 6)
    const column = [...Array(40).keys()].filter((j) => out[j * 40 + 20]).length;
    expect(column).toBe(8);
    expect(out[20 * 40 + 6]).toBe(1);
    expect(out[20 * 40 + 5]).toBe(0);
  });

  it("draws lines beside a line, and walks along it", () => {
    const l = parseLayer(layerBuffer([[1, [[0.1, 0.5, 0.9, 0.5]]]]));
    const out = new Uint8Array(40 * 40);
    strokeOffset(l, 0, grid, out, 1, 5);
    strokeOffset(l, 0, grid, out, 2, -5);
    // Heading east, the right is south (y down)
    expect(out[25 * 40 + 20]).toBe(1);
    expect(out[15 * 40 + 20]).toBe(2);
    const seen: number[] = [];
    walkFeature(l, 0, grid, 4, (x, y, tx, ty, d) => {
      seen.push(d);
      expect(y).toBeCloseTo(20, 6);
      expect([tx, ty]).toEqual([1, 0]);
      expect(x).toBeCloseTo(4 + d, 6);
    });
    expect(seen).toEqual([0, 4, 8, 12, 16, 20, 24, 28]);
  });

  it("finds a building's long axis and size", () => {
    // 20 × 8 pixels, turned 90° (tall)
    const l = parseLayer(layerBuffer([[1, [[0.4, 0.2, 0.6, 0.2, 0.6, 0.7, 0.4, 0.7]]]]));
    const fr = featureFrame(l, 0, grid);
    expect(fr.cx).toBeCloseTo(20, 4);
    expect(fr.cy).toBeCloseTo(18, 4);
    expect(Math.abs(fr.ay)).toBeCloseTo(1, 4);
    expect(fr.half).toBeCloseTo(10, 4);
    expect(fr.width).toBeCloseTo(4, 4);
  });
});

describe("speeds", () => {
  it("are the real pace at every zoom", () => {
    // Far out a car barely creeps (11 m/s at 500 m to the pixel); at 0.1 m to the pixel, 11 m/s
    expect(speedFor("car", 500)).toBeCloseTo(11 / 500, 9);
    expect(speedFor("car", 0.1)).toBeCloseTo(110, 6);
    expect(speedFor("plane", 0.01)).toBe(320);
    // An airliner at zoom 5 (about 4.9 km to the CSS pixel) moves under 0.05 px a second
    expect(speedFor("plane", 4900)).toBeLessThan(0.05);
  });
});
