import { describe, expect, it } from "vitest";
import {
  clampView,
  fillZoom,
  fitZoom,
  latToY,
  lonToX,
  screenToWorld,
  visibleTiles,
  worldToScreen,
  wrapSpans,
  xToLon,
  yToLat,
  zoomAround,
  type View,
} from "../map/mercator";

const view: View = { cx: 0.52, cy: 0.33, zoom: 6, width: 1000, height: 600 };

describe("mercator", () => {
  it("round-trips longitude and latitude", () => {
    for (const lon of [-31, 0, 12.5, 45]) expect(xToLon(lonToX(lon))).toBeCloseTo(lon, 9);
    for (const lat of [27, 50.85, 71]) expect(yToLat(latToY(lat))).toBeCloseTo(lat, 9);
    expect(latToY(0)).toBeCloseTo(0.5, 12);
    expect(latToY(60)).toBeLessThan(latToY(30));
  });

  it("maps screen and world points both ways", () => {
    const w = screenToWorld(view, 384, 123, 456);
    const s = worldToScreen(view, 384, w.x, w.y);
    expect(s.x).toBeCloseTo(123, 6);
    expect(s.y).toBeCloseTo(456, 6);
    expect(screenToWorld(view, 384, 500, 300)).toEqual({ x: 0.52, y: 0.33 });
  });

  it("zooms around the anchor without moving it", () => {
    const before = screenToWorld(view, 384, 200, 100);
    const next = zoomAround(view, 384, 9.3, 200, 100);
    const after = screenToWorld(next, 384, 200, 100);
    expect(next.zoom).toBe(9.3);
    expect(after.x).toBeCloseTo(before.x, 12);
    expect(after.y).toBeCloseTo(before.y, 12);
  });

  it("clamps the centre north and south and the zoom, and wraps it east and west", () => {
    const b = { x0: 0.4, x1: 0.6, y0: 0.3, y1: 0.4 };
    expect(clampView({ ...view, cx: 0.9, cy: 0.1, zoom: 30 }, b, 2, 14)).toMatchObject({ cx: 0.9, cy: 0.3, zoom: 14 });
    expect(clampView({ ...view, cx: 1.25 }, b, 2, 14).cx).toBeCloseTo(0.25, 12);
    expect(clampView({ ...view, cx: -0.1 }, b, 2, 14).cx).toBeCloseTo(0.9, 12);
    expect(clampView({ ...view, zoom: 0 }, b, 2, 14).zoom).toBe(2);
  });

  it("keeps the window on the map north and south, and fills it at the least zoom", () => {
    const world = { x0: 0, x1: 1, y0: 0.0016, y1: 0.9984 };
    // At the pole the top edge of the window stops at the edge of the world
    const v = clampView({ ...view, cy: 0, zoom: 3 }, world, 1, 22, 384);
    const top = screenToWorld(v, 384, 0, 0).y;
    expect(top).toBeCloseTo(world.y0, 9);
    const bottom = screenToWorld(clampView({ ...view, cy: 1, zoom: 3 }, world, 1, 22, 384), 384, 0, view.height).y;
    expect(bottom).toBeCloseTo(world.y1, 9);
    // A wide and a tall window: at the least zoom the world covers both ways
    for (const [w, h] of [
      [3840, 1080],
      [800, 1600],
    ]) {
      const z = fillZoom(world, w, h, 384);
      expect(384 * 2 ** z).toBeGreaterThanOrEqual(w - 1e-6);
      expect((world.y1 - world.y0) * 384 * 2 ** z).toBeGreaterThanOrEqual(h - 1e-6);
    }
  });

  it("goes on round the world past 180°", () => {
    // Looking at the date line: a place just east of it shows to the right, not a world away
    const v = { ...view, cx: 0.999, zoom: 6 };
    const s = worldToScreen(v, 384, 0.001, v.cy);
    expect(s.x).toBeCloseTo(500 + 0.002 * 384 * 64, 6);
    const t = visibleTiles(v, 384, 6);
    expect(t.x0).toBeLessThan(64);
    expect(t.x1).toBeGreaterThanOrEqual(64);
    expect(wrapSpans(0.9, 1.1).map((s) => s.map((x) => +x.toFixed(6)))).toEqual([
      [0.9, 1],
      [0, 0.1],
    ]);
    expect(wrapSpans(-0.2, 0.1).map((s) => s.map((x) => +x.toFixed(6)))).toEqual([
      [0.8, 1],
      [0, 0.1],
    ]);
    expect(wrapSpans(0.2, 0.3)).toHaveLength(1);
  });

  it("fits a box and lists the tiles a view covers", () => {
    const b = { x0: 0.4, x1: 0.6, y0: 0.3, y1: 0.35 };
    const z = fitZoom(b, 1000, 600, 384);
    expect(384 * 2 ** z * 0.2).toBeCloseTo(1000, 6);
    const t = visibleTiles(view, 384, 6);
    expect(t.x0).toBeLessThanOrEqual(Math.floor(0.52 * 64));
    expect(t.x1).toBeGreaterThanOrEqual(Math.floor(0.52 * 64));
    expect(t.x1 - t.x0 + 1).toBeLessThanOrEqual(Math.ceil(1000 / 384) + 1);
  });
});
