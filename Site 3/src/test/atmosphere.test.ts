// @vitest-environment node
import { describe, expect, it } from "vitest";
import { Atmosphere, type Frame } from "../map/atmosphere";

const view = { cx: 0.5, cy: 0.5, zoom: 8, width: 800, height: 600 };
const W = 384 * 2 ** view.zoom;
const frame = (t: number): Frame => ({
  W,
  dpr: 1,
  ox: view.width / 2 - view.cx * W,
  oy: view.height / 2 - view.cy * W,
  width: 800,
  height: 600,
  t,
});

describe("the sky", () => {
  it("glints only where the map shows water", () => {
    // Water to the west of the centre, land to the east
    const sky = new Atmosphere({ view, darkAt: () => 0, waterAt: (x) => x < 0.5, osmTiles: () => [] });
    for (let t = 0; t < 2000; t += 50) sky.update(frame(t), 50);
    const glints = (sky as unknown as { glints: { x: number }[] }).glints;
    expect(glints.length).toBeGreaterThan(0);
    expect(glints.every((g) => g.x < 0.5)).toBe(true);
  });

  it("sends flocks across and lets them leave", () => {
    const sky = new Atmosphere({ view, darkAt: () => 0, waterAt: () => false, osmTiles: () => [] });
    const flocks = () => (sky as unknown as { flocks: { x: number; y: number }[] }).flocks;
    let t = 0;
    for (; t < 600000 && !flocks().length; t += 100) sky.update(frame(t), 100);
    expect(flocks().length).toBeGreaterThan(0);
    const start = { ...flocks()[0] };
    sky.update(frame(t + 1000), 1000);
    if (flocks().length) expect(flocks()[0].x !== start.x || flocks()[0].y !== start.y).toBe(true);
  });
});
