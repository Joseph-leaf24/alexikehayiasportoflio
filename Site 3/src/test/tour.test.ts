// @vitest-environment node
import { describe, expect, it } from "vitest";
import { SCENES, nextScene } from "../map/tour";

describe("wallpaper tour", () => {
  it("never shows the same place twice in a row", () => {
    for (let i = 0; i < SCENES.length; i++) {
      // A random draw that lands on the current scene moves on to the next one
      expect(nextScene(i, () => i / SCENES.length)).not.toBe(i);
    }
  });

  it("only visits places on the map, at zooms the map can show", () => {
    for (const s of SCENES) {
      // The whole world, within the map's Mercator limits
      expect(Math.abs(s.lat)).toBeLessThan(85);
      expect(Math.abs(s.lon)).toBeLessThanOrEqual(180);
      expect(s.zoom).toBeGreaterThanOrEqual(2);
      expect(s.zoom).toBeLessThanOrEqual(20);
    }
  });
});
