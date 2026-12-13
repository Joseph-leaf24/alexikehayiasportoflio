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
      expect(s.lat).toBeGreaterThan(30);
      expect(s.lat).toBeLessThan(72);
      expect(s.lon).toBeGreaterThan(-25);
      expect(s.lon).toBeLessThan(45);
      expect(s.zoom).toBeGreaterThanOrEqual(3);
      expect(s.zoom).toBeLessThanOrEqual(20);
    }
  });
});
