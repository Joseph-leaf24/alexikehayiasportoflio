import { describe, expect, it, vi } from "vitest";
import type { AtlasBuilder, Frame } from "@/engine";
import { BattleGame } from "@/battle";
import { ASSETS } from "@/battle/art/assets";
import { CATALOG } from "@/battle/art/catalog";
import { INSTALLS } from "@/battle/game/installs";
import { THEMES } from "@/battle/level/themes";
import { mockCanvas2d } from "./canvas-mock";

/** An atlas that just counts what it's given. */
function countingAtlas() {
  const ids: string[] = [];
  const atlas: AtlasBuilder = {
    add: (id) => ids.push(id) - 1,
    frame: (): Frame => ({ page: 0, x: 0, y: 0, w: 8, h: 8, ox: 0, oy: 0 }),
    index: (id) => ids.indexOf(id),
  };
  return { atlas, ids };
}

describe("battle art", () => {
  it("paints every art set the game registers, each into at least one frame, with no painter failing", () => {
    const drawn = mockCanvas2d();
    const errors = vi.spyOn(console, "error");
    const g = new BattleGame({ seed: 3, viewW: 640, viewH: 360 });
    const { atlas, ids } = countingAtlas();
    g.paintArt(atlas);
    const art = g.content.art;
    const empty: string[] = [];
    for (let k = 1; k <= art.size; k++) {
      // Both facings: a two-facing set paints each
      if (g.art.frame(k, 0, 1) < 0 || g.art.frame(k, 0, -1) < 0) empty.push(art.id(k));
    }
    // The cave is underground: no mountain peaks behind it
    expect(empty).toEqual(["backdrop.cave.peaks"]);
    expect(errors).not.toHaveBeenCalled();
    expect(drawn.calls).toBeGreaterThan(10_000);
    // Players, every theme's troops and backdrop layers, and every prop of the catalogue
    expect(ids.some((id) => id.startsWith("art:player.7.16:"))).toBe(true);
    for (const t of Object.values(THEMES)) {
      expect(art.has(`backdrop.${t.backdrop}.near`)).toBe(true);
      expect(art.has(`troop.${t.look}.mook`)).toBe(true);
    }
    for (const id of Object.keys(ASSETS)) expect(art.has(`asset.${id}`)).toBe(true);
    expect(Object.keys(CATALOG).every((id) => id in ASSETS)).toBe(true);
    g.dispose();
  });

  it("cuts the block sheet into a tile for every material variant the terrain draws", () => {
    mockCanvas2d();
    const g = new BattleGame({ seed: 5, viewW: 640, viewH: 360 });
    const { atlas, ids } = countingAtlas();
    g.paintArt(atlas);
    const tiles = g.terrain.tiles;
    expect(ids.filter((id) => id.startsWith("tile:")).length).toBeGreaterThan(200);
    // Air has no tile; grass does, in every variant
    expect(tiles.slice(0, 4).every((f) => f <= 0)).toBe(true);
    expect([...tiles].filter((f) => f > 0).length).toBeGreaterThan(200);
    g.dispose();
  });

  it("reports a broken painter once and draws that set as nothing, so the scene carries on", () => {
    mockCanvas2d();
    const errors = vi.spyOn(console, "error").mockImplementation(() => {});
    const broken = {
      name: "broken",
      install: (game: BattleGame) =>
        void game.content.art.register("test.broken", {
          paint: () => {
            throw new Error("no paint");
          },
        }),
    };
    const g = new BattleGame({ seed: 5, viewW: 640, viewH: 360, features: [...INSTALLS, broken] });
    const { atlas } = countingAtlas();
    g.paintArt(atlas);
    const k = g.art.index("test.broken");
    expect(g.art.frame(k, 0, 1)).toBe(-1);
    expect(g.art.frame(k, 0, 1)).toBe(-1);
    expect(g.art.poses(k)).toBe(0);
    expect(errors).toHaveBeenCalledTimes(1);
    // Headless (detached), lookups come back empty
    g.art.detach();
    expect(g.art.frame(1, 0, 1)).toBe(-1);
    g.dispose();
  });
});
