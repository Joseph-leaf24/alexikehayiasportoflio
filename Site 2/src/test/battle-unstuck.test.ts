/** The squad never stays stuck: soldiers shoot through any rock, a stalled squad gets on, a boss never strands it. */
import { describe, expect, it } from "vitest";
import { indexOf, materials, runHeadless, TILE } from "@/engine";
import { BattleGame } from "@/battle";
import { BOSS } from "@/battle/enemies/bosses";
import { SQUAD } from "@/battle/squad/squad";
import { breach } from "@/battle/squad/breach";

/** A soldier on foot in the fight. */
const soldier = (g: BattleGame) => g.world.res(SQUAD).players.find((id) => g.fighting(id))!;

describe("breaching", () => {
  it("shoots a passage through a wall of any material, but never the bedrock", () => {
    const g = new BattleGame({ seed: 3, feature: { enemies: { spawn: false }, level: { theme: "city" } } });
    runHeadless(g.world, 8);
    const id = soldier(g);
    const i = indexOf(id);
    const t = g.terrain;
    const c = Math.floor((g.core.pos.x[i] + g.core.body.hw[i]) / TILE);
    const feet = Math.floor((g.core.pos.y[i] - 1) / TILE);
    const kinds = [materials.REINFORCED, materials.STEEL, materials.BEDROCK, materials.STONE];
    for (let k = 0; k < 4; k++) for (let r = feet - 3; r <= feet; r++) t.set(c + k, r, kinds[k]);
    expect(breach(g, id, 1)).toBeGreaterThan(0);
    for (let r = feet - 2; r <= feet; r++) {
      expect(t.get(c, r)).not.toBe(materials.REINFORCED);
      expect(t.get(c + 1, r)).not.toBe(materials.STEEL);
      expect(t.get(c + 2, r)).toBe(materials.BEDROCK);
    }
  });

  it("gets a squad walled in by reinforced concrete from the ground to the sky on through it", () => {
    const g = new BattleGame({ seed: 5, feature: { enemies: { spawn: false }, level: { theme: "city" } } });
    runHeadless(g.world, 6);
    const sq = g.world.res(SQUAD);
    const t = g.terrain;
    const c0 = Math.floor((sq.advance + 90) / TILE);
    for (let c = c0; c < c0 + 16; c++) {
      const top = Math.floor(t.surfaceY(c * TILE + 4, 0) / TILE);
      for (let r = 0; r < top; r++) t.set(c, r, materials.REINFORCED);
    }
    runHeadless(g.world, 60);
    expect(sq.advance).toBeGreaterThan((c0 + 16) * TILE);
  });
});

describe("bosses", () => {
  it("wait for the squad to come up out of the metro before they arrive", () => {
    // A world where the boss used to come in on the street with half the squad down the stairwell to the metro
    const g = new BattleGame({ seed: 2, feature: { level: { theme: "megacity" } } });
    let under = -1;
    runHeadless(g.world, 100, {
      onTick: () => {
        if (under >= 0 || !g.world.res(BOSS).id) return;
        under = 0;
        for (const id of g.world.res(SQUAD).players) {
          if (!g.fighting(id)) continue;
          const i = indexOf(id);
          if (g.terrain.surfaceY(g.core.pos.x[i], 0) < g.core.pos.y[i] - 8 * TILE) under++;
        }
      },
    });
    expect(under).toBe(0);
  });
});
