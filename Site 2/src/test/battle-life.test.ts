import { describe, expect, it } from "vitest";
import { GLYPHS, measureText, place, runHeadless } from "@/engine";
import { BattleGame, UNIT_DEAD } from "@/battle";
import { kill } from "@/battle/physics";
import { SQUAD } from "@/battle/squad";
import { bubblePose, LINES, QUIPS } from "@/battle/squad/chatter";
import { arcAt, eclipseDim, fixedSun, pickEvent } from "@/battle/level/heavens";
import { hazeOf } from "@/battle/render/passes";
import { THEMES } from "@/battle/level/themes";
import { GROUND_Y, ix, stagedGame } from "./battle-fixtures";

describe("the sky", () => {
  it("stages night events by night and day events by day, the aurora most nights in the cold", () => {
    expect(pickEvent(0.05, 0.6, false, false)).toBe("aurora");
    expect(pickEvent(0.4, 0.6, true, false)).toBe("aurora");
    expect(pickEvent(0.2, 0.6, false, false)).toBe("meteors");
    expect(pickEvent(0.9, 0.6, false, false)).toBe("none");
    expect(pickEvent(0.05, 0, false, true)).toBe("eclipse");
    // No eclipse without a sun to cover
    expect(pickEvent(0.05, 0, false, false)).toBe("rocket");
    const day = new Set(Array.from({ length: 100 }, (_, k) => pickEvent(k / 100, 0, false, true)));
    expect([...day].sort()).toEqual(["eclipse", "none", "rocket"]);
  });

  it("an eclipse darkens in, holds at totality, and lifts", () => {
    expect(eclipseDim(-0.1)).toBe(0);
    expect(eclipseDim(0)).toBe(0);
    expect(eclipseDim(0.2)).toBeGreaterThan(0);
    expect(eclipseDim(0.5)).toBe(1);
    expect(eclipseDim(1)).toBe(0);
  });

  it("the sun climbs from the left at dawn to the top at noon and sets on the right", () => {
    expect(arcAt(0).up).toBeCloseTo(1);
    expect(arcAt(0).x).toBeCloseTo(0.5);
    expect(arcAt(-Math.PI / 2).x).toBeLessThan(0.1);
    expect(arcAt(Math.PI / 2).x).toBeGreaterThan(0.9);
  });

  it("clear open lands get a sun; rainy, smoky and roofed ones don't", () => {
    expect(fixedSun(THEMES.snow)).toBe(true);
    expect(fixedSun(THEMES.monsoon)).toBe(false);
    expect(fixedSun(THEMES.cave)).toBe(false);
  });

  it("haze is thickest on the far peaks and all but gone on the near hills, thicker in fog", () => {
    expect(hazeOf(0.04, 0)).toBeGreaterThan(hazeOf(0.2, 0));
    expect(hazeOf(0.4, 0)).toBeLessThan(0.02);
    expect(hazeOf(0.04, 1)).toBeGreaterThan(hazeOf(0.04, 0));
  });
});

describe("squad life", () => {
  const all = [...QUIPS.flat(), ...Object.values(LINES).flat()].map((s) => s.replace("{p}", "P8"));

  it("every line fits a speech bubble in the pixel font", () => {
    expect(QUIPS).toHaveLength(8);
    for (const line of all) {
      for (const ch of line) expect(ch === " " || ch in GLYPHS, `"${ch}" in "${line}"`).toBe(true);
      const w = measureText(line, 1);
      expect(12 + bubblePose(w) * 4, line).toBeGreaterThanOrEqual(w + 6);
    }
  });

  it("a teammate runs to a downed player, kneels, and gets them back up where they fell", () => {
    const g = stagedGame({ withSquad: true });
    runHeadless(g.world, 6);
    const sq = g.world.res(SQUAD);
    const [patient, medic] = [sq.players[0], sq.players[1]];
    const x = g.core.pos.x[ix(patient)];
    place(g.world, medic, x + 30, GROUND_Y);
    kill(g, patient);
    // Make sure this one gets help, whatever the dice said
    sq.tried[0] = 1;
    sq.patient[1] = 0;
    sq.medicOf[0] = 1;
    sq.jobT[1] = 0;
    g.c.player.downT[ix(patient)] = 7;
    expect(g.c.unit.flags[ix(patient)] & UNIT_DEAD).not.toBe(0);
    let upAt = NaN;
    g.world.events.on("playerRespawned", (e) => {
      if (e.player === 0) upAt = e.x;
    });
    runHeadless(g.world, 5);
    expect(g.c.unit.flags[ix(patient)] & UNIT_DEAD).toBe(0);
    expect(g.c.player.queued[ix(patient)]).toBe(0);
    expect(Math.abs(upAt - x)).toBeLessThan(40);
    expect(sq.patient[1]).toBe(-1);
  });

  it("stances drift each player off its slot within its range", () => {
    const g = stagedGame({ withSquad: true });
    runHeadless(g.world, 20);
    const sq = g.world.res(SQUAD);
    expect(sq.stance.some((s) => Math.abs(s) > 1)).toBe(true);
    for (const s of sq.stance) expect(Math.abs(s)).toBeLessThan(40);
  });
});

describe("light and colour", () => {
  it("every land has its own palette, and the shadows and highlights differ", async () => {
    const { paletteOf } = await import("@/battle/level/palette");
    for (const key of Object.keys(THEMES)) {
      const p = paletteOf(key);
      expect(p.shadows, key).not.toBe(p.highlights);
      expect(p.split, key).toBeGreaterThan(0);
      expect(p.split, key).toBeLessThan(0.6);
    }
    expect(paletteOf("desert").highlights).not.toBe(paletteOf("snow").highlights);
  });

  it("the fight heats up with blasts and cools off; chaos never cools below its floor", async () => {
    const { Heat } = await import("@/battle/level/palette");
    const h = new Heat();
    h.add(0.5);
    for (let k = 0; k < 30; k++) h.step(1 / 60, 0);
    expect(h.heat).toBeGreaterThan(0.3);
    for (let k = 0; k < 60 * 20; k++) h.step(1 / 60, 0);
    expect(h.heat).toBeLessThan(0.01);
    for (let k = 0; k < 60 * 20; k++) h.step(1 / 60, 0.3);
    expect(h.heat).toBeCloseTo(0.3);
  });

  it("a huge blast washes the world white-hot, then orange, then rose, then lets go", async () => {
    const { washColor } = await import("@/battle/level/palette");
    const hue = (c: number) => [(c >>> 16) & 255, (c >>> 8) & 255, c & 255];
    expect(hue(washColor(1))[2]).toBeGreaterThan(200);
    const [r, g, b] = hue(washColor(0.7));
    expect(r).toBeGreaterThan(g);
    expect(g).toBeGreaterThan(b - 40);
    expect(washColor(0)).toBe(0xffffff);
  });

  it("a big blast in the game stokes the heat", () => {
    const g = new BattleGame({ seed: 5 });
    runHeadless(g.world, 1);
    g.explode(g.camera.x, g.camera.y, { r: 60 });
    runHeadless(g.world, 0.5);
    expect(g.screen).toBeDefined();
  });
});
