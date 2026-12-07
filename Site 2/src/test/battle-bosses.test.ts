/** Bosses: the director brings one 60 s in, holding the squad and the finale until it dies; each boss fights. */
import { describe, expect, it } from "vitest";
import { runHeadless, TICK } from "@/engine";
import { BattleGame, TEAM_SQUAD, type Feature } from "@/battle";
import { BOSS, liveBoss } from "@/battle/enemies/bosses";
import { advanceX } from "@/battle/enemies/vehicle";
import { FLOW } from "@/battle/flow";
import { LETTERBOX } from "@/battle/render/letterbox";
import { SQUAD } from "@/battle/squad";
import { drawEvery, GROUND_Y, stagedGame } from "./battle-fixtures";

const targets: Feature = {
  name: "targets",
  install(g) {
    g.content.units.register("test.friend", {
      name: "Friend",
      hw: 3,
      h: 15,
      hp: 100000,
      team: TEAM_SQUAD,
      art: "player.0.0",
    });
  },
};

/** The first seed (from 1) whose jungle level brings its boss, run to just after it comes. */
function bossGame(finaleAfter = 62): BattleGame {
  for (let seed = 1; seed < 12; seed++) {
    const g = new BattleGame({ seed, feature: { level: { theme: "jungle" }, flow: { finaleAfter } } });
    runHeadless(g.world, 61);
    if (liveBoss(g) !== 0) return g;
  }
  throw new Error("no seed brought a boss");
}

describe("battle army: bosses", () => {
  it("the director brings a boss 60 s in, holding the squad and the finale until it dies", () => {
    const g = bossGame();
    const b = g.world.res(BOSS);
    expect(["boss.tank", "boss.gunship"]).toContain(g.content.units.id(g.core.kind.def[b.id & 0xfffff]));
    expect(b.since).toBeGreaterThanOrEqual(60);
    // The intro: the letterbox is up, and the squad holds just ahead of where it stood
    expect(g.world.res(LETTERBOX).start).toBeGreaterThanOrEqual(0);
    expect(Number.isFinite(g.world.res(SQUAD).holdAt)).toBe(true);
    // Past the finale's time, but it waits while the boss lives
    runHeadless(g.world, 2, { onTick: drawEvery(g, 5) });
    expect(g.world.res(FLOW).phase).toBe("play");
    g.kill(b.id);
    runHeadless(g.world, 1);
    expect(liveBoss(g)).toBe(0);
    // The finale was due: it starts, and holds the squad 60 px on (the boss's release leaves that be)
    expect(g.world.res(FLOW).phase).toBe("finale");
    const sq = g.world.res(SQUAD);
    expect(sq.holdAt).toBeLessThan(sq.advance + 61);
  });

  it("a boss downed before the finale is due lets the squad move on", () => {
    const g = bossGame(300);
    g.kill(g.world.res(BOSS).id);
    runHeadless(g.world, 1);
    expect(g.world.res(FLOW).phase).toBe("play");
    expect(g.world.res(SQUAD).holdAt).toBe(Infinity);
  });

  for (const def of ["boss.tank", "boss.mech", "boss.gunship", "legion.colossus", "brood.queen"])
    it(`${def} comes in and hurts the squad`, () => {
      const g = stagedGame({ extra: [targets] });
      const friend = g.spawn("test.friend", 1200, GROUND_Y);
      const air = def === "boss.gunship";
      const x = advanceX(g) + 340;
      const id = g.spawn(def, x, air ? g.camera.top + 48 : GROUND_Y, { facing: -1, force: true });
      runHeadless(g.world, TICK * 2);
      let hits = 0;
      g.world.events.on("unitHurt", (e) => void (e.id === friend && hits++));
      runHeadless(g.world, 20, { onTick: drawEvery(g) });
      expect(g.fighting(id)).toBe(true);
      expect(hits).toBeGreaterThan(0);
    });
});
