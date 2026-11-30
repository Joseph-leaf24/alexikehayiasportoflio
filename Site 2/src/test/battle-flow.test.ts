import { describe, expect, it } from "vitest";
import { runHeadless, TICK } from "@/engine";
import { BattleGame } from "@/battle";
import { FLOW, startFinale, WAVES } from "@/battle/flow";
import { SQUAD, START_X } from "@/battle/squad";

describe("level flow", () => {
  it("steps through the intensity waves, each setting how many enemies the spawner keeps", () => {
    const g = new BattleGame({ seed: 2 });
    runHeadless(g.world, TICK);
    const flow = g.world.res(FLOW);
    expect(flow.phase).toBe("play");
    expect(flow.waveName).toBe("Skirmish");
    expect(flow.k).toBe(1);
    runHeadless(g.world, 26);
    expect(flow.waveName).toBe("Assault");
    expect(flow.k).toBe(WAVES[2].k);
    runHeadless(g.world, 25);
    expect(flow.waveName).toBe("Lull");
    expect(flow.k).toBeLessThan(1);
  });

  it("ends each level with a finale, salvo and nuke in turn, then whites out and starts the next level ahead", () => {
    const g = new BattleGame({ seed: 6, feature: { flow: { finaleAfter: 5 } } });
    const flow = g.world.res(FLOW);
    const sq = g.world.res(SQUAD);
    const finales: string[] = [];
    const ended: number[] = [];
    let held = false;
    let white = 0;
    let startedAt = 0;
    g.world.events.on("levelEnd", (e) => ended.push(e.no));
    g.world.events.on("levelStart", (e) => {
      if (e.no === 2) startedAt = sq.advance;
    });
    let phase = flow.phase;
    runHeadless(g.world, 45, {
      onTick: () => {
        if (flow.phase !== phase && flow.phase === "finale") finales.push(flow.finale);
        phase = flow.phase;
        held ||= flow.phase === "finale" && Number.isFinite(sq.holdAt);
        white = Math.max(white, g.screen.white);
      },
    });
    expect(finales.slice(0, 2)).toEqual(["salvo", "nuke"]);
    expect(ended.slice(0, 2)).toEqual([1, 2]);
    expect(g.level.no).toBeGreaterThanOrEqual(3);
    expect(held).toBe(true);
    expect(white).toBeGreaterThan(0.9);
    // The next level is the ground ahead: the squad doesn't go back to the start
    expect(startedAt).toBeGreaterThan(START_X + 100);
  });

  it("in endless mode no finale comes, and a finale already running isn't started twice", () => {
    const g = new BattleGame({ seed: 8, feature: { flow: { finaleAfter: 3 } } });
    const flow = g.world.res(FLOW);
    flow.endless = true;
    runHeadless(g.world, 15);
    expect(g.level.no).toBe(1);
    expect(flow.phase).toBe("play");
    startFinale(g, "nuke");
    startFinale(g, "salvo");
    expect(flow.finale).toBe("nuke");
    expect(flow.waveName).toBe("");
    expect(flow.k).toBe(0);
  });
});

describe("the transport jet", () => {
  it("flies a downed player back in, drops them under a parachute, then leaves", () => {
    const g = new BattleGame({ seed: 3 });
    const sq = g.world.res(SQUAD);
    runHeadless(g.world, 4);
    const back: number[] = [];
    g.world.events.on("playerRespawned", (e) => back.push(e.player));
    g.kill(sq.players[2]);
    let jet = false;
    let gone = false;
    runHeadless(g.world, 40, {
      onTick: () => {
        if (sq.jetId) jet = true;
        else if (jet) gone = true;
      },
    });
    expect(jet).toBe(true);
    expect(back).toContain(2);
    expect(gone).toBe(true);
  });
});
