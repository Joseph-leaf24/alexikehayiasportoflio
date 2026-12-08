import { describe, expect, it } from "vitest";
import { runHeadless, TICK } from "@/engine";
import { BattleGame } from "@/battle";
import { FINALES, FLOW, startFinale, WAVES } from "@/battle/flow";
import { SQUAD, START_X } from "@/battle/squad";

describe("level flow", () => {
  it("deals the intensity waves at random, never one twice running, each setting how many enemies the spawner keeps", () => {
    const g = new BattleGame({ seed: 2, feature: { flow: { finaleAfter: 1000 } } });
    runHeadless(g.world, TICK);
    const flow = g.world.res(FLOW);
    expect(flow.phase).toBe("play");
    expect(flow.waveName).toBe("Skirmish");
    expect(flow.k).toBe(1);
    const waves = [flow.wave];
    runHeadless(g.world, 300, {
      onTick: () => {
        if (flow.wave !== waves[waves.length - 1]) waves.push(flow.wave);
        if (Number.isNaN(flow.kOverride)) expect(flow.k).toBe(WAVES[flow.wave].k);
      },
    });
    // 300 s of waves 18-40 s long: every one dealt was a change, and they vary
    expect(waves.length).toBeGreaterThanOrEqual(8);
    expect(waves.length - 1).toBe(flow.dealt);
    expect(new Set(waves).size).toBeGreaterThanOrEqual(3);
  });

  it("lasts five to seven minutes a level unless the options say, the same for the same seed", () => {
    const after = (seed: number) => {
      const g = new BattleGame({ seed });
      runHeadless(g.world, TICK);
      return g.world.res(FLOW).after;
    };
    const a = after(3);
    expect(a).toBeGreaterThanOrEqual(300);
    expect(a).toBeLessThanOrEqual(420);
    expect(after(3)).toBe(a);
    expect(new Set([1, 2, 3, 4, 5].map(after)).size).toBeGreaterThan(1);
  });

  it("ends each level with a finale, never the same twice running, then carries straight on into the next level", () => {
    const g = new BattleGame({ seed: 6, feature: { flow: { finaleAfter: 5 } } });
    const flow = g.world.res(FLOW);
    const sq = g.world.res(SQUAD);
    const finales: string[] = [];
    const ended: number[] = [];
    let held = false;
    let white = 0;
    let startedAt = 0;
    let seamless = false;
    let before = 0;
    g.world.events.on("levelEnd", (e) => {
      ended.push(e.no);
      if (e.no === 1) before = sq.advance;
    });
    g.world.events.on("levelStart", (e) => {
      if (e.no === 2) {
        startedAt = sq.advance;
        seamless = !!e.seamless;
      }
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
    expect(finales.length).toBeGreaterThanOrEqual(2);
    for (const f of finales) expect(FINALES).toContain(f);
    for (let k = 1; k < finales.length; k++) expect(finales[k]).not.toBe(finales[k - 1]);
    expect(ended.slice(0, 2)).toEqual([1, 2]);
    expect(g.level.no).toBeGreaterThanOrEqual(3);
    expect(held).toBe(true);
    // No white-out between levels: the battle never stops
    expect(white).toBeLessThan(0.5);
    // The next level is the ground ahead: the squad doesn't go back to the start, nor drop in again
    expect(startedAt).toBeGreaterThan(START_X + 100);
    expect(seamless).toBe(true);
    expect(startedAt).toBeGreaterThanOrEqual(before);
  });

  it("in endless mode no finale comes but the levels still count up, and a finale already running isn't started twice", () => {
    const g = new BattleGame({ seed: 8, feature: { flow: { finaleAfter: 3 } } });
    const flow = g.world.res(FLOW);
    flow.endless = true;
    let finales = 0;
    runHeadless(g.world, 15, { onTick: () => void (finales += flow.phase === "finale" ? 1 : 0) });
    expect(finales).toBe(0);
    expect(g.level.no).toBeGreaterThanOrEqual(3);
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
