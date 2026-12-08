/** The director's cuts, the difficulty ramp, the metro, the works, the mines, the ordnance art, the B-52 and the APC. */
import { describe, expect, it } from "vitest";
import { runHeadless, TICK } from "@/engine";
import { BattleGame } from "@/battle";
import { ORDNANCE } from "@/battle/art";
import { TIERS, tierOf } from "@/battle/flow";
import { createLevel, extend, type Spawn } from "@/battle/level/blocks";
import { DIRECTOR, highlight } from "@/battle/level/director";
import { doorsAt, stepTrain } from "@/battle/level/metro";
import { haulAt, HAULERS } from "@/battle/level/works";
import { minerPose } from "@/battle/level/mines";
import { THEMES } from "@/battle/level/themes";
import { SQUAD } from "@/battle/squad";
import { b52Strike, bombersOf } from "@/battle/squad/bomber";
import { ridersOf, riding } from "@/battle/squad/apc";
import { UNIT_HIDDEN } from "@/battle/game/components";
import { buried, ix } from "./battle-fixtures";

/** The spawns of a level that has only `piece` to build, `cols` columns of it. */
function piece(theme: string, piece: string, cols = 900, seed = 3): Spawn[] {
  const t = { ...THEMES[theme], features: { [piece]: 1 } };
  const L = createLevel(t, seed);
  return extend(L, cols);
}

describe("difficulty ramp", () => {
  it("climbs a tier a level from Easy to Extremely hard, and stays there", () => {
    expect(tierOf(1).name).toBe("Easy");
    expect(tierOf(TIERS.length).name).toBe("Extremely hard");
    expect(tierOf(40)).toBe(TIERS[TIERS.length - 1]);
    for (let k = 1; k < TIERS.length; k++) {
      expect(TIERS[k].k).toBeGreaterThan(TIERS[k - 1].k);
      expect(TIERS[k].vehicles).toBeGreaterThan(TIERS[k - 1].vehicles);
    }
  });
});

describe("director", () => {
  it("cuts in with a caption, leans the shot over, then waits a random gap before the next", () => {
    const g = new BattleGame({ seed: 5 });
    runHeadless(g.world, 8);
    const d = g.world.res(DIRECTOR);
    const sq = g.world.res(SQUAD);
    d.next = 0;
    sq.focus = NaN;
    const x = g.camera.right + 200;
    expect(highlight(g, x, "TEST")).toBe(true);
    expect(sq.cut).toBe(x);
    expect(d.next - g.now).toBeGreaterThan(11);
    // Too soon for another
    expect(highlight(g, x, "AGAIN")).toBe(false);
    const before = g.camera.x;
    runHeadless(g.world, 1.5);
    expect(g.camera.x - before).toBeGreaterThan(40);
    runHeadless(g.world, 4);
    expect(Number.isNaN(sq.cut)).toBe(true);
  });

  it("calls cuts of its own over a long run", () => {
    const g = new BattleGame({ seed: 9 });
    runHeadless(g.world, 120);
    expect(g.world.res(DIRECTOR).cuts).toBeGreaterThanOrEqual(2);
  });
});

describe("metro", () => {
  it("calls at every station with the doors opening and closing, and turns back at the end of the line", () => {
    const line = { x0: 0, x1: 1000, y: 100, stops: [100, 500, 900], trains: [] };
    const tr = { x: 100, dir: 1 as 1 | -1, v: 0, next: 0, dwell: 0, cars: 3, look: 0 };
    const calls: number[] = [];
    let opened = 0,
      reversed = false;
    for (let k = 0; k < 4000; k++) {
      const was = tr.dwell;
      stepTrain(line, tr, 1 / 30);
      if (was < 0 && tr.dwell === 0) calls.push(tr.x);
      if (doorsAt(tr.dwell) === 1) opened++;
      if (tr.dir < 0) reversed = true;
      // On the move the doors are shut
      if (tr.dwell < 0) expect(doorsAt(tr.dwell)).toBe(0);
    }
    expect(calls.slice(0, 3)).toEqual([500, 900, 500]);
    expect(opened).toBeGreaterThan(0);
    expect(reversed).toBe(true);
    expect(doorsAt(0)).toBe(0);
  });

  it("runs a long line with several stations deep under an underground level", () => {
    const s = piece("metroline", "deepmetro");
    const lines = s.filter((p) => p.kind === "metro");
    expect(lines.length).toBeGreaterThanOrEqual(2);
    const ex = lines[0].extra!;
    expect(ex[1] - ex[0]).toBeGreaterThan(1200);
    expect(ex.length - 2).toBeGreaterThanOrEqual(4);
    expect(THEMES.metroline.ceiling).toBe(true);
  });

  it("links an airport to the city by metro", () => {
    const s = piece("airbase", "airport");
    expect(s.some((p) => p.kind === "metro")).toBe(true);
    expect(s.some((p) => p.kind === "haul")).toBe(true);
  });
});

describe("works and mines", () => {
  it("send trucks up and down their haul roads, stopping at either end", () => {
    const run = 200;
    for (const h of HAULERS) {
      const [a0] = haulAt(0, run, h.speed, h.wait);
      const [a1, dir1] = haulAt(run / h.speed + h.wait / 2, run, h.speed, h.wait);
      expect(a0).toBe(0);
      expect(a1).toBe(run);
      expect(dir1).toBe(1);
    }
    expect(piece("industry", "powerplant").filter((p) => p.kind === "haul").length).toBeGreaterThanOrEqual(2);
    expect(piece("hq", "milbase").some((p) => p.kind === "haul")).toBe(true);
  });

  it("dig big mines with coal and gold lines and miners at work", () => {
    const s = piece("canyon", "mineshaft", 1200);
    const rails = s.filter((p) => p.kind === "minerail");
    expect(rails.length).toBeGreaterThanOrEqual(2);
    expect(new Set(rails.map((p) => p.extra![2]))).toEqual(new Set([0, 1]));
    expect(rails[0].extra![1] - rails[0].extra![0] + (rails[1].extra![1] - rails[1].extra![0])).toBeGreaterThan(600);
    expect(s.filter((p) => p.kind === "miner").length).toBeGreaterThanOrEqual(3);
    expect(new Set(Array.from({ length: 20 }, (_, k) => minerPose(k * 0.18, 0))).size).toBe(4);
  });
});

describe("ordnance and the B-52", () => {
  it("draws every big round as itself", () => {
    const g = new BattleGame({ seed: 2 });
    for (const id of ORDNANCE) expect(g.content.art.has(id)).toBe(true);
    const defs = g.content.projectiles;
    for (const id of [
      "regime.missile",
      "flow.warhead",
      "flow.warhead.big",
      "flow.warhead.small",
      "squad.nuke.bomb",
    ].filter((k) => defs.has(k)))
      expect(defs.get(defs.index(id)).art, id).toMatch(/^ord\./);
    let withArt = 0;
    for (let k = 1; k <= defs.size; k++) if (defs.get(k).explode && defs.get(k).art) withArt++;
    expect(withArt).toBeGreaterThanOrEqual(10);
  });

  it("flies a B-52 over to drop the bomb, a huge blast that wipes out the enemy round it", () => {
    const g = new BattleGame({ seed: 4 });
    runHeadless(g.world, 6);
    const blasts: number[] = [];
    let cells = 0;
    g.world.events.on("blast", (e) => {
      blasts.push(e.r);
      cells += e.cells;
    });
    const sq = g.world.res(SQUAD);
    const tx = sq.advance + 260;
    const foe = g.spawn("regime.trooper", tx + 80, g.terrain.surfaceY(tx + 80, 0), { force: true });
    const t = b52Strike(g, tx);
    expect(bombersOf(g)).toBe(1);
    expect(t).toBeGreaterThan(1);
    runHeadless(g.world, t + 1);
    expect(Math.max(...blasts)).toBeGreaterThanOrEqual(170);
    // It takes a great bite out of the land, crater and all
    expect(cells).toBeGreaterThan(900);
    expect(g.fighting(foe)).toBe(false);
  });
});

describe("APC", () => {
  it("rolls up, waits for the whole squad to get in, drives on and lets them out, never in the ground", () => {
    // (Not seed 6: that one keeps the squad down a mine, where no APC comes)
    const g = new BattleGame({ seed: 5 });
    let most = 0,
      offender = 0;
    runHeadless(g.world, 150, {
      onTick: () => {
        most = Math.max(most, ridersOf(g));
        offender ||= buried(g);
      },
    });
    // The whole squad gets in before it drives on
    expect(most).toBe(g.world.res(SQUAD).players.length);
    expect(offender).toBe(0);
    // Nobody is left hidden who isn't aboard or waiting to drop back in
    const { unit, player } = g.c;
    for (const id of g.world.res(SQUAD).players)
      if (!riding(g, id) && !player.queued[ix(id)]) expect(unit.flags[ix(id)] & UNIT_HIDDEN).toBe(0);
  });

  it("keeps the squad moving at a good pace", () => {
    const g = new BattleGame({ seed: 8 });
    const sq = g.world.res(SQUAD);
    runHeadless(g.world, TICK);
    const x0 = sq.advance;
    runHeadless(g.world, 30);
    expect(sq.advance - x0).toBeGreaterThan(400);
  });
});
