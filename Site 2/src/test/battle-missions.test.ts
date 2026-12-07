/** The eight specials each do their thing, each mission ends its own way, and the orbital strike finds a crowd. */
import { describe, expect, it } from "vitest";
import { materials as M, runHeadless, TICK, TILE } from "@/engine";
import { BattleGame, TAG_INFANTRY, TEAM_REGIME, TEAM_SQUAD, UNIT_ALLIED, type Feature } from "@/battle";
import { FLOW } from "@/battle/flow";
import { DEFENCE, placeDefend } from "@/battle/flow/defend";
import { GOALS, MISSION, type MissionKind } from "@/battle/flow/missions";
import { ORBITAL } from "@/battle/flow/orbital";
import { RESCUE, placeRescue } from "@/battle/flow/rescue";
import { placeSabotage } from "@/battle/flow/sabotage";
import { SQUAD } from "@/battle/squad";
import { SPECIAL_FNS, SPECIALS } from "@/battle/squad/specials";
import { drawEvery, GROUND, GROUND_Y, ix, stagedGame } from "./battle-fixtures";

/** Enemy infantry that stands and soaks up a fight, and an enemy that isn't infantry. */
const foes: Feature = {
  name: "foes",
  install(g) {
    const base = { hw: 3, h: 15, hp: 5000, team: TEAM_REGIME, art: "player.0.0" };
    g.content.units.register("test.foe", { ...base, name: "Foe", tags: TAG_INFANTRY });
    g.content.units.register("test.crate", { ...base, name: "Crate" });
  },
};

/** A staged game with the squad on the ground, every special's own timer stopped. */
function specialsGame(): BattleGame {
  const g = stagedGame({ withSquad: true, extra: [foes] });
  g.world.res(SPECIALS).cooldown.fill(1e9);
  runHeadless(g.world, 2);
  return g;
}

/** Player p's entity, facing right, and its feet. */
function player(g: BattleGame, p: number) {
  const id = g.world.res(SQUAD).players[p];
  const i = ix(id);
  g.c.unit.facing[i] = 1;
  return { id, x: g.core.pos.x[i], y: g.core.pos.y[i] };
}

const foesAt = (g: BattleGame, xs: number[], def = "test.foe") =>
  xs.map((x) => g.spawn(def, x, GROUND_Y, { facing: -1, force: true }));

const fire = (g: BattleGame, p: number, id: number, target: number) => SPECIAL_FNS[p]!(g, p, id, target);
const kinds = (g: BattleGame) => g.world.res(SPECIALS).active.map((a) => a.kind);

describe("battle specials", () => {
  it("P1 Pipeline sets a barricade 2 cells wide and 3 high just ahead", () => {
    const g = specialsGame();
    const { id, x } = player(g, 0);
    const c0 = Math.floor((x + 16) / TILE);
    const bags = () => {
      let n = 0;
      for (let c = c0 - 3; c <= c0 + 3; c++)
        for (let r = GROUND - 5; r < GROUND; r++) n += +(g.terrain.get(c, r) === M.SANDBAG);
      return n;
    };
    const before = bags();
    fire(g, 0, id, 0);
    expect(bags() - before).toBe(6);
  });

  it("P2 Insight marks the five nearest enemies for 6 s", () => {
    const g = specialsGame();
    const { id, x } = player(g, 1);
    foesAt(
      g,
      [60, 80, 100, 120, 140, 160].map((d) => x + d)
    );
    runHeadless(g.world, TICK);
    fire(g, 1, id, 0);
    const marks = g.world.res(SPECIALS).marks;
    expect(marks.size).toBe(5);
    runHeadless(g.world, 6.2);
    expect(marks.size).toBe(0);
  });

  it("P3 Clustering lobs a bomb over the group that bursts into bomblets", () => {
    const g = specialsGame();
    const { id, x } = player(g, 2);
    const [t] = foesAt(g, [x + 110, x + 120, x + 130]);
    runHeadless(g.world, TICK);
    let bomblets = 0;
    g.world.events.on("blast", (e) => void (e.source === id && e.r === 12 && bomblets++));
    fire(g, 2, id, t);
    expect(kinds(g)).toContain("cluster");
    runHeadless(g.world, 4);
    expect(bomblets).toBeGreaterThanOrEqual(3);
    expect(kinds(g)).not.toContain("cluster");
  });

  it("P4 Deploy sets down a turret that fires; a second replaces the first; it folds away after 15 s", () => {
    const g = specialsGame();
    const { id, x } = player(g, 3);
    foesAt(g, [x + 90]);
    runHeadless(g.world, TICK);
    fire(g, 3, id, 0);
    const turret = () => g.world.res(SPECIALS).active.find((a) => a.kind === "turret")?.ids[0] ?? 0;
    const first = turret();
    expect(g.world.alive(first)).toBe(true);
    let hits = 0;
    g.world.events.on("unitHurt", (e) => void (e.source === turret() && hits++));
    runHeadless(g.world, 3, { onTick: drawEvery(g) });
    expect(hits).toBeGreaterThan(0);
    fire(g, 3, id, 0);
    runHeadless(g.world, TICK);
    expect(g.world.alive(first)).toBe(false);
    expect(kinds(g).filter((k) => k === "turret")).toHaveLength(1);
    const second = turret();
    runHeadless(g.world, 15.2);
    expect(g.world.alive(second)).toBe(false);
  });

  it("P5 Lock-on boxes the three nearest in sight, and 0.8 s later each takes 8", () => {
    const g = specialsGame();
    const { id, x } = player(g, 4);
    foesAt(g, [x + 80, x + 100, x + 120, x + 140]);
    runHeadless(g.world, TICK);
    fire(g, 4, id, 0);
    const lock = g.world.res(SPECIALS).active.find((a) => a.kind === "lock")!;
    expect(lock.ids).toHaveLength(3);
    const struck = new Set<number>();
    g.world.events.on("unitHurt", (e) => void (e.source === id && e.dmg === 8 && struck.add(e.id)));
    runHeadless(g.world, 1, { onTick: drawEvery(g, 3) });
    expect([...struck].sort()).toEqual([...lock.ids].sort());
  });

  it("P6 Persuade turns nearby infantry (only) to the squad for 10 s, then back", () => {
    const g = specialsGame();
    const { id, x } = player(g, 5);
    const turned = foesAt(g, [x + 60, x + 80, x + 100]);
    const [crate] = foesAt(g, [x + 70], "test.crate");
    runHeadless(g.world, TICK);
    fire(g, 5, id, 0);
    const team = (e: number) => g.core.team.id[ix(e)];
    for (const e of turned) {
      expect(team(e)).toBe(TEAM_SQUAD);
      expect(g.c.unit.flags[ix(e)] & UNIT_ALLIED).toBeTruthy();
    }
    expect(team(crate)).toBe(TEAM_REGIME);
    runHeadless(g.world, 10.2, { onTick: drawEvery(g) });
    for (const e of turned) {
      expect(team(e)).toBe(TEAM_REGIME);
      expect(g.c.unit.flags[ix(e)] & UNIT_ALLIED).toBe(0);
    }
  });

  it("P7 Experiment's gravity well drags enemies in, then bursts", () => {
    const g = specialsGame();
    const { id, x } = player(g, 6);
    const [foe] = foesAt(g, [x + 170]);
    runHeadless(g.world, TICK);
    const x0 = g.core.pos.x[ix(foe)];
    let burst = 0;
    g.world.events.on("blast", (e) => void (e.source === id && e.r === 30 && Math.abs(e.x - (x + 120)) < 4 && burst++));
    fire(g, 6, id, 0);
    runHeadless(g.world, 1, { onTick: drawEvery(g, 3) });
    expect(g.core.pos.x[ix(foe)]).toBeLessThan(x0 - 5);
    runHeadless(g.world, 2.2);
    expect(burst).toBe(1);
  });

  it("P8 Agents: three drones shoot the nearest enemy, and fold away when P8 goes down", () => {
    const g = specialsGame();
    const { id, x } = player(g, 7);
    foesAt(g, [x + 80]);
    runHeadless(g.world, TICK);
    let shots = 0;
    const shoot = g.shoot.bind(g);
    g.shoot = (def, ...rest) => {
      if (def === "squad.agent.shot") shots++;
      return shoot(def, ...rest);
    };
    fire(g, 7, id, 0);
    runHeadless(g.world, 2, { onTick: drawEvery(g, 3) });
    expect(shots).toBeGreaterThanOrEqual(3);
    g.kill(id);
    runHeadless(g.world, TICK * 2);
    expect(kinds(g)).not.toContain("agents");
  });
});

/** Level 1 of a jungle run, its mission swapped for `kind` with its objectives set out (and, if `near`, in view). */
function missionGame(kind: MissionKind, near = true, finaleAfter = 150) {
  const g = new BattleGame({ seed: 1, feature: { level: { theme: "jungle" }, flow: { finaleAfter } } });
  runHeadless(g.world, 0.5);
  const m = g.world.res(MISSION);
  Object.assign(m, { kind, goal: GOALS[kind], done: false, failed: false, left: 0, line: "", flash: false });
  m.places.length = 0;
  m.ids.length = 0;
  if (kind === "sabotage") placeSabotage(g, m);
  else if (kind === "rescue") placeRescue(g, m);
  else if (kind === "defend") placeDefend(g, m);
  if (near) {
    const a = g.world.res(SQUAD).advance;
    for (let k = 0; k < m.places.length; k++) m.places[k] = a + 60 + k * 50;
  }
  const banners: string[] = [];
  const banner = g.banner.bind(g);
  g.banner = (t, s, c, o) => {
    banners.push(`${t}/${s}`);
    banner(t, s, c, o);
  };
  return { g, m, flow: g.world.res(FLOW), banners };
}

describe("battle missions", () => {
  it("sabotage: three masts, counted down; the last brings the finale", () => {
    const { g, m, flow } = missionGame("sabotage");
    runHeadless(g.world, 0.5);
    expect(m.ids).toHaveLength(3);
    expect(m.line).toBe("3 masts left");
    const ids = [...m.ids];
    runHeadless(g.world, TICK, { onTick: drawEvery(g, 1) });
    g.kill(ids[0]);
    expect(m.line).toBe("2 masts left");
    g.kill(ids[1]);
    g.kill(ids[2]);
    expect(m.left).toBe(0);
    expect(flow.phase).toBe("play");
    runHeadless(g.world, 2.5, { onTick: drawEvery(g, 5) });
    expect(m.done).toBe(true);
    expect(flow.phase).toBe("finale");
  });

  it("rescue: each cage broken frees a hostage; the jet lifts them out and the finale comes", () => {
    const { g, m, flow } = missionGame("rescue");
    runHeadless(g.world, 0.5);
    const r = g.world.res(RESCUE);
    expect(r.cages).toHaveLength(3);
    runHeadless(g.world, TICK, { onTick: drawEvery(g, 1) });
    for (const c of [...r.cages]) g.kill(c);
    expect(r.hostages).toHaveLength(3);
    expect(m.line).toBe("Extraction inbound");
    // A hostage shot on the way out is replaced by another cage further on: here they all get out
    for (const h of r.hostages) g.core.health.hp[ix(h)] = g.core.health.max[ix(h)] = 1e6;
    let rescued = 0;
    const popup = g.popup.bind(g);
    g.popup = (t, ...rest) => {
      if (t === "RESCUED") rescued++;
      popup(t, ...rest);
    };
    runHeadless(g.world, 1, { onTick: drawEvery(g, 5) });
    expect(r.jet).not.toBe(0);
    runHeadless(g.world, 20, { onTick: () => !m.done });
    expect(rescued).toBe(3);
    expect(m.done).toBe(true);
    runHeadless(g.world, TICK * 2);
    expect(flow.phase).toBe("finale");
  });

  it("defend: the squad holds at the beacon, and holding it out wins", () => {
    const { g, m, flow } = missionGame("defend");
    const d = g.world.res(DEFENCE);
    const sq = g.world.res(SQUAD);
    runHeadless(g.world, 30, { onTick: () => Number.isNaN(d.left) });
    expect(g.world.alive(d.beacon)).toBe(true);
    expect(Number.isFinite(sq.holdAt)).toBe(true);
    expect(flow.kOverride).toBe(2.5);
    expect(m.line).toMatch(/^HOLD 0:4\d$/);
    runHeadless(g.world, 0.2, { onTick: drawEvery(g, 2) });
    d.left = 0.5;
    runHeadless(g.world, 1);
    expect(m.done).toBe(true);
    // The finale follows at once, and holds the squad just on from where it stands
    expect(flow.phase).toBe("finale");
    expect(sq.holdAt).toBeLessThan(sq.advance + 61);
  });

  it("defend: the beacon lost fails the mission, and the next level starts", () => {
    const { g, m, flow, banners } = missionGame("defend");
    const d = g.world.res(DEFENCE);
    runHeadless(g.world, 30, { onTick: () => Number.isNaN(d.left) });
    g.kill(d.beacon);
    expect(m.failed).toBe(true);
    expect(flow.phase).toBe("clear");
    runHeadless(g.world, 4);
    expect(banners).toContain("Mission failed/The beacon fell");
    expect(g.level.no).toBe(2);
  });

  it("a mission left open past twice the finale time is lost", () => {
    const { g, m, flow, banners } = missionGame("sabotage", false, 5);
    runHeadless(g.world, 9);
    expect(flow.phase).toBe("play");
    runHeadless(g.world, 1.5);
    expect(m.failed).toBe(true);
    runHeadless(g.world, 1.5);
    expect(banners).toContain("Mission failed/Out of time");
  });
});

describe("battle orbital strike", () => {
  it("aims at the densest group in view for 1.2 s, then strikes it", () => {
    const g = stagedGame({ extra: [foes] });
    const ids = foesAt(g, [1240, 1250, 1260, 1270, 1280]);
    runHeadless(g.world, TICK * 2);
    const o = g.world.res(ORBITAL);
    o.next = g.now;
    let at = Number.NaN;
    g.world.events.on("blast", (e) => void (e.r === 44 && (at = e.x)));
    runHeadless(g.world, 1, { onTick: drawEvery(g, 5) });
    expect(o.phase).toBe("aim");
    expect(at).toBeNaN();
    runHeadless(g.world, 0.5, { onTick: drawEvery(g, 2) });
    expect(Math.abs(at - 1260)).toBeLessThan(30);
    expect(ids.every((e) => g.core.health.hp[ix(e)] < 5000)).toBe(true);
  });
});
