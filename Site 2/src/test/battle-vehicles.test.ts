/** Vehicles and aircraft: the schedule brings each, jeeps and tanks stop short, trucks unload, helicopters hover and leave, jets bomb, drones swarm. */
import { describe, expect, it } from "vitest";
import { runHeadless, TICK } from "@/engine";
import { TEAM_SQUAD, type BattleGame, type Feature } from "@/battle";
import { DRONE_ENTRY } from "@/battle/enemies/drone";
import { JET_ENTRY } from "@/battle/enemies/jet";
import { SCHEDULE } from "@/battle/enemies/schedule";
import { advanceX } from "@/battle/enemies/vehicle";
import { drawEvery, GROUND_Y, ix, stagedGame } from "./battle-fixtures";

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

const setup = (seed = 1) => stagedGame({ seed, extra: [targets] });

/** Spawns by def id over a run. */
function spawnsDuring(g: BattleGame, seconds: number): Map<string, number> {
  const seen = new Map<string, number>();
  const off = g.world.events.on("unitSpawned", (e) => {
    const id = g.content.units.id(e.def);
    seen.set(id, (seen.get(id) ?? 0) + 1);
  });
  runHeadless(g.world, seconds, { onTick: drawEvery(g) });
  off?.();
  return seen;
}

describe("battle army: vehicles and aircraft", () => {
  it("the schedule brings every vehicle and aircraft when its timer runs out", () => {
    const g = setup();
    g.spawn("test.friend", 1200, GROUND_Y);
    runHeadless(g.world, TICK * 2);
    g.level.no = 10;
    const sc = g.world.res(SCHEDULE);
    sc.timers.fill(0);
    const seen = spawnsDuring(g, 1);
    for (const id of ["regime.jeep", "regime.truck", "regime.heli", "regime.drone"])
      expect(seen.get(id)).toBeGreaterThan(0);
    expect((seen.get("regime.tank") ?? 0) + (seen.get("regime.tank.medium") ?? 0)).toBeGreaterThan(0);
    expect([...seen.keys()].some((k) => k.startsWith("regime.jet"))).toBe(true);
    // The Legion's hover tank only comes on Legion levels
    expect(seen.get("legion.hovertank") ?? 0).toBe(0);
  });

  // Each stops at its own distance ahead of the squad's advance
  for (const [def, stop] of [
    ["regime.jeep", 90],
    ["regime.tank", 240],
  ] as const)
    it(`${def} rolls in and stops short of the squad`, () => {
      const g = setup();
      g.spawn("test.friend", 1200, GROUND_Y);
      // Vehicles roll in once the squad's advance is near (here, with no squad, the view's left edge)
      const x0 = advanceX(g) + 300;
      const id = g.spawn(def, x0, GROUND_Y, { facing: -1 });
      runHeadless(g.world, 20, { onTick: drawEvery(g) });
      expect(g.fighting(id)).toBe(true);
      const x = g.core.pos.x[ix(id)];
      expect(x).toBeLessThan(x0 - 20);
      expect(x).toBeGreaterThan(advanceX(g) + stop - 12);
      expect(Math.abs(g.core.vel.vx[ix(id)])).toBeLessThan(1);
    });

  it("the truck unloads its troops, then drives off", () => {
    const g = setup();
    g.spawn("test.friend", 1200, GROUND_Y);
    g.spawn("regime.truck", advanceX(g) + 380, GROUND_Y, { facing: -1 });
    const seen = spawnsDuring(g, 20);
    const riders = [...seen].filter(([k]) => k !== "regime.truck").reduce((n, [, c]) => n + c, 0);
    expect(riders).toBe(5);
  });

  it("the helicopter hovers over the fight, then leaves without being shot down", () => {
    const g = setup();
    g.spawn("test.friend", 1200, GROUND_Y);
    const heli = g.spawn("regime.heli", g.camera.right + 40, g.camera.top + 40, { facing: -1 });
    let killed = false;
    g.world.events.on("unitKilled", (e) => void (e.id === heli && (killed = true)));
    runHeadless(g.world, 8, { onTick: drawEvery(g) });
    expect(g.fighting(heli)).toBe(true);
    expect(g.core.pos.y[ix(heli)]).toBeLessThan(GROUND_Y - 30);
    runHeadless(g.world, 50);
    expect(g.world.alive(heli)).toBe(false);
    expect(killed).toBe(false);
  });

  it("jets make a bombing run: the bombs go off on the ground", () => {
    const g = setup();
    g.spawn("test.friend", 1200, GROUND_Y);
    let blasts = 0;
    g.world.events.on("blast", () => void blasts++);
    expect(JET_ENTRY.spawn?.(g, g.camera.right + 60, g.camera.top + 40)).toBeGreaterThan(0);
    runHeadless(g.world, 10, { onTick: drawEvery(g, 5) });
    expect(blasts).toBeGreaterThan(0);
  });

  it("drones come as a swarm and close on the squad", () => {
    const g = setup();
    g.spawn("test.friend", 1200, GROUND_Y);
    const x0 = g.camera.right + 60;
    const seen = new Set<number>();
    g.world.events.on("unitSpawned", (e) => void seen.add(e.id));
    const n = DRONE_ENTRY.spawn?.(g, x0, g.camera.top + 40) ?? 0;
    expect(n).toBeGreaterThanOrEqual(3);
    runHeadless(g.world, 6, { onTick: drawEvery(g) });
    const xs = [...seen].filter((id) => g.fighting(id)).map((id) => g.core.pos.x[ix(id)]);
    expect(xs.length).toBeGreaterThan(0);
    expect(Math.min(...xs)).toBeLessThan(x0 - 100);
  });
});
