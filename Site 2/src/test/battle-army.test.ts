/** The infantry: each unit finds a target and fires its own weapon, the dog's leap and bite, the shield, the sniper's aim. */
import { describe, expect, it } from "vitest";
import { BODY_GROUNDED, runHeadless, TICK } from "@/engine";
import { TEAM_SQUAD, type BattleGame, type Feature } from "@/battle";
import { drawEvery, GROUND_Y, ix, stagedGame } from "./battle-fixtures";

/** A squad-side target that soaks up a fight, and an armed one (its shots are bullets). */
const targets: Feature = {
  name: "targets",
  install(g) {
    g.content.units.register("test.friend", {
      name: "Friend",
      hw: 3,
      h: 15,
      hp: 10000,
      team: TEAM_SQUAD,
      art: "player.0.0",
    });
    g.content.units.register("test.gunner", {
      name: "Gunner",
      hw: 3,
      h: 15,
      hp: 10000,
      team: TEAM_SQUAD,
      art: "player.0.0",
      weapon: "regime.rifle",
    });
  },
};

const setup = (seed = 1) => stagedGame({ seed, extra: [targets] });
const settle = (g: BattleGame) => runHeadless(g.world, TICK * 2);

/** Shots fired by `id` and hits taken by `target` over `seconds`. */
function watch(g: BattleGame, id: number, target: number, seconds: number) {
  let shots = 0,
    hits = 0;
  const off1 = g.world.events.on("weaponFired", (e) => void (e.id === id && shots++));
  const off2 = g.world.events.on("unitHurt", (e) => void (e.id === target && hits++));
  runHeadless(g.world, seconds, { onTick: drawEvery(g) });
  off1?.();
  off2?.();
  return { shots, hits };
}

describe("battle army: infantry", () => {
  const ARMED = [
    "regime.trooper",
    "regime.heavy",
    "regime.rocket",
    "regime.sniper",
    "regime.shield",
    "regime.flamer",
    "regime.grenadier",
    "regime.mortar",
    "regime.mg",
    "legion.arc",
    "brood.spitter",
  ];
  for (const def of ARMED)
    it(`${def} finds a squad member and fires at them`, () => {
      const g = setup();
      const friend = g.spawn("test.friend", 1200, GROUND_Y);
      const near = def === "regime.flamer" ? 1240 : def === "regime.mortar" ? 1330 : 1290;
      const id = g.spawn(def, near, GROUND_Y, { facing: -1 });
      settle(g);
      const { shots } = watch(g, id, friend, 8);
      expect(g.c.intent.target[ix(id)] === friend || shots > 0).toBe(true);
      expect(shots).toBeGreaterThan(0);
    });

  it("the dog runs at a squad member, leaps and bites", () => {
    const g = setup();
    const friend = g.spawn("test.friend", 1200, GROUND_Y);
    const dog = g.spawn("regime.dog", 1300, GROUND_Y, { facing: -1 });
    settle(g);
    let airborne = false;
    let bites = 0;
    g.world.events.on("unitHurt", (e) => void (e.id === friend && e.source === dog && bites++));
    runHeadless(g.world, 4, {
      onTick: () => void (airborne ||= !(g.core.body.flags[ix(dog)] & BODY_GROUNDED)),
    });
    expect(airborne).toBe(true);
    expect(bites).toBeGreaterThan(0);
  });

  it("the shield glances bullets off from the front, but not from behind, and never a blast", () => {
    const g = setup();
    const shield = g.spawn("regime.shield", 1300, GROUND_Y, { facing: -1 });
    const front = g.spawn("test.gunner", 1250, GROUND_Y);
    const back = g.spawn("test.gunner", 1350, GROUND_Y);
    settle(g);
    const i = ix(shield);
    g.c.unit.facing[i] = -1;
    const hp0 = g.core.health.hp[i];
    g.hurt(shield, 1, front);
    expect(g.core.health.hp[i]).toBe(hp0);
    g.c.unit.facing[i] = -1;
    g.hurt(shield, 1, back);
    expect(g.core.health.hp[i]).toBeLessThan(hp0);
    const hp1 = g.core.health.hp[i];
    g.c.unit.facing[i] = -1;
    g.hurt(shield, 2.5, front);
    expect(g.core.health.hp[i]).toBeLessThan(hp1);
  });

  it("the shield bashes a squad member who comes up close, knocking them back", () => {
    const g = setup();
    const shield = g.spawn("regime.shield", 1300, GROUND_Y, { facing: -1 });
    const friend = g.spawn("test.friend", 1292, GROUND_Y);
    settle(g);
    const x0 = g.core.pos.x[ix(friend)];
    let bashed = 0;
    g.world.events.on("unitHurt", (e) => void (e.id === friend && e.source === shield && bashed++));
    runHeadless(g.world, 1);
    expect(bashed).toBeGreaterThan(0);
    expect(g.core.pos.x[ix(friend)]).toBeLessThan(x0 - 10);
  });

  it("the sniper holds its laser on a target for 0.9 s before the shot", () => {
    const g = setup();
    const friend = g.spawn("test.friend", 1150, GROUND_Y);
    const sniper = g.spawn("regime.sniper", 1330, GROUND_Y, { facing: -1 });
    settle(g);
    let seen = -1,
      fired = -1;
    g.world.events.on("weaponFired", (e) => void (e.id === sniper && fired < 0 && (fired = g.now)));
    runHeadless(g.world, 6, {
      onTick: () => void (seen < 0 && g.c.intent.target[ix(sniper)] === friend && (seen = g.now)),
    });
    expect(seen).toBeGreaterThanOrEqual(0);
    expect(fired).toBeGreaterThan(seen);
    expect(fired - seen).toBeGreaterThanOrEqual(0.85);
  });
});
