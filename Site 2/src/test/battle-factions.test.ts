/** The factions: each follows its land, fields its own units, and their special rules (the Colossus's core, the Queen's brood, the brute's front, acid). */
import { describe, expect, it } from "vitest";
import { materials as M, runHeadless, TICK } from "@/engine";
import { BattleGame, TEAM_SQUAD, UNIT_HIDDEN, type Feature } from "@/battle";
import { factionOf, landFaction } from "@/battle/enemies/factions";
import { advanceX } from "@/battle/enemies/vehicle";
import { hurtAt } from "@/battle/physics/damage";
import { drawEvery, fill, GROUND, GROUND_Y, ix, stagedGame } from "./battle-fixtures";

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

const staged = () => stagedGame({ extra: [targets] });
const hp = (g: BattleGame, id: number) => g.core.health.hp[ix(id)];

describe("battle factions", () => {
  it("each land has its faction", () => {
    expect(landFaction("hive")).toBe("brood");
    expect(landFaction("swamp")).toBe("brood");
    expect(landFaction("industry")).toBe("legion");
    expect(landFaction("airbase")).toBe("legion");
    expect(landFaction("jungle")).toBe("regime");
  });

  for (const [theme, faction, line, unit] of [
    ["hive", "brood", "Brood infestation", "brood."],
    ["industry", "legion", "Iron Legion territory", "legion."],
  ] as const)
    it(`a ${theme} level is fought against the ${faction}, named on its banner, with its own units only`, () => {
      const g = new BattleGame({ seed: 2, feature: { level: { theme } } });
      // The level's banner goes up at boot, its sub-line naming the faction
      expect(g.banners.queue.some((b) => b.sub.includes(line))).toBe(true);
      const seen = new Set<string>();
      g.world.events.on("unitSpawned", (e) => void seen.add(g.content.units.id(e.def)));
      runHeadless(g.world, 40, { onTick: drawEvery(g, 30) });
      expect(factionOf(g)).toBe(faction);
      expect([...seen].some((k) => k.startsWith(unit))).toBe(true);
      // No Regime troops or vehicles on a faction's level (wrecks and the squad's allies aside)
      expect([...seen].filter((k) => k.startsWith("regime.") && k !== "regime.wreck")).toEqual([]);
    });

  it("a jungle level stays the Regime's", () => {
    const g = new BattleGame({ seed: 2, feature: { level: { theme: "jungle" } } });
    runHeadless(g.world, 2);
    expect(factionOf(g)).toBe("regime");
  });

  it("the Colossus takes three times the damage at its core and a third elsewhere", () => {
    const g = staged();
    const id = g.spawn("legion.colossus", 1400, GROUND_Y, { facing: -1, force: true });
    runHeadless(g.world, TICK * 2);
    const i = ix(id);
    const f = g.c.unit.facing[i];
    const x = g.core.pos.x[i],
      y = g.core.pos.y[i];
    const h0 = hp(g, id);
    hurtAt(g, id, 10, 0, x + f * 8, y - 44);
    const core = h0 - hp(g, id);
    const h1 = hp(g, id);
    hurtAt(g, id, 10, 0, x - f * 20, y - 20);
    const body = h1 - hp(g, id);
    expect(core).toBeCloseTo(30 * (g.unitDef(id).armour ?? 1), 5);
    expect(body).toBeCloseTo(3 * (g.unitDef(id).armour ?? 1), 5);
  });

  it("the brute's bony front takes half; from behind it takes it all", () => {
    const g = staged();
    const id = g.spawn("brood.brute", 1300, GROUND_Y, { facing: -1 });
    runHeadless(g.world, TICK * 2);
    const i = ix(id);
    g.c.unit.facing[i] = -1;
    const x = g.core.pos.x[i];
    const h0 = hp(g, id);
    hurtAt(g, id, 4, 0, x - 10, GROUND_Y - 12);
    expect(h0 - hp(g, id)).toBeCloseTo(2, 5);
    g.c.unit.facing[i] = -1;
    const h1 = hp(g, id);
    hurtAt(g, id, 4, 0, x + 10, GROUND_Y - 12);
    expect(h1 - hp(g, id)).toBeCloseTo(4, 5);
  });

  it("the Queen births crawlers from her sac", () => {
    const g = staged();
    g.spawn("test.friend", 1200, GROUND_Y);
    g.spawn("brood.queen", advanceX(g) + 240, GROUND_Y, { facing: -1, force: true });
    let crawlers = 0;
    g.world.events.on("unitSpawned", (e) => void (g.content.units.id(e.def) === "brood.crawler" && crawlers++));
    runHeadless(g.world, 9, { onTick: drawEvery(g) });
    expect(crawlers).toBeGreaterThanOrEqual(2);
  });

  it("the burrower travels hidden, then erupts beside a squad member and bites", () => {
    const g = staged();
    const friend = g.spawn("test.friend", 1200, GROUND_Y);
    const id = g.spawn("brood.burrower", 1320, GROUND_Y, { facing: -1 });
    runHeadless(g.world, 0.5);
    expect(g.c.unit.flags[ix(id)] & UNIT_HIDDEN).toBeTruthy();
    let bites = 0;
    g.world.events.on("unitHurt", (e) => void (e.id === friend && e.source === id && bites++));
    // As the ground cracks, the cells over it work loose
    let rubble = false;
    const draw = drawEvery(g);
    runHeadless(g.world, 8, {
      onTick: () => {
        draw();
        if (!rubble && g.c.ai.state[ix(id)] === 2)
          for (let c = 140; c < 170; c++) rubble ||= g.terrain.get(c, GROUND) === M.RUBBLE;
      },
    });
    expect(rubble).toBe(true);
    expect(bites).toBeGreaterThan(0);
  });

  it("a crawler climbs a wall too tall to jump and gets at the squad member behind it", () => {
    const g = staged();
    const friend = g.spawn("test.friend", 1200, GROUND_Y);
    // 7 cells (56 px) of stone between them
    fill(g.terrain, 156, GROUND - 7, 2, 7, M.STONE, true);
    const id = g.spawn("brood.crawler", 1300, GROUND_Y, { facing: -1 });
    let top = GROUND_Y;
    let bites = 0;
    g.world.events.on("unitHurt", (e) => void (e.id === friend && e.source === id && bites++));
    runHeadless(g.world, 12, { onTick: () => void (top = Math.min(top, g.core.pos.y[ix(id)])) });
    expect(top).toBeLessThan(GROUND_Y - 7 * 8 + 1);
    expect(bites).toBeGreaterThan(0);
  });

  it("a spitter's globs leave acid on the ground", () => {
    const g = staged();
    g.spawn("test.friend", 1200, GROUND_Y);
    g.spawn("brood.spitter", 1320, GROUND_Y, { facing: -1 });
    let acid = 0;
    runHeadless(g.world, 10, {
      onTick: () => {
        if (acid > 0 || g.world.time.tick % 15 !== 0) return;
        for (let c = 130; c < 175; c++)
          for (let r = GROUND - 4; r <= GROUND + 2; r++) if (g.terrain.get(c, r) === M.ACID) acid++;
      },
    });
    expect(acid).toBeGreaterThan(0);
  });

  for (const def of ["legion.scuttler", "legion.sentry", "legion.hovertank", "brood.crawler", "brood.brute"])
    it(`${def} closes in and hurts a squad member`, () => {
      const g = staged();
      // The hover tank stands off 240 px ahead of the advance, where the squad is
      const tank = def === "legion.hovertank";
      const friend = g.spawn("test.friend", tank ? advanceX(g) + 20 : 1200, GROUND_Y);
      const x = tank ? advanceX(g) + 300 : 1290;
      const id = g.spawn(def, x, GROUND_Y, { facing: -1 });
      runHeadless(g.world, TICK * 2);
      let hits = 0;
      g.world.events.on("unitHurt", (e) => void (e.id === friend && e.source === id && hits++));
      runHeadless(g.world, 15, { onTick: drawEvery(g) });
      expect(hits).toBeGreaterThan(0);
    });
});
