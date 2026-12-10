/**
 * The living world: the climate behind the biomes and the land (Minecraft-style multi-noise), the events director,
 * longer levels with more finales, giants, the Behemoth and the airship, and foot soldiers keeping apart.
 */
import { describe, expect, it } from "vitest";
import { runHeadless, TICK } from "@/engine";
import { BattleGame, TEAM_SQUAD, type Feature } from "@/battle";
import { FLOW, startFinale } from "@/battle/flow";
import {
  CLIMATE,
  climateAt,
  distance,
  districts,
  grad1,
  landform,
  nextBiome,
  RECENT_LANDS,
} from "@/battle/level/climate";
import { createLevel, PEAK_ROW, terrainAt, VALLEY_ROW } from "@/battle/level/blocks";
import { ROTATION, THEMES } from "@/battle/level/themes";
import { EVENT_LIST, EVENTS, runEvent } from "@/battle/enemies/events";
import { GIANT, makeGiant, spawnAirship, spawnBehemoth } from "@/battle/enemies/giants";
import { crowding } from "@/battle/enemies/infantry";
import { BEHEMOTH_WRECK } from "@/battle/art/giants";
import { GROUND_Y, ix, stagedGame } from "./battle-fixtures";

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

function countShots(g: BattleGame): Map<string, number> {
  const seen = new Map<string, number>();
  const shoot = g.shoot.bind(g);
  g.shoot = (def, ...rest) => {
    const key = typeof def === "string" ? def : g.content.projectiles.id(def);
    seen.set(key, (seen.get(key) ?? 0) + 1);
    return shoot(def, ...rest);
  };
  return seen;
}

describe("the climate", () => {
  it("is gradient noise: zero on the lattice, smooth between, the same for the same seed", () => {
    for (let x = -3; x <= 3; x++) expect(Math.abs(grad1(7, x))).toBeLessThan(1e-9);
    expect(grad1(7, 2.37)).toBe(grad1(7, 2.37));
    let jump = 0;
    for (let x = 0; x < 20; x += 0.01) jump = Math.max(jump, Math.abs(grad1(7, x + 0.01) - grad1(7, x)));
    expect(jump).toBeLessThan(0.1);
  });

  it("runs five fields along the world, each in -1..1, changing slowly and never the same everywhere", () => {
    const seen = [new Set<number>(), new Set<number>(), new Set<number>(), new Set<number>(), new Set<number>()];
    let prev = climateAt(3, 0);
    for (let c = 1; c < 6000; c += 1) {
      const v = climateAt(3, c);
      for (let k = 0; k < 5; k++) {
        expect(Math.abs(v[k])).toBeLessThanOrEqual(1);
        expect(Math.abs(v[k] - prev[k])).toBeLessThan(0.05);
        seen[k].add(Math.round(v[k] * 4));
      }
      prev = v;
    }
    for (const s of seen) expect(s.size).toBeGreaterThanOrEqual(3);
  });

  it("puts every theme dealt to levels at a point in climate space", () => {
    for (const key of ROTATION) expect(CLIMATE[key]).toHaveLength(5);
  });

  it("draws each next biome by its climate, never the one it leaves, and brings every land round", () => {
    const walk = (seed: number, borders: number, start: string) => {
      const order: string[] = [];
      const recent: string[] = [];
      const counts: Record<string, number> = { [start]: 1 };
      let cur = start;
      for (let k = 1; k <= borders; k++) {
        const next = nextBiome(seed, k * 320, cur, recent, ROTATION, counts);
        expect(next).not.toBe(cur);
        expect(ROTATION).toContain(next);
        counts[next] = (counts[next] ?? 0) + 1;
        order.push(next);
        recent.push(next);
        if (recent.length > RECENT_LANDS) recent.shift();
        cur = next;
      }
      return order;
    };
    // The same world every time
    expect(walk(11, 30, "jungle")).toEqual(walk(11, 30, "jungle"));
    // A wander, not a loop: most lands within the first thirty borders
    const order = walk(11, 40, "jungle");
    expect(new Set(order.slice(0, 30)).size).toBeGreaterThanOrEqual(20);
    // Each land suits the climate at its border: over many borders, the land drawn lies well nearer that climate
    // than lands do on average (one walk alone is too short to say, its balancing pulling in far lands too)
    let near = 0,
      any = 0;
    for (let seed = 1; seed <= 10; seed++)
      for (let k = 1; k <= 40; k++) {
        const here = climateAt(seed, k * 320);
        near += distance(here, CLIMATE[nextBiome(seed, k * 320, "jungle", [], ROTATION, {})]);
        for (const key of ROTATION) any += distance(here, CLIMATE[key]) / ROTATION.length;
      }
    expect(near).toBeLessThan(any * 0.8);
    // Over many worlds every land comes up, and none several times as often as another (the nearest-climate pick
    // alone never reached the far corners: desert, inferno, the hive)
    const tally: Record<string, number> = {};
    for (let seed = 1; seed <= 30; seed++)
      for (const key of walk(seed, 40, ROTATION[seed % ROTATION.length])) tally[key] = (tally[key] ?? 0) + 1;
    const n = ROTATION.map((k) => tally[k] ?? 0);
    expect(Math.min(...n)).toBeGreaterThan(0);
    expect(Math.max(...n) / Math.min(...n)).toBeLessThan(5);
  });

  it("shapes the land above the theme's hills: plateaus and basins, rugged and eroded stretches", () => {
    const L = createLevel(THEMES.jungle, 5);
    let lo = Infinity,
      hi = -Infinity;
    const rises = new Set<number>();
    for (let c = 0; c < 8000; c += 3) {
      const h = terrainAt(L, c);
      expect(h).toBeGreaterThanOrEqual(PEAK_ROW);
      expect(h).toBeLessThanOrEqual(VALLEY_ROW);
      lo = Math.min(lo, h);
      hi = Math.max(hi, h);
      const { rise, shape } = landform(5, c);
      expect(shape).toBeGreaterThanOrEqual(0.55);
      expect(shape).toBeLessThanOrEqual(1.45);
      rises.add(Math.round(rise));
    }
    expect(hi - lo).toBeGreaterThan(15);
    expect(rises.size).toBeGreaterThanOrEqual(6);
  });

  it("drifts the set pieces' mix by district along the world", () => {
    const w = { ruin: 2, village: 1, forest: 3 };
    const a = districts(w, 9, 100),
      b = districts(w, 9, 2100);
    expect(Object.keys(a)).toEqual(Object.keys(w));
    for (const k of Object.keys(w) as (keyof typeof w)[]) {
      expect(a[k]).toBeGreaterThan(0);
      expect(a[k]).toBe(districts(w, 9, 100)[k]);
    }
    expect(a.ruin! / a.forest!).not.toBeCloseTo(b.ruin! / b.forest!, 2);
  });
});

describe("longer levels, more finales", () => {
  for (const kind of ["carpet", "barrage"] as const)
    it(`ends a level with a ${kind}: blasts all over, then the next level`, () => {
      const g = new BattleGame({ seed: 4, feature: { flow: { finaleAfter: 1000 } } });
      runHeadless(g.world, TICK);
      let blasts = 0;
      g.world.events.on("blast", () => void blasts++);
      startFinale(g, kind);
      expect(g.world.res(FLOW).finale).toBe(kind);
      runHeadless(g.world, 16);
      expect(blasts).toBeGreaterThan(8);
      expect(g.level.no).toBe(2);
    });
});

describe("the events director", () => {
  it("brings an event every half minute or so, called out, never one of the last four again", () => {
    const g = new BattleGame({ seed: 4, feature: { flow: { finaleAfter: 1000 } } });
    const ids: string[] = [];
    g.world.events.on("battleEvent", (e) => void ids.push(e.id));
    runHeadless(g.world, 200);
    expect(ids.length).toBeGreaterThanOrEqual(3);
    const known = new Set(EVENT_LIST.map((e) => e.id));
    for (let k = 0; k < ids.length; k++) {
      expect(known.has(ids[k])).toBe(true);
      expect(ids.slice(Math.max(0, k - 4), k)).not.toContain(ids[k]);
    }
  });

  it("runs every event it knows, each bringing its forces", () => {
    const g = new BattleGame({ seed: 6, feature: { flow: { finaleAfter: 1000 } } });
    runHeadless(g.world, 3);
    g.level.no = 2;
    const ran: string[] = [];
    for (const e of EVENT_LIST) {
      g.world.res(EVENTS).recent.length = 0;
      if (runEvent(g, e.id) === e.id) ran.push(e.id);
      runHeadless(g.world, 2);
    }
    // All but those that need open ground just there
    expect(ran.length).toBeGreaterThanOrEqual(EVENT_LIST.length - 2);
    for (const id of ["airRaid", "airborne", "barrage", "rockets", "flank", "behemoth", "giants", "airship", "massed"])
      expect(ran).toContain(id);
  });
});

describe("the big ones", () => {
  it("a giant is twice the size, five times the health, once only, and a recycled entity starts small", () => {
    const g = setup();
    const id = g.spawn("regime.trooper", 900, GROUND_Y);
    const i = ix(id);
    const { body, health } = g.core;
    const [hw, h, max] = [body.hw[i], body.h[i], health.max[i]];
    makeGiant(g, id);
    makeGiant(g, id);
    expect(g.c.unit.scale[i]).toBe(GIANT);
    expect(body.hw[i]).toBeCloseTo(hw * GIANT, 4);
    expect(body.h[i]).toBeCloseTo(h * GIANT, 4);
    expect(health.max[i]).toBeCloseTo(max * 5, 4);
    expect(health.hp[i]).toBeCloseTo(max * 5, 4);
    g.world.destroy(id);
    runHeadless(g.world, TICK);
    const again = g.spawn("regime.trooper", 900, GROUND_Y);
    expect(g.c.unit.scale[ix(again)]).toBe(1);
  });

  it("the Behemoth grinds forward, shells the squad from both turrets, and goes up leaving its wreck", () => {
    const g = setup();
    g.spawn("test.friend", g.camera.right - 330, GROUND_Y);
    const shots = countShots(g);
    const id = spawnBehemoth(g, g.camera.right - 80);
    expect(id).toBeGreaterThan(0);
    const x0 = g.core.pos.x[ix(id)];
    runHeadless(g.world, 10);
    expect(shots.get("regime.gun.shell") ?? 0).toBeGreaterThanOrEqual(3);
    expect(g.core.pos.x[ix(id)]).toBeLessThan(x0);
    let blasts = 0;
    g.world.events.on("blast", () => void blasts++);
    const wrecks: number[] = [];
    g.world.events.on("unitSpawned", (e) => {
      if (g.content.units.id(g.core.kind.def[ix(e.id)]) === "regime.wreck") wrecks.push(e.id);
    });
    g.kill(id);
    runHeadless(g.world, 2);
    expect(blasts).toBeGreaterThanOrEqual(6);
    expect(wrecks.length).toBe(1);
    expect(BEHEMOTH_WRECK).toBe(6);
  });

  it("the airship drifts over, bombs what's under it, drops troops, and comes down in flames where it lands", () => {
    const g = setup();
    const cam = g.camera;
    g.spawn("test.friend", cam.right - 160, GROUND_Y);
    const shots = countShots(g);
    const chutes: number[] = [];
    g.world.events.on("unitSpawned", (e) => {
      if (g.content.units.id(g.core.kind.def[ix(e.id)]) === "regime.trooper") chutes.push(e.id);
    });
    const id = spawnAirship(g, cam.right - 60);
    expect(id).toBeGreaterThan(0);
    const y0 = g.core.pos.y[ix(id)];
    runHeadless(g.world, 12);
    expect(shots.get("regime.bomb") ?? 0).toBeGreaterThan(0);
    expect(chutes.length).toBeGreaterThanOrEqual(2);
    expect(Math.abs(g.core.pos.y[ix(id)] - y0)).toBeLessThan(4);
    let fell = 0;
    g.world.events.on("unitSpawned", (e) => {
      if (g.content.units.id(g.core.kind.def[ix(e.id)]) === "regime.airship.fall") fell = e.id;
    });
    g.kill(id);
    runHeadless(g.world, TICK * 2);
    expect(fell).toBeGreaterThan(0);
    let big = 0;
    g.world.events.on("blast", (e) => void (big = Math.max(big, e.r)));
    runHeadless(g.world, 20);
    expect(g.world.alive(fell)).toBe(false);
    expect(big).toBeGreaterThanOrEqual(48);
  });
});

describe("foot soldiers keep apart", () => {
  it("feel a push away from a comrade at their elbow, and fan out once fighting", () => {
    const g = setup();
    const x = g.camera.left + 300;
    g.spawn("test.friend", x, GROUND_Y);
    const a = g.spawn("regime.trooper", x + 90, GROUND_Y);
    const b = g.spawn("regime.trooper", x + 94, GROUND_Y);
    runHeadless(g.world, TICK);
    expect(crowding(g, ix(a))).toBeLessThan(0);
    expect(crowding(g, ix(b))).toBeGreaterThan(0);
    runHeadless(g.world, 4);
    expect(Math.abs(g.core.pos.x[ix(a)] - g.core.pos.x[ix(b)])).toBeGreaterThan(10);
  });
});
