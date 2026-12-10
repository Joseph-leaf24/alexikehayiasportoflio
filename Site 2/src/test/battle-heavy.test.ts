/** The heavy pieces: artillery that fires and is destroyed, warships and carriers at sea, and trains. */
import { describe, expect, it } from "vitest";
import { MAYHEM } from "@/battle/flow/mayhem";
import { materials as M, runHeadless, TICK } from "@/engine";
import { TEAM_SQUAD, type BattleGame, type Feature } from "@/battle";
import { TAG_INFANTRY } from "@/battle/game/defs";
import { GUN_KINDS, GUN_WRECK } from "@/battle/art/artillery";
import { ARTILLERY_ENTRY, gunUnit } from "@/battle/enemies/artillery";
import { placeShip, waterline } from "@/battle/enemies/ships";
import { carUnit, flatRun, spawnTrain, TRAIN_ENTRY } from "@/battle/enemies/train";
import { backdropLayers } from "@/battle/level";
import { clear, drawEvery, fill, GROUND, GROUND_Y, ix, stagedGame } from "./battle-fixtures";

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

/** Counts the shots fired by def id while it runs. */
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

describe("battle heavy pieces: artillery", () => {
  const rounds: Record<string, string> = {
    howitzer: "regime.gun.shell",
    rocketpod: "regime.gun.rocket",
    flakgun: "regime.gun.flak",
    samsite: "regime.missile",
  };
  for (const kind of GUN_KINDS)
    it(`the ${kind} trains on the squad, fires, and is destroyed into a wreck`, () => {
      const g = setup();
      g.spawn("test.friend", 1150, GROUND_Y);
      const id = g.spawn(gunUnit(kind), 1400, GROUND_Y, { facing: -1 });
      const shots = countShots(g);
      runHeadless(g.world, 8, { onTick: drawEvery(g) });
      expect(g.fighting(id)).toBe(true);
      expect(g.c.unit.facing[ix(id)]).toBe(-1);
      expect(shots.get(rounds[kind]) ?? 0).toBeGreaterThan(1);
      // It never moves
      expect(g.core.pos.x[ix(id)]).toBeCloseTo(1400, 0);
      // The art's pose is one of its aims, never the wreck while it fights
      const pose = g.unitDef(id).pose!(g, ix(id));
      expect(pose).toBeGreaterThanOrEqual(0);
      expect(pose).toBeLessThan(GUN_WRECK);
      const spawned: string[] = [];
      g.world.events.on("unitSpawned", (e) => void spawned.push(g.content.units.id(e.def)));
      g.kill(id);
      runHeadless(g.world, 1, { onTick: drawEvery(g) });
      expect(spawned).toContain("regime.wreck");
    });

  it("chaos mode reloads the guns faster", () => {
    const fired = (chaos: boolean) => {
      const g = setup();
      g.chaos = chaos;
      // Only the reload is under test: hold chaos mode's strikes, which would wreck the gun
      Object.assign(g.world.res(MAYHEM), { was: chaos, next: Infinity });
      g.spawn("test.friend", 1150, GROUND_Y);
      g.spawn(gunUnit("howitzer"), 1400, GROUND_Y, { facing: -1 });
      const shots = countShots(g);
      runHeadless(g.world, 16);
      return shots.get("regime.gun.shell") ?? 0;
    };
    expect(fired(true)).toBeGreaterThan(fired(false));
  });

  it("the schedule brings a battery of one or two pieces", () => {
    const g = setup();
    let n = 0;
    g.world.events.on("unitSpawned", (e) => {
      if (GUN_KINDS.some((k) => g.content.units.id(e.def) === gunUnit(k))) n++;
    });
    const got = ARTILLERY_ENTRY.spawn!(g, 1600, GROUND_Y);
    runHeadless(g.world, TICK);
    expect(got).toBeGreaterThan(0);
    expect(n).toBe(got);
  });
});

/** A stretch of sea from x = 1,160 to 1,760, 12 rows deep. */
function sea(g: BattleGame): void {
  clear(g.terrain, 145, GROUND, 75, 12);
  fill(g.terrain, 145, GROUND, 75, 12, M.WATER);
}

describe("battle heavy pieces: warships", () => {
  it("the battleship floats at the waterline, sails, and shells the squad on the shore", () => {
    const g = setup();
    sea(g);
    g.spawn("test.friend", 1120, GROUND_Y);
    expect(waterline(g, 1400, GROUND_Y)).toBe(GROUND_Y);
    expect(Number.isNaN(waterline(g, 1000, GROUND_Y))).toBe(true);
    const id = placeShip(g, "regime.battleship", 1400, GROUND_Y);
    expect(id).toBeGreaterThan(0);
    const shots = countShots(g);
    runHeadless(g.world, 10, { onTick: drawEvery(g) });
    expect(g.fighting(id)).toBe(true);
    const i = ix(id);
    expect(Math.abs(g.core.pos.y[i] - (GROUND_Y + 3))).toBeLessThan(1.5);
    expect(g.core.pos.x[i]).not.toBeCloseTo(1400, 0);
    expect(shots.get("regime.gun.shell") ?? 0).toBeGreaterThan(2);
    // No sea there: no ship
    expect(placeShip(g, "regime.battleship", 1000, GROUND_Y)).toBe(0);
  });

  it("the carrier launches jets and helicopters off its deck", () => {
    const g = setup();
    sea(g);
    g.spawn("test.friend", 1120, GROUND_Y);
    const id = placeShip(g, "regime.carrier", 1400, GROUND_Y);
    let air = 0;
    g.world.events.on("unitSpawned", (e) => {
      const k = g.content.units.id(e.def);
      if (k.startsWith("regime.jet") || k === "regime.heli") air++;
    });
    runHeadless(g.world, 20, { onTick: drawEvery(g) });
    expect(g.fighting(id)).toBe(true);
    expect(air).toBeGreaterThan(1);
  });

  for (const def of ["regime.battleship", "regime.carrier"])
    it(`${def} goes up in a chain of blasts and its hulk sinks`, () => {
      const g = setup();
      sea(g);
      const id = placeShip(g, def, 1400, GROUND_Y);
      runHeadless(g.world, 1);
      let hulk = 0;
      g.world.events.on("unitSpawned", (e) => {
        if (g.content.units.id(e.def) === `${def}.hulk`) hulk = e.id;
      });
      g.kill(id);
      runHeadless(g.world, 3, { onTick: drawEvery(g) });
      expect(hulk).toBeGreaterThan(0);
      const y = g.core.pos.y[ix(hulk)];
      runHeadless(g.world, 3);
      expect(g.core.pos.y[ix(hulk)]).toBeGreaterThan(y + 10);
      runHeadless(g.world, 4);
      expect(g.world.alive(hulk)).toBe(false);
    });
});

describe("battle heavy pieces: trains", () => {
  /** The train's cars by def id, in order from the engine back. */
  function train(g: BattleGame, x: number): number[] {
    const ids: number[] = [];
    const off = g.world.events.on("unitSpawned", (e) => {
      if (g.content.units.id(e.def).startsWith("regime.train.")) ids.push(e.id);
    });
    const n = spawnTrain(g, x);
    runHeadless(g.world, TICK);
    off?.();
    expect(ids.length).toBe(n);
    return ids;
  }

  it("rolls on as one train, its cars keeping their places behind the engine", () => {
    const g = setup();
    g.level.no = 3;
    const ids = train(g, 1500);
    expect(ids.length).toBeGreaterThanOrEqual(4);
    expect(g.content.units.id(g.core.kind.def[ix(ids[0])])).toBe(carUnit("loco"));
    runHeadless(g.world, 5, { onTick: drawEvery(g) });
    const xs = ids.map((id) => g.core.pos.x[ix(id)]);
    expect(xs[0]).toBeLessThan(1500 - 60);
    for (let k = 1; k < xs.length; k++) {
      expect(xs[k]).toBeGreaterThan(xs[k - 1] + 40);
      expect(xs[k]).toBeLessThan(xs[k - 1] + 70);
    }
  });

  it("without its engine the cars run on a little, stop, and the coaches empty", () => {
    const g = setup();
    const ids = train(g, 1500);
    runHeadless(g.world, 1);
    let troops = 0;
    g.world.events.on("unitSpawned", (e) => {
      if ((g.unitDef(e.id).tags ?? 0) & TAG_INFANTRY) troops++;
    });
    g.kill(ids[0]);
    runHeadless(g.world, 4, { onTick: drawEvery(g) });
    for (const id of ids.slice(1)) if (g.fighting(id)) expect(Math.abs(g.core.vel.vx[ix(id)])).toBeLessThan(1);
    const coaches = ids.filter((id) => g.content.units.id(g.core.kind.def[ix(id)]) === carUnit("coach"));
    if (coaches.length > 0) expect(troops).toBeGreaterThan(0);
  });

  it("a fuel tanker goes up and sets off the cars beside it", () => {
    const g = setup();
    const ids = train(g, 1500);
    // The second car made a tanker for the test
    const tanker = g.spawn(carUnit("tanker"), 1700, GROUND_Y, { facing: -1, force: true });
    const near = g.spawn(carUnit("boxcar"), 1757, GROUND_Y, { facing: -1, force: true });
    runHeadless(g.world, TICK);
    const hp = g.core.health.hp[ix(near)];
    g.kill(tanker);
    runHeadless(g.world, 1, { onTick: drawEvery(g) });
    expect(!g.fighting(near) || g.core.health.hp[ix(near)] < hp).toBe(true);
    expect(ids.length).toBeGreaterThan(0);
  });

  it("the flak car fires at what flies; the schedule brings trains only over flat ground", () => {
    const g = setup();
    g.spawn("test.friend", 1300, GROUND_Y - 120);
    const flak = g.spawn(carUnit("flak"), 1400, GROUND_Y, { facing: -1, force: true });
    const shots = countShots(g);
    runHeadless(g.world, 3, { onTick: drawEvery(g) });
    expect(g.fighting(flak)).toBe(true);
    expect(shots.get("regime.gun.flak") ?? 0).toBeGreaterThan(0);
    expect(flatRun(g, 1000, 320)).toBe(true);
    fill(g.terrain, 140, GROUND - 4, 2, 4, M.STONE);
    expect(flatRun(g, 1000, 320)).toBe(false);
    expect(TRAIN_ENTRY.spawn!(g, 1000, GROUND_Y)).toBe(0);
    expect(TRAIN_ENTRY.spawn!(g, 1400, GROUND_Y)).toBeGreaterThan(0);
  });
});

describe("battle backdrop: the railway", () => {
  it("lands with a railway have its band in front of their hills; jungles have none", () => {
    expect(backdropLayers("city").map((l) => l.art)).toContain("backdrop.rail.steel");
    expect(backdropLayers("desert").map((l) => l.art)).toContain("backdrop.rail.stone");
    expect(backdropLayers("jungle").some((l) => l.art.startsWith("backdrop.rail."))).toBe(false);
    const rail = backdropLayers("desert").at(-1)!;
    expect(rail.factor).toBeGreaterThan(backdropLayers("desert")[3].factor);
  });
});
