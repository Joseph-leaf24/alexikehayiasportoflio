/** The metro, the sewers, the mines and rail lines at their size; set pieces in keeping with their land; a random start. */
import { describe, expect, it } from "vitest";
import { runHeadless } from "@/engine";
import { BattleGame } from "@/battle";
import {
  cell,
  CITY_LANDS,
  createLevel,
  DISTRICTS,
  extend,
  LADDER,
  METRO_H,
  PIPE,
  PLATFORM_W,
  STEEL,
  WATER,
  type Spawn,
} from "@/battle/level/blocks";
import { inKeeping, THEMES } from "@/battle/level/themes";
import { LEVEL } from "@/battle/level";
import { DIRECTOR } from "@/battle/level/director";
import { SQUAD } from "@/battle/squad";

/** A level that has only `piece` to build: its spawns and the level itself. */
function only(theme: string, piece: string, cols: number, seed = 3) {
  const L = createLevel({ ...THEMES[theme], features: { [piece]: 1 } }, seed);
  const s: Spawn[] = extend(L, cols);
  return { L, s };
}

describe("metro", () => {
  it("runs city lines in tall tunnels with entrances up to the street at every station", () => {
    const { L, s } = only("city", "metro", 400, 5);
    const lines = s.filter((p) => p.kind === "metro");
    expect(lines.length).toBeGreaterThan(0);
    const floor = lines[0].y;
    // Lamps hang from a roof METRO_H rows over the rails
    expect(L.props.some((p) => p.kind === "lamp" && p.y === floor - METRO_H * 8 + 1)).toBe(true);
    expect(lines[0].extra!.length - 2).toBeGreaterThanOrEqual(3);
    const entrances = L.props.filter((p) => p.kind === "sprite" && p.id === "metroentrance");
    // Every station still in the ring (the oldest columns have been built over) has its entrance just along
    const last = Math.max(...lines.flatMap((l) => l.extra!));
    const kept = lines.flatMap((l) => l.extra!.slice(2)).filter((x) => x > last - 440 * 8);
    expect(kept.length).toBeGreaterThanOrEqual(3);
    for (const x of kept) expect(entrances.some((e) => Math.abs(e.x - x) < PLATFORM_W * 8)).toBe(true);
    // A ladder down every stairwell
    for (const e of entrances) {
      const c = Math.floor(e.x / 8);
      let found = false;
      for (let dc = -3; dc <= 3 && !found; dc++)
        for (let r = Math.floor(e.y / 8); r < floor / 8; r++) if (L.fg[cell(c + dc, r)] === LADDER) found = true;
      expect(found).toBe(true);
    }
    // And the tunnel walls are kitted out
    const kit = new Set(L.props.filter((p) => p.kind === "sprite").map((p) => (p.kind === "sprite" ? p.id : "")));
    expect(["cabletray", "turnstile", "tunnelsignal"].filter((k) => kit.has(k)).length).toBeGreaterThanOrEqual(2);
  });

  it("strings long deep lines of five or more stations", () => {
    const { s } = only("metroline", "deepmetro", 1400);
    const ex = s.find((p) => p.kind === "metro")!.extra!;
    expect(ex.length - 2).toBeGreaterThanOrEqual(5);
    expect(ex[1] - ex[0]).toBeGreaterThan(8 * (5 * PLATFORM_W + 4 * 40));
  });
});

describe("sewers", () => {
  it("dig a main with foul water in its sumps, manholes up to the street and a deeper outfall", () => {
    const { L } = only("city", "sewers", 300, 7);
    let water = 0,
      ladders = 0;
    const rows = new Set<number>();
    for (let c = 0; c < 300; c++)
      for (let r = 0; r < 240; r++) {
        const m = L.fg[cell(c, r)];
        if (m === WATER) {
          water++;
          rows.add(r);
        }
        if (m === LADDER) ladders++;
      }
    expect(water).toBeGreaterThan(10);
    // Water at two depths: the sumps in the main, and the outfall under it
    expect(Math.max(...rows) - Math.min(...rows)).toBeGreaterThanOrEqual(5);
    expect(ladders).toBeGreaterThan(20);
    expect(L.props.some((p) => p.kind === "sprite" && (p.id === "sewersluice" || p.id === "valve"))).toBe(true);
  });

  it("are only dug under towns", () => {
    expect(THEMES.city.features.sewers).toBeGreaterThan(0);
    expect(THEMES.jungle.features.sewers).toBeUndefined();
  });
});

describe("in keeping with the land", () => {
  it("keeps towers out of the wild, reactors and dams out of the fire, and mines out of the swamp", () => {
    for (const t of Object.values(THEMES))
      for (const piece of Object.keys(t.features)) expect(inKeeping(t, piece as never), `${t.key} ${piece}`).toBe(true);
    expect(THEMES.jungle.features.metropolis).toBeUndefined();
    expect(THEMES.inferno.features.nuclear).toBeUndefined();
    expect(THEMES.swamp.features.mineshaft).toBeUndefined();
    expect(THEMES.city.features.metropolis).toBeGreaterThan(0);
  });

  it("makes mines and rail lines big", () => {
    const rails = only("canyon", "mineshaft", 1200).s.filter((p) => p.kind === "minerail");
    const run = rails.reduce((n, p) => n + p.extra![1] - p.extra![0], 0);
    expect(run).toBeGreaterThan(900);
    const freight = only("desert", "railway", 600).s.find((p) => p.kind === "freight")!;
    expect(freight.extra![1] - freight.extra![0]).toBeGreaterThanOrEqual(90 * 8);
  });
});

describe("start and the director", () => {
  it("names the first level for the land it deals", () => {
    const names = new Set<string>();
    for (const seed of [1, 2, 3, 4, 5]) {
      const g = new BattleGame({ seed });
      runHeadless(g.world, 0.1);
      expect(g.level.name).toBe(g.world.res(LEVEL).biome.name);
      names.add(g.level.name);
    }
    expect(names.size).toBeGreaterThan(1);
  });

  it("always cuts to a boss going down, even mid-fight", () => {
    const g = new BattleGame({ seed: 6 });
    runHeadless(g.world, 5);
    const sq = g.world.res(SQUAD);
    sq.focus = g.camera.x + 100;
    const u = g.content.units;
    let boss = 0;
    for (let k = 1; k <= u.size && !boss; k++) if ((u.get(k).tags ?? 0) & 16) boss = k;
    expect(boss).toBeGreaterThan(0);
    const x = g.camera.right - 30;
    const id = g.spawn(boss, x, g.terrain.surfaceY(x, 0), { force: true });
    const cuts = g.world.res(DIRECTOR).cuts;
    g.kill(id, 0, 0, 0);
    runHeadless(g.world, 0.2);
    expect(g.world.res(DIRECTOR).cuts).toBeGreaterThan(cuts);
    expect(sq.cutHard).toBe(true);
  });
});

describe("city districts", () => {
  it("raises a skyway street on a deck, its escalators stepping up a row a column to it, with traffic up top", () => {
    const { L, s } = only("uptown", "skyway", 300, 4);
    const road = s.find((p) => p.kind === "road")!;
    const [x0, x1] = road.extra!;
    const g = L.ground[(Math.floor(x0 / 8) + 2) & 511];
    expect(road.y).toBe((g - 12) * 8);
    // The escalator up to the deck's first column: a steel step a row higher each column
    const d0 = Math.floor(x0 / 8);
    for (let k = 1; k < 12; k++) expect(L.fg[cell(d0 - 12 + k, g - k)]).toBe(STEEL);
    expect(x1 - x0).toBeGreaterThanOrEqual(40 * 8);
    // A way down through the deck to the arcade underneath
    expect(Array.from({ length: (x1 - x0) / 8 }, (_, k) => L.fg[cell(d0 + k, g - 12)]).includes(LADDER)).toBe(true);
  });

  it("lines a high street with small shops, and strings wires along its poles", () => {
    const { L, s } = only("oldtown", "highstreet", 300, 6);
    expect(s.some((p) => p.kind === "road")).toBe(true);
    expect(L.props.filter((p) => p.kind === "sprite" && p.id === "powerpole").length).toBeGreaterThanOrEqual(2);
    expect(L.props.filter((p) => p.kind === "cable").length).toBeGreaterThanOrEqual(4);
    expect(L.props.filter((p) => p.kind === "sign").length).toBeGreaterThanOrEqual(3);
  });

  it("builds hill towns in terraces and the town's utilities: pylons, wires and the water main", () => {
    const hill = only("oldtown", "hillside", 300, 2).L;
    const rows = Array.from({ length: 250 }, (_, c) => hill.ground[(c + 40) & 511]);
    expect(Math.max(...rows) - Math.min(...rows)).toBeGreaterThanOrEqual(6);
    const { L } = only("industry", "utilities", 300, 2);
    expect(L.props.filter((p) => p.kind === "sprite" && p.id === "pylon").length).toBeGreaterThanOrEqual(2);
    expect(L.props.some((p) => p.kind === "cable")).toBe(true);
    let pipe = 0;
    for (let c = 0; c < 300; c++) if (L.fg[cell(c, L.ground[c & 511] - 4)] === PIPE) pipe++;
    expect(pipe).toBeGreaterThan(30);
  });

  it("marks the border between two parts of a city with a gantry naming the district, and a river elsewhere", () => {
    for (const [from, to, gate] of [
      ["city", "oldtown", true],
      ["city", "jungle", false],
    ] as const) {
      const L = createLevel(THEMES[from], 3, { length: 60 });
      L.pickTheme = () => THEMES[to];
      extend(L, 200);
      expect(L.props.some((p) => p.kind === "sign" && p.text === DISTRICTS[to])).toBe(gate);
    }
    expect(CITY_LANDS.has("uptown") && CITY_LANDS.has("industry")).toBe(true);
  });
});
