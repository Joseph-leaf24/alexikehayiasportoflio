import { describe, expect, it } from "vitest";
import { runHeadless } from "@/engine";
import type { BattleGame } from "@/battle";
import type { LevelSource } from "@/battle/level";
import { HAVOC, installHavoc } from "@/battle/level/havoc";
import { installSpectacle, SPECTACLE, startSpectacle } from "@/battle/level/spectacle";
import { bringRival, endMutator, installStory, lighten, STORY } from "@/battle/level/story";
import { season } from "@/battle/level/palette";
import { THEMES } from "@/battle/level/themes";
import { GROUND_Y, ix, stagedGame } from "./battle-fixtures";

/** A staged game with the havoc, spectacle and story installed over a land. */
function game(land = "savanna"): BattleGame {
  const level = { biome: THEMES[land] } as unknown as LevelSource;
  return stagedGame({
    extra: [
      {
        name: "set",
        install(g) {
          installHavoc(g, level);
          installSpectacle(g, level);
          installStory(g, level);
        },
      },
    ],
  });
}

describe("havoc", () => {
  it("a big blast on the ground leaves one smouldering site, and near blasts feed it", () => {
    const g = game();
    runHeadless(g.world, 0.5);
    const hv = g.world.res(HAVOC);
    hv.sites.length = 0;
    g.explode(1200, GROUND_Y, { r: 40 });
    g.explode(1210, GROUND_Y, { r: 40 });
    runHeadless(g.world, 0.2);
    expect(hv.sites.length).toBe(1);
    // In the crater it dug
    expect(Math.abs(hv.sites[0].y - GROUND_Y)).toBeLessThan(40);
    // A small one doesn't smoulder
    g.explode(1300, GROUND_Y, { r: 8 });
    runHeadless(g.world, 0.2);
    expect(hv.sites.length).toBe(1);
  });

  it("a smoulder burns out after its time", () => {
    const g = game();
    runHeadless(g.world, 0.5);
    const hv = g.world.res(HAVOC);
    hv.sites.length = 0;
    hv.add(1200, GROUND_Y, 1, 1, 2);
    runHeadless(g.world, 3);
    expect(hv.sites.length).toBe(0);
  });
});

describe("spectacle", () => {
  it("the orbital laser carves a trench across its sweep", () => {
    const g = game();
    runHeadless(g.world, 0.5);
    const sp = g.world.res(SPECTACLE);
    startSpectacle(g, sp, "laser");
    sp.x0 = 1150;
    sp.x1 = 1300;
    const before = g.terrain.surfaceY(1225, 0);
    runHeadless(g.world, 4.5);
    expect(sp.kind).toBe("none");
    expect(g.terrain.surfaceY(1225, 0)).toBeGreaterThan(before + 4);
  });

  it("the mothership darkens the sky while it's over, and lets go after", () => {
    const g = game();
    runHeadless(g.world, 0.5);
    const sp = g.world.res(SPECTACLE);
    startSpectacle(g, sp, "mothership");
    runHeadless(g.world, 10);
    expect(g.sky.dim).toBeGreaterThan(0.3);
    runHeadless(g.world, 30);
    // (The heavens put the light back each tick; they aren't staged here)
    expect(sp.kind).toBe("none");
  });
});

describe("story", () => {
  it("low gravity lightens a unit, and the level's end puts it right", () => {
    const g = game();
    runHeadless(g.world, 0.5);
    const st = g.world.res(STORY);
    const id = g.spawn("regime.trooper", 1250, GROUND_Y - 10);
    const grav = g.c.motor.grav[ix(id)];
    lighten(g, st, id);
    lighten(g, st, id);
    expect(g.c.motor.grav[ix(id)]).toBeCloseTo(grav * 0.45);
    endMutator(g, st);
    expect(g.c.motor.grav[ix(id)]).toBeCloseTo(grav);
  });

  it("the level's end leaves gravity alone where something else has set it since", () => {
    const g = game();
    runHeadless(g.world, 0.5);
    const st = g.world.res(STORY);
    const id = g.spawn("regime.trooper", 1250, GROUND_Y - 10);
    lighten(g, st, id);
    // A leaper's wall-cling puts its own gravity back while the mutator runs
    g.c.motor.grav[ix(id)] = 1;
    endMutator(g, st);
    expect(g.c.motor.grav[ix(id)]).toBe(1);
  });

  it("killed outright before the third meeting, the rival is dragged off and keeps his name", () => {
    const g = game();
    runHeadless(g.world, 0.5);
    const st = g.world.res(STORY);
    bringRival(g, st);
    const name = st.name;
    g.kill(st.rival);
    runHeadless(g.world, 0.1);
    expect(st.rival).toBe(0);
    expect(st.met).toBe(1);
    expect(st.nameNo).toBe(0);
    expect(st.name).toBe(name);
  });

  it("the rival smokes out when beaten down, and on the third meeting he can't", () => {
    const g = game();
    runHeadless(g.world, 0.5);
    const st = g.world.res(STORY);
    bringRival(g, st);
    const id = st.rival;
    expect(id).not.toBe(0);
    g.core.health.hp[ix(id)] = 1;
    runHeadless(g.world, 0.1);
    expect(st.rival).toBe(0);
    expect(g.world.alive(id)).toBe(false);
    st.met = 2;
    bringRival(g, st);
    const third = st.rival;
    g.core.health.hp[ix(third)] = 1;
    runHeadless(g.world, 0.1);
    expect(st.rival).toBe(third);
    expect(g.world.alive(third)).toBe(true);
  });

  it("the seasons tint the light in the open, and stay out of the cities", () => {
    const g = game("farmland");
    runHeadless(g.world, 8);
    expect(season.k).toBeGreaterThan(0.5);
    const city = game("city");
    runHeadless(city.world, 8);
    expect(season.k).toBeLessThan(0.05);
  });
});
