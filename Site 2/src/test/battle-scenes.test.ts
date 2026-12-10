import { describe, expect, it } from "vitest";
import { BODY_GROUNDED, runHeadless } from "@/engine";
import { UNIT_DEAD } from "@/battle";
import { kill } from "@/battle/physics";
import { SQUAD } from "@/battle/squad";
import { DRESS } from "@/battle/squad/arms";
import { humanoidPose } from "@/battle/render/poses";
import { MISSION } from "@/battle/flow/missions";
import { ESCORT, placeEscort } from "@/battle/flow/escort";
import { structAt } from "@/battle/level/life";
import { boxesAt, farmAt, harborAt, inBasin } from "@/battle/level/harbor";
import { MAYHEM } from "@/battle/flow/mayhem";
import { GROUND_Y, ix, stagedGame } from "./battle-fixtures";

describe("limb motion", () => {
  it("a full soldier set kicks with a shot and crouches off a hard landing; an old set keeps to its six", () => {
    const g = stagedGame();
    runHeadless(g.world, 0.5);
    const id = g.spawn("regime.trooper", 1250, GROUND_Y - 10);
    runHeadless(g.world, 1);
    const i = ix(id);
    g.core.vel.vx[i] = 0;
    g.core.body.flags[i] |= BODY_GROUNDED;
    g.c.unit.kick[i] = 0.05;
    expect(humanoidPose(g, i, 11)).toBe(10);
    expect(humanoidPose(g, i, 6)).toBe(0);
    g.c.unit.land[i] = 0.1;
    expect(humanoidPose(g, i, 11)).toBe(9);
    expect(humanoidPose(g, i, 6)).toBeLessThan(6);
  });

  it("a fall long enough ends in a crouch", () => {
    const g = stagedGame();
    runHeadless(g.world, 0.5);
    const id = g.spawn("regime.trooper", 1250, GROUND_Y - 200);
    let crouched = false;
    for (let k = 0; k < 120 && !crouched; k++) {
      runHeadless(g.world, 1 / 60);
      crouched = g.c.unit.land[ix(id)] > 0;
    }
    expect(crouched).toBe(true);
  });
});

describe("the VIP escort", () => {
  /** A staged level turned escort, the VIP out by the squad. */
  function escort() {
    const g = stagedGame({ withSquad: true });
    runHeadless(g.world, 6);
    const m = g.world.res(MISSION);
    Object.assign(m, { kind: "escort", done: false, failed: false });
    m.places.length = 0;
    placeEscort(g, m);
    runHeadless(g.world, 2);
    return { g, m, e: g.world.res(ESCORT) };
  }

  it("the squad suits up and the VIP walks with them", () => {
    const { g, e } = escort();
    expect(g.world.res(DRESS).suits).toBe(true);
    expect(e.vip).not.toBe(0);
    const sq = g.world.res(SQUAD);
    expect(Math.abs(g.core.pos.x[ix(e.vip)] - sq.advance)).toBeLessThan(80);
  });

  it("the VIP at the car is driven off and the mission is done; a dead VIP loses it", () => {
    const won = escort();
    won.m.places.length = 0;
    won.m.places.push(won.g.core.pos.x[ix(won.e.vip)] + 4);
    runHeadless(won.g.world, 1);
    expect(won.m.done).toBe(true);
    const lost = escort();
    kill(lost.g, lost.e.vip);
    expect(lost.g.c.unit.flags[ix(lost.e.vip || 1)] & UNIT_DEAD || lost.m.failed).toBeTruthy();
    expect(lost.m.failed).toBe(true);
  });

  it("a new level clears away the last escort's VIP and car", () => {
    const { g, m, e } = escort();
    m.places.length = 0;
    m.places.push(g.camera.right + 20);
    runHeadless(g.world, 0.1);
    const vip = e.vip,
      car = e.car;
    expect(vip && car).toBeTruthy();
    g.world.events.dispatch("levelStart", { no: 2, name: "", time: 0, seamless: true });
    runHeadless(g.world, 0.1);
    expect(g.world.alive(vip)).toBe(false);
    expect(g.world.alive(car)).toBe(false);
    expect(m.failed).toBe(false);
  });
});

describe("the settlement", () => {
  it("each land builds its own kind of place, and the roofed lands none", () => {
    const seen = (kind: string) => new Set(Array.from({ length: 200 }, (_, k) => structAt(k, kind)));
    expect(seen("fort").has("barracks")).toBe(true);
    expect(seen("farmland").has("hut")).toBe(true);
    expect(seen("farmland").has("barracks")).toBe(false);
    expect(seen("desert").has("tent")).toBe(true);
    expect([...seen("cave")]).toEqual([null]);
    // Open ground between the buildings
    expect(seen("city").has(null)).toBe(true);
  });
});

describe("chaos mode's mayhem", () => {
  it("chaos brings a strike every few seconds and a far bigger enemy cap; off, nothing", () => {
    const calm = stagedGame({ withSquad: true });
    runHeadless(calm.world, 20);
    expect(calm.world.res(MAYHEM).strikes).toBe(0);
    const g = stagedGame({ withSquad: true });
    g.chaos = true;
    runHeadless(g.world, 20);
    expect(g.world.res(MAYHEM).strikes).toBeGreaterThanOrEqual(5);
    expect(g.enemyCap).toBeGreaterThan(calm.enemyCap * 3);
  });
});

describe("the harbors and wind farms", () => {
  it("harbors only on the coast and in industry, with open water in their basins; wind farms in open country", () => {
    const ports = (kind: string) => Array.from({ length: 40 }, (_, n) => harborAt(n * 1024 + 300, kind));
    expect(ports("city").some((s) => !Number.isNaN(s))).toBe(true);
    expect(ports("fort").every((s) => Number.isNaN(s))).toBe(true);
    const s = ports("city").find((x) => !Number.isNaN(x)) ?? NaN;
    expect(inBasin(s + 10, "city")).toBe(false);
    expect(inBasin(s + 200, "city")).toBe(true);
    const farms = (kind: string) => Array.from({ length: 20 }, (_, n) => farmAt(n, kind).length);
    expect(Math.max(...farms("farmland"))).toBeGreaterThanOrEqual(4);
    expect(Math.max(...farms("city"))).toBe(0);
  });

  it("the cranes move every box between ship and quay, and none goes missing on the way", () => {
    for (const load of [false, true]) {
      const before = boxesAt(0, load),
        after = boxesAt(79, load);
      expect(before.aboard.filter(Boolean).length).toBe(load ? 0 : 8);
      expect(after.aboard.filter(Boolean).length).toBe(load ? 8 : 0);
      for (let tau = 0; tau < 80; tau += 0.25) {
        const b = boxesAt(tau, load);
        // A box is aboard, ashore, or on a hook (never two at once, and at most one per crane on a hook)
        const hanging = b.aboard.filter((a, k) => !a && !b.ashore[k]).length;
        expect(b.aboard.every((a, k) => !(a && b.ashore[k]))).toBe(true);
        expect(hanging).toBeLessThanOrEqual(2);
      }
    }
  });
});
