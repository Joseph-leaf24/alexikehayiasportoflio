import { describe, expect, it } from "vitest";
import { runHeadless } from "@/engine/headless";
import { Registry, TICK, World, indexOf, nextPow2, place, resource, shiftOrigin } from "@/engine/core";

describe("registry", () => {
  interface UnitDef {
    hp: number;
  }

  it("indexes defs from 1 so a zero kind means none", () => {
    const reg = new Registry<UnitDef>("units");
    const soldier = reg.register("soldier", { hp: 10 });
    const tank = reg.register("tank", { hp: 200 });
    expect(soldier).toBe(1);
    expect(tank).toBe(2);
    expect(reg.size).toBe(2);
    expect(reg.get(tank).hp).toBe(200);
    expect(reg.byId("soldier").hp).toBe(10);
    expect(reg.index("tank")).toBe(2);
    expect(reg.index("nope")).toBe(0);
    expect(reg.id(1)).toBe("soldier");
    expect(reg.has("tank")).toBe(true);
    expect(reg.tryGet(0)).toBeUndefined();
    expect(() => reg.get(0)).toThrow(RangeError);
    expect(() => reg.get(3)).toThrow(RangeError);
    expect(() => reg.id(0)).toThrow(RangeError);
    expect(() => reg.byId("nope")).toThrow(/unknown/);
    expect(() => reg.register("tank", { hp: 1 })).toThrow(/already/);
    expect([...reg].map((d) => d.hp)).toEqual([10, 200]);
    expect(reg.ids).toEqual(["soldier", "tank"]);
  });

  it("freezes into a read-only view after boot", () => {
    const reg = new Registry<UnitDef>("units");
    reg.register("a", { hp: 1 });
    const view = reg.freeze();
    expect(view.frozen).toBe(true);
    expect(() => reg.register("b", { hp: 2 })).toThrow(/frozen/);
    expect(Object.isFrozen(view.get(1))).toBe(true);
    expect(() => {
      (view.get(1) as { hp: number }).hp = 5;
    }).toThrow();
    expect(reg.freeze()).toBe(view);
  });
});

describe("math", () => {
  it("nextPow2 rounds up to a power of two", () => {
    expect(nextPow2(1)).toBe(1);
    expect(nextPow2(5)).toBe(8);
    expect(nextPow2(1024)).toBe(1024);
    expect(nextPow2(1025)).toBe(2048);
  });
});

describe("helpers", () => {
  it("place sets pos and prev together; shiftOrigin moves both", () => {
    const w = new World({ coreSystems: false });
    const e = w.create();
    expect(place(w, e, 5, 6)).toBe(true);
    const i = indexOf(e);
    expect([w.core.pos.x[i], w.core.prev.x[i], w.core.pos.y[i], w.core.prev.y[i]]).toEqual([5, 5, 6, 6]);
    shiftOrigin(w, -4096, 10);
    expect([w.core.pos.x[i], w.core.prev.x[i], w.core.pos.y[i]]).toEqual([5 - 4096, 5 - 4096, 16]);
    w.destroy(e);
    w.flush();
    expect(place(w, e, 0, 0)).toBe(false);
  });

  it("typed resource keys", () => {
    const CAMERA = resource<{ x: number }>("camera");
    const w = new World();
    w.setRes(CAMERA, { x: 3 });
    expect(w.res(CAMERA).x).toBe(3);
    expect(w.res<{ x: number }>("camera").x).toBe(3);
  });
});

describe("headless", () => {
  it("runs whole ticks for the given sim time and reports timings", () => {
    const w = new World({ seed: 1 });
    let calls = 0;
    w.addSystem({ name: "count", phase: "late", run: () => calls++ });
    w.time.paused = true;
    const rep = runHeadless(w, 2);
    expect(rep.ticks).toBe(60);
    expect(calls).toBe(60);
    expect(rep.simSeconds).toBeCloseTo(2);
    expect(rep.msPerTick).toBeGreaterThanOrEqual(0);
    expect(rep.maxTickMs).toBeGreaterThanOrEqual(rep.p95TickMs);
    expect(rep.stoppedEarly).toBe(false);
    expect(w.time.now).toBeCloseTo(60 * TICK);
  });

  it("stops early when onTick says so", () => {
    const w = new World({ seed: 1 });
    const rep = runHeadless(w, 10, { onTick: (_w, t) => t < 5 });
    expect(rep.ticks).toBe(5);
    expect(rep.stoppedEarly).toBe(true);
    expect(runHeadless(w, 0).ticks).toBe(0);
  });
});
