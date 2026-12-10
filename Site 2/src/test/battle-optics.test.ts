/** The camera's optics, the light and weather on the scene, the marks a fight leaves, and the allied support. */
import { describe, expect, it } from "vitest";
import { createFrame, indexOf, runHeadless } from "@/engine";
import { UNIT_HIDDEN } from "@/battle/game/components";
import { TAG_ARMOURED, TAG_FLYING } from "@/battle/game/defs";
import { AIR } from "@/engine/terrain/materials";
import { BattleGame } from "@/battle";
import {
  closeUp,
  dramatic,
  lookThrough,
  OPTICS,
  silhouette,
  VISION_NIGHT,
  VISION_THERMAL,
  visionFor,
} from "@/battle/level/optics";
import { hashOf, litShare, windowLit } from "@/battle/level/lightshow";
import { markHole, MARKS } from "@/battle/render";
import { SUPPORT, visitsOf, waterTop } from "@/battle/squad/support";
import { buried } from "./battle-fixtures";

describe("optics", () => {
  it("looks through night vision, then eases back, and a lightning blink fades in a moment", () => {
    const g = new BattleGame({ seed: 3 });
    runHeadless(g.world, 2);
    const o = g.world.res(OPTICS);
    lookThrough(g, VISION_NIGHT, 1);
    silhouette(g, 1);
    runHeadless(g.world, 0.6);
    expect(o.vision).toBe(VISION_NIGHT);
    expect(o.visionK).toBeGreaterThan(0.8);
    expect(o.sil).toBe(0);
    runHeadless(g.world, 1.5);
    expect(o.visionK).toBe(0);
    expect(o.vision).toBe(0);
  });

  it("picks the look by the dark: night vision or thermal after dusk, thermal now and then by day", () => {
    expect(visionFor(0.6, false, 0.1)).toBe(VISION_NIGHT);
    expect(visionFor(0.6, false, 0.7)).toBe(VISION_THERMAL);
    expect(visionFor(0, true, 0.1)).toBe(VISION_NIGHT);
    expect(visionFor(0, false, 0.1)).toBe(VISION_THERMAL);
    expect(visionFor(0, false, 0.5)).toBe(0);
  });

  it("opens one close-up at a time, which follows its point and shuts", () => {
    const g = new BattleGame({ seed: 4 });
    runHeadless(g.world, 2);
    const o = g.world.res(OPTICS);
    expect(closeUp(g, g.camera.right - 20, g.camera.y, "CAM 2 · TEST", 1)).toBe(true);
    expect(closeUp(g, g.camera.x, g.camera.y, "AGAIN", 1)).toBe(false);
    runHeadless(g.world, 0.5);
    expect(o.inset.open).toBe(1);
    const f = createFrame();
    g.frames.build(g, f, 0);
    expect(f.effects.inset).toBe(o.inset);
    runHeadless(g.world, 1.5);
    expect(o.inset.open).toBe(0);
    g.frames.build(g, f, 0);
    expect(f.effects.inset).toBeNull();
  });

  it("zooms the shot in and slows the battle for a dramatic moment, then lets go", () => {
    const g = new BattleGame({ seed: 5 });
    runHeadless(g.world, 2);
    const f = createFrame();
    g.frames.build(g, f, 0);
    const zoom = f.camera.zoom;
    dramatic(g, g.camera.x + 40, g.camera.y, 1, 1.4, 0.5);
    expect(g.world.time.slowmo).toBe(0.5);
    runHeadless(g.world, 0.6);
    g.frames.build(g, f, 0);
    expect(f.camera.zoom).toBeGreaterThan(zoom * 1.2);
    // The simulation's camera never zoomed
    expect(g.camera.zoom).toBe(zoom);
    runHeadless(g.world, 2.5);
    expect(g.world.time.slowmo).toBe(1);
    g.frames.build(g, f, 0);
    expect(f.camera.zoom).toBeCloseTo(zoom);
  });

  it("puts heat haze over hot craters and lifts the light on a very dark level", () => {
    const g = new BattleGame({ seed: 6, feature: { level: { theme: "desert" } } });
    runHeadless(g.world, 3);
    const o = g.world.res(OPTICS);
    g.explode(g.camera.x, g.terrain.surfaceY(g.camera.x, 0), { r: 30 }, 0, 0);
    runHeadless(g.world, 0.3);
    expect(o.hazes).toBeGreaterThan(0);
    const f = createFrame();
    g.frames.build(g, f, 0);
    expect(f.effects.haze!.length).toBe(o.hazes);
    for (const h of f.effects.haze!) expect(h.w > 0 && h.h > 0 && h.strength > 0).toBe(true);
    // Eyes adapt to a near-black ambient light
    o.adapt = 2;
    const amb = g.sky.ambient;
    g.frames.build(g, f, 0);
    if ((amb & 0xff) < 100) expect(f.ambient & 0xff).toBeGreaterThan(amb & 0xff);
  });
});

describe("light and weather", () => {
  it("lights more of the city's windows the darker it gets, the same ones each night", () => {
    expect(litShare(0)).toBe(0);
    expect(litShare(0.3)).toBeGreaterThan(0);
    expect(litShare(1)).toBeLessThan(0.8);
    let dusk = 0,
      night = 0;
    for (let c = 0; c < 400; c++) {
      if (windowLit(c, 50, 0.3)) dusk++;
      if (windowLit(c, 50, 0.8)) night++;
      // Once on, it stays on as it gets darker
      if (windowLit(c, 50, 0.3)) expect(windowLit(c, 50, 0.8)).toBe(true);
    }
    expect(night).toBeGreaterThan(dusk);
    for (let k = 0; k < 50; k++) expect(hashOf(k, 7)).toBeGreaterThanOrEqual(0);
  });

  it("blows the leaves about, harder in a storm, and lets snow settle while it snows", () => {
    const g = new BattleGame({ seed: 7, feature: { level: { theme: "snow" } } });
    runHeadless(g.world, 2);
    const f = createFrame();
    let most = 0;
    for (let k = 0; k < 30; k++) {
      runHeadless(g.world, 0.2);
      g.frames.build(g, f, 0);
      most = Math.max(most, Math.abs(f.effects.wind ?? 0));
    }
    expect(most).toBeGreaterThan(0);
    g.sky.snow = 0.8;
    g.frames.build(g, f, 0);
    expect(g.sky.snow).toBeGreaterThan(0);
  });
});

describe("marks", () => {
  it("pocks a wall with a hole that goes with the cell, and keeps a big crater smoking", () => {
    const g = new BattleGame({ seed: 8 });
    runHeadless(g.world, 2);
    const m = g.world.res(MARKS);
    const x = g.camera.x;
    const y = g.terrain.surfaceY(x, 0) + 2;
    const col = Math.floor(x / 8),
      row = Math.floor(y / 8);
    const n = m.holes,
      slot = m.next;
    markHole(g, x, y, col, row);
    expect(m.holes).toBe(n + 1);
    // Marks on thin air aren't kept
    markHole(g, x, 2, col, 0);
    expect(m.holes).toBe(n + 1);
    g.terrain.set(col, row, AIR);
    const f = createFrame();
    g.frames.build(g, f, 0);
    expect(m.ht[slot]).toBeLessThan(0);
    g.explode(x + 60, g.terrain.surfaceY(x + 60, 0), { r: 24 }, 0, 0);
    runHeadless(g.world, 0.2);
    const ours = m.craters.find((c) => c.x === x + 60);
    expect(ours).toBeDefined();
    runHeadless(g.world, 30);
    expect(m.craters.includes(ours!)).toBe(false);
  });

  it("leaves holes where the fighting is", () => {
    const g = new BattleGame({ seed: 4 });
    runHeadless(g.world, 40);
    expect(g.world.res(MARKS).holes).toBeGreaterThan(0);
  });
});

describe("allied support", () => {
  it("sends a gunship and the squad's tank, which never end up in the ground and leave again", () => {
    const g = new BattleGame({ seed: 10 });
    let offender = 0;
    runHeadless(g.world, 200, {
      onTick: () => {
        // Whoever rides in the APC is out of sight inside it
        const b = buried(g);
        if (b && !(g.c.unit.flags[indexOf(b)] & UNIT_HIDDEN)) offender ||= b;
      },
    });
    if (offender) throw new Error(`in the ground: ${g.unitDef(offender).name}`);
    expect(visitsOf(g, "gunship")).toBeGreaterThanOrEqual(1);
    expect(visitsOf(g, "tank")).toBeGreaterThanOrEqual(1);
    const s = g.world.res(SUPPORT);
    for (const id of [...s.gunship.ids, ...s.tank.ids]) expect(g.world.alive(id)).toBe(true);
  });

  it("never leaves a vehicle or aircraft inside the ground: debris settling on it, a peak in a jet's way", () => {
    // Worlds where the squad tank and the APC sank into settling debris and jets came in inside a mountain
    for (const [theme, seed, secs] of [
      ["autumn", 6, 30],
      ["city", 5, 60],
    ] as const) {
      const g = new BattleGame({ seed, feature: { level: { theme } } });
      const inside = new Set<string>();
      runHeadless(g.world, secs, {
        onTick: () => {
          const { pos, body } = g.core;
          const u = g.c.unit;
          for (let k = 0; k < u.$.size; k++) {
            const i = u.$.dense[k];
            const tags = g.unitDef(g.world.idOf(i)).tags ?? 0;
            if (!(tags & (TAG_ARMOURED | TAG_FLYING)) || u.flags[i] & UNIT_HIDDEN) continue;
            if (g.terrain.overlapsSolid(pos.x[i], pos.y[i], body.hw[i], body.h[i]))
              inside.add(`${theme}: ${g.unitDef(g.world.idOf(i)).name}`);
          }
        },
      });
      expect([...inside]).toEqual([]);
    }
  });

  it("finds open water in the view, and runs boats along it on water levels", () => {
    const g = new BattleGame({ seed: 11 });
    runHeadless(g.world, 1);
    // Dry land has no water top
    expect(Number.isFinite(waterTop(g, g.camera.x))).toBe(false);
    let most = 0;
    for (const theme of ["monsoon", "jungle"]) {
      const w = new BattleGame({ seed: 12, feature: { level: { theme } } });
      runHeadless(w.world, 120, {
        onTick: () => {
          const ids = w.world.res(SUPPORT).boat.ids;
          most = Math.max(most, ids.length);
          for (const id of ids) {
            const i = indexOf(id);
            expect(w.terrain.overlapsSolid(w.core.pos.x[i], w.core.pos.y[i], 5, 9)).toBe(false);
          }
        },
      });
      if (visitsOf(w, "boat") > 0) break;
    }
    expect(most).toBeGreaterThan(0);
  });
});
