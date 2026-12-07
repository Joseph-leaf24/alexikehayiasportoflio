/**
 * The units' own draw hooks (lights, beams, lasers, trails) by day and by night, called straight with a
 * recording sink: headless there is no canvas, so the units pass never reaches them through a frame.
 */
import { describe, expect, it } from "vitest";
import { runHeadless, TICK } from "@/engine";
import { TEAM_SQUAD, type DrawSink, type Feature } from "@/battle";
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

describe("battle unit draw hooks", () => {
  it("every unit with its own draw paints by day and by night, in each of its states, without a throw", () => {
    const g = stagedGame({ extra: [targets] });
    g.spawn("test.friend", 1200, GROUND_Y);
    let out = 0;
    const sink: DrawSink = {
      sprite: () => void out++,
      particle: () => void out++,
      light: () => void out++,
    };
    const units = g.content.units;
    const drawn: string[] = [];
    for (let d = 1; d <= units.defs.length; d++) {
      const def = units.defs[d - 1];
      if (!def.draw) continue;
      const key = units.id(d);
      const air = (def.move as { fly?: boolean } | undefined)?.fly === true;
      const id = g.spawn(key, 1290, air ? g.camera.top + 40 : GROUND_Y, { facing: -1, force: true });
      if (!id) continue;
      drawn.push(key);
      const i = ix(id);
      for (const clock of [0, 0.5]) {
        g.sky.clock = clock;
        runHeadless(g.world, 1.5, {
          onTick: () => {
            if (g.world.time.tick % 2 === 0 && g.world.alive(id))
              def.draw!(g, i, g.core.pos.x[i], g.core.pos.y[i], sink);
          },
        });
      }
      // Once more as a wreck or corpse, where it has one
      if (g.fighting(id)) {
        g.kill(id);
        runHeadless(g.world, TICK);
        if (g.world.alive(id)) def.draw(g, i, g.core.pos.x[i], g.core.pos.y[i], sink);
      }
      if (g.world.alive(id)) g.world.destroy(id);
      runHeadless(g.world, TICK);
    }
    expect(drawn.length).toBeGreaterThan(15);
    expect(out).toBeGreaterThan(0);
  });
});
