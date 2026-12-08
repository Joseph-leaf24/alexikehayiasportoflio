/**
 * Storm fronts: every minute or two a front rolls over the battle for half a minute, by the land it comes to. A
 * sandstorm (desert country) or a blizzard (snow country) drives streaks across the view and veils it; anywhere
 * else open to the sky it is a thunderstorm whose lightning strikes the ground ahead of the squad, cratering it and
 * setting it alight. It eases in and out over a few seconds; how thick it falls follows `game.detail`.
 *
 * System: level.storms (late). Pass: storms 620.
 */
import { PARTICLE_ADDITIVE, PARTICLE_EMISSIVE } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import type { EffectDef } from "../game/defs";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import { SQUAD } from "../squad/squad";
import { silhouette } from "./optics";
import type { LevelSource } from "./generator";

type Kind = "sand" | "blizzard" | "thunder";

const SANDY = new Set(["desert", "badlands", "canyon", "savanna"]);
const COLD = new Set(["snow", "tundra", "summit"]);
const ROOFED = new Set(["cave", "hive", "depths", "inferno", "metroline"]);
const EASE = 4;
/** The veil over the view per kind: RGB, and its alpha at full strength. */
const VEIL: Record<Kind, [number, number]> = {
  sand: [0xd8a860, 0x58],
  blizzard: [0xe8f0f8, 0x48],
  thunder: [0x141822, 0x50],
};
const NAME: Record<Kind, [string, number]> = {
  sand: ["SANDSTORM", 0xe8c890ff],
  blizzard: ["BLIZZARD", 0xdcecffff],
  thunder: ["THUNDERSTORM", 0xb8c8ffff],
};

const EFFECTS: Readonly<Record<string, EffectDef>> = {
  "storm.sand": {
    count: 1,
    speed: [180, 260],
    angle: Math.PI + 0.08,
    spread: 0.1,
    life: [1.2, 2],
    size: [1, 2],
    colors: [0xe0b878c0, 0xc8985890],
    fade: true,
  },
  "storm.snow": {
    count: 1,
    speed: [120, 190],
    angle: Math.PI * 0.8,
    spread: 0.2,
    life: [1.4, 2.4],
    size: [1, 2],
    colors: [0xffffffe0, 0xdce8f4c0],
    fade: true,
  },
  "storm.spark": {
    count: 1,
    speed: [40, 120],
    angle: -Math.PI / 2,
    spread: 1.2,
    life: [0.2, 0.5],
    gravity: 200,
    size: [1, 1],
    colors: [0xffffffff, 0xc8d8ffff],
    flags: PARTICLE_EMISSIVE | PARTICLE_ADDITIVE,
  },
};

export class Storm {
  kind: Kind = "thunder";
  /** Seconds into the front, and how long it lasts; −1 between fronts. */
  t = -1;
  len = 0;
  /** Seconds to the next front, and to the next strike. */
  gap = 50;
  strike = 3;
  /** The last bolt: where it hit (world px), when (`v.time`-free: seconds left showing) and its seed. */
  boltX = 0;
  boltY = 0;
  boltT = 0;
  boltSeed = 0;
  /** 0..1, eased in and out. */
  get strength(): number {
    return this.t < 0 ? 0 : Math.max(0, Math.min(1, this.t / EASE, (this.len - this.t) / EASE));
  }
}

export function installStorms(game: BattleGame, level: LevelSource): Storm {
  for (const [id, def] of Object.entries(EFFECTS)) game.content.effects.register(id, def);
  registerShapeArt(game.content, "storm.px", {
    w: 2,
    h: 2,
    ox: 1,
    oy: 1,
    paint: (c) => ((c.fillStyle = "#fff"), c.fillRect(-1, -1, 2, 2)),
  });
  const st = new Storm();
  game.world.events.on("originShift", (e) => (st.boltX += e.dx));
  game.world.events.on("levelStart", () => {
    st.t = -1;
    st.gap = 30 + game.rng.fx.next() * 40;
  });

  game.world.addSystem({
    name: "level.storms",
    phase: "late",
    run(w, dt) {
      const rng = game.rng.fx;
      const cam = game.camera;
      st.boltT = Math.max(0, st.boltT - dt);
      if (st.t < 0) {
        if ((st.gap -= dt) > 0) return;
        const key = level.biome.key;
        if (ROOFED.has(key)) {
          st.gap = 20;
          return;
        }
        st.kind = SANDY.has(key) ? "sand" : COLD.has(key) ? "blizzard" : "thunder";
        st.t = 0;
        st.len = 25 + rng.next() * 15;
        st.strike = 4;
        const [name, color] = NAME[st.kind];
        game.banner(name, "", color);
        return;
      }
      st.t += dt;
      if (st.t >= st.len) {
        st.t = -1;
        st.gap = 70 + rng.next() * 50;
        return;
      }
      const a = st.strength;
      const h = cam.bottom - cam.top;
      // A front blows hard; a blizzard leaves snow on every roof
      game.sky.wind = Math.max(game.sky.wind, 1 + a * 2.4);
      if (st.kind === "blizzard") game.sky.snow = Math.min(1, game.sky.snow + dt * 0.05 * a);
      if (st.kind !== "thunder") {
        const id = st.kind === "sand" ? "storm.sand" : "storm.snow";
        for (let n = Math.round(a * 7 * game.detail); n > 0; n--)
          emitEffect(game, id, cam.right + 6, cam.top - 20 + rng.next() * (h + 20));
        return;
      }
      if ((st.strike -= dt) > 0 || a < 0.5) return;
      st.strike = 2.5 + rng.next() * 4;
      const sq = w.tryRes(SQUAD);
      const from = Math.max(cam.left, (sq?.advance ?? cam.left) + 90);
      if (from >= cam.right - 20) return;
      const x = from + rng.next() * (cam.right - 20 - from);
      const y = game.terrain.surfaceY(x, Math.max(0, cam.top));
      if (y > cam.bottom + 40) return;
      st.boltX = x;
      st.boltY = y;
      st.boltT = 0.22;
      st.boltSeed = rng.int(1 << 30);
      game.explode(x, y, { r: 12, dig: 0.4, ignite: 0.8 }, 0, 0);
      game.flash(x, y - 40, 260, 0xdce6ff, 2.2, 0.12);
      game.shake(5);
      silhouette(game, 1);
      emitEffect(game, "storm.spark", x, y - 2, { count: 10 });
    },
  });
  game.frames.add(stormPass(st));
  return st;
}

function stormPass(st: Storm): RenderPass {
  let px = -1;
  return {
    name: "storms",
    order: 620,
    draw(g, f, v) {
      if (px < 0) px = artLookup(g)("storm.px");
      const a = st.strength;
      const dot = g.art.frame(px, 0, 1);
      if (dot < 0 || a <= 0) return;
      const [rgb, alpha] = VEIL[st.kind];
      const vw = v.right - v.left,
        vh = v.bottom - v.top;
      // One big square over the whole view, tinted
      const tint = ((rgb << 8) | Math.round(alpha * a)) >>> 0;
      f.sprites.push(
        dot,
        (v.left + v.right) / 2,
        (v.top + v.bottom) / 2,
        LAYER.FRONT,
        0,
        tint,
        Math.max(vw, vh) / 2 + 4,
        0
      );
      if (st.boltT <= 0) return;
      // The bolt: a jagged line from the top of the view down to the strike
      let x = st.boltX + ((st.boltSeed % 60) - 30);
      let s = st.boltSeed;
      const steps = 14;
      const dy = (st.boltY - v.top) / steps;
      for (let k = 0; k < steps; k++) {
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        const tx = k === steps - 1 ? st.boltX : x + ((s % 17) - 8);
        const y0 = v.top + k * dy;
        for (let t = 0; t < 1; t += 0.2)
          f.sprites.push(dot, x + (tx - x) * t, y0 + dy * t, LAYER.FX, 0, 0xf0f4ffff, 0.6, 0);
        x = tx;
      }
      if (f.lights.count < g.budgets.maxLights) f.lights.push(st.boltX, st.boltY - 20, 120, 0xc8d8ff, 1.6);
    },
  };
}
