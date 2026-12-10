/**
 * Havoc, what the fighting leaves behind it: every wrecked vehicle and every big blast smoulders for a minute or so,
 * a column of smoke rising off it and leaning with the wind, embers spitting out of it and its fire lighting the
 * smoke from below at night; anything heavy that falls (a collapsing house, a bridge, a felled tree) throws up a
 * great cloud of dust; and in dry country a wildfire now and then catches on the hillside ahead of the squad and
 * creeps along it with the wind.
 *
 * System: level.havoc (late). Pass: havoc 95.
 */
import { PARTICLE_ADDITIVE, PARTICLE_EMISSIVE, resource, SPRITE_ADDITIVE, SPRITE_EMISSIVE } from "@/engine";
import { PUFFS } from "../art/distant";
import type { BattleGame } from "../game/BattleGame";
import { TAG_ARMOURED, TAG_BOSS, TAG_SHIP, TAG_STRUCTURE, type EffectDef } from "../game/defs";
import { artLookup, LAYER, type RenderPass } from "../render";
import { SQUAD } from "../squad/squad";
import type { LevelSource } from "./generator";

/** Lands dry enough for a hillside to catch. */
const DRY = new Set(["savanna", "badlands", "canyon", "autumn", "farmland", "desert", "village", "temple"]);
const MAX_SITES = 12;
const WRECK = TAG_ARMOURED | TAG_SHIP | TAG_BOSS | TAG_STRUCTURE;

const EFFECTS: Readonly<Record<string, EffectDef>> = {
  "havoc.dust": {
    count: [10, 16],
    speed: [30, 90],
    angle: -Math.PI / 2,
    spread: 2.8,
    life: [1.8, 3.4],
    gravity: -14,
    drag: 1.2,
    size: [3, 5],
    colors: [0xb0a490b0, 0x968a7898, 0x7c7468a0],
    fade: true,
    jitter: 18,
  },
  "havoc.ember": {
    count: 1,
    speed: [16, 50],
    angle: -Math.PI / 2,
    spread: 0.9,
    life: [0.8, 1.8],
    gravity: -20,
    drag: 0.6,
    size: [1, 1],
    colors: [0xffd070ff, 0xff8a30ff, 0xff5020ff],
    fade: true,
    jitter: 6,
    flags: PARTICLE_EMISSIVE | PARTICLE_ADDITIVE,
  },
};

interface Site {
  x: number;
  y: number;
  /** Seconds since it caught, and how long it smoulders. */
  t: number;
  life: number;
  /** 1 for a wreck, less for a crater. */
  size: number;
  seed: number;
}

export class Havoc {
  sites: Site[] = [];
  /** The wildfire: where its front is (world px), seconds left, which way it creeps; seconds to the next. */
  fireX = 0;
  fireT = 0;
  fireDir = 1;
  fireGap = 120;
  fireTick = 0;

  add(x: number, y: number, size: number, seed: number, life: number): void {
    for (const s of this.sites)
      if (Math.abs(s.x - x) < 24 && Math.abs(s.y - y) < 30) {
        s.size = Math.max(s.size, size);
        s.t = Math.min(s.t, 4);
        return;
      }
    if (this.sites.length >= MAX_SITES) this.sites.shift();
    this.sites.push({ x, y, t: 0, life, size, seed });
  }
}

/** The havoc state, for tests and anything that wants the smouldering sites. */
export const HAVOC = resource<Havoc>("level.havoc");

const mod = (a: number, b: number) => ((a % b) + b) % b;
const hash01 = (a: number, b: number) => {
  const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return s - Math.floor(s);
};

export function installHavoc(game: BattleGame, level: LevelSource): Havoc {
  for (const [id, def] of Object.entries(EFFECTS)) game.content.effects.register(id, def);
  const hv = game.world.setRes(HAVOC, new Havoc());
  const sparkle = game.rng.sparkle;
  const ev = game.world.events;
  ev.on("originShift", (e) => {
    for (const s of hv.sites) s.x += e.dx;
    hv.fireX += e.dx;
  });
  ev.on("levelStart", (e) => {
    if (!e.seamless) hv.sites.length = 0;
    hv.fireT = 0;
  });
  ev.on("unitKilled", (e) => {
    const def = game.content.units.get(e.def);
    if (!def || !((def.tags ?? 0) & WRECK)) return;
    const y = game.terrain.surfaceY(e.x, e.y - 20);
    if (y - e.y > 80) return; // shot down over a gap: it smokes where it falls, not here
    hv.add(
      e.x,
      Math.min(y, e.y + def.h / 2),
      Math.min(1.4, 0.7 + def.hw / 60),
      sparkle.int(1 << 20),
      55 + sparkle.next() * 35
    );
  });
  ev.on("blast", (e) => {
    if (e.r < 28) return;
    const y = game.terrain.surfaceY(e.x, e.y - 10);
    if (Math.abs(y - e.y) > 40) return;
    hv.add(e.x, y, Math.min(1, e.r / 60), sparkle.int(1 << 20), 25 + sparkle.next() * 20);
  });

  game.world.addSystem({
    name: "level.havoc",
    phase: "late",
    run(w, dt) {
      const cam = game.camera;
      for (let i = hv.sites.length - 1; i >= 0; i--) {
        const s = hv.sites[i];
        s.t += dt;
        if (s.t > s.life || s.x < cam.left - 500) {
          hv.sites.splice(i, 1);
          continue;
        }
        // Embers spit out of the fire while it still burns hot
        const hot = 1 - s.t / s.life;
        if (s.x > cam.left - 40 && s.x < cam.right + 40 && sparkle.next() < dt * 6 * hot * s.size * game.detail)
          game.effect("havoc.ember", s.x + (sparkle.next() - 0.5) * 14, s.y - 4, { rng: sparkle });
      }
      wildfire(game, hv, level, w.tryRes(SQUAD)?.advance ?? cam.left, dt);
    },
  });
  game.frames.add(havocPass(game, hv));
  return hv;
}

/** A wildfire in dry country: every couple of minutes it catches ahead of the squad and creeps with the wind. */
function wildfire(game: BattleGame, hv: Havoc, level: LevelSource, advance: number, dt: number): void {
  const rng = game.rng.story;
  const cam = game.camera;
  if (hv.fireT <= 0) {
    if ((hv.fireGap -= dt) > 0) return;
    hv.fireGap = 25;
    if (!DRY.has(level.biome.key) || game.sky.wet > 0.3 || game.sky.snow > 0.3) return;
    const from = Math.max(cam.left + 80, advance + 140);
    if (from >= cam.right - 40) return;
    hv.fireX = from + rng.next() * (cam.right - 40 - from);
    hv.fireDir = game.sky.wind >= 0 ? 1 : -1;
    hv.fireT = 18 + rng.next() * 14;
    hv.fireGap = 110 + rng.next() * 80;
    game.banner("WILDFIRE", "the hills are burning", 0xffa050ff);
    return;
  }
  hv.fireT -= dt;
  if ((hv.fireTick -= dt) > 0) return;
  hv.fireTick = 0.5;
  hv.fireX += hv.fireDir * (10 + rng.next() * 12);
  if (hv.fireX < cam.left - 60 || hv.fireX > cam.right + 200) {
    hv.fireT = 0;
    return;
  }
  const y = game.terrain.surfaceY(hv.fireX, Math.max(0, cam.top - 40));
  if (y > cam.bottom + 60) return;
  game.terrain.ignite(hv.fireX, y + 2, 10);
  if (rng.next() < 0.3) hv.add(hv.fireX, y, 0.6, rng.int(1 << 20), 20 + rng.next() * 12);
}

/** Big dust off a heavy landing, for the terrain's impact events. */
export function collapseDust(game: BattleGame, x: number, y: number, v: number): void {
  if (v < 120 || !game.content.effects.has("havoc.dust")) return;
  game.effect("havoc.dust", x, y, { count: Math.min(2.5, v / 160), rng: game.rng.sparkle });
}

function havocPass(game: BattleGame, hv: Havoc): RenderPass {
  let puff = -1;
  return {
    name: "havoc",
    order: 95,
    draw(g, f, v) {
      if (!hv.sites.length) return;
      if (puff < 0) puff = artLookup(g)("sky.puff");
      if (puff < 0) return;
      const t = v.time;
      const night = game.sky.night;
      const wind = game.sky.wind;
      const grey = night > 0.5 ? 0x26282e : 0x3e3c40;
      for (const s of hv.sites) {
        if (s.x < v.left - 260 || s.x > v.right + 120) continue;
        const into = s.t;
        const fade = Math.min(1, into / 2, (s.life - into) / 10);
        if (fade <= 0) continue;
        const hot = Math.max(0, 1 - into / (s.life * 0.7));
        const tall = (120 + hash01(s.seed, 3) * 90) * s.size;
        const n = Math.round(10 + 8 * s.size);
        for (let m = 0; m < n; m++) {
          const rise = mod(t * 0.07 + m / n + hash01(s.seed, m), 1);
          const lean = rise * rise * (30 + 40 * wind);
          const x = s.x + lean + Math.sin(t * 0.7 + m * 1.9 + s.seed) * (2 + rise * 6);
          const y = s.y - 4 - rise * tall;
          const pose = Math.min(PUFFS - 1, Math.floor(rise * PUFFS));
          const a = fade * (1 - rise) * (0.55 + 0.25 * s.size);
          const rgb = rise < 0.15 && hot > 0 ? 0x5a4030 : grey;
          f.sprites.push(
            g.art.frame(puff, pose, 1),
            Math.round(x),
            Math.round(y),
            LAYER.BEHIND,
            0,
            ((rgb << 8) | Math.round(Math.min(1, a) * 255)) >>> 0,
            (1 + rise * 2.6) * (0.7 + 0.3 * s.size),
            0
          );
        }
        // The fire at its foot: a glow, and light on the smoke at night
        if (hot > 0.05) {
          const flick = 0.8 + 0.2 * Math.sin(t * 13 + s.seed);
          f.sprites.push(
            g.art.frame(puff, 1, 1),
            Math.round(s.x),
            Math.round(s.y - 3),
            LAYER.BEHIND,
            SPRITE_EMISSIVE | SPRITE_ADDITIVE,
            ((0xff7a28 << 8) | Math.round(hot * fade * flick * 150)) >>> 0,
            0.6 * s.size,
            0
          );
          if (f.lights.count < g.budgets.maxLights)
            f.lights.push(s.x, s.y - 10, 50 * s.size, 0xff8a40, (0.4 + night * 0.8) * hot * fade * flick);
        }
      }
    },
  };
}
