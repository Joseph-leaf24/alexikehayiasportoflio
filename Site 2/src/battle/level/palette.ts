/**
 * Light and colour, drawing only (bar the heat, which the fighting drives):
 * - each land has its own palette: a hue for its shadows and one for its highlights (teal and gold in the jungle,
 *   violet and amber in the desert, magenta and cyan in the cities, blood and fire in the hell lands), how strongly
 *   they tone the picture, and how far dull colours are lifted; dusk warms the highlights and night cools the
 *   shadows; a biome border crossfades from one palette to the next;
 * - the heat of the fight: blasts, kills and gunfire heat it up and it cools over a few seconds; the hotter it is,
 *   the more saturated, contrasty and bloomy the picture, with the edges pulled in; chaos mode runs hot;
 * - a colour wash after a huge blast (the nuke): the world flares orange, then rose, then settles;
 * - light shafts: rays fanning down from the sun through the clouds, and beams slanting through a jungle canopy.
 *
 * System: fx.heat (late). Passes: shafts 60, palette 610 (after the screen effects are copied in).
 */
import { mixRgb, SPRITE_ADDITIVE, type System } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { RenderPass } from "../render/extract";
import { LAYER } from "../render/layers";
import type { Theme } from "./themes";

/** A land's grade: shadow and highlight hues (RGB), how strongly they tone, how far dull colours are lifted. */
export interface Palette {
  readonly shadows: number;
  readonly highlights: number;
  readonly split: number;
  readonly vibrance: number;
  /** Extra saturation, × (1 = none). */
  readonly saturation: number;
}

const P = (shadows: number, highlights: number, split: number, vibrance: number, saturation = 1.1): Palette => ({
  shadows,
  highlights,
  split,
  vibrance,
  saturation,
});

const JUNGLE = P(0x1f6a70, 0xffd27a, 0.34, 0.4, 1.14);
const DESERT = P(0x5a46a0, 0xffae58, 0.4, 0.32);
const COLD = P(0x3458b0, 0xe6f6ff, 0.3, 0.25);
const NEON = P(0x7a30b0, 0x6ae8ff, 0.38, 0.45, 1.14);
const WORKS = P(0x235a60, 0xffa04a, 0.4, 0.32);
const HELL = P(0x7a1440, 0xffc050, 0.45, 0.38, 1.15);
const PASTORAL = P(0x4058b0, 0xffe0a8, 0.3, 0.45, 1.12);
const SAKURA = P(0x5a48b0, 0xffc4dc, 0.34, 0.45, 1.12);
const DEFAULT = P(0x3a5090, 0xffe0b0, 0.3, 0.35);

/** The season's touch on the grade (`story.ts`): a hue the highlights lean to, a saturation ×, and how much (0..1). */
export const season = { tint: 0xffffff, sat: 1, k: 0 };

const LANDS: Readonly<Record<string, Palette>> = {
  jungle: JUNGLE,
  deepjungle: JUNGLE,
  temple: JUNGLE,
  monsoon: P(0x2a5a78, 0xc8e8d0, 0.3, 0.3),
  nightraid: P(0x1a3a8a, 0x8affc8, 0.38, 0.35),
  mangrove: JUNGLE,
  swamp: P(0x2e5a3a, 0xd8e070, 0.36, 0.35),
  desert: DESERT,
  canyon: DESERT,
  badlands: DESERT,
  savanna: P(0x6a4a90, 0xffc060, 0.38, 0.38, 1.12),
  snow: COLD,
  tundra: COLD,
  summit: COLD,
  fortress: P(0x40508a, 0xffd8a0, 0.32, 0.3),
  city: NEON,
  megacity: NEON,
  uptown: NEON,
  oldtown: PASTORAL,
  metroline: NEON,
  hq: NEON,
  suburbs: PASTORAL,
  airbase: P(0x2e4a7a, 0xffd090, 0.34, 0.32),
  refinery: WORKS,
  industry: WORKS,
  silos: WORKS,
  inferno: HELL,
  hive: P(0x5a1a6a, 0x9aff6a, 0.42, 0.4, 1.14),
  depths: HELL,
  cave: P(0x2a2a6a, 0xffb060, 0.36, 0.3),
  village: PASTORAL,
  farmland: PASTORAL,
  autumn: P(0x5a3a8a, 0xffa848, 0.38, 0.42, 1.14),
  sakura: SAKURA,
  archipelago: P(0x1a6a9a, 0xfff0b0, 0.32, 0.45, 1.14),
};

export function paletteOf(key: string): Palette {
  return LANDS[key] ?? DEFAULT;
}

/** Seconds a biome border takes to blend palettes; the heat's half-life; the wash's length. */
const BLEND = 2;
const COOL = 2.2;
const WASH = 5;
/** Blasts at least this big wash the world in colour. */
const WASH_R = 100;

/** The fight's heat 0..1 and the colour wash 0..1 (both eased in the simulation, read when drawing). */
export class Heat {
  heat = 0;
  wash = 0;
  /** A burst of heat to add over the next ticks (so one big blast swells rather than jumps). */
  pending = 0;

  add(k: number): void {
    this.pending = Math.min(1.5, this.pending + k);
  }

  step(dt: number, floor: number): void {
    const take = Math.min(this.pending, dt * 3);
    this.pending -= take;
    this.heat = Math.min(1, this.heat + take);
    this.heat = Math.max(floor, this.heat * Math.pow(0.5, dt / COOL));
    this.wash = Math.max(0, this.wash - dt / WASH);
  }
}

function heatSystem(game: BattleGame, h: Heat): System {
  return {
    name: "fx.heat",
    phase: "late",
    run(_w, dt) {
      h.step(dt, game.chaos ? 0.3 : 0);
    },
  };
}

/** The wash's colour `w` of the way through (1 fresh … 0 gone): white-hot, orange, rose, then nothing. */
export function washColor(w: number): number {
  if (w > 0.85) return mixRgb(0xffc070, 0xfff4e0, (w - 0.85) / 0.15);
  if (w > 0.5) return mixRgb(0xff6a8a, 0xffc070, (w - 0.5) / 0.35);
  return mixRgb(0xffffff, 0xff6a8a, w / 0.5);
}

function palettePass(biome: () => Theme, h: Heat): RenderPass {
  let key = "";
  let from: Palette = DEFAULT;
  let to: Palette = DEFAULT;
  let since = -BLEND;
  return {
    name: "palette",
    order: 610,
    draw(g, f, v) {
      const t = biome();
      if (t.key !== key) {
        from = key === "" ? paletteOf(t.key) : current(v.time);
        to = paletteOf(t.key);
        key = t.key;
        since = v.time;
      }
      const p = current(v.time);
      const sky = g.sky;
      const nightK = Math.min(1, sky.night / 0.7);
      const dusk = Math.max(sky.twilight, t.sun === "red" ? 0.8 : 0);
      const grade = f.effects.grade;
      const heat = h.heat;
      const wash = h.wash;
      // Dusk gilds the highlights; night sinks the shadows into blue
      grade.highlights = mixRgb(p.highlights, 0xff9050, dusk * 0.6);
      grade.shadows = mixRgb(p.shadows, 0x2030a8, nightK * 0.5);
      grade.split = Math.min(0.7, (p.split + 0.04) * (1 + 0.25 * nightK) + 0.12 * heat);
      grade.vibrance = Math.min(1, p.vibrance + 0.08 + 0.3 * heat);
      grade.saturation *= p.saturation * (1 + 0.22 * heat) * (1 + (season.sat - 1) * season.k);
      if (season.k > 0) grade.highlights = mixRgb(grade.highlights, season.tint, season.k * 0.3);
      grade.contrast *= 1 + 0.08 * heat;
      if (wash > 0) {
        const c = washColor(wash);
        grade.tint = mixRgb(grade.tint, c, wash * 0.55);
        grade.exposure *= 1 + 0.35 * wash * wash;
        grade.highlights = mixRgb(grade.highlights, c, wash);
      }
      const fx = f.effects;
      fx.bloom = Math.min(1.6, fx.bloom + 0.55 * heat + 0.8 * wash);
      fx.vignette = Math.min(0.75, fx.vignette + 0.18 * heat);
    },
  };

  function current(now: number): Palette {
    const k = Math.min(1, Math.max(0, (now - since) / BLEND));
    if (k >= 1) return to;
    return {
      shadows: mixRgb(from.shadows, to.shadows, k),
      highlights: mixRgb(from.highlights, to.highlights, k),
      split: from.split + (to.split - from.split) * k,
      vibrance: from.vibrance + (to.vibrance - from.vibrance) * k,
      saturation: from.saturation + (to.saturation - from.saturation) * k,
    };
  }
}

const hash01 = (a: number, b: number) => {
  let x = Math.imul(a | 0, 374761393) ^ Math.imul(b | 0, 668265263);
  x = Math.imul(x ^ (x >>> 13), 1274126177);
  return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
};

/** Lands under a canopy, where beams of light slant down through the leaves. */
const CANOPY = new Set(["jungle", "deepjungle", "temple", "mangrove", "swamp", "sakura", "autumn"]);

function shaftsPass(biome: () => Theme): RenderPass {
  let shaft = 0;
  return {
    name: "shafts",
    order: 60,
    draw(g, f, v) {
      const sky = g.sky;
      shaft ||= g.art.index("sky.shaft");
      if (shaft === 0) return;
      const frame = g.art.frame(shaft, 0, 1);
      if (frame < 0) return;
      const t = v.time;
      const W = v.w / v.zoom;
      const H = v.h / v.zoom;
      const day = 1 - Math.min(1, sky.night / 0.45);
      const k = sky.sunK * day;
      // Rays fanning down from the sun: stronger through broken cloud and haze, warmer when it hangs low
      if (k > 0.05 && sky.clouds) {
        const cloudy = Math.min(1, 0.45 + 0.6 * sky.overcastK + 0.5 * sky.fog);
        const rgb = sky.sunRgb;
        const n = 7;
        for (let i = 0; i < n; i++) {
          const spread = (i / (n - 1) - 0.5) * (1.5 - 0.6 * sky.sunLow);
          // Rays lean away from the sun's side of the view when it's low
          const lean = (sky.sunX / W - 0.5) * 0.9 * sky.sunLow;
          const rot = spread + lean;
          const pulse = 0.5 + 0.5 * Math.sin(t * (0.21 + hash01(i, 3) * 0.2) + i * 1.7);
          const a = Math.round(255 * k * cloudy * (0.05 + 0.09 * pulse) * (0.7 + 0.6 * sky.sunLow));
          if (a < 3) continue;
          const scale = 1.4 + hash01(i, 5) * 0.8 + sky.sunLow * 0.8;
          f.sprites.push(
            frame,
            v.left + sky.sunX,
            v.top + sky.sunY + 4,
            LAYER.SKY,
            SPRITE_ADDITIVE,
            ((rgb << 8) | a) >>> 0,
            scale,
            rot
          );
        }
      }
      // Beams through a canopy, fixed in the world so they pass by as the squad moves on
      const theme = biome();
      if (!CANOPY.has(theme.key) || day < 0.2) return;
      const lean = sky.sunK > 0 ? (sky.sunX / W - 0.5) * -0.5 : 0.18;
      const cell = 150;
      const c0 = Math.floor(v.left / cell) - 1;
      const c1 = Math.ceil(v.right / cell) + 1;
      for (let c = c0; c <= c1; c++) {
        if (hash01(c, 11) < 0.45) continue;
        const x = c * cell + hash01(c, 13) * cell;
        const pulse = 0.5 + 0.5 * Math.sin(t * 0.3 + c * 2.3);
        const a = Math.round(255 * day * (0.05 + 0.06 * pulse));
        f.sprites.push(
          frame,
          x,
          v.top - 6,
          LAYER.FRONT,
          SPRITE_ADDITIVE,
          (0xfff0b000 | a) >>> 0,
          (H / 240) * 1.1,
          lean
        );
      }
    },
  };
}

/** The heat, for anything that wants to stoke it. */
export function installPalette(game: BattleGame, biome: () => Theme): Heat {
  const h = new Heat();
  game.world.addSystem(heatSystem(game, h));
  game.frames.add(palettePass(biome, h));
  game.frames.add(shaftsPass(biome));
  const ev = game.world.events;
  ev.on("blast", (e) => {
    h.add(Math.min(0.5, e.r / 90));
    if (e.r >= WASH_R) h.wash = 1;
  });
  ev.on("unitKilled", () => h.add(0.025));
  ev.on("weaponFired", () => h.add(0.002));
  return h;
}
