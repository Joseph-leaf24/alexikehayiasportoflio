/**
 * The sky's own bodies and its rare events. With a day–night cycle the sun climbs from the left, swells red as it
 * sets on the right, and the moon follows it round in a new phase every night; a land with fixed light keeps its
 * own sun, red dusk sun or moon where it hangs. Each sits in a soft glow, behind the backdrop (`sky.heavens`).
 *
 * Every `SLOT` seconds the sky may stage something, picked from the clock and the run's seed (never a gameplay
 * stream): by night an aurora (nearly always in the cold lands), a meteor shower, a train of satellites, or a comet;
 * by day a total eclipse that dims the world; at any hour a rocket climbing off the far horizon on its smoke trail.
 * Now and then a lone shooting star crosses a clear night. Chaos mode stages them more often.
 *
 * System: level.heavens (late). Pass: heavens -10 (before the sky pass, which draws `sky.heavens` first).
 */
import { SPRITE_ADDITIVE, type ParallaxLayer } from "@/engine";
import {
  AURORA_FRAMES,
  AURORA_W,
  MOON_DARK,
  MOON_PHASES,
  PIP_DOT,
  PIP_SPARK,
  registerHeavensArt,
} from "../art/heavens";
import type { BattleGame } from "../game/BattleGame";
import type { RenderPass } from "../render/extract";
import { LAYER } from "../render/layers";
import type { Theme } from "./themes";

export type SkyEvent = "none" | "aurora" | "meteors" | "satellites" | "comet" | "eclipse" | "rocket";

/** Seconds between chances of a sky event (chaos mode: `CHAOS_SLOT`). */
const SLOT = 45;
const CHAOS_SLOT = 26;
/** Lands cold and clear enough for the aurora most nights. */
const COLD = new Set(["snow", "tundra", "summit", "fortress"]);

const hash01 = (a: number, b: number) => {
  let h = Math.imul(a | 0, 374761393) ^ Math.imul(b | 0, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
const mod = (a: number, n: number) => ((a % n) + n) % n;
const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (v: number) => {
  const t = clamp01(v);
  return t * t * (3 - 2 * t);
};

/** What the sky is staging: the event, when it began (simulation s), how long it runs, and where the camera was. */
export class Heavens {
  event: SkyEvent = "none";
  t0 = 0;
  len = 0;
  /** Camera left at the start, so a far event drifts only a little as the squad moves on. */
  camX0 = 0;
  /** The slot last decided. */
  slot = -1;
  /** 0..1 through the event, or -1 when none runs. */
  progress(now: number): number {
    if (this.event === "none") return -1;
    const p = (now - this.t0) / this.len;
    return p >= 0 && p <= 1 ? p : -1;
  }
}

/** The event a slot stages, from its hash, by the hour and the land; "none" more often than not. */
export function pickEvent(h: number, night: number, cold: boolean, sunUp: boolean): SkyEvent {
  if (night > 0.35) {
    if (cold && h < 0.55) return "aurora";
    if (h < 0.1) return "aurora";
    if (h < 0.32) return "meteors";
    if (h < 0.48) return "satellites";
    if (h < 0.56) return "comet";
    if (h < 0.66) return "rocket";
    return "none";
  }
  if (sunUp && h < 0.09) return "eclipse";
  if (h < 0.26) return "rocket";
  return "none";
}

const LENGTHS: Record<SkyEvent, number> = {
  none: 0,
  aurora: 1,
  meteors: 0.55,
  satellites: 0.8,
  comet: 1,
  eclipse: 0.9,
  rocket: 0.5,
};

/** Where the sun or moon of a cycle stands at clock angle `a` (0 noon), as fractions of the view: x across, and up. */
export function arcAt(a: number): { x: number; up: number } {
  return { x: 0.5 + 0.46 * Math.sin(a), up: Math.cos(a) };
}

/** How dark an eclipse `p` of the way through has made the day: in, a hold at totality, out. */
export function eclipseDim(p: number): number {
  if (p < 0 || p > 1) return 0;
  return p < 0.4 ? smooth(p / 0.4) : p < 0.6 ? 1 : smooth((1 - p) / 0.4);
}

function heavensSystem(game: BattleGame, biome: () => Theme, state: Heavens) {
  return {
    name: "level.heavens",
    phase: "late" as const,
    run() {
      const sky = game.sky;
      const slotLen = game.chaos ? CHAOS_SLOT : SLOT;
      const slot = Math.floor(game.now / slotLen);
      if (slot !== state.slot) {
        state.slot = slot;
        const t = biome();
        const open = sky.clouds;
        const sunUp = sunVisible(game, t);
        const h = hash01(slot, game.options.seed | 0);
        const ev = open ? pickEvent(h, sky.night, COLD.has(t.key), sunUp) : "none";
        state.event = ev;
        state.t0 = game.now;
        state.len = LENGTHS[ev] * slotLen;
        state.camX0 = game.camera.left;
      }
      const p = state.event === "eclipse" ? state.progress(game.now) : -1;
      sky.dim = p >= 0 && sky.clouds ? eclipseDim(p) : 0;
    },
  };
}

/** Weather that hides the sun all day. */
const SUNLESS: ReadonlySet<string> = new Set(["rain", "storm", "ash", "smoke", "spores"]);

/**
 * The white sun a land with fixed light shows: its own, or, in an open land that names none, one in clear daylight
 * (a dull, rainy, smoky or roofed land keeps its sky empty).
 */
export function fixedSun(t: Theme): boolean {
  return t.sun === "sun" || (t.sun === "none" && t.night < 0.3 && !t.ceiling && !SUNLESS.has(t.ambient));
}

/** The sun is in the sky now: a cycle's day, or a land with a fixed white sun. */
function sunVisible(game: BattleGame, t: Theme): boolean {
  const sky = game.sky;
  if (sky.look.cycle) return t.sun !== "none" && Math.cos(sky.clock * Math.PI * 2) > 0.25;
  return fixedSun(t);
}

function heavensPass(game: BattleGame, biome: () => Theme, state: Heavens): RenderPass {
  const ids = { sun: 0, halo: 0, moon: 0, aurora: 0, meteor: 0, rocket: 0, pip: 0, puff: 0 };
  const art = (k: keyof typeof ids, id: string) => (ids[k] ||= game.art.index(id));
  const pool: ParallaxLayer[] = [];
  return {
    name: "heavens",
    order: -10,
    draw(g, f, v) {
      const sky = g.sky;
      const list = sky.heavens;
      list.length = 0;
      sky.sunK = sky.moonK = 0;
      if (!sky.clouds) return;
      const W = v.w / v.zoom;
      const H = v.h / v.zoom;
      const horizon = H * sky.horizon;
      const t = v.time;
      const night = sky.night;
      const nightK = clamp01(night / 0.7);
      const cover = 1 - 0.8 * sky.overcastK - 0.5 * sky.fog;
      let used = 0;
      /** A body at screen (x, y), in px of the view, behind the backdrop. */
      const body = (k: number, pose: number, x: number, y: number, rgb: number, alpha: number, flags = 0) => {
        const frame = k > 0 ? g.art.frame(k, pose, 1) : -1;
        if (frame < 0 || alpha <= 0.01) return;
        const l = (pool[used++] ??= { frame: 0, factor: 0, y: 0, tint: 0, repeatX: false });
        l.frame = frame;
        l.factor = 0;
        l.repeatX = false;
        l.x = Math.round(x - W / 2);
        l.y = Math.round(y - H / 2);
        l.tint = (rgb * 256 + Math.round(clamp01(alpha) * 255)) >>> 0;
        l.flags = flags;
        list.push(l);
      };
      const theme = biome();
      const sun = art("sun", "sky.sun");
      const halo = art("halo", "sky.halo");
      const moon = art("moon", "sky.moon");
      const p = state.progress(v.time);
      const ev = p >= 0 ? state.event : "none";
      const day = Math.floor(game.now / sky.dayLength + 0.5);

      // The aurora: curtains drifting along behind everything, two frames crossfading
      const coldNight = COLD.has(theme.key) && hash01(state.slot, 7) < 0.6;
      const aurora = (ev === "aurora" ? smooth(p * 6) * smooth((1 - p) * 6) : coldNight ? 0.6 : 0) * nightK * cover;
      const au = aurora > 0.03 ? art("aurora", "sky.aurora") : 0;
      if (au > 0) {
        const phase = t * 0.12;
        const a = Math.floor(phase) % AURORA_FRAMES;
        const b = (a + 1) % AURORA_FRAMES;
        const mix = phase - Math.floor(phase);
        const y = horizon - H * 0.22;
        for (const [pose, k] of [
          [a, 1 - mix],
          [b, mix],
        ] as const) {
          const frame = g.art.frame(au, pose, 1);
          if (frame < 0) continue;
          const l = (pool[used++] ??= { frame: 0, factor: 0, y: 0, tint: 0, repeatX: true });
          l.frame = frame;
          l.factor = 0.01;
          l.repeatX = true;
          l.x = -mod(t * 4, AURORA_W);
          l.y = Math.round(y - H / 2);
          l.tint = (0xffffff00 | Math.round(aurora * k * 230)) >>> 0;
          l.flags = SPRITE_ADDITIVE;
          list.push(l);
        }
      }

      // Sun and moon
      if (sky.look.cycle && theme.sun !== "none") {
        const a = sky.clock * Math.PI * 2;
        const s = arcAt(a);
        const sy = horizon + 10 - s.up * H * 0.62;
        const low = 1 - clamp01(s.up / 0.35);
        if (s.up > -0.15) {
          const warm = low > 0.3 ? 0xff8040 : 0xfff0c0;
          noteSun(s.x * W, sy, clamp01((s.up + 0.1) / 0.3) * cover, low, low > 0.3 ? 0xffa060 : 0xfff0c0);
          body(halo, 0, s.x * W, sy, warm, (0.35 + 0.35 * low) * cover, SPRITE_ADDITIVE);
          body(sun, low > 0.55 ? 1 : 0, s.x * W, sy, 0xffffff, cover + 0.15);
          if (ev === "eclipse") eclipse(s.x * W, sy, p);
        }
        const m = arcAt(a + Math.PI);
        const my = horizon + 10 - m.up * H * 0.58;
        if (m.up > -0.15) {
          const phase = mod(day, MOON_PHASES);
          const lit = 0.5 - 0.5 * Math.cos((phase / MOON_PHASES) * Math.PI * 2);
          body(halo, 0, m.x * W, my, 0x8090c0, (0.08 + 0.2 * lit) * nightK * cover, SPRITE_ADDITIVE);
          body(moon, phase, m.x * W, my, 0xffffff, (0.35 + 0.65 * nightK) * (0.5 + 0.5 * cover));
          sky.moonK = clamp01((m.up + 0.1) / 0.3) * nightK * cover * (0.4 + 0.6 * lit);
        }
      } else if (fixedSun(theme)) {
        const x = W * (0.62 + hash01(game.level.no, 71) * 0.24),
          y = horizon - H * (0.42 + hash01(game.level.no, 73) * 0.16);
        body(halo, 0, x, y, 0xfff0c0, 0.38 * cover, SPRITE_ADDITIVE);
        body(sun, 0, x, y, 0xffffff, cover + 0.15);
        noteSun(x, y, cover * (1 - sky.dim), 0.15, 0xfff0c0);
        if (ev === "eclipse") eclipse(x, y, p);
      } else if (theme.sun === "red") {
        const x = W * 0.28,
          y = horizon - H * 0.13;
        body(halo, 0, x, y, 0xff6a30, 0.7 * cover, SPRITE_ADDITIVE);
        body(halo, 0, x, y, 0xffa060, 0.35 * cover, SPRITE_ADDITIVE);
        body(sun, 1, x, y, 0xffffff, cover + 0.2);
        noteSun(x, y, cover, 1, 0xff9050);
      } else if (theme.sun === "moon") {
        const x = W * 0.78,
          y = horizon - H * 0.56;
        body(halo, 0, x, y, 0x8090c0, 0.28 * cover, SPRITE_ADDITIVE);
        body(moon, MOON_PHASES / 2 - (mod(day, 3) === 1 ? 1 : 0), x, y, 0xffffff, 0.6 + 0.4 * cover);
        sky.moonK = 0.8 * cover;
      }

      /** Note where the sun is and how it shines, for the shafts and the rim light. */
      function noteSun(x: number, y: number, k: number, low: number, rgb: number): void {
        sky.sunX = x;
        sky.sunY = y;
        sky.sunK = clamp01(k) * (1 - sky.dim);
        sky.sunLow = low;
        sky.sunRgb = rgb;
      }

      /** The dark disc crossing the sun, the corona flaring round it at totality. */
      function eclipse(x: number, y: number, q: number): void {
        const off = q < 0.4 ? (1 - q / 0.4) * 17 : q > 0.6 ? -((q - 0.6) / 0.4) * 17 : 0;
        const total = eclipseDim(q);
        body(halo, 0, x, y, 0xe8f0ff, total * 0.75, SPRITE_ADDITIVE);
        body(moon, MOON_DARK, x + off, y - off * 0.2, 0xffffff, 1);
      }

      // Sprites in the sky from here on: world px, in front of the backdrop
      const L = v.left,
        T = v.top;
      const drift = (k: number) => (v.left - state.camX0) * k;
      const pip = art("pip", "sky.pip");
      const pipAt = (pose: number, x: number, y: number, rgba: number, flags = SPRITE_ADDITIVE) => {
        const frame = pip > 0 ? g.art.frame(pip, pose, 1) : -1;
        if (frame >= 0) f.sprites.push(frame, L + x, T + y, LAYER.SKY, flags, rgba >>> 0, 1, 0);
      };
      const meteor = night > 0.3 ? art("meteor", "sky.meteor") : 0;
      const streak = (seed: number, period: number, life: number) => {
        const c = Math.floor((t + hash01(seed, 3) * period) / period);
        const into = mod(t + hash01(seed, 3) * period, period);
        if (into > life || meteor === 0) return;
        const q = into / life;
        const ang = 0.35 + hash01(c, seed + 5) * 0.5;
        const dir = hash01(c, seed + 9) < 0.75 ? 1 : -1;
        const len = 90 + hash01(c, seed + 11) * 120;
        const x0 = hash01(c, seed + 13) * W;
        const y0 = horizon - H * (0.55 + hash01(c, seed + 17) * 0.3);
        const x = x0 + dir * Math.cos(ang) * len * q;
        const y = y0 + Math.sin(ang) * len * q;
        const a = Math.round(255 * Math.sin(q * Math.PI) * nightK * cover);
        const frame = g.art.frame(meteor, 0, 1);
        if (frame >= 0 && a > 4)
          f.sprites.push(
            frame,
            L + x,
            T + y,
            LAYER.SKY,
            SPRITE_ADDITIVE,
            (0xffffff00 | a) >>> 0,
            1,
            dir > 0 ? ang : Math.PI - ang
          );
      };
      // A lone shooting star on any clear night
      if (nightK > 0.4) streak(901, 23, 0.8);
      if (ev === "meteors") for (let k = 0; k < 9; k++) streak(k * 7 + 1, 2.4 + hash01(k, 31) * 2.2, 0.55);

      // A train of satellites crossing high up, evenly spaced, catching the sun
      if (ev === "satellites") {
        const dir = hash01(state.slot, 41) < 0.5 ? 1 : -1;
        const y0 = horizon - H * (0.7 + hash01(state.slot, 43) * 0.15);
        for (let k = 0; k < 14; k++) {
          const x = dir > 0 ? -40 + (W + 80) * p - k * 9 : W + 40 - (W + 80) * p + k * 9;
          const y = y0 + k * 2 * (hash01(state.slot, 45) - 0.5) + p * 30;
          const a = Math.round(200 * nightK * cover * (k === 0 ? 1 : 0.8));
          pipAt(PIP_DOT, x, y, 0xe8f0ff00 | a);
        }
      }

      // A comet hung in the night: a bright head and a long, fanning tail away from the sun's side
      if (ev === "comet") {
        const a = smooth(p * 5) * smooth((1 - p) * 5) * nightK * cover;
        const hx = W * (0.25 + hash01(state.slot, 51) * 0.5) - drift(0.01);
        const hy = horizon - H * (0.62 + hash01(state.slot, 53) * 0.12);
        const dir = hash01(state.slot, 55) < 0.5 ? 1 : -1;
        for (let k = 0; k < 46; k++) {
          const s = k / 46;
          const spread = s * s * 14;
          for (const side of [-1, 0, 1]) {
            if (side !== 0 && k % 2) continue;
            const x = hx + dir * k * 2.2;
            const y = hy - k * 0.9 + side * spread * (0.6 + 0.4 * Math.sin(t * 0.3 + k));
            pipAt(PIP_DOT, x, y, 0xc8e0ff00 | Math.round(a * 200 * (1 - s) ** 1.4));
          }
        }
        pipAt(PIP_SPARK, hx, hy, 0xf0f8ff00 | Math.round(a * 255));
      }

      // A rocket climbing off the far horizon, pitching over as it goes, on a widening smoke trail
      if (ev === "rocket") {
        const rocket = art("rocket", "sky.rocket");
        const puff = art("puff", "sky.puff");
        const lean = hash01(state.slot, 61) < 0.5 ? 1 : -1;
        const x0 = W * (0.2 + hash01(state.slot, 63) * 0.6) - drift(0.03);
        const y0 = horizon - 6;
        const dur = state.len;
        const at = (s: number) => {
          const u = clamp01(s / dur);
          return { x: x0 + lean * u * u * W * 0.45, y: y0 - (u * 1.2 - u * u * 0.45) * H * 0.75 };
        };
        const into = t - state.t0;
        const nightGlow = 0.35 + 0.65 * nightK;
        for (let k = 1; k < 40 && puff > 0; k++) {
          const s = into - k * 0.3;
          if (s < 0) break;
          const q = at(s);
          const age = k / 40;
          const frame = g.art.frame(puff, Math.min(3, Math.floor(age * 4)), 1);
          const a = Math.round(170 * (1 - age) * cover);
          const grey = night > 0.4 ? 0x8a90a800 : 0xe8e8ec00;
          if (frame >= 0 && a > 4)
            f.sprites.push(frame, L + q.x + Math.sin(k * 1.7) * age * 6, T + q.y, LAYER.SKY, 0, (grey | a) >>> 0, 1, 0);
        }
        if (into < dur) {
          const q = at(into);
          const nx = at(into + 0.2);
          const rot = Math.atan2(nx.x - q.x, q.y - nx.y);
          const frame = rocket > 0 ? g.art.frame(rocket, 0, 1) : -1;
          if (frame >= 0) f.sprites.push(frame, L + q.x, T + q.y, LAYER.SKY, 0, 0xffffffff, 1, rot);
          const fx = q.x - Math.sin(rot) * 2,
            fy = q.y + Math.cos(rot) * 2;
          pipAt(PIP_SPARK, fx, fy, 0xffc06000 | Math.round(255 * nightGlow));
          pipAt(PIP_SPARK, fx - Math.sin(rot) * 3, fy + Math.cos(rot) * 3, 0xff702000 | Math.round(180 * nightGlow));
          if (night > 0.3 && f.lights.count < g.budgets.maxLights >> 1)
            f.lights.push(L + fx, T + fy, 26, 0xffa040, 0.7);
        }
      }
    },
  };
}

export function installHeavens(game: BattleGame, biome: () => Theme): void {
  registerHeavensArt(game.content, game.budgets.clouds);
  const state = new Heavens();
  game.world.addSystem(heavensSystem(game, biome, state));
  game.frames.add(heavensPass(game, biome, state));
  game.world.events.on("levelStart", () => {
    state.slot = -1;
  });
}
