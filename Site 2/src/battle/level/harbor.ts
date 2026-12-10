/**
 * Industry on the settlement's terrace (`life.ts`), past the battle:
 * - wind farms in open country: rows of tall white turbines, their rotors turning faster as the wind picks up, the red
 *   lights on their nacelles blinking together after dark;
 * - harbors on the coast and in the industrial lands: a quay with a warehouse and stacks of containers, two gantry
 *   cranes, a basin of open water and a lighthouse at its far end. A container ship comes in out of the haze with a tug
 *   at its stern, berths, and the cranes swing its containers ashore one by one (the trolley runs out along the boom,
 *   the hook drops, lifts a box, runs back and sets it on the stack); it sounds its horn and puts out again, and the
 *   next one comes to load them back on. After dark the ship's lights, the cranes' warning lights and the lighthouse
 *   beam come on.
 * Drawing only, all on the render clock: no state, nothing that touches the battle.
 *
 * Pass: harbor 57 (under the terrace and its folk).
 */
import { SPRITE_ADDITIVE, SPRITE_EMISSIVE, SPRITE_FLIP_X } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, LAYER, type RenderPass } from "../render";
import { hazeOf } from "../render/passes";

/** The terrace's depth (parallax factor) and how far above the horizon its ground stands (shared with `life.ts`). */
export const TERRACE_K = 0.15;
export const TERRACE_LIFT = -9;

/** Lands with a harbor now and then, and lands with wind farms. */
const HARBOR_LANDS = new Set(["city", "megacity", "factory", "archipelago", "mangrove", "monsoon", "swamp", "tundra"]);
const WIND_LANDS = new Set([
  "farmland",
  "autumn",
  "savanna",
  "tundra",
  "snow",
  "archipelago",
  "desert",
  "badlands",
  "sakura",
  "canyon",
  "monsoon",
]);

/** A harbor stretch every `PORT_EVERY` px of terrace (some left out): the quay, then the basin of water. */
const PORT_EVERY = 1024;
const PORT_FROM = 192;
const QUAY = 128;
const BASIN = 448;
/** Wind farms: one every `FARM_EVERY` px (some left out), 4 to 7 turbines `TURBINE_GAP` apart. */
const FARM_EVERY = 1100;
const TURBINE_GAP = 38;

export const hash = (a: number, b: number) => {
  const v = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return v - Math.floor(v);
};

/** The land the terrace belongs to: the backdrop now showing, by its kind ("" with a roof overhead). */
export function landKind(game: BattleGame): string {
  const b = game.sky.backdrop.find((l) => l.art.endsWith(".mid"));
  return b && game.sky.clouds ? b.art.split(".")[1] : "";
}

/** Where the harbor stretch holding terrace x `u` starts (its quay's left end), or NaN when there's none there. */
export function harborAt(u: number, kind: string): number {
  if (!HARBOR_LANDS.has(kind)) return NaN;
  const n = Math.floor(u / PORT_EVERY);
  if (hash(n, 41) >= 0.75) return NaN;
  const s = n * PORT_EVERY + PORT_FROM;
  return u >= s - 24 && u < s + QUAY + BASIN + 24 ? s : NaN;
}

/** True where the terrace is open water (a harbor's basin): no ground, no buildings, nobody walking. */
export function inBasin(u: number, kind: string): boolean {
  const s = harborAt(u, kind);
  return u >= s + QUAY && u < s + QUAY + BASIN;
}

/** The terrace x of each turbine of the wind farm in the stretch `n`, or none. */
export function farmAt(n: number, kind: string): number[] {
  if (!WIND_LANDS.has(kind) || hash(n, 51) >= 0.65) return [];
  const count = 4 + Math.floor(hash(n, 53) * 4);
  const x0 = n * FARM_EVERY + 60 + Math.floor(hash(n, 57) * 300);
  const out: number[] = [];
  for (let k = 0; k < count; k++) {
    const x = x0 + k * TURBINE_GAP + Math.floor((hash(n, k + 60) - 0.5) * 8);
    if (Number.isNaN(harborAt(x, kind))) out.push(x);
  }
  return out;
}

/* The harbor's ship visits, on the render clock: each `VISIT` s a ship comes in, is worked, and puts out again */
const VISIT = 80;
const SAIL_IN = 16;
const WORK_FROM = 20;
/** Seconds a crane takes over one container, and the second crane's lag behind the first. */
const LIFT_LEN = 7;
const LAG = 3.5;
const SAIL_OUT = 54;
const GONE = 72;
/** Containers each crane moves a visit. */
const PER_CRANE = 4;

/** How far crane `c` is through its `k`th container at `tau` s into a visit (0 before it starts, 1 once done). */
export function liftProgress(tau: number, c: number, k: number): number {
  const t0 = WORK_FROM + c * LAG + k * LIFT_LEN;
  return Math.max(0, Math.min(1, (tau - t0) / LIFT_LEN));
}

/** The hook takes a box at 0.2 of a lift and lets it go at 0.65. */
const TAKE = 0.2;
const DROP = 0.65;

const CONTAINER_COLORS = [0xc83a2a, 0x2a6ac8, 0x3a9a4a, 0xe8a020, 0x8a8a90, 0xd8d0c0, 0x7a3aa8, 0x1a8a9a];

type Ctx = CanvasRenderingContext2D;

const TURBINE_POSES = 12;
const HUB = 35;

function tower(c: Ctx): void {
  for (let y = 0; y < HUB; y++) {
    const w = y < 12 ? 3 : y < 26 ? 2 : 2;
    c.fillStyle = "#f4f4f0";
    c.fillRect(-1, -1 - y, w, 1);
    c.fillStyle = "#c8ccd0";
    c.fillRect(-1 + w - 1, -1 - y, 1, 1);
  }
  // The nacelle
  c.fillStyle = "#f4f4f0";
  c.fillRect(-2, -HUB - 2, 6, 3);
  c.fillStyle = "#c8ccd0";
  c.fillRect(-2, -HUB, 6, 1);
}

/** Three blades turned by `p` twelfths of a third of a turn. */
function rotor(c: Ctx, p: number): void {
  const a0 = (p / TURBINE_POSES) * ((Math.PI * 2) / 3);
  for (let b = 0; b < 3; b++) {
    const a = a0 + (b * Math.PI * 2) / 3;
    for (let t = 1; t <= 15; t += 0.5) {
      const x = Math.round(Math.cos(a) * t),
        y = Math.round(Math.sin(a) * t);
      c.fillStyle = t > 13 ? "#e0e0dc" : "#f8f8f4";
      c.fillRect(x, y, 1, 1);
      if (t < 6) c.fillRect(x + (Math.abs(Math.sin(a)) > 0.7 ? 1 : 0), y + (Math.abs(Math.sin(a)) > 0.7 ? 0 : 1), 1, 1);
    }
  }
  c.fillStyle = "#b0b4b8";
  c.fillRect(-1, -1, 2, 2);
}

/** The container ship, bow to the left, its waterline at the pivot. */
function ship(c: Ctx): void {
  for (let y = -7; y <= 5; y++) {
    const l = -46 + Math.round(Math.max(0, y + 7) * 0.6),
      r = 46 - Math.round(Math.max(0, y + 2) * 0.4);
    c.fillStyle = y < -5 ? "#3a4456" : y < 0 ? "#262c38" : y < 2 ? "#e8e4dc" : "#9a3428";
    c.fillRect(l, y, r - l + 1, 1);
  }
  // The bridge and its windows, the funnel, the bow mast
  c.fillStyle = "#ecebe4";
  c.fillRect(30, -18, 13, 11);
  c.fillStyle = "#bdbdb6";
  c.fillRect(42, -18, 1, 11);
  c.fillStyle = "#2a3040";
  c.fillRect(31, -16, 11, 2);
  c.fillStyle = "#8a909c";
  c.fillRect(31, -12, 11, 1);
  c.fillRect(31, -10, 11, 1);
  c.fillStyle = "#d0503a";
  c.fillRect(37, -23, 4, 5);
  c.fillStyle = "#1a1a1a";
  c.fillRect(37, -24, 4, 1);
  c.fillStyle = "#d8d8d0";
  c.fillRect(-42, -14, 1, 7);
  c.fillRect(-44, -12, 5, 1);
}

function tug(c: Ctx): void {
  for (let y = -4; y <= 3; y++) {
    const l = -10 + Math.max(0, y + 2),
      r = 10 - Math.max(0, y);
    c.fillStyle = y < 0 ? "#b83a2a" : y < 1 ? "#1a1a1a" : "#5a2a20";
    c.fillRect(l, y, r - l + 1, 1);
  }
  c.fillStyle = "#ecebe4";
  c.fillRect(-3, -9, 7, 5);
  c.fillStyle = "#2a3040";
  c.fillRect(-2, -8, 5, 1);
  c.fillStyle = "#e8a020";
  c.fillRect(1, -12, 2, 3);
}

/** A gantry crane's legs and machine house; the boom is its own sprite. */
function gantry(c: Ctx): void {
  c.fillStyle = "#e8a828";
  for (const lx of [-10, 9]) {
    c.fillRect(lx, -32, 2, 32);
    // Bracing between the legs
  }
  c.fillRect(-10, -32, 21, 2);
  c.fillRect(-10, -14, 21, 1);
  for (let k = 0; k < 18; k++) c.fillRect(-9 + k, -30 + Math.floor(k / 1.2), 1, 1);
  c.fillStyle = "#b87a18";
  c.fillRect(-9, -1, 4, 1);
  c.fillRect(8, -1, 4, 1);
  c.fillStyle = "#ecebe4";
  c.fillRect(-6, -38, 11, 6);
  c.fillStyle = "#2a3040";
  c.fillRect(2, -36, 2, 2);
}

/** The boom: a truss running out over the water, 46 px back from the crane and 104 ahead. */
const BOOM_BACK = 46;
const BOOM_OUT = 104;
function boom(c: Ctx): void {
  const w = BOOM_BACK + BOOM_OUT;
  c.fillStyle = "#e8a828";
  c.fillRect(-BOOM_BACK, -2, w, 1);
  c.fillRect(-BOOM_BACK, 1, w, 1);
  for (let x = -BOOM_BACK; x < BOOM_OUT; x += 4) {
    c.fillRect(x, -1, 1, 1);
    c.fillRect(x + 2, 0, 1, 1);
  }
}

function box(c: Ctx): void {
  c.fillStyle = "#ffffff";
  c.fillRect(-4, -4, 9, 4);
  c.fillStyle = "#c8c8c8";
  for (let x = -3; x < 5; x += 2) c.fillRect(x, -3, 1, 3);
  c.fillStyle = "#a0a0a0";
  c.fillRect(-4, -1, 9, 1);
}

function shed(c: Ctx): void {
  c.fillStyle = "#ffffff";
  c.fillRect(-24, -11, 48, 11);
  for (let x = -25; x <= 24; x++) {
    const h = Math.round(4 * Math.sqrt(Math.max(0, 1 - (x / 25) ** 2)));
    c.fillRect(x, -11 - h, 1, h + 1);
  }
  c.clearRect(-18, -8, 8, 8);
  c.clearRect(4, -8, 8, 8);
  c.fillStyle = "#c0c0c0";
  for (let x = -17; x < -10; x += 2) c.fillRect(x, -8, 1, 8);
  for (let x = 5; x < 12; x += 2) c.fillRect(x, -8, 1, 8);
}

function lighthouse(c: Ctx): void {
  for (let y = 0; y < 22; y++) {
    const w = 6 - Math.floor(y / 8);
    c.fillStyle = Math.floor(y / 5) % 2 ? "#c83a2a" : "#f0eee6";
    c.fillRect(-Math.floor(w / 2), -1 - y, w, 1);
  }
  c.fillStyle = "#2a3040";
  c.fillRect(-2, -26, 4, 4);
  c.fillStyle = "#ffe8a0";
  c.fillRect(-1, -25, 2, 2);
  c.fillStyle = "#2a3040";
  c.fillRect(-3, -27, 6, 1);
}

/** A tile of the basin's water: a bright edge, then the water fading into the haze below. */
function water(c: Ctx): void {
  c.fillStyle = "#ffffff";
  c.fillRect(0, 0, 32, 1);
  for (let y = 1; y < 20; y++) {
    c.fillStyle = `rgba(215,225,235,${y < 6 ? 1 : Math.max(0, 1 - (y - 6) / 14)})`;
    c.fillRect(0, y, 32, 1);
  }
  c.fillStyle = "#ffffff";
  for (let x = 0; x < 32; x += 7) c.fillRect(x, 2 + ((x * 5) % 3), 3, 1);
}

export function installHarbor(game: BattleGame): void {
  const content = game.content;
  registerShapeArt(content, "harbor.tower", { w: 8, h: HUB + 4, ox: 2, oy: HUB + 3, paint: tower });
  registerShapeArt(content, "harbor.rotor", {
    w: 33,
    h: 33,
    ox: 16,
    oy: 16,
    poses: TURBINE_POSES,
    paint: rotor,
  });
  registerShapeArt(content, "harbor.ship", { w: 96, h: 30, ox: 48, oy: 24, paint: ship });
  registerShapeArt(content, "harbor.tug", { w: 24, h: 17, ox: 12, oy: 13, paint: tug });
  registerShapeArt(content, "harbor.gantry", { w: 26, h: 40, ox: 12, oy: 39, paint: gantry });
  registerShapeArt(content, "harbor.boom", {
    w: BOOM_BACK + BOOM_OUT + 2,
    h: 5,
    ox: BOOM_BACK + 1,
    oy: 3,
    paint: boom,
  });
  registerShapeArt(content, "harbor.box", { w: 11, h: 6, ox: 5, oy: 5, paint: box });
  registerShapeArt(content, "harbor.shed", { w: 52, h: 17, ox: 26, oy: 16, paint: shed });
  registerShapeArt(content, "harbor.lighthouse", { w: 10, h: 29, ox: 5, oy: 28, paint: lighthouse });
  registerShapeArt(content, "harbor.water", { w: 32, h: 20, ox: 0, oy: 0, paint: water });
  game.frames.add(harborPass(game));
}

function harborPass(game: BattleGame): RenderPass {
  const art = artLookup(game);
  return {
    name: "harbor",
    order: 57,
    draw(g, f, v) {
      const kind = landKind(g);
      const ports = HARBOR_LANDS.has(kind),
        farms = WIND_LANDS.has(kind);
      if (!ports && !farms) return;
      const sky = g.sky;
      const H = v.h / v.zoom,
        W = v.w / v.zoom;
      const K = TERRACE_K;
      const gy = Math.round(
        H * sky.horizon - H / 2 + (H / 2 + sky.horizonY - H * sky.horizon) * K + TERRACE_LIFT + f.camera.y * (1 - K)
      );
      const ox = v.left + W / 2 - (f.camera.x + g.origin.x) * K;
      const night = sky.night;
      const dark = night > 0.45;
      const haze = Math.min(0.8, hazeOf(K, sky.fog) * 1.3 + 0.15);
      const hz = f.sky.bottom;
      const alpha = Math.round(255 * sky.fade);
      const mixc = (c: number, k: number) => {
        const m = (sh: number) => Math.round(((c >> sh) & 255) * (1 - k) + ((hz >> sh) & 255) * k);
        return (m(16) << 16) | (m(8) << 8) | m(0);
      };
      const tint = (c: number, k = haze, a = alpha) => ((mixc(c, k) << 8) | Math.round(a)) >>> 0;
      const t = v.time;
      const dimmed = night > 0.5 ? 0x9098a8 : 0xffffff;
      const lit = tint(dimmed, haze * 0.5);
      const glowA = Math.round(alpha * Math.min(1, Math.max(0, (night - 0.25) * 3)));
      const dotArt = art("storm.px");
      const dot = dotArt > 0 ? g.art.frame(dotArt, 0, 1) : -1;
      const push = (id: string, pose: number, x: number, y: number, tnt: number, flags = 0, scale = 1) => {
        const a = art(id);
        const fr = a > 0 ? g.art.frame(a, pose, 1) : -1;
        if (fr >= 0) f.sprites.push(fr, Math.round(x), Math.round(y), LAYER.SKY, flags, tnt, scale, 0);
      };
      const light = (x: number, y: number, color: number, a: number, scale = 0.75) => {
        if (dot >= 0 && a > 0)
          f.sprites.push(
            dot,
            Math.round(x),
            Math.round(y),
            LAYER.SKY,
            SPRITE_EMISSIVE,
            ((color << 8) | a) >>> 0,
            scale,
            0
          );
      };
      const u0 = v.left - ox - 60,
        u1 = v.right - ox + 60;

      // Wind farms: the rotors' speed follows the wind, and the red lights on top blink together after dark
      if (farms) {
        const spin = 0.7 + Math.min(2.5, Math.abs(sky.wind)) * 0.5;
        const blink = Math.floor(t * 1.2) % 2 === 0;
        for (let n = Math.floor(u0 / FARM_EVERY) - 1; n * FARM_EVERY < u1; n++)
          for (const u of farmAt(n, kind)) {
            if (u < u0 || u > u1) continue;
            const x = ox + u;
            push("harbor.tower", 0, x, gy, lit);
            const turn = (t * spin + hash(u, 3) * 7) / ((Math.PI * 2) / 3);
            const pose = Math.floor((turn - Math.floor(turn)) * TURBINE_POSES);
            push("harbor.rotor", pose, x + 1, gy - HUB - 1, lit);
            if (dark && blink) light(x + 1, gy - HUB - 3, 0xff2a20, glowA);
          }
      }
      if (!ports) return;

      for (let n = Math.floor(u0 / PORT_EVERY) - 1; n * PORT_EVERY < u1; n++) {
        if (hash(n, 41) >= 0.75) continue;
        const s = n * PORT_EVERY + PORT_FROM;
        if (s + QUAY + BASIN + 30 < u0 || s - 30 > u1) continue;
        const x0 = ox + s;
        const b0 = x0 + QUAY,
          b1 = b0 + BASIN;
        const wall = tint(night > 0.5 ? 0x3a3e4a : 0x8a8478, Math.min(0.8, haze + 0.05));

        // The visit under way: where the ship is, how far in it's faded, whether it's loading or unloading
        const off = hash(n, 43) * VISIT;
        const visit = Math.floor((t + off) / VISIT);
        const tau = t + off - visit * VISIT;
        const load = visit % 2 === 1;
        const berth = b0 + 56,
          far = b1 - 60;
        let sx = NaN;
        if (tau < SAIL_IN) sx = far + (berth - far) * (1 - (1 - tau / SAIL_IN) ** 2);
        else if (tau < SAIL_OUT) sx = berth;
        else if (tau < GONE) sx = berth + (far - berth) * ((tau - SAIL_OUT) / (GONE - SAIL_OUT)) ** 2;
        const moving = tau < SAIL_IN - 1 || (tau > SAIL_OUT && tau < GONE);
        const fade = Number.isNaN(sx) ? 0 : Math.min(1, 0.1 + (far - sx) / 50);
        const shipA = alpha * fade;
        const wy = gy + 3;
        const counts = boxesAt(tau, load);

        // The ship and its tug, then the water over their hulls
        if (!Number.isNaN(sx)) {
          const hull = tint(dimmed, haze * 0.5, shipA);
          push("harbor.ship", 0, sx, wy, hull);
          const tugX = sx + 58 + (moving ? 0 : 6);
          push("harbor.tug", 0, tugX, wy, hull);
          // Smoke from the funnel while under way, and a burst for the horn before it leaves
          const horn = tau > SAIL_OUT - 2 && tau < SAIL_OUT - 0.5;
          if ((moving || horn) && dot >= 0)
            for (let k = 0; k < (horn ? 6 : 3); k++) {
              const age = (t * 0.8 + k / 3) % 1;
              const px = sx + 39 + age * 10 + (horn ? Math.sin(k) * 2 : 0);
              f.sprites.push(
                dot,
                Math.round(px),
                Math.round(wy - 25 - age * 10),
                LAYER.SKY,
                0,
                tint(0xd8d8d8, haze, shipA * (1 - age) * 0.8),
                horn ? 1.5 : 1,
                0
              );
            }
          // Containers aboard (each crane's boxes are its own columns; the top tier comes off first)
          for (let cr = 0; cr < 2; cr++)
            for (let k = 0; k < PER_CRANE; k++) {
              if (!counts.aboard[cr * PER_CRANE + k]) continue;
              const [dx, tier] = shipSlot(cr, k);
              push("harbor.box", 0, sx + dx, wy - 7 - tier * 4, tint(boxColor(n, cr, k), haze * 0.55, shipA));
            }
          if (glowA > 0) {
            light(sx + 33, wy - 14, 0xffe0a0, Math.round(glowA * fade));
            light(sx + 38, wy - 14, 0xffe0a0, Math.round(glowA * fade));
            light(sx - 42, wy - 15, 0xffffff, Math.round(glowA * fade));
            light(tugX, wy - 12, 0x60ff80, Math.round(glowA * fade));
          }
          // A wake behind it while it moves
          if (moving && dot >= 0)
            for (let k = 0; k < 4; k++) {
              const wx = tau < SAIL_IN ? sx + 70 + k * 8 : sx - 50 - k * 8;
              f.sprites.push(
                dot,
                Math.round(wx + Math.sin(t * 3 + k) * 2),
                wy,
                LAYER.SKY,
                0,
                tint(0xffffff, haze, shipA * 0.6),
                1,
                0
              );
            }
        }
        const waterTint = tint(night > 0.5 ? 0x2a3a58 : 0x4a8ab8, Math.min(0.75, haze));
        const tile = art("harbor.water") > 0 ? g.art.frame(art("harbor.water"), 0, 1) : -1;
        if (tile >= 0)
          for (let x = b0; x < b1; x += 32) f.sprites.push(tile, Math.round(x), wy - 1, LAYER.SKY, 0, waterTint, 1, 0);
        // A glint here and there on the water
        if (dot >= 0)
          for (let k = 0; k < 6; k++) {
            const gx = b0 + ((hash(n, k + 70) * BASIN + t * 4) % BASIN);
            if ((Math.floor(t * 2 + k) & 1) === 0)
              f.sprites.push(
                dot,
                Math.round(gx),
                wy + 1 + (k % 3),
                LAYER.SKY,
                0,
                tint(0xffffff, haze, alpha * 0.7),
                1,
                0
              );
          }

        // The lighthouse at the basin's far end, and its beam turning after dark
        push("harbor.lighthouse", 0, b1 + 8, gy, lit);
        if (glowA > 0) {
          light(b1 + 8, gy - 24, 0xffe8a0, glowA, 1);
          const cone = art("life.cone");
          const sweep = Math.cos(t * 1.4);
          if (cone > 0 && Math.abs(sweep) > 0.2) {
            const fc = g.art.frame(cone, 0, 1);
            const a = Math.round(glowA * Math.abs(sweep) * 0.8);
            if (fc >= 0)
              f.sprites.push(
                fc,
                Math.round(b1 + 8),
                gy - 24,
                LAYER.SKY,
                (sweep < 0 ? SPRITE_FLIP_X : 0) | SPRITE_EMISSIVE | SPRITE_ADDITIVE,
                (0xfff0c800 | a) >>> 0,
                1.6,
                0
              );
          }
          if (f.lights.count < g.budgets.maxLights >> 1) f.lights.push(b1 + 8, gy - 24, 16, 0xffe8a0, 0.5);
        }

        // The quay: a warehouse, the stacks, then the cranes over the water
        push("harbor.shed", 0, x0 + 26, gy, wall);
        for (let cr = 0; cr < 2; cr++)
          for (let k = 0; k < PER_CRANE; k++) {
            if (!counts.ashore[cr * PER_CRANE + k]) continue;
            const [qx, tier] = quaySlot(cr, k);
            push("harbor.box", 0, x0 + qx, gy - tier * 4, tint(boxColor(n, cr, k), haze * 0.55));
          }
        for (let q = 0; q < 2; q++)
          for (let tier = 0; tier < 2; tier++)
            push(
              "harbor.box",
              0,
              x0 + 98 + q * 10,
              gy - tier * 4,
              tint(CONTAINER_COLORS[(n + q * 3 + tier) % 8], haze * 0.55)
            );
        for (let cr = 1; cr >= 0; cr--) {
          const cx = x0 + CRANE_X[cr];
          const ct = tint(dimmed, Math.min(0.85, haze * (cr === 1 ? 0.8 : 0.55)));
          const by = gy - 33;
          push("harbor.boom", 0, cx, by, ct);
          push("harbor.gantry", 0, cx, gy, ct);
          // The trolley, its cable and hook, and the box on it
          const { x: hx, drop, box: held, k } = hookAt(tau, cr, load, sx);
          const trolleyX = cx + hx;
          if (dot >= 0) {
            f.sprites.push(dot, Math.round(trolleyX), by + 1, LAYER.SKY, 0, tint(0x3a3a40, haze), 2, 0);
            for (let y = by + 2; y < by + 2 + drop; y++)
              f.sprites.push(dot, Math.round(trolleyX), y, LAYER.SKY, 0, tint(0x2a2a30, haze), 0.5, 0);
          }
          if (held) push("harbor.box", 0, trolleyX, by + 2 + drop + 4, tint(boxColor(n, cr, k), haze * 0.55));
          if (dark && Math.floor(t * 0.9 + cr * 0.5) % 2 === 0) light(cx + BOOM_OUT - 1, by - 2, 0xff2a20, glowA);
        }
      }
    },
  };
}

/** Where the two cranes stand on the quay, from its left end. */
const CRANE_X = [118, 92];

/** A crane's `k`th box aboard: how far from the ship's middle it sits, and its tier. */
function shipSlot(cr: number, k: number): [number, number] {
  const col = (cr === 0 ? 2 : 0) + (k & 1);
  return [-34 + col * 10, k < 2 ? 1 : 0];
}

/** A crane's `k`th box ashore: where on the quay (from its left end), and its tier on the stack. */
function quaySlot(cr: number, k: number): [number, number] {
  const col = (cr === 0 ? 2 : 0) + (k & 1);
  return [58 + col * 10, k < 2 ? 0 : 1];
}

function boxColor(n: number, cr: number, k: number): number {
  return CONTAINER_COLORS[Math.floor(hash(n * 8 + cr * 4 + k, 47) * CONTAINER_COLORS.length)];
}

/**
 * Which of the cranes' boxes are aboard and which ashore at `tau` s into a visit (the rest hang on a hook). Unloading,
 * the top tier comes off first and lands on the bottom of the stack; loading runs the same lifts backwards.
 */
export function boxesAt(tau: number, load: boolean): { aboard: boolean[]; ashore: boolean[] } {
  const aboard: boolean[] = [],
    ashore: boolean[] = [];
  for (let cr = 0; cr < 2; cr++)
    for (let k = 0; k < PER_CRANE; k++) {
      // Loading, box k makes the trip of the unloading's lift (PER_CRANE - 1 - k) in reverse
      const p = liftProgress(tau, cr, load ? PER_CRANE - 1 - k : k);
      const hanging = p >= TAKE && p < DROP;
      const moved = p >= TAKE;
      aboard.push(!hanging && moved === load);
      ashore.push(!hanging && moved !== load);
    }
  return { aboard, ashore };
}

/**
 * Where crane `cr`'s trolley is (from the crane), how far its hook hangs, and whether it holds a box (and which).
 * A lift: out over the source, down, up with the box, over to the target, down, let go, up, and back to rest.
 */
function hookAt(
  tau: number,
  cr: number,
  load: boolean,
  shipX: number
): { x: number; drop: number; box: boolean; k: number } {
  const rest = 24;
  for (let j = 0; j < PER_CRANE; j++) {
    const p = liftProgress(tau, cr, j);
    if (p <= 0 || p >= 1 || Number.isNaN(shipX)) continue;
    const k = load ? PER_CRANE - 1 - j : j;
    const [sdx, stier] = shipSlot(cr, k);
    const [qx, qtier] = quaySlot(cr, k);
    // Ship x relative to the crane: the berth is fixed, so take it from the quay's layout
    const shipRel = QUAY + 56 + sdx - CRANE_X[cr];
    const quayRel = qx - CRANE_X[cr];
    // How far the hook drops to reach the top of a box: aboard (deck 7 px over the waterline, 3 under the quay)
    // or on the stack
    const shipDrop = 23 - stier * 4;
    const quayDrop = 27 - qtier * 4;
    const [ax, ad, bx, bd] = load ? [quayRel, quayDrop, shipRel, shipDrop] : [shipRel, shipDrop, quayRel, quayDrop];
    const lerp = (a: number, b: number, q: number) => a + (b - a) * Math.max(0, Math.min(1, q));
    if (p < 0.1) return { x: lerp(rest, ax, p / 0.1), drop: 2, box: false, k };
    if (p < TAKE) return { x: ax, drop: lerp(2, ad, (p - 0.1) / 0.1), box: false, k };
    if (p < 0.3) return { x: ax, drop: lerp(ad, 2, (p - TAKE) / 0.1), box: true, k };
    if (p < 0.55) return { x: lerp(ax, bx, (p - 0.3) / 0.25), drop: 2, box: true, k };
    if (p < DROP) return { x: bx, drop: lerp(2, bd, (p - 0.55) / 0.1), box: true, k };
    if (p < 0.75) return { x: bx, drop: lerp(bd, 2, (p - DROP) / 0.1), box: false, k };
    return { x: lerp(bx, rest, (p - 0.75) / 0.25), drop: 2, box: false, k };
  }
  return { x: rest, drop: 2, box: false, k: 0 };
}
