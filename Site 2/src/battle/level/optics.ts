/**
 * The camera's optics, drawing only:
 * - heat shimmer over burning ground, lava, hot craters, the engines of armour and over sand in the heat of the day;
 * - the director's looks: night vision after dark, thermal now and then (`lookThrough`);
 * - lightning that turns the sky white and everything before it black for a blink (`silhouette`);
 * - a picture-in-picture close-up of something far off in the view, with its own caption (`closeUp`);
 * - a dramatic zoom and slow motion on a boss's death and the nuke (`dramatic`);
 * - eyes that adapt to the dark: very dark levels lift their ambient light a little, easing over a second or two.
 * Each has a lighter version at low quality: fewer haze patches and none at all on the lowest tier.
 *
 * System: fx.optics (effects). Pass: optics 590 (before the screen effects are copied in).
 */
import { indexOf, resource, type Haze, type Inset } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { TAG_ARMOURED, TAG_BOSS, TAG_FLYING, TAG_PROP } from "../game/defs";
import { LAVA } from "@/engine/terrain/materials";
import { TEXT_LAYER, type RenderPass } from "../render";

const MAX_HAZE = 8;
const SANDY = new Set(["desert", "badlands", "canyon", "savanna"]);

export const VISION_NONE = 0;
export const VISION_NIGHT = 1;
export const VISION_THERMAL = 2;

export class Optics {
  /** Haze patches this tick, world px. */
  readonly haze: Haze[] = Array.from({ length: MAX_HAZE }, () => ({ x: 0, y: 0, w: 0, h: 0, strength: 0 }));
  hazes = 0;
  /** Hot craters: x, y, r, when. */
  readonly hot: { x: number; y: number; r: number; t: number }[] = [];
  vision = VISION_NONE;
  visionK = 0;
  visionUntil = -1;
  /** The lightning silhouette, 0..1, decaying fast. */
  sil = 0;
  readonly inset: Inset = { x: 0, y: 0, zoom: 2.5, size: 72, open: 0 };
  insetUntil = -1;
  insetFollow = 0;
  insetLabel = "";
  insets = 0;
  /** The dramatic zoom: centre, zoom, how far in (0..1) and until when. */
  lensX = 0;
  lensY = 0;
  lensZoom = 1;
  lensK = 0;
  lensUntil = -1;
  lensFollow = 0;
  /** Whether the lens set the slow motion (so it only resets its own). */
  slowed = false;
  slow = 1;
  dramas = 0;
  /** Eyes adapting to the dark: the ambient gain now. */
  adapt = 1;
}

export const OPTICS = resource<Optics>("level.optics");

/** Look through night vision (1) or thermal (2) for `secs`. */
export function lookThrough(game: BattleGame, mode: number, secs: number): void {
  const o = game.world.tryRes(OPTICS);
  if (!o) return;
  o.vision = mode;
  o.visionUntil = game.now + secs;
}

/** A lightning flash: the sky white, the land and everything on it black, for a blink. */
export function silhouette(game: BattleGame, k = 1): void {
  const o = game.world.tryRes(OPTICS);
  if (o) o.sil = Math.max(o.sil, k);
}

/** Open the picture-in-picture on (x, y), following `follow` if it lives, for `secs`. False if one is open. */
export function closeUp(game: BattleGame, x: number, y: number, label: string, secs = 3.5, follow = 0): boolean {
  const o = game.world.tryRes(OPTICS);
  if (!o || game.now < o.insetUntil || !Number.isFinite(x) || !Number.isFinite(y)) return false;
  // Only what the scene has drawn can be blown up
  const cam = game.camera;
  if (!cam.inViewX(x, 0) || y < cam.top || y > cam.bottom) return false;
  o.inset.x = x;
  o.inset.y = y;
  o.insetUntil = game.now + secs;
  o.insetFollow = follow;
  o.insetLabel = label.toUpperCase();
  o.insets++;
  return true;
}

/** Zoom the shot in on (x, y) and slow the battle down for `secs`: a boss's death, the nuke. */
export function dramatic(game: BattleGame, x: number, y: number, secs = 2.4, zoom = 1.35, slow = 0.45, follow = 0) {
  const o = game.world.tryRes(OPTICS);
  if (!o || !Number.isFinite(x) || !Number.isFinite(y)) return;
  o.lensX = x;
  o.lensY = y;
  o.lensZoom = zoom;
  o.lensUntil = game.now + secs;
  o.lensFollow = follow;
  o.slow = slow;
  o.dramas++;
  const t = game.world.time;
  if (t.slowmo > slow) {
    t.slowmo = slow;
    o.slowed = true;
  }
}

/** Whether the camera is on its lighter settings. */
const lite = (game: BattleGame) => game.budgets.maxLights <= 32 || game.detail < 0.5;

const burning: number[] = [];
const warm: number[] = [];
const near: number[] = [];

/** Gather this tick's haze patches, the hottest first, within a budget. */
function gather(game: BattleGame, o: Optics, biome: string): void {
  let n = 0;
  const cap = game.budgets.maxLights <= 32 ? 0 : Math.max(2, Math.round(MAX_HAZE * game.detail));
  const add = (x: number, y: number, w: number, h: number, s: number) => {
    if (n >= cap) return;
    const z = o.haze[n++];
    z.x = x;
    z.y = y;
    z.w = w;
    z.h = h;
    z.strength = s;
  };
  // None at all on the lowest tier: nothing to look for
  if (cap === 0) {
    o.hazes = 0;
    return;
  }
  const cam = game.camera;
  // Burning ground, in 64 px buckets
  const c0 = Math.floor(cam.left / 8),
    c1 = Math.ceil(cam.right / 8);
  const m = game.terrain.collectBurning(c0, c1, burning);
  let bucket = -1,
    top = 0,
    count = 0;
  const flush = () => {
    if (count >= 2) add(bucket * 64 - 8, top - 44, 80, 52, 1.3);
  };
  for (let k = 0; k < m; k++) {
    const b = Math.floor((burning[k * 2] * 8) / 64);
    const y = burning[k * 2 + 1] * 8;
    if (b !== bucket) {
      flush();
      bucket = b;
      top = y;
      count = 0;
    }
    top = Math.min(top, y);
    count++;
  }
  flush();
  // Hot craters for a few seconds after a big blast
  for (const h of o.hot) {
    const age = game.now - h.t;
    if (age < 5) add(h.x - h.r, h.y - h.r * 1.6, h.r * 2, h.r * 1.8, 1.6 * (1 - age / 5));
  }
  // Lava at the surface, sampled across the view
  for (let x = cam.left + 12; x < cam.right && n < cap; x += 48) {
    const y = game.terrain.surfaceY(x, Math.max(0, cam.top));
    if (game.terrain.materialAt(x, y - 4) === LAVA || game.terrain.materialAt(x, y + 2) === LAVA)
      add(x - 30, y - 50, 60, 54, 1.1);
  }
  // Engines of armour and aircraft
  const k = game.world.spatial.rect(cam.left, cam.top, cam.right, cam.bottom, -1, near);
  for (let j = 0; j < k && n < cap; j++) {
    const id = near[j];
    if (!game.fighting(id)) continue;
    const tags = game.unitDef(id).tags ?? 0;
    if (tags & TAG_PROP || !(tags & (TAG_ARMOURED | TAG_FLYING))) continue;
    const i = indexOf(id);
    const x = game.core.pos.x[i],
      y = game.core.pos.y[i];
    add(x - 14, y - 34, 28, 26, 0.8);
  }
  // Sand shimmering over the ground in the heat of the day
  if (SANDY.has(biome) && game.sky.night < 0.25 && n < cap) {
    const y = game.terrain.surfaceY(cam.x, Math.max(0, cam.top));
    add(cam.left, y - 36, cam.right - cam.left, 40, 0.7);
  }
  o.hazes = n;
}

export function installOptics(game: BattleGame, biome: () => string): void {
  const { world } = game;
  const o = world.setRes(OPTICS, new Optics());
  world.events.on("blast", (e) => {
    if (e.r < 18) return;
    if (o.hot.length >= 6) o.hot.shift();
    o.hot.push({ x: e.x, y: e.y, r: Math.min(60, e.r), t: game.now });
  });
  world.events.on("originShift", (e) => {
    for (const h of o.hot) h.x += e.dx;
    for (let k = 0; k < o.hazes; k++) o.haze[k].x += e.dx;
    o.inset.x += e.dx;
    o.lensX += e.dx;
  });
  world.events.on("unitKilled", (e) => {
    const def = game.content.units.get(e.def);
    const tags = def.tags ?? 0;
    if (tags & TAG_BOSS) dramatic(game, e.x, e.y - 20, 2.8, 1.45, 0.4);
    else if (tags & TAG_ARMOURED && !(tags & TAG_PROP) && !game.camera.inViewX(e.x, -game.camera.halfW * 0.5))
      // Far off in the view: a close-up of it going up
      closeUp(game, e.x, e.y - 10, `CAM 2 · ${def.name.toUpperCase()}`, 3);
  });
  world.addSystem({
    name: "fx.optics",
    phase: "effects",
    run(_w, dt) {
      const now = game.now;
      o.sil = Math.max(0, o.sil - dt * 5);
      // Looks ease in and out over a third of a second
      const looking = now < o.visionUntil;
      o.visionK += ((looking ? 1 : 0) - o.visionK) * Math.min(1, dt * 6);
      if (!looking && o.visionK < 0.02) {
        o.visionK = 0;
        o.vision = VISION_NONE;
      }
      // The inset opens and follows
      const open = now < o.insetUntil;
      o.inset.open = Math.max(0, Math.min(1, o.inset.open + (open ? dt : -dt) * 5));
      if (open && o.insetFollow && world.alive(o.insetFollow)) {
        const i = indexOf(o.insetFollow);
        o.inset.x = game.core.pos.x[i];
        o.inset.y = game.core.pos.y[i] - 10;
      }
      // The lens: in fast, out slower; the slow motion ends with it
      const lensOn = now < o.lensUntil;
      o.lensK = Math.max(0, Math.min(1, o.lensK + (lensOn ? dt * 3 : -dt * 1.5)));
      if (lensOn && o.lensFollow && world.alive(o.lensFollow)) {
        const i = indexOf(o.lensFollow);
        o.lensX = game.core.pos.x[i];
        o.lensY = game.core.pos.y[i];
      }
      if (!lensOn && o.slowed) {
        if (world.time.slowmo === o.slow) world.time.slowmo = 1;
        o.slowed = false;
      }
      const L = game.frames.lens;
      L.x = o.lensX;
      L.y = o.lensY;
      L.zoom = o.lensZoom;
      L.k = o.lensK * o.lensK * (3 - 2 * o.lensK);
      // Eyes adapt: very dark ambient light is lifted towards a floor
      const a = game.sky.ambient;
      const luma = (((a >> 16) & 255) * 0.299 + ((a >> 8) & 255) * 0.587 + (a & 255) * 0.114) / 255;
      const want = luma > 0 ? Math.min(2.2, Math.max(1, 0.3 / luma)) : 2.2;
      o.adapt += (want - o.adapt) * Math.min(1, dt * 0.8);
      if (world.time.tick % 4 === 0) gather(game, o, biome());
    },
  });
  game.frames.add(opticsPass());
}

const lift = (c: number, k: number) => Math.min(255, Math.round(c * k));

function opticsPass(): RenderPass {
  const haze: Haze[] = [];
  return {
    name: "optics",
    order: 590,
    draw(g, f, v) {
      const o = g.world.tryRes(OPTICS);
      if (!o) return;
      const fx = f.effects;
      haze.length = 0;
      for (let k = 0; k < o.hazes; k++) haze.push(o.haze[k]);
      fx.haze = haze;
      fx.vision = o.vision;
      fx.visionK = o.visionK;
      fx.silhouette = lite(g) ? o.sil * 0.6 : o.sil;
      // Through thermal every body in view glows with its own heat
      if (o.vision === VISION_THERMAL && o.visionK > 0.05) {
        const n = g.world.spatial.rect(v.left, v.top, v.right, v.bottom, -1, warm);
        const cap = g.budgets.maxLights - 4;
        for (let k = 0; k < n && f.lights.count < cap; k++) {
          const id = warm[k];
          if (!g.fighting(id) || (g.unitDef(id).tags ?? 0) & TAG_PROP) continue;
          const i = indexOf(id);
          const big = (g.unitDef(id).tags ?? 0) & (TAG_ARMOURED | TAG_FLYING) ? 2 : 1;
          f.lights.push(g.core.pos.x[i], g.core.pos.y[i] - 6 * big, 9 * big, 0xffffff, 1.6 * o.visionK);
        }
      }
      // Auto-exposure
      if (o.adapt > 1.01) {
        const a = f.ambient;
        f.ambient =
          (lift((a >> 16) & 255, o.adapt) << 16) | (lift((a >> 8) & 255, o.adapt) << 8) | lift(a & 255, o.adapt);
        fx.grade.exposure *= 1 + (o.adapt - 1) * 0.12;
      }
      if (o.inset.open > 0) {
        o.inset.size = Math.round(Math.min(v.w, v.h) * 0.3);
        fx.inset = o.inset;
        // Its caption over the frame, and a blinking dot
        const size = Math.round(o.inset.size * o.inset.open);
        const m = Math.round(v.h * 0.05);
        const x = v.w - m - size,
          y = m + Math.round(v.h * 0.08);
        if (o.inset.open > 0.9) {
          f.text.push(o.insetLabel, x + 1, y - 7, 0xebebe0ff, 1, 0, TEXT_LAYER.BANNERS);
          if (Math.floor(v.time * 2) % 2 === 0)
            f.text.push("REC", x + size - 14, y + 3, 0xff3b3bff, 1, 0, TEXT_LAYER.BANNERS);
        }
      } else fx.inset = null;
    },
  };
}

/** Whether a unit can be seen in the dark through night vision or thermal (exported for the director). */
export const visionFor = (night: number, underground: boolean, roll: number): number =>
  night > 0.45 || underground
    ? roll < 0.55
      ? VISION_NIGHT
      : roll < 0.85
        ? VISION_THERMAL
        : VISION_NONE
    : roll < 0.18
      ? VISION_THERMAL
      : VISION_NONE;
