/**
 * Life in the background: a settlement on a terrace just above the horizon, past the battle, and the little people
 * who live there, each with a routine:
 * - what stands there follows the land: houses and lamp posts in town, barracks, watchtowers, tents and a flag pole
 *   at the bases, huts and fences in the country, tents and crates in the desert; lit windows and lamps after dark;
 * - townsfolk stroll, look about and stop for a chat ("…" over their heads); kids dart about;
 * - workers carry crates from one spot to another and back, bending to set each one down;
 * - guards walk their beat, and by night carry a torch;
 * - at the bases soldiers march in a squad behind their sergeant, then drop for push-ups;
 * - every couple of minutes a bell calls a roll: everyone in view walks to one spot and lines up till it's done;
 *   after dark most go in, and the guards and the night shift are left;
 * - a big blast nearby sends everyone running with their arms up.
 * Drawing only: they're on the cosmetic stream and never touch the battle.
 *
 * System: level.life (late, every 2 ticks). Pass: life 58.
 */
import { resource, SPRITE_ADDITIVE, SPRITE_EMISSIVE, SPRITE_FLIP_X } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, LAYER, type RenderPass } from "../render";
import { hazeOf } from "../render/passes";
import { harborAt, inBasin, installHarbor, landKind, TERRACE_K, TERRACE_LIFT } from "./harbor";

type Role = "civ" | "kid" | "worker" | "guard" | "soldier";
type State = "walk" | "idle" | "chat" | "work" | "drill" | "roll" | "flee";

/** Who lives in each backdrop, by weight; lands missing here are empty. */
const FOLK: Partial<Record<string, Partial<Record<Role, number>>>> = {
  city: { civ: 6, kid: 1, worker: 2, guard: 2 },
  megacity: { civ: 7, worker: 2, guard: 2 },
  factory: { worker: 6, guard: 2, civ: 1 },
  fort: { soldier: 6, guard: 3, worker: 1 },
  silo: { soldier: 5, guard: 3, worker: 2 },
  airbase: { soldier: 4, worker: 3, guard: 2 },
  farmland: { civ: 4, kid: 2, worker: 3 },
  savanna: { civ: 3, kid: 1, soldier: 2 },
  autumn: { civ: 4, kid: 2, worker: 2 },
  sakura: { civ: 5, kid: 2, guard: 1 },
  jungle: { civ: 3, kid: 2, soldier: 1 },
  deepjungle: { civ: 2, soldier: 2 },
  temple: { civ: 3, guard: 2 },
  monsoon: { civ: 3, worker: 2 },
  swamp: { civ: 2, worker: 1 },
  mangrove: { civ: 2, worker: 1 },
  archipelago: { civ: 4, kid: 2, worker: 2 },
  desert: { civ: 2, soldier: 3, worker: 2 },
  canyon: { soldier: 3, worker: 2 },
  badlands: { civ: 1, worker: 3, soldier: 1 },
  snow: { soldier: 3, worker: 2, guard: 1 },
  tundra: { soldier: 2, worker: 2 },
};
const SHIRTS: Record<Role, readonly number[]> = {
  civ: [0xd84a3a, 0x3a7ad8, 0xe8c040, 0x5ab860, 0xe8e4d8, 0xa858c8, 0xe88a3a, 0x40b8c0],
  kid: [0xff6a5a, 0x5ac8ff, 0xffd84a, 0x8aff7a],
  worker: [0xf0a020, 0xe86a20, 0x4a6ad0],
  guard: [0x2a3a6a, 0x30344a],
  soldier: [0x5a6a3a, 0x4a5a32, 0x6a6a48],
};
const SPEED: Record<Role, number> = { civ: 9, kid: 20, worker: 8, guard: 6, soldier: 10 };

/** Poses of the little people. */
const P = { stand: 0, walk: 1, carry: 3, bend: 5, push: 6, flee: 8, salute: 9 } as const;
const POSES = 10;

/** The terrace's depth (parallax factor) and how far above the horizon its ground stands. */
const K = TERRACE_K;
const LIFT = TERRACE_LIFT;
/** Structures stand in slots this wide along the terrace. */
const SLOT = 40;

type Struct = "house" | "barracks" | "hut" | "tent" | "tower" | "flag" | "fence" | "crates" | "lamp";
const STRUCTS: readonly Struct[] = ["house", "barracks", "hut", "tent", "tower", "flag", "fence", "crates", "lamp"];
/** Each structure's size, pivot at the middle of its foot, and its windows (lit after dark), from the pivot. */
const SHAPE: Record<Struct, { w: number; h: number; windows: readonly [number, number][] }> = {
  house: {
    w: 22,
    h: 17,
    windows: [
      [-6, -7],
      [4, -7],
    ],
  },
  barracks: {
    w: 36,
    h: 12,
    windows: [
      [-13, -6],
      [-6, -6],
      [1, -6],
      [8, -6],
    ],
  },
  hut: { w: 15, h: 13, windows: [[2, -5]] },
  tent: { w: 17, h: 9, windows: [] },
  tower: { w: 11, h: 24, windows: [[0, -20]] },
  flag: { w: 9, h: 22, windows: [] },
  fence: { w: 26, h: 6, windows: [] },
  crates: { w: 11, h: 7, windows: [] },
  lamp: { w: 5, h: 13, windows: [[1, -12]] },
};
/** What a land builds, by weight per slot (the rest of the slots stay open ground). */
const TOWN: Partial<Record<Struct, number>> = { house: 4, lamp: 3, crates: 1, fence: 1 };
const BASE: Partial<Record<Struct, number>> = { barracks: 4, tower: 2, tent: 2, flag: 1, fence: 2, crates: 2, lamp: 1 };
const COUNTRY: Partial<Record<Struct, number>> = { hut: 3, house: 2, fence: 4, crates: 1, lamp: 1 };
const CAMP: Partial<Record<Struct, number>> = { tent: 4, crates: 3, tower: 1, flag: 1, fence: 1 };
const BUILDS: Partial<Record<string, Partial<Record<Struct, number>>>> = {
  city: TOWN,
  megacity: TOWN,
  factory: { barracks: 2, crates: 4, lamp: 2, tower: 1, fence: 2 },
  fort: BASE,
  silo: BASE,
  airbase: BASE,
  snow: BASE,
  tundra: BASE,
  farmland: COUNTRY,
  savanna: COUNTRY,
  autumn: COUNTRY,
  sakura: COUNTRY,
  swamp: COUNTRY,
  mangrove: COUNTRY,
  monsoon: COUNTRY,
  archipelago: COUNTRY,
  jungle: { hut: 4, tower: 1, fence: 1, crates: 1 },
  deepjungle: { hut: 3, tent: 2, tower: 1 },
  temple: { hut: 3, tent: 1, flag: 1 },
  desert: CAMP,
  canyon: CAMP,
  badlands: CAMP,
};

const hash = (a: number, b: number) => {
  const v = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return v - Math.floor(v);
};

/** The structure standing in a terrace slot, or null; slots near each other leave a gap now and then. */
export function structAt(slot: number, kind: string): Struct | null {
  const builds = BUILDS[kind];
  if (!builds || hash(slot, 7) < 0.35) return null;
  return pick(builds, hash(slot, 11));
}

/** Roll call: how often (s), how long it stands, and the fewest it's worth calling for. */
const ROLL_EVERY = 110;
const ROLL_LEN = 12;

interface Folk {
  role: Role;
  state: State;
  /** Layer-space x (px along the mid layer from its pivot; the layer repeats every `w`). */
  u: number;
  dir: number;
  /** Where it's going, layer space, and seconds left in its state. */
  to: number;
  t: number;
  shirt: number;
  carry: boolean;
  seed: number;
  /** Its job's two ends (workers) or its beat (guards). */
  a: number;
  b: number;
  /** The sergeant it marches behind (soldiers in a squad), or null. */
  lead: Folk | null;
  /** Goes in after dark. */
  home: boolean;
}

export class Life {
  folk: Folk[] = [];
  kind = "";
  /** Seconds to the next roll call; where it stands (layer space) and seconds left while one is on. */
  rollIn = 60;
  rollAt = 0;
  rollT = 0;
  /** Seconds everyone keeps running, and from which way. */
  panic = 0;
  panicFrom = 0;
}

export const LIFE = resource<Life>("level.life");

type Ctx = CanvasRenderingContext2D;

/** A little person, 7 px tall, its shirt left white for the tint (`life.shirt`) and the rest in colour (`life.rest`). */
function person(c: Ctx, pose: number, shirt: boolean): void {
  const px = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = shirt ? "#ffffff" : col;
    c.fillRect(x, y, w, h);
  };
  const skin = (x: number, y: number, w: number, h: number) => !shirt && px(x, y, w, h, "#e0b088");
  const legs = (x: number, y: number, w: number, h: number) => !shirt && px(x, y, w, h, "#2a2a36");
  const top = (x: number, y: number, w: number, h: number) => shirt && px(x, y, w, h, "#fff");
  if (pose === P.push || pose === P.push + 1) {
    // Push-ups: stretched along the ground, the body down or pushed up on the arms
    const up = pose === P.push + 1 ? 1 : 0;
    skin(3, -2 - up, 2, 2);
    top(-1, -1 - up, 4, 1);
    legs(-4, -1, 3, 1);
    if (up) skin(2, -1, 1, 1);
    return;
  }
  const bend = pose === P.bend;
  const hy = bend ? -5 : -7;
  skin(bend ? 1 : 0, hy, 2, 2);
  top(0, hy + 2, 2, 3);
  if (pose === P.flee) {
    skin(-1, hy - 1, 1, 2);
    skin(2, hy - 1, 1, 2);
  } else if (pose === P.salute) skin(2, hy, 1, 1);
  else if (pose === P.carry || pose === P.carry + 1) {
    skin(2, hy + 3, 1, 1);
    if (!shirt) px(2, hy + 1, 3, 3, "#8a5a2e");
  } else skin(pose === P.walk ? 2 : pose === P.walk + 1 ? -1 : 2, hy + 3, 1, 1);
  const stride = pose === P.walk || pose === P.carry || pose === P.flee ? 1 : 0;
  if (bend) {
    legs(0, -2, 1, 2);
    legs(1, -2, 1, 2);
  } else if (stride) {
    legs(-1, -2, 1, 2);
    legs(2, -2, 1, 2);
  } else {
    legs(0, -2, 1, 2);
    legs(1, -2, 1, 2);
  }
}

/** A structure on the terrace in white, its windows left open (the night fills them), pivot at its foot's middle. */
function struct(c: Ctx, what: Struct): void {
  const f = (x: number, y: number, w: number, h: number) => c.fillRect(x, y, w, h);
  const hole = (x: number, y: number, w: number, h: number) => c.clearRect(x, y, w, h);
  c.fillStyle = "#ffffff";
  switch (what) {
    case "house":
      f(-9, -10, 18, 10);
      for (let k = 0; k < 6; k++) f(-11 + k, -11 - k, 22 - 2 * k, 1);
      f(5, -17, 2, 4);
      hole(-7, -8, 2, 2);
      hole(3, -8, 2, 2);
      hole(-1, -5, 3, 5);
      break;
    case "barracks":
      f(-18, -9, 36, 9);
      f(-19, -10, 38, 1);
      for (const x of [-14, -7, 0, 7]) hole(x, -7, 2, 2);
      hole(13, -6, 3, 6);
      break;
    case "hut":
      f(-6, -6, 12, 6);
      for (let k = 0; k < 6; k++) f(-7 + k, -7 - k, 14 - 2 * k, 1);
      hole(1, -6, 2, 2);
      hole(-3, -4, 2, 4);
      break;
    case "tent":
      for (let k = 0; k < 9; k++) f(-8 + k, -1 - k, 17 - 2 * k, 1);
      hole(-1, -4, 2, 4);
      break;
    case "tower":
      f(-4, -17, 1, 17);
      f(3, -17, 1, 17);
      for (let y = -15; y < 0; y += 5) f(-4, y, 8, 1);
      f(-5, -22, 11, 5);
      f(-6, -24, 13, 2);
      hole(-2, -21, 4, 2);
      break;
    case "flag":
      f(-3, -21, 1, 21);
      f(-4, -1, 3, 1);
      break;
    case "fence":
      for (let x = -13; x <= 12; x += 5) f(x, -6, 1, 6);
      f(-13, -5, 26, 1);
      f(-13, -2, 26, 1);
      break;
    case "crates":
      f(-5, -4, 5, 4);
      f(0, -4, 5, 4);
      f(-3, -7, 5, 3);
      break;
    case "lamp":
      f(0, -11, 1, 11);
      f(0, -12, 3, 1);
      f(2, -12, 1, 2);
      break;
  }
}

/** A tile of the terrace's ground: its lit lip, then the earth fading away into the haze below. */
function terrace(c: Ctx): void {
  c.fillStyle = "#ffffff";
  c.fillRect(0, 0, 32, 1);
  for (let y = 1; y < 24; y++) {
    c.fillStyle = `rgba(200,200,200,${y < 5 ? 1 : Math.max(0, 1 - (y - 5) / 19)})`;
    c.fillRect(0, y, 32, 1);
  }
  c.fillStyle = "#b0b0b0";
  for (let x = 0; x < 32; x += 5) c.fillRect(x, 1 + ((x * 7) % 3), 2, 1);
}

/** A guard's torch beam: a soft cone pointing right. */
function cone(c: Ctx): void {
  for (let x = 0; x < 18; x++) {
    const h = 1 + Math.floor(x / 3);
    c.fillStyle = `rgba(255,240,200,${0.5 * (1 - x / 18)})`;
    c.fillRect(x, -h, 1, h * 2);
  }
}

function pick<T extends string>(weights: Partial<Record<T, number>>, r: number): T {
  const entries = Object.entries(weights) as [T, number][];
  let sum = 0;
  for (const [, w] of entries) sum += w;
  let x = r * sum;
  for (const [k, w] of entries) if ((x -= w) < 0) return k;
  return entries[0][0];
}

export function installLife(game: BattleGame): Life {
  const content = game.content;
  registerShapeArt(content, "life.rest", {
    w: 12,
    h: 11,
    ox: 5,
    oy: 10,
    poses: POSES,
    paint: (c, p) => person(c, p, false),
  });
  registerShapeArt(content, "life.shirt", {
    w: 12,
    h: 11,
    ox: 5,
    oy: 10,
    poses: POSES,
    paint: (c, p) => person(c, p, true),
  });
  registerShapeArt(content, "life.cone", { w: 18, h: 14, ox: 0, oy: 7, paint: cone });
  for (const what of STRUCTS) {
    const { w, h } = SHAPE[what];
    registerShapeArt(content, `life.${what}`, {
      w: w + 4,
      h: h + 2,
      ox: (w >> 1) + 2,
      oy: h + 1,
      paint: (c) => struct(c, what),
    });
  }
  registerShapeArt(content, "life.terrace", { w: 32, h: 24, ox: 0, oy: 0, paint: terrace });
  registerShapeArt(content, "life.flagcloth", {
    w: 8,
    h: 5,
    ox: 0,
    oy: 0,
    poses: 2,
    paint: (c, p) => {
      c.fillStyle = "#ffffff";
      for (let x = 0; x < 7; x++) c.fillRect(x, (x + p) % 3 === 0 ? 1 : 0, 1, 4);
    },
  });
  const life = game.world.setRes(LIFE, new Life());
  game.world.events.on("blast", (e) => {
    if (e.r < 40) return;
    const cam = game.camera;
    if (e.x < cam.left - 200 || e.x > cam.right + 200) return;
    life.panic = 6 + Math.min(6, e.r / 30);
    life.panicFrom = e.x < (cam.left + cam.right) / 2 ? -1 : 1;
  });
  game.world.addSystem({
    name: "level.life",
    phase: "late",
    every: 2,
    run(_w, dt) {
      step(game, life, dt * 2);
    },
  });
  game.frames.add(lifePass(game, life));
  installHarbor(game);
  return life;
}

/** Fill the view with folk for this land, recycle those that walk off it, and run their routines. */
function step(game: BattleGame, life: Life, dt: number): void {
  const kind = landKind(game);
  const folkOf = FOLK[kind];
  if (kind !== life.kind) {
    life.kind = kind;
    life.folk.length = 0;
  }
  if (!folkOf) return;
  const r = game.rng.sparkle;
  const cam = game.camera;
  const W = cam.right - cam.left;
  // The view's span in terrace space: screen x = W/2 − camX·K + u
  const u0 = (cam.x + game.origin.x) * K - W / 2;
  const want = Math.round((W / 26) * (0.5 + 0.5 * game.detail));
  // Recycle the ones that wandered off, and fill up
  for (let k = life.folk.length - 1; k >= 0; k--) {
    const p = life.folk[k];
    if (p.u < u0 - 80 || p.u > u0 + W + 80) life.folk.splice(k, 1);
  }
  for (let tries = 0; life.folk.length < want && tries < 20; tries++) {
    const fresh = life.folk.length < want / 2;
    const u = fresh ? u0 + r.next() * W : r.next() < 0.5 ? u0 - 30 : u0 + W + 30;
    spawn(life, pick(folkOf, r.next()), u, r);
  }
  // The roll call: everyone near walks to one spot and lines up
  if (life.rollT > 0) life.rollT -= dt;
  else if ((life.rollIn -= dt) <= 0) {
    life.rollIn = ROLL_EVERY * (0.7 + r.next() * 0.6);
    for (let tries = 0; tries < 10; tries++) {
      // At the flag pole if there's one in view, else anywhere mid-view
      let u = u0 + W * (0.25 + r.next() * 0.5);
      for (let slot = Math.floor(u0 / SLOT); slot * SLOT < u0 + W; slot++)
        if (structAt(slot, kind) === "flag") u = slot * SLOT + SLOT / 2 + 14;
      life.rollAt = u;
      life.rollT = ROLL_LEN;
      let n = 0;
      for (const p of life.folk)
        if (p.role !== "kid" && Math.abs(p.u - u) < 260) {
          p.state = "roll";
          p.to = u - 24 + (n++ % 8) * 7;
        }
      break;
    }
  }
  if (life.panic > 0) life.panic -= dt;
  for (const p of life.folk) routine(game, life, p, dt);
}

function spawn(life: Life, role: Role, u: number, r: { next(): number }): void {
  const shirts = SHIRTS[role];
  const p: Folk = {
    role,
    state: "walk",
    u,
    dir: r.next() < 0.5 ? -1 : 1,
    to: u,
    t: 0,
    shirt: shirts[Math.floor(r.next() * shirts.length)],
    carry: false,
    seed: Math.floor(r.next() * 1000),
    a: u - 20 - r.next() * 60,
    b: u + 20 + r.next() * 60,
    lead: null,
    home: role === "civ" || role === "kid" ? r.next() < 0.75 : role === "worker" && r.next() < 0.5,
  };
  p.to = role === "guard" || role === "worker" ? p.b : u + (r.next() - 0.5) * 120;
  life.folk.push(p);
  // A sergeant brings his squad along behind him
  if (role === "soldier" && r.next() < 0.6) {
    p.state = "drill";
    for (let k = 1; k <= 4; k++)
      life.folk.push({ ...p, u: u - k * 6, lead: p, seed: p.seed + k, home: false, a: 0, b: 0, state: "drill" });
  }
}

/** One little person's routine for this step. */
function routine(game: BattleGame, life: Life, p: Folk, dt: number): void {
  const r = game.rng.sparkle;
  const sp = SPEED[p.role];
  const walk = (to: number, speed: number) => {
    const gap = to - p.u;
    if (Math.abs(gap) < 1) return true;
    p.dir = Math.sign(gap);
    const next = p.u + p.dir * Math.min(Math.abs(gap), speed * dt);
    p.u = next;
    return false;
  };
  if (life.panic > 0) {
    p.state = "flee";
    walk(p.u - life.panicFrom * 50, sp * 3.2);
    return;
  }
  if (p.state === "flee") p.state = "walk";
  if (p.state === "roll") {
    if (life.rollT <= 0) {
      p.state = "walk";
      p.to = p.u + (r.next() - 0.5) * 140;
    } else if (walk(p.to, sp * 1.4)) p.dir = life.rollAt > p.u ? 1 : -1;
    return;
  }
  // The squad keeps step behind its sergeant, then drops when he does
  if (p.lead) {
    const s = p.lead;
    if (!life.folk.includes(s)) {
      p.lead = null;
      p.state = "walk";
      return;
    }
    const k = p.seed - s.seed;
    p.state = s.state;
    if (s.state === "work") p.dir = s.dir;
    else walk(s.u - s.dir * k * 6, sp * 1.3);
    return;
  }
  p.t -= dt;
  switch (p.role) {
    case "worker":
      if (p.state === "work") {
        if (p.t <= 0) {
          p.state = "walk";
          p.carry = !p.carry;
          p.to = Math.abs(p.u - p.a) < Math.abs(p.u - p.b) ? p.b : p.a;
        }
      } else if (walk(p.to, sp)) {
        p.state = "work";
        p.t = 1.2 + r.next();
      }
      return;
    case "guard":
      if (p.state === "idle") {
        if (p.t <= 0) {
          p.state = "walk";
          p.to = Math.abs(p.u - p.a) < Math.abs(p.u - p.b) ? p.b : p.a;
        }
      } else if (walk(p.to, sp)) {
        p.state = "idle";
        p.t = 2 + r.next() * 3;
      }
      return;
    case "soldier":
      // March a stretch, then push-ups (state "work"), then march on
      if (p.state === "work") {
        if (p.t <= 0) {
          p.state = "drill";
          p.to = p.u + p.dir * (60 + r.next() * 80);
        }
      } else if (walk(p.to, sp)) {
        p.state = "work";
        p.t = 3 + r.next() * 3;
      }
      return;
    default:
      if (p.state === "idle" || p.state === "chat") {
        if (p.t <= 0) {
          p.state = "walk";
          p.to = p.u + (r.next() - 0.5) * (p.role === "kid" ? 160 : 120);
        }
      } else if (walk(p.to, p.role === "kid" ? sp * (0.6 + r.next()) : sp)) {
        p.t = 2 + r.next() * 4;
        p.state = "idle";
        // Someone close by: stop for a word
        for (const q of life.folk)
          if (q !== p && q.role === "civ" && q.state === "idle" && Math.abs(q.u - p.u) < 9) {
            p.state = q.state = "chat";
            q.t = p.t;
            p.dir = q.u > p.u ? 1 : -1;
            q.dir = -p.dir;
            break;
          }
      }
  }
}

function lifePass(game: BattleGame, life: Life): RenderPass {
  const art = artLookup(game);
  return {
    name: "life",
    order: 58,
    draw(g, f, v) {
      const kind = landKind(g);
      if (!BUILDS[kind] && !FOLK[kind]) return;
      const rest = art("life.rest"),
        shirt = art("life.shirt"),
        coneArt = art("life.cone"),
        dotArt = art("storm.px"),
        ground = art("life.terrace");
      const sky = g.sky;
      const H = v.h / v.zoom,
        W = v.w / v.zoom;
      // The terrace's ground line, in world px, as the distant war places things at this depth
      const gy = Math.round(
        H * sky.horizon - H / 2 + (H / 2 + sky.horizonY - H * sky.horizon) * K + LIFT + f.camera.y * (1 - K)
      );
      const ox = v.left + W / 2 - (f.camera.x + g.origin.x) * K;
      const night = sky.night;
      const dark = night > 0.45;
      const haze = Math.min(0.8, hazeOf(K, sky.fog) * 1.3 + 0.15);
      const hz = f.sky.bottom;
      const mixc = (c: number, k = haze) => {
        const m = (sh: number) => Math.round(((c >> sh) & 255) * (1 - k) + ((hz >> sh) & 255) * k);
        return (m(16) << 16) | (m(8) << 8) | m(0);
      };
      const alpha = Math.round(255 * sky.fade);
      const tint = (c: number, k?: number) => ((mixc(c, k) << 8) | alpha) >>> 0;
      // The terrace: a long shelf of earth, then what stands on it
      const earth = tint(night > 0.5 ? 0x30343c : 0x6a6450, Math.min(0.85, haze + 0.1));
      const tile = ground > 0 ? g.art.frame(ground, 0, 1) : -1;
      if (tile >= 0)
        for (let x = Math.floor((v.left - ox) / 32) * 32; ox + x < v.right; x += 32)
          if (!inBasin(x, kind)) f.sprites.push(tile, Math.round(ox + x), gy, LAYER.SKY, 0, earth, 1, 0);
      const builds = BUILDS[kind];
      if (builds) {
        const wall = tint(night > 0.5 ? 0x3a3e4a : 0x8a8478, Math.min(0.8, haze + 0.05));
        const glowA = Math.round(alpha * Math.min(1, Math.max(0, (night - 0.25) * 3)));
        for (let slot = Math.floor((v.left - ox) / SLOT) - 1; ox + slot * SLOT < v.right + SLOT; slot++) {
          const what = structAt(slot, kind);
          // A harbor's quay and basin have buildings of their own (`harbor.ts`)
          if (!what || !Number.isNaN(harborAt(slot * SLOT + SLOT / 2, kind))) continue;
          const x = Math.round(ox + slot * SLOT + SLOT / 2 + (hash(slot, 3) - 0.5) * 10);
          const fr = g.art.frame(art(`life.${what}`), 0, 1);
          const flip = hash(slot, 5) < 0.5 ? SPRITE_FLIP_X : 0;
          if (fr >= 0) f.sprites.push(fr, x, gy, LAYER.SKY, flip, wall, 1, 0);
          if (what === "flag") {
            const cloth = g.art.frame(art("life.flagcloth"), Math.floor(v.time * 3 + slot) & 1, 1);
            const sx = flip ? x + 3 : x - 3;
            if (cloth >= 0)
              f.sprites.push(cloth, flip ? sx - 8 : sx + 1, gy - 21, LAYER.SKY, flip, tint(0xc83a30, haze * 0.7), 1, 0);
          }
          // Lit windows and lamps after dark
          if (glowA > 0 && dotArt > 0) {
            const dot = g.art.frame(dotArt, 0, 1);
            for (const [wx, wy] of SHAPE[what].windows) {
              if (hash(slot, wx * 3 + wy) < 0.3) continue;
              const lx = flip ? x - wx - 1 : x + wx + 1;
              f.sprites.push(dot, lx, gy + wy + 1, LAYER.SKY, SPRITE_EMISSIVE, (0xffd88000 | glowA) >>> 0, 0.75, 0);
              if (what === "lamp" && f.lights.count < g.budgets.maxLights >> 1)
                f.lights.push(lx, gy + wy + 2, 18, 0xffd890, 0.5);
            }
          }
        }
      }
      if (!life.folk.length || rest <= 0 || shirt <= 0) return;
      const restTint = tint(0xffffff, haze * 0.45);
      const t = v.time;
      for (const p of life.folk) {
        if ((dark && p.home && p.state !== "flee") || inBasin(p.u, kind)) continue;
        const x = Math.round(ox + p.u);
        if (x < v.left - 10 || x > v.right + 10) continue;
        const y = gy;
        const moving = p.state === "walk" || p.state === "drill" || p.state === "flee" || p.state === "roll";
        const step = Math.floor(t * (p.state === "flee" ? 9 : 5) + p.seed) & 1;
        let pose: number = P.stand;
        if (p.state === "flee") pose = step ? P.flee : P.walk;
        else if (p.state === "work") pose = p.role === "soldier" ? P.push + (Math.floor(t * 2 + p.seed) & 1) : P.bend;
        else if (moving && Math.abs(p.to - p.u) > 1) pose = (p.carry ? P.carry : P.walk) + step;
        else if (p.state === "roll") pose = p.role === "soldier" || p.role === "guard" ? P.salute : P.stand;
        const flip = p.dir < 0 ? SPRITE_FLIP_X : 0;
        const fr = g.art.frame(rest, pose, 1),
          fs = g.art.frame(shirt, pose, 1);
        if (fr >= 0) f.sprites.push(fr, x, y, LAYER.SKY, flip, restTint, 1, 0);
        if (fs >= 0) f.sprites.push(fs, x, y, LAYER.SKY, flip, tint(p.shirt, haze * 0.35), 1, 0);
        // A word between two: "…" over the one talking
        if (p.state === "chat" && (Math.floor(t * 1.2 + p.seed) & 1) === 0 && dotArt > 0) {
          const dot = g.art.frame(dotArt, 0, 1);
          if (dot >= 0)
            for (let k = 0; k < 3; k++)
              if (Math.floor(t * 4) % 4 > k) f.sprites.push(dot, x - 1 + k * 2, y - 10, LAYER.SKY, 0, restTint, 0.5, 0);
        }
        // The guards' torches after dark
        if (dark && p.role === "guard" && coneArt > 0) {
          const fc = g.art.frame(coneArt, 0, 1);
          if (fc >= 0)
            f.sprites.push(
              fc,
              x + p.dir * 2,
              y - 4,
              LAYER.SKY,
              flip | SPRITE_EMISSIVE | SPRITE_ADDITIVE,
              0xfff0c8a0,
              1,
              0
            );
          if (f.lights.count < g.budgets.maxLights >> 1) f.lights.push(x + p.dir * 10, y - 4, 14, 0xfff0c0, 0.5);
        }
      }
    },
  };
}
