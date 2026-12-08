/**
 * A mine's machinery at work (the generator's "minelift", "minerail", "conveyor" and "stampmill" spawns). In each
 * shaft the cage rides up and down on its cable, the headframe's winding wheel spinning as it goes. Along the gallery
 * a string of carts shuttles between the face, where it's loaded, and the shaft, where it's tipped. Up top a conveyor
 * carries the ore up into the bin, and at a gold mine a stamp mill's stamps pound the ore, throwing up dust. All of it
 * is worked out from the clock, so it costs no entities.
 *
 * System: level.mines (late, for the dust and sparks). Pass: mines 152.
 */
import { TILE } from "@/engine";
import { asset } from "../art/assets";
import { assetArt, registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import type { Spawn } from "./blocks";
import type { LevelSource } from "./generator";

/** A cage's round trip: waiting at the bottom, rising, waiting at the top, falling, in s. */
const CAGE_WAIT = 3.5;
const CAGE_RIDE = 4;
const CAGE_CYCLE = 2 * (CAGE_WAIT + CAGE_RIDE);
/** Carts: speed in px/s, the wait at each end, the length of a cart and its coupling. */
const CART_SPEED = 24;
const CART_WAIT = 3;
const CART_LEN = 15;
/** The stamp mill's beat. */
const STAMPS = 3;
const STAMP_BEAT = 0.9;
const COAL = 0;
const GOLD = 1;
const ORE_COLOR = ["#2a2a30", "#ffcf40"];
const ORE_SHINE = ["#5a5a66", "#fff2a0"];

const mod = (a: number, n: number) => ((a % n) + n) % n;
const smooth = (u: number) => u * u * (3 - 2 * u);

/** How high a cage is, 0 at the bottom and 1 at the top, and whether it's moving, at time t. */
function cageAt(t: number, phase: number): [number, boolean] {
  const u = mod(t + phase, CAGE_CYCLE);
  if (u < CAGE_WAIT) return [0, false];
  if (u < CAGE_WAIT + CAGE_RIDE) return [smooth((u - CAGE_WAIT) / CAGE_RIDE), true];
  if (u < 2 * CAGE_WAIT + CAGE_RIDE) return [1, false];
  return [1 - smooth((u - 2 * CAGE_WAIT - CAGE_RIDE) / CAGE_RIDE), true];
}

/** Where a string of carts is along its rail (0 at x0), whether it's loaded, and whether it's moving. */
function cartsAt(t: number, phase: number, run: number): [number, boolean, boolean] {
  const ride = run / CART_SPEED;
  const u = mod(t + phase, 2 * (ride + CART_WAIT));
  if (u < CART_WAIT) return [0, true, false];
  if (u < CART_WAIT + ride) return [smooth((u - CART_WAIT) / ride) * run, true, true];
  if (u < 2 * CART_WAIT + ride) return [run, false, false];
  return [run * (1 - smooth((u - 2 * CART_WAIT - ride) / ride)), false, true];
}

/** How far stamp k is lifted at time t, px: a slow cam lift, then a drop. */
function stampLift(t: number, k: number): number {
  const u = mod(t / STAMP_BEAT + k / STAMPS, 1);
  return u < 0.75 ? Math.round((u / 0.75) * 5) : Math.round((1 - (u - 0.75) / 0.25) * 5);
}

interface Lift {
  x: number;
  bottom: number;
  top: number;
  /** The winding wheel's middle, when there's a headframe over the shaft. */
  wx: number;
  wy: number;
  phase: number;
}
interface Rail {
  x0: number;
  x1: number;
  y: number;
  ore: number;
  carts: number;
  phase: number;
}
interface Belt {
  x0: number;
  x1: number;
  y: number;
  ore: number;
}
interface Mill {
  x: number;
  y: number;
}

export class Mines {
  readonly lifts: Lift[] = [];
  readonly rails: Rail[] = [];
  readonly belts: Belt[] = [];
  readonly mills: Mill[] = [];
  /** The mine spawns placed but not yet near the camera. */
  readonly pending: Spawn[] = [];
}

const MINE_KINDS = new Set<string>(["minelift", "minerail", "conveyor", "stampmill"]);
/** How far behind the camera the machinery is dropped, px. */
const BEHIND = 600;

/** Drop the entries of `list` that `end` puts well behind `left`, in place. */
function prune<T>(list: T[], end: (e: T) => number, left: number): void {
  let n = 0;
  for (const e of list) if (end(e) >= left - BEHIND) list[n++] = e;
  list.length = n;
}

function registerMineArt(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "mine.cable", {
    w: 1,
    h: 8,
    ox: 0,
    oy: 0,
    paint(ctx) {
      ctx.fillStyle = "#1a1a20";
      ctx.fillRect(0, 0, 1, 8);
    },
  });
  // The winding wheel's spokes, in four turns
  registerShapeArt(c, "mine.wheel", {
    w: 9,
    h: 9,
    ox: 4,
    oy: 4,
    poses: 4,
    paint(ctx, pose) {
      ctx.fillStyle = "#c8ccd8";
      const a = (pose / 4) * (Math.PI / 2);
      for (let s = 0; s < 4; s++) {
        const r = a + (s * Math.PI) / 4;
        for (let d = -3; d <= 3; d++) ctx.fillRect(Math.round(Math.cos(r) * d), Math.round(Math.sin(r) * d), 1, 1);
      }
      ctx.fillStyle = "#3a3a44";
      ctx.fillRect(0, 0, 1, 1);
    },
  });
  // A heap of ore over a cart's rim, and a lump on the belt
  for (const ore of [COAL, GOLD]) {
    registerShapeArt(c, `mine.load.${ore}`, {
      w: 12,
      h: 3,
      ox: 6,
      oy: 3,
      paint(ctx) {
        ctx.fillStyle = ORE_COLOR[ore];
        ctx.fillRect(-5, -2, 10, 2);
        ctx.fillRect(-3, -3, 6, 1);
        ctx.fillStyle = ORE_SHINE[ore];
        for (const x of [-4, -1, 2]) ctx.fillRect(x, -2, 1, 1);
        ctx.fillRect(0, -3, 1, 1);
      },
    });
    registerShapeArt(c, `mine.lump.${ore}`, {
      w: 2,
      h: 2,
      ox: 1,
      oy: 2,
      paint(ctx) {
        ctx.fillStyle = ORE_COLOR[ore];
        ctx.fillRect(-1, -2, 2, 2);
        ctx.fillStyle = ORE_SHINE[ore];
        ctx.fillRect(-1, -2, 1, 1);
      },
    });
  }
  // The belt and its frame, a 4 px piece at a time, and a trestle leg
  registerShapeArt(c, "mine.belt", {
    w: 4,
    h: 3,
    ox: 0,
    oy: 1,
    poses: 4,
    paint(ctx, pose) {
      ctx.fillStyle = "#2a2a30";
      ctx.fillRect(0, -1, 4, 1);
      ctx.fillStyle = "#4a4a52";
      ctx.fillRect(0, 0, 4, 1);
      ctx.fillStyle = "#6a6a74";
      ctx.fillRect(pose, 0, 1, 1);
      ctx.fillStyle = "#8a6a3a";
      ctx.fillRect(0, 1, 4, 1);
    },
  });
  registerShapeArt(c, "mine.leg", {
    w: 1,
    h: 8,
    ox: 0,
    oy: 0,
    paint(ctx) {
      ctx.fillStyle = "#5a3816";
      ctx.fillRect(0, 0, 1, 8);
    },
  });
  // The stamp mill: a timber frame over the mortar box, and a stamp (stem and iron shoe)
  registerShapeArt(c, "mine.mill", {
    w: 22,
    h: 26,
    ox: 11,
    oy: 26,
    paint(ctx) {
      ctx.fillStyle = "#1a1a20";
      ctx.fillRect(-11, -26, 22, 26);
      ctx.clearRect(-9, -22, 18, 14);
      ctx.fillStyle = "#6a4422";
      ctx.fillRect(-10, -25, 20, 2);
      ctx.fillRect(-10, -25, 2, 25);
      ctx.fillRect(8, -25, 2, 25);
      ctx.fillStyle = "#8a5a2a";
      ctx.fillRect(-10, -25, 20, 1);
      // The cam shaft across the top, and the mortar box at the foot
      ctx.fillStyle = "#4a4a52";
      ctx.fillRect(-8, -22, 16, 1);
      ctx.fillStyle = "#5a5a64";
      ctx.fillRect(-9, -8, 18, 6);
      ctx.fillStyle = "#7a7a84";
      ctx.fillRect(-9, -8, 18, 1);
      ctx.fillStyle = "#3a3a44";
      ctx.fillRect(-9, -2, 18, 2);
    },
  });
  registerShapeArt(c, "mine.stamp", {
    w: 3,
    h: 13,
    ox: 1,
    oy: 13,
    paint(ctx) {
      ctx.fillStyle = "#8a8e98";
      ctx.fillRect(0, -13, 1, 9);
      ctx.fillStyle = "#3a3a44";
      ctx.fillRect(-1, -4, 3, 4);
      ctx.fillStyle = "#c8ccd8";
      ctx.fillRect(-1, -4, 1, 1);
      ctx.fillRect(-1, -11, 3, 1);
    },
  });
}

export function installMines(game: BattleGame, level: LevelSource): void {
  registerMineArt(game);
  const mines = new Mines();
  level.onSpawn((s) => {
    if (MINE_KINDS.has(s.kind)) mines.pending.push(s);
  });
  game.world.events.on("levelStart", () => {
    mines.lifts.length = mines.rails.length = mines.belts.length = mines.mills.length = 0;
  });
  const frame = asset("headframe");
  game.world.addSystem({
    name: "level.mines",
    phase: "late",
    every: 2,
    run() {
      const off = game.origin.cols * TILE;
      const cam = game.camera;
      const left = cam.left + off,
        right = cam.right + off;
      const r = game.rng.fx;
      for (let k = mines.pending.length - 1; k >= 0; k--) {
        const s = mines.pending[k];
        if (s.x > right + 400) continue;
        mines.pending.splice(k, 1);
        const ex = s.extra ?? [];
        const phase = r.next() * 30;
        if (s.kind === "minelift") {
          // Hang it from the headframe over this shaft, if there is one: its wheel's left side
          let wx = s.x,
            wy = (ex[0] ?? s.y) - 40;
          for (const p of level.old.props)
            if (p.kind === "sprite" && p.id === "headframe" && Math.abs(p.x - s.x) < 24) {
              wx = p.x + (p.flip ? frame.w / 2 - 10 : 10 - frame.w / 2) - 3;
              wy = p.y - frame.h + 4;
            }
          mines.lifts.push({ x: wx, bottom: s.y, top: ex[0] ?? s.y - 100, wx: wx + 3, wy, phase });
        } else if (s.kind === "minerail")
          mines.rails.push({
            x0: ex[0] ?? s.x,
            x1: ex[1] ?? s.x + 200,
            y: s.y,
            ore: ex[2] ?? COAL,
            carts: ex[3] ?? 2,
            phase,
          });
        else if (s.kind === "conveyor")
          mines.belts.push({ x0: ex[0] ?? s.x, x1: ex[1] ?? s.x + 40, y: s.y, ore: ex[2] ?? COAL });
        else mines.mills.push({ x: s.x, y: s.y });
      }
      // Machinery well behind: gone
      prune(mines.lifts, (e) => e.wx + 20, left);
      prune(mines.rails, (e) => e.x1, left);
      prune(mines.belts, (e) => e.x1, left);
      prune(mines.mills, (e) => e.x + 20, left);
      const t = game.now;
      // Sparks off the cart wheels on the move, dust where the stamps fall
      for (const rail of mines.rails) {
        const run = rail.x1 - rail.x0 - rail.carts * CART_LEN;
        const [at, , moving] = cartsAt(t, rail.phase, run);
        const x = rail.x0 + at;
        if (!moving || x > right + 20 || x + rail.carts * CART_LEN < left - 20) continue;
        if (r.chance(0.15))
          emitEffect(game, "level.ember", x - off + r.next() * rail.carts * CART_LEN, rail.y - 1, { count: 1 });
      }
      for (const mill of mines.mills) {
        if (mill.x < left - 20 || mill.x > right + 20) continue;
        for (let k = 0; k < STAMPS; k++)
          if (stampLift(t, k) === 0 && r.chance(0.5))
            emitEffect(game, "level.exhaust", mill.x - off - 5 + k * 5, mill.y - 9, { vx: (r.next() - 0.5) * 10 });
      }
    },
  });
  game.frames.add(minesPass(game, mines));
}

function minesPass(game: BattleGame, mines: Mines): RenderPass {
  const art = artLookup(game);
  return {
    name: "mines",
    order: 152,
    draw(g, f, v) {
      const off = g.origin.cols * TILE;
      const t = v.time;
      const push = (k: number, pose: number, x: number, y: number, layer: number = LAYER.PROPS) => {
        const fr = g.art.frame(k, pose, 1);
        if (fr >= 0) f.sprites.push(fr, Math.round(x), Math.round(y), layer, 0, 0xffffffff, 1, 0);
      };
      const cable = art("mine.cable"),
        wheel = art("mine.wheel"),
        cage = art(assetArt("minecage"));
      for (const lift of mines.lifts) {
        const x = lift.x - off;
        if (x < v.left - 40 || x > v.right + 40) continue;
        const [u, moving] = cageAt(t, lift.phase);
        const y = Math.round(lift.bottom + (lift.top - lift.bottom) * u);
        push(cage, 0, x, y);
        // The cable from the wheel to the cage's hook
        for (let cy = lift.wy + 3; cy < y - 16; cy += 8) push(cable, 0, x, Math.min(cy, y - 24), LAYER.BACK);
        push(wheel, moving ? Math.floor(t * 12) % 4 : 0, lift.wx - off, lift.wy, LAYER.PROPS);
        if (f.lights.count < g.budgets.maxLights >> 1) f.lights.push(x, y - 10, 20, 0xffd479, 0.5);
      }
      for (const rail of mines.rails) {
        const run = rail.x1 - rail.x0 - rail.carts * CART_LEN;
        const [at, loaded] = cartsAt(t, rail.phase, run);
        const x0 = rail.x0 + at - off;
        if (x0 > v.right + 20 || x0 + rail.carts * CART_LEN < v.left - 20) continue;
        const cart = art(assetArt(loaded && rail.ore === COAL ? "cartcoal" : "minecart"));
        const load = art(`mine.load.${rail.ore}`);
        for (let k = 0; k < rail.carts; k++) {
          const cx = x0 + CART_LEN / 2 + k * CART_LEN;
          push(cart, 0, cx, rail.y);
          if (loaded && rail.ore === GOLD) push(load, 0, cx, rail.y - 9);
        }
      }
      const belt = art("mine.belt"),
        leg = art("mine.leg");
      for (const b of mines.belts) {
        const x0 = b.x0 - off,
          x1 = b.x1 - off;
        if (x1 < v.left - 20 || x0 > v.right + 20) continue;
        // Rising from the shaft's mouth up into the bin's hopper
        const y0 = b.y - 6,
          y1 = b.y - 23;
        const yAt = (x: number) => y0 + ((y1 - y0) * (x - x0)) / Math.max(1, x1 - x0);
        const roll = Math.floor(t * 10) % 4;
        for (let x = x0; x < x1; x += 4) push(belt, roll, x, yAt(x));
        for (let x = x0 + 6; x < x1 - 2; x += 14)
          for (let y = yAt(x) + 2; y < b.y; y += 8) push(leg, 0, x, Math.min(y, b.y - 8), LAYER.BACK);
        // The lumps riding up it
        const lump = art(`mine.lump.${b.ore}`);
        for (let k = 0; k < 6; k++) {
          const q = mod(t * 0.35 + k / 6, 1);
          const x = x0 + (x1 - x0) * q;
          push(lump, 0, x, yAt(x) - 1);
        }
      }
      const mill = art("mine.mill"),
        stamp = art("mine.stamp");
      for (const m of mines.mills) {
        const x = m.x - off;
        if (x < v.left - 30 || x > v.right + 30) continue;
        for (let k = 0; k < STAMPS; k++) push(stamp, 0, x - 5 + k * 5, m.y - 8 - stampLift(t, k));
        push(mill, 0, x, m.y);
      }
    },
  };
}
