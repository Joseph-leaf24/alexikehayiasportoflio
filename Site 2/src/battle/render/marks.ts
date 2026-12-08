/**
 * What a fight leaves behind: bullet holes pocking the walls and ground where rounds struck (gone with the cell
 * they're in, or after a minute), and craters that keep smoking for a while after a big blast, glowing at first.
 * The blast itself scorches the cells round a crater (the terrain does that). Holes are fewer at low detail.
 *
 * System: fx.marks (effects, every 6 ticks). Pass: marks 120 (over the terrain).
 */
import { resource } from "@/engine";
import { AIR } from "@/engine/terrain/materials";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { emitEffect } from "./effects";
import type { RenderPass } from "./extract";
import { LAYER } from "./layers";
import { artLookup } from "./passes";

const HOLES = 160;
const HOLE_LIFE = 60;
const CRATERS = 16;

export class Marks {
  /** Ring of holes: x, y, the cell they're in, when. */
  readonly hx = new Float32Array(HOLES);
  readonly hy = new Float32Array(HOLES);
  readonly hc = new Int32Array(HOLES);
  readonly hr = new Int32Array(HOLES);
  readonly ht = new Float32Array(HOLES).fill(-1e9);
  next = 0;
  holes = 0;
  readonly craters: { x: number; y: number; r: number; t: number; life: number }[] = [];
}

export const MARKS = resource<Marks>("fx.marks");

/** A bullet hole at (x, y), in cell (col, row). */
export function markHole(game: BattleGame, x: number, y: number, col: number, row: number): void {
  const m = game.world.tryRes(MARKS);
  if (!m || game.terrain.get(col, row) === AIR) return;
  // At low detail only every other one
  if (game.detail < 0.5 && (m.holes & 1) === 1) {
    m.holes++;
    return;
  }
  const k = m.next;
  m.next = (k + 1) % HOLES;
  m.hx[k] = Math.round(x);
  m.hy[k] = Math.round(y);
  m.hc[k] = col;
  m.hr[k] = row;
  m.ht[k] = game.now;
  m.holes++;
}

export function installMarks(game: BattleGame): void {
  const { world } = game;
  const m = world.setRes(MARKS, new Marks());
  const c = game.content;
  // A bullet hole: a dark pit with a pale chipped rim (two looks)
  registerShapeArt(c, "fx.hole", {
    w: 3,
    h: 3,
    ox: 1,
    oy: 1,
    poses: 2,
    paint(g, pose) {
      g.fillStyle = "rgba(220,214,200,0.55)";
      if (pose === 0) g.fillRect(-1, -1, 2, 1);
      else g.fillRect(0, 1, 2, 1);
      g.fillStyle = "#16141a";
      g.fillRect(0, 0, 1, 1);
      if (pose === 1) g.fillRect(-1, 0, 1, 1);
    },
  });
  world.events.on("blast", (e) => {
    // A crater is a hole in the ground: an airburst over open sky leaves none
    if (e.r < 14 || e.cells <= 0) return;
    if (m.craters.length >= CRATERS) m.craters.shift();
    m.craters.push({ x: e.x, y: e.y, r: e.r, t: game.now, life: Math.min(28, 10 + e.r * 0.35) });
  });
  world.events.on("originShift", (e) => {
    for (let k = 0; k < HOLES; k++) {
      m.hx[k] += e.dx;
      m.hc[k] += e.cols;
    }
    for (const cr of m.craters) cr.x += e.dx;
  });
  world.addSystem({
    name: "fx.marks",
    phase: "effects",
    every: 6,
    run() {
      const cam = game.camera;
      const r = game.rng.fx;
      for (let k = m.craters.length - 1; k >= 0; k--) {
        const cr = m.craters[k];
        const age = game.now - cr.t;
        if (age > cr.life) {
          m.craters.splice(k, 1);
          continue;
        }
        if (!cam.inViewX(cr.x, 60)) continue;
        // Smoke from the crater floor, thinning as it cools; embers while it's hot
        const u = 1 - age / cr.life;
        const x = cr.x + (r.next() - 0.5) * cr.r;
        const y = game.terrain.surfaceY(x, Math.max(0, cr.y - cr.r * 1.5));
        if (r.chance(u * game.detail + 0.15)) emitEffect(game, "level.smoke", x, y - 2, { count: 1 });
        if (age < 4 && r.chance(0.5)) emitEffect(game, "level.ember", x, y - 1, { count: 1 });
        if (age < 6) game.flash(x, y - 4, 26, 0xff7a2a, 0.5 * (1 - age / 6), 0.25);
      }
    },
  });
  game.frames.add(marksPass(m));
}

function marksPass(m: Marks): RenderPass {
  let hole = -1;
  return {
    name: "marks",
    order: 120,
    draw(g, f, v) {
      if (hole < 0) hole = artLookup(g)("fx.hole");
      if (hole <= 0) return;
      const now = g.now;
      for (let k = 0; k < HOLES; k++) {
        const age = now - m.ht[k];
        if (age > HOLE_LIFE || age < 0) continue;
        const x = m.hx[k],
          y = m.hy[k];
        if (x < v.left - 4 || x > v.right + 4 || y < v.top - 4 || y > v.bottom + 4) continue;
        // Gone with the cell
        if (g.terrain.get(m.hc[k], m.hr[k]) === AIR) {
          m.ht[k] = -1e9;
          continue;
        }
        const fr = g.art.frame(hole, k & 1, 1);
        const a = age > HOLE_LIFE - 5 ? (HOLE_LIFE - age) / 5 : 1;
        if (fr >= 0) f.sprites.push(fr, x, y, LAYER.CHUNKS, 0, (0xffffff00 | Math.round(a * 255)) >>> 0, 1, 0);
      }
    },
  };
}
