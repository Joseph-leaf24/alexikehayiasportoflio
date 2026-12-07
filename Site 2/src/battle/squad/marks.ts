/**
 * What the specials show: P2's Insight marks as red corner brackets blinking at 4 Hz; P5's lock boxes in their
 * colour shrinking onto the targets, "LOCK" over each; a green mark over P6's persuaded enemies; P7's gravity well
 * as violet and white dots spiralling in; P8's drones on their orbits with faint trails.
 *
 * Pass: squad.marks (360, over the beams).
 */
import { indexOf, PARTICLE_EMISSIVE, type ParticleBuffer } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { RenderPass, View } from "../render/extract";
import { LAYER, TEXT_LAYER } from "../render/layers";
import { SQUAD } from "./squad";
import {
  agentAt,
  AGENTS,
  AGENT_SPIN,
  LOCK_TIME,
  PERSUADE_GREEN,
  SPECIALS,
  WELL_REACH,
  type ActiveSpecial,
} from "./specials";

const MARK_RED = 0xff3b3bff;
/** Bracket arms, px past the corner. */
const ARM = 2;

/** Corner brackets on the box (x0, y0)–(x1, y1), whole pixels, each arm `arm` px past its corner. */
export function brackets(
  out: ParticleBuffer,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  arm: number,
  color: number
): void {
  for (let c = 0; c < 4; c++) {
    const cx = c & 1 ? x1 : x0,
      sx = c & 1 ? -1 : 1;
    const cy = c & 2 ? y1 : y0,
      sy = c & 2 ? -1 : 1;
    out.push(cx, cy, 1, color, PARTICLE_EMISSIVE);
    for (let k = 1; k <= arm; k++) {
      out.push(cx + sx * k, cy, 1, color, PARTICLE_EMISSIVE);
      out.push(cx, cy + sy * k, 1, color, PARTICLE_EMISSIVE);
    }
  }
}

/** Brackets round a live unit's box (its def's `hw` and `h`), `pad` px out, at its interpolated position. */
export function bracketUnit(g: BattleGame, out: ParticleBuffer, v: View, id: number, pad: number, color: number): void {
  if (!g.fighting(id)) return;
  const { pos, prev } = g.core;
  const i = indexOf(id);
  const x = prev.x[i] + (pos.x[i] - prev.x[i]) * v.alpha;
  const y = prev.y[i] + (pos.y[i] - prev.y[i]) * v.alpha;
  const def = g.unitDef(id);
  if (x + def.hw < v.left || x - def.hw > v.right || y < v.top || y - def.h > v.bottom) return;
  const x0 = Math.round(x - def.hw) - pad - 1,
    x1 = Math.round(x + def.hw) + pad;
  brackets(out, x0, Math.round(y - def.h) - pad - 1, x1, Math.round(y) + pad, ARM, color);
}

export function marksPass(): RenderPass {
  return {
    name: "squad.marks",
    order: 360,
    draw(g, f, v) {
      const sp = g.world.tryRes(SPECIALS);
      if (!sp) return;
      // Blinking at 4 Hz: on for the first half of each quarter second
      if ((Math.floor(v.time * 8) & 1) === 0)
        for (const [id, until] of sp.marks) if (until > v.time) bracketUnit(g, f.particles, v, id, 1, MARK_RED);
      for (const id of sp.persuaded.keys()) persuadedMark(g, f.particles, v, id);
      const colors = g.world.res(SQUAD).colors;
      for (const a of sp.active) {
        if (a.kind === "lock") lockBoxes(g, f, v, a, colors[a.player]);
        else if (a.kind === "well") well(f.particles, v, a);
        else if (a.kind === "agents") drones(g, f, v, a, colors[a.player]);
      }
    },
  };
}

type Frame = Parameters<RenderPass["draw"]>[1];

/** A unit's interpolated feet, or undefined once it's out of the fight. */
function lerped(g: BattleGame, v: View, id: number, out: { x: number; y: number }): boolean {
  if (!g.fighting(id)) return false;
  const { pos, prev } = g.core;
  const i = indexOf(id);
  out.x = prev.x[i] + (pos.x[i] - prev.x[i]) * v.alpha;
  out.y = prev.y[i] + (pos.y[i] - prev.y[i]) * v.alpha;
  return true;
}

const p = { x: 0, y: 0 };

/** P5's lock: brackets 6 px out closing to 1 px over the 0.8 s, and "LOCK" over each. */
function lockBoxes(g: BattleGame, f: Frame, v: View, a: ActiveSpecial, color: number): void {
  const left = Math.max(0, Math.min(1, (a.until - v.time) / LOCK_TIME));
  const pad = 1 + Math.round(left * 5);
  for (const id of a.ids) {
    bracketUnit(g, f.particles, v, id, pad, color);
    if (!lerped(g, v, id, p)) continue;
    const top = p.y - g.unitDef(id).h - pad - 6;
    f.text.push("LOCK", (p.x - v.left) * v.zoom, (top - v.top) * v.zoom, color, 1, 1, TEXT_LAYER.POPUPS);
  }
}

/** A small green "!" over a persuaded enemy's head. */
function persuadedMark(g: BattleGame, out: ParticleBuffer, v: View, id: number): void {
  if (!lerped(g, v, id, p)) return;
  const x = Math.round(p.x),
    y = Math.round(p.y - g.unitDef(id).h) - 4;
  for (let k = 0; k < 3; k++) out.push(x, y - 4 + k, 1, PERSUADE_GREEN, PARTICLE_EMISSIVE);
  out.push(x, y, 1, PERSUADE_GREEN, PARTICLE_EMISSIVE);
}

const WELL_VIOLET = 0xb070ffff;

/** P7's well: 18 dots on two spiral arms, drifting in from its edge to the centre once a second. */
function well(out: ParticleBuffer, v: View, a: ActiveSpecial): void {
  const t = v.time - a.from;
  for (let k = 0; k < 18; k++) {
    const phase = (t + k / 18) % 1;
    const r = WELL_REACH * 0.7 * (1 - phase);
    const ang = phase * 6 + (k & 1) * Math.PI + t * 3;
    out.push(
      Math.round(a.x + Math.cos(ang) * r),
      Math.round(a.y + Math.sin(ang) * r * 0.6),
      1,
      k % 3 === 0 ? 0xffffffff : WELL_VIOLET,
      PARTICLE_EMISSIVE
    );
  }
  out.push(Math.round(a.x), Math.round(a.y), 2, 0xe8d8ffff, PARTICLE_EMISSIVE);
}

/** P8's drones at their orbit points round P8, each with three fading trail dots behind it. */
function drones(g: BattleGame, f: Frame, v: View, a: ActiveSpecial, color: number): void {
  if (!lerped(g, v, a.owner, p)) return;
  const set = g.art.index("squad.agent");
  const fr = g.art.frame(set, Math.floor(v.time * 20) & 1, 1);
  const cx = p.x,
    cy = p.y;
  const rgb = color & 0xffffff00;
  for (let k = 0; k < AGENTS; k++) {
    for (let m = 3; m >= 1; m--) {
      agentAt(a, k, v.time - (m * 0.12) / AGENT_SPIN, cx, cy, p);
      f.particles.push(Math.round(p.x), Math.round(p.y - 2), 1, (rgb | (0x60 - m * 0x14)) >>> 0, PARTICLE_EMISSIVE);
    }
    agentAt(a, k, v.time, cx, cy, p);
    if (fr >= 0) f.sprites.push(fr, Math.round(p.x), Math.round(p.y), LAYER.FX, 0, 0xffffffff, 1, 0);
  }
}
