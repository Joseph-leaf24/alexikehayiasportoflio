/**
 * What the specials show over their targets: P2's Insight marks as red corner brackets blinking at 4 Hz.
 *
 * Pass: squad.marks (360, over the beams).
 */
import { indexOf, PARTICLE_EMISSIVE, type ParticleBuffer } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { RenderPass, View } from "../render/extract";
import { SPECIALS } from "./specials";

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
    },
  };
}
