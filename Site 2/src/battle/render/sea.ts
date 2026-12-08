/**
 * The sea, shaded by depth: every run of water in view darkens from the sunlit turquoise at its surface to deep navy
 * a few dozen rows down (over whatever swims in it, so subs and divers look submerged), and its open surface carries
 * a rolling line of wave crests, with foam where it laps against a shore or a hull of rock. The surface heaves in two
 * travelling swells, whitecaps break along them now and then, the sun (or the moon) glints off it, and under it
 * rippling bands of light play across the shallows.
 *
 * Pass: sea 250.
 */
import { hash2, materials as M, SPRITE_ADDITIVE, SPRITE_EMISSIVE, TILE } from "@/engine";
import { registerShapeArt } from "../art/index";
import type { BattleGame } from "../game/BattleGame";
import type { RenderPass } from "./extract";
import { LAYER } from "./layers";
import { artLookup } from "./passes";

/** Rows of water each shading piece covers, and pieces in the gradient before it's at its darkest. */
const PIECE_ROWS = 2;
const PIECES = 14;
const PIECE_H = PIECE_ROWS * TILE;
/** The darkest the deep gets, and the colour it darkens to. */
const DEEPEST = 0.78;
const NAVY = [6, 24, 58] as const;
/** Wave crests repeat every 16 px and roll by this many px a second. */
const WAVE = 16;
const ROLL = 9;
const FOAM_POSES = 4;
/** Caustics: 16 px across, in two shimmer phases; drawn down this many shading pieces. */
const CAUSTIC_POSES = WAVE * 2;
const CAUSTIC_PIECES = 3;

/** How far the surface heaves at column `col` at time `t`: two swells running at different speeds. */
const heave = (col: number, t: number) =>
  Math.round(Math.sin(col * 0.4 - t * 1.7) * 1.3 + Math.sin(col * 0.11 + t * 0.8) * 1.1);

/** Darkness at `y` px below the surface: quick at first, then easing into the deep. */
const shade = (y: number) => DEEPEST * (1 - Math.exp(-y / 70));

const rgba = (a: number) => `rgba(${NAVY[0]}, ${NAVY[1]}, ${NAVY[2]}, ${a.toFixed(3)})`;

export function registerSeaArt(game: BattleGame): void {
  const c = game.content;
  // Pose k: the gradient from PIECE_H * k px down, one px row at a time
  registerShapeArt(c, "sea.shade", {
    w: TILE,
    h: PIECE_H,
    ox: 0,
    oy: 0,
    poses: PIECES,
    paint(ctx, k) {
      for (let y = 0; y < PIECE_H; y++) {
        ctx.fillStyle = rgba(shade(k * PIECE_H + y));
        ctx.fillRect(0, y, TILE, 1);
      }
    },
  });
  registerShapeArt(c, "sea.deep", {
    w: TILE,
    h: PIECE_H * 4,
    ox: 0,
    oy: 0,
    paint(ctx) {
      ctx.fillStyle = rgba(DEEPEST);
      ctx.fillRect(0, 0, TILE, PIECE_H * 4);
    },
  });
  // Pose p: crests with the wave shifted p px; pivot on the waterline
  registerShapeArt(c, "sea.surf", {
    w: TILE,
    h: 4,
    ox: 0,
    oy: 2,
    poses: WAVE,
    paint(ctx, p) {
      for (let x = 0; x < TILE; x++) {
        const s = Math.sin(((x + p) / WAVE) * Math.PI * 2);
        // Crest above the line, a bright band on it, a darker trough under it
        if (s > 0.55) {
          ctx.fillStyle = "rgba(240, 252, 255, 0.95)";
          ctx.fillRect(x, 0, 1, 1);
        }
        ctx.fillStyle = s > -0.2 ? "rgba(190, 240, 252, 0.85)" : "rgba(120, 205, 235, 0.7)";
        ctx.fillRect(x, 1, 1, 1);
        ctx.fillStyle = "rgba(255, 255, 255, 0.18)";
        if ((x + p) % 5 === 0) ctx.fillRect(x, 2, 1, 1);
      }
    },
  });
  // Caustics: a net of light bands, pose p shifted p px (and its second shimmer phase from WAVE on)
  registerShapeArt(c, "sea.caustic", {
    w: TILE,
    h: PIECE_H,
    ox: 0,
    oy: 0,
    poses: CAUSTIC_POSES,
    paint(ctx, pose) {
      const p = pose % WAVE,
        ph = pose >= WAVE ? 1.3 : 0;
      ctx.fillStyle = "#ffffff";
      for (let y = 0; y < PIECE_H; y++)
        for (let x = 0; x < TILE; x++) {
          const u = ((x + p) / WAVE) * Math.PI * 2;
          const a = Math.sin(u + Math.sin(y * 0.45 + ph) * 1.4);
          const b = Math.sin(u * 2 - y * 0.6 + ph);
          if (Math.abs(a) < 0.3 || Math.abs(b) < 0.16) ctx.fillRect(x, y, 1, 1);
        }
    },
  });
  // A glint of sun on the water
  registerShapeArt(c, "sea.glint", {
    w: 3,
    h: 1,
    ox: 1,
    oy: 0,
    paint(ctx) {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(-1, 0, 3, 1);
    },
  });
  // Foam where the surface meets the shore
  registerShapeArt(c, "sea.foam", {
    w: TILE,
    h: 5,
    ox: 0,
    oy: 3,
    poses: FOAM_POSES,
    paint(ctx, p) {
      ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
      for (let x = 0; x < TILE; x++) {
        const h = (x * 7 + p * 3) % 5;
        if (h < 3) ctx.fillRect(x, 2 - (h === 0 ? 1 : 0), 1, 1);
        if ((x + p) % 3 === 0) ctx.fillRect(x, 3 + (p & 1), 1, 1);
      }
    },
  });
}

export function seaPass(game: BattleGame): RenderPass {
  const art = artLookup(game);
  return {
    name: "sea",
    order: 250,
    draw(g, f, v) {
      const t = g.terrain;
      const shadeK = art("sea.shade"),
        deepK = art("sea.deep"),
        surfK = art("sea.surf"),
        foamK = art("sea.foam"),
        causticK = art("sea.caustic"),
        glintK = art("sea.glint");
      if (shadeK <= 0) return;
      const now = g.now;
      const night = g.sky.night;
      const glintTint = night > 0.5 ? 0xb8c8ffc0 : 0xfffff0ff;
      const shimmer = Math.floor(now * 3) % 2 === 0 ? 0 : WAVE;
      const drift = Math.floor(now * 6);
      const deepF = g.art.frame(deepK, 0, 1);
      const roll = Math.floor(g.now * ROLL);
      const foamPose = Math.floor(g.now * 5) % FOAM_POSES;
      const c0 = Math.floor(v.left / TILE) - 1,
        c1 = Math.ceil(v.right / TILE) + 1;
      const r0 = Math.max(0, Math.floor(v.top / TILE) - 1),
        r1 = Math.ceil(v.bottom / TILE) + 1;
      const lit = 0xffffffff;
      for (let col = c0; col <= c1; col++) {
        const x = col * TILE;
        let row = r0;
        while (row <= r1) {
          if (t.get(col, row) !== M.WATER) {
            row++;
            continue;
          }
          // A run of water: find where it starts (it may begin above the view) and where it ends
          let top = row;
          while (top > 0 && top > row - 60 && t.get(col, top - 1) === M.WATER) top--;
          let end = row;
          while (end < r1 + 1 && t.get(col, end + 1) === M.WATER) end++;
          const above = t.get(col, top - 1);
          if (above === M.AIR && top >= r0 - 1) {
            const y = top * TILE + heave(col, now);
            const sf = g.art.frame(surfK, (col * TILE + roll) % WAVE, 1);
            if (sf >= 0) f.sprites.push(sf, x, y, LAYER.UNDER_PARTICLES, 0, lit, 1, 0);
            // A whitecap breaking where the swells pile up
            if (Math.sin(col * 0.23 - now * 1.3 + Math.sin(col * 0.05)) > 0.93) {
              const wf = g.art.frame(foamK, (foamPose + col * 3) % FOAM_POSES, 1);
              if (wf >= 0) f.sprites.push(wf, x, y - 1, LAYER.UNDER_PARTICLES, 0, lit, 1, 0);
            }
            // Glints, winking on and off
            const tick = Math.floor(now * 4 + hash2(col, 5) * 4);
            if (g.detail > 0.4 && hash2(col, tick) < 0.16) {
              const gf = g.art.frame(glintK, 0, 1);
              if (gf >= 0)
                f.sprites.push(
                  gf,
                  x + Math.floor(hash2(col, tick + 1) * TILE),
                  y + 2 + Math.floor(hash2(tick, col) * 8),
                  LAYER.UNDER_PARTICLES,
                  SPRITE_EMISSIVE,
                  glintTint,
                  1,
                  0
                );
            }
            // Caustics playing over the shallows
            const caustics = g.detail > 0.6 ? CAUSTIC_PIECES : 0;
            for (let k = 0; k < caustics && top + k * PIECE_ROWS <= end; k++) {
              const cf = g.art.frame(causticK, ((col * TILE + drift + k * 5) % WAVE) + shimmer, 1);
              const a = Math.round((night > 0.5 ? 0x14 : 0x30) * (1 - k / CAUSTIC_PIECES));
              if (cf >= 0)
                f.sprites.push(
                  cf,
                  x,
                  top * TILE + 3 + k * PIECE_H,
                  LAYER.UNDER_PARTICLES,
                  SPRITE_ADDITIVE,
                  (0xd8fcff00 | a) >>> 0,
                  1,
                  0
                );
            }
            // Foam where it laps against something solid beside it
            const left = t.get(col - 1, top),
              right = t.get(col + 1, top);
            if ((left !== M.WATER && left !== M.AIR) || (right !== M.WATER && right !== M.AIR)) {
              const ff = g.art.frame(foamK, (foamPose + col) % FOAM_POSES, 1);
              if (ff >= 0) f.sprites.push(ff, x, y, LAYER.UNDER_PARTICLES, 0, lit, 1, 0);
            }
          }
          // The depth shading, from the first row in view down to the run's last
          const first = Math.max(top, r0);
          let k = Math.floor((first - top) / PIECE_ROWS);
          let r = top + k * PIECE_ROWS;
          for (; r <= end && k < PIECES; r += PIECE_ROWS, k++) {
            const fr = g.art.frame(shadeK, k, 1);
            if (fr >= 0) f.sprites.push(fr, x, r * TILE, LAYER.UNDER_PARTICLES, 0, lit, 1, 0);
          }
          // Then the deep, in long pieces while they fit and short ones to the floor
          for (; r + PIECE_ROWS * 4 - 1 <= end && deepF >= 0; r += PIECE_ROWS * 4)
            f.sprites.push(deepF, x, r * TILE, LAYER.UNDER_PARTICLES, 0, lit, 1, 0);
          const lastF = r <= end ? g.art.frame(shadeK, PIECES - 1, 1) : -1;
          for (; r <= end && lastF >= 0; r += PIECE_ROWS)
            f.sprites.push(lastF, x, r * TILE, LAYER.UNDER_PARTICLES, 0, lit, 1, 0);
          row = end + 1;
        }
      }
    },
  };
}
