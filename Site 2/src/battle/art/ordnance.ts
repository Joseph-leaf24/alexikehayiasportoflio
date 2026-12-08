/**
 * The big rounds, each drawn as itself rather than a streak of dots: artillery and tank shells with their brass and
 * copper bands, mortar bombs with tail fins, rockets and guided missiles with fins and a burning motor, ICBM warheads
 * in two sizes, aircraft bombs, and the nuclear bomb, fat and finned with its warning band. Every one is drawn nose
 * to the right, pivoted at its middle: the projectiles pass turns it along its flight.
 */
import type { Content } from "../game/content";
import { paintShape } from "./painters";

type Ctx = CanvasRenderingContext2D;
let c: Ctx;
const R = (x: number, y: number, w: number, h: number, col: string) => {
  c.fillStyle = col;
  c.fillRect(x, y, w, h);
};

/** A pointed nose from column x0 over `len` columns, `h` high at its base, centred on row 0. */
function nose(x0: number, len: number, h: number, col: string, tip: string): void {
  for (let k = 0; k < len; k++) {
    const half = Math.max(0.5, (h / 2) * (1 - k / len));
    R(x0 + k, -Math.ceil(half), 1, Math.max(1, Math.round(half * 2)), k === len - 1 ? tip : col);
  }
}

/** A motor's flame trailing left of column x, `h` high. */
function flame(x: number, len: number, h: number): void {
  R(x - len, -Math.floor(h / 2), len, h, "#ff8a1a");
  R(
    x - Math.ceil(len * 0.6),
    -Math.floor(h / 2) + (h > 2 ? 1 : 0),
    Math.ceil(len * 0.6),
    Math.max(1, h - 2),
    "#ffe27a"
  );
  R(x - 2, -1, 2, Math.min(2, h), "#ffffff");
}

/** Swept fins at the tail, column x, reaching `span` above and below the body of half-height `half`. */
function fins(x: number, half: number, span: number, col: string): void {
  for (let k = 0; k < span; k++) {
    R(x + k, -half - span + k, 2, 1, col);
    R(x + k, half + span - k - 1, 2, 1, col);
  }
}

const PAINTERS: Record<string, { w: number; h: number; paint: () => void }> = {
  /** An artillery shell: grey-green body, a copper driving band, a brass fuze nose. */
  "ord.shell": {
    w: 12,
    h: 6,
    paint() {
      R(-5, -2, 7, 4, "#5a6a4a");
      R(-5, -2, 7, 1, "#8a9a6a");
      R(-5, 1, 7, 1, "#3a4a2a");
      R(-3, -2, 1, 4, "#c87a3a");
      nose(2, 4, 4, "#8a9a6a", "#e8c86a");
      R(-6, -1, 1, 2, "#3a3a34");
    },
  },
  /** A tank round: shorter and darker, a brass base. */
  "ord.tankshell": {
    w: 10,
    h: 4,
    paint() {
      R(-4, -1, 5, 3, "#3a3f4f");
      R(-4, -1, 5, 1, "#6a7080");
      R(-5, -1, 1, 3, "#d8b048");
      nose(1, 3, 3, "#6a7080", "#ffe27a");
    },
  },
  /** A mortar bomb: a teardrop with a finned tail. */
  "ord.mortar": {
    w: 10,
    h: 6,
    paint() {
      R(-2, -2, 4, 4, "#3a4a32");
      R(-2, -2, 4, 1, "#5a6a4a");
      nose(2, 2, 4, "#3a4a32", "#c8302a");
      R(-4, -1, 2, 2, "#2a2a2a");
      fins(-5, 1, 2, "#4a4a44");
    },
  },
  /** An artillery rocket: an olive tube with a red warhead, fins and its motor burning. */
  "ord.rocket": {
    w: 16,
    h: 6,
    paint() {
      R(-4, -1, 8, 2, "#7a8a5a");
      R(-4, -1, 8, 1, "#9aa08a");
      nose(4, 3, 2, "#c8302a", "#e8584a");
      fins(-5, 1, 2, "#4a5a3a");
      flame(-4, 3, 2);
    },
  },
  /** A guided missile: white, a red band, a dark seeker nose, cruciform fins front and back, a long flame. */
  "ord.missile": {
    w: 22,
    h: 8,
    paint() {
      R(-5, -1, 11, 3, "#e8e4d8");
      R(-5, -1, 11, 1, "#ffffff");
      R(-5, 1, 11, 1, "#b8b4a8");
      R(1, -1, 1, 3, "#c8302a");
      nose(6, 4, 3, "#e8e4d8", "#2a2a2a");
      R(3, -2, 2, 1, "#9a968a");
      R(3, 2, 2, 1, "#9a968a");
      fins(-6, 1, 3, "#9a968a");
      flame(-5, 5, 3);
    },
  },
  /** An ICBM warhead: a long white re-entry cone with black roll stripes, glowing from the heat of its fall. */
  "ord.icbm": {
    w: 22,
    h: 8,
    paint() {
      R(-8, -2, 7, 5, "#d8dce4");
      R(-8, -2, 7, 1, "#ffffff");
      R(-8, 2, 7, 1, "#9aa0ac");
      for (const x of [-7, -4]) R(x, -2, 1, 5, "#1e1e24");
      nose(-1, 9, 5, "#d8dce4", "#ffb070");
      R(-10, -1, 2, 3, "#3a3a44");
      R(3, -1, 4, 3, "#ffd0a0");
    },
  },
  /** The heavy warhead, bigger, with a red band and stencilled roundel. */
  "ord.icbm.big": {
    w: 30,
    h: 12,
    paint() {
      R(-11, -3, 10, 7, "#d8dce4");
      R(-11, -3, 10, 1, "#ffffff");
      R(-11, 3, 10, 1, "#9aa0ac");
      R(-9, -3, 1, 7, "#c8302a");
      R(-6, -1, 3, 3, "#1e1e24");
      R(-5, 0, 1, 1, "#ffcc33");
      nose(-1, 13, 7, "#d8dce4", "#ffb070");
      R(-13, -2, 2, 5, "#3a3a44");
      R(4, -1, 6, 3, "#ffd0a0");
    },
  },
  /** An aircraft bomb: dark olive, a yellow nose band, a box tail. */
  "ord.bomb": {
    w: 12,
    h: 7,
    paint() {
      R(-3, -2, 6, 4, "#3a4a32");
      R(-3, -2, 6, 1, "#5a6a4a");
      R(2, -2, 1, 4, "#ffcc33");
      nose(3, 2, 4, "#3a4a32", "#2a2a2a");
      R(-5, -1, 2, 2, "#2a2a2a");
      fins(-6, 1, 2, "#4a5a3a");
    },
  },
  /** A heavy bomb for the carpet, longer, with two yellow bands. */
  "ord.bomb.big": {
    w: 16,
    h: 9,
    paint() {
      R(-5, -3, 9, 5, "#3a4a32");
      R(-5, -3, 9, 1, "#5a6a4a");
      R(-5, 1, 9, 1, "#26301e");
      R(-2, -3, 1, 5, "#ffcc33");
      R(2, -3, 1, 5, "#ffcc33");
      nose(4, 3, 5, "#3a4a32", "#2a2a2a");
      R(-7, -1, 2, 2, "#2a2a2a");
      fins(-8, 2, 2, "#4a5a3a");
    },
  },
  /**
   * The nuclear bomb: a fat olive-drab body with a yellow band of black trefoils, a rounded nose, a box-fin tail, and
   * the stencilled lettering along its flank.
   */
  "ord.nuke": {
    w: 30,
    h: 16,
    paint() {
      // Body: an ellipse of rows
      for (let x = -9; x <= 9; x++) {
        const half = Math.round(5 * Math.sqrt(Math.max(0, 1 - ((x - 1) / 10.5) ** 2)));
        R(x, -half, 1, half * 2, "#5a6a3a");
        R(x, -half, 1, 1, "#8a9a5a");
        R(x, half - 1, 1, 1, "#3a4a22");
      }
      // Rounded nose cap
      for (const [x, h] of [
        [10, 4],
        [11, 3],
        [12, 1],
      ] as const)
        R(x, -h, 1, h * 2, "#4a5a2a");
      // The warning band with its trefoils
      R(-2, -5, 4, 10, "#ffcc33");
      R(-1, -3, 2, 2, "#1e1e24");
      R(-1, 1, 2, 2, "#1e1e24");
      R(-2, -1, 1, 2, "#1e1e24");
      R(1, -1, 1, 2, "#1e1e24");
      // Stencil and a red arming plug
      for (let x = 4; x < 9; x += 2) R(x, 0, 1, 1, "#e8e4d8");
      R(-6, -1, 2, 2, "#c8302a");
      // Box-fin tail
      R(-13, -2, 4, 4, "#3a4a22");
      R(-15, -6, 2, 12, "#4a5a2a");
      R(-15, -6, 6, 1, "#4a5a2a");
      R(-15, 5, 6, 1, "#4a5a2a");
      R(-15, -6, 1, 12, "#8a9a5a");
    },
  },
};

/** Register every round's art (`ord.*`); one already registered is left as it is. */
export function registerOrdnanceArt(content: Content): void {
  for (const [id, p] of Object.entries(PAINTERS))
    if (!content.art.has(id))
      content.art.register(id, {
        paint: () =>
          paintShape({
            w: p.w,
            h: p.h,
            ox: p.w >> 1,
            oy: p.h >> 1,
            paint: (ctx) => {
              c = ctx;
              p.paint();
            },
          }),
      });
}

/** The ids, for tests. */
export const ORDNANCE = Object.keys(PAINTERS);
