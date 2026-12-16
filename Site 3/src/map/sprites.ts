/**
 * Close-up vehicles as pixel art. Each is a list of flat shapes in metres (bow or cab ahead, along
 * +a; +b to its right), and is drawn by sampling those shapes at the centre of every pixel of the
 * map's own art grid, so a ship turning across the screen stays a crisp pixel sprite, its edges
 * stepped like the coastline it sails past, never a smooth vector shape.
 *
 * The designs follow the real thing seen from above: a container ship's bays of boxes, its bridge
 * and funnel aft; a tanker's pipe run and manifold; a bulk carrier's hatches and cranes; a ferry's
 * decks, windows, lifeboats and funnels; a carriage's roof, air-conditioning boxes and pantograph,
 * its window band and livery stripe; wagons of containers, tanks, coal and timber.
 */
import { hash } from "./hash";

/** A shape: a rectangle, a convex polygon or an ellipse (in its box), in one colour. */
export interface Shape {
  /** 0 rectangle, 1 polygon, 2 ellipse. */
  t: 0 | 1 | 2;
  a0: number;
  b0: number;
  a1: number;
  b1: number;
  /** Polygon points (a, b pairs). */
  pts?: number[];
  c: string;
  /** Part of the silhouette: casts the shadow. */
  solid?: boolean;
  /** Translucent (wakes, light beams): no dark outline at night. */
  soft?: boolean;
}

export interface Sprite {
  shapes: Shape[];
  /** Box of every shape (metres). */
  a0: number;
  b0: number;
  a1: number;
  b1: number;
}

const rect = (a0: number, b0: number, a1: number, b1: number, c: string, solid = false, soft = false): Shape => ({
  t: 0,
  a0: Math.min(a0, a1),
  b0: Math.min(b0, b1),
  a1: Math.max(a0, a1),
  b1: Math.max(b0, b1),
  c,
  solid,
  soft,
});

const poly = (pts: number[], c: string, solid = false, soft = false): Shape => {
  let a0 = Infinity;
  let b0 = Infinity;
  let a1 = -Infinity;
  let b1 = -Infinity;
  for (let i = 0; i < pts.length; i += 2) {
    a0 = Math.min(a0, pts[i]);
    a1 = Math.max(a1, pts[i]);
    b0 = Math.min(b0, pts[i + 1]);
    b1 = Math.max(b1, pts[i + 1]);
  }
  return { t: 1, a0, b0, a1, b1, pts, c, solid, soft };
};

const oval = (a0: number, b0: number, a1: number, b1: number, c: string, solid = false): Shape => ({
  t: 2,
  a0,
  b0,
  a1,
  b1,
  c,
  solid,
});

function sprite(shapes: Shape[]): Sprite {
  let a0 = Infinity;
  let b0 = Infinity;
  let a1 = -Infinity;
  let b1 = -Infinity;
  for (const s of shapes) {
    a0 = Math.min(a0, s.a0);
    b0 = Math.min(b0, s.b0);
    a1 = Math.max(a1, s.a1);
    b1 = Math.max(b1, s.b1);
  }
  return { shapes, a0, b0, a1, b1 };
}

function inside(s: Shape, a: number, b: number) {
  if (a < s.a0 || a >= s.a1 || b < s.b0 || b >= s.b1) return false;
  if (s.t === 0) return true;
  if (s.t === 2) {
    const ca = (s.a0 + s.a1) / 2;
    const cb = (s.b0 + s.b1) / 2;
    const ra = (s.a1 - s.a0) / 2;
    const rb = (s.b1 - s.b0) / 2;
    const x = (a - ca) / ra;
    const y = (b - cb) / rb;
    return x * x + y * y <= 1;
  }
  const p = s.pts!;
  let inPoly = false;
  for (let i = 0, j = p.length - 2; i < p.length; j = i, i += 2) {
    const ai = p[i];
    const bi = p[i + 1];
    const aj = p[j];
    const bj = p[j + 1];
    if (bi > b !== bj > b && a < ((aj - ai) * (b - bi)) / (bj - bi) + ai) inPoly = !inPoly;
  }
  return inPoly;
}

/** Puts one sprite pixel on the canvas (see life.ts), `size` device pixels square (one sprite pixel by default). */
export type PutPx = (x: number, y: number, c: string, outline?: boolean, size?: number) => void;

const SHADOW = "rgba(10,12,20,0.3)";

/**
 * Draw `sp` centred at device pixel (cx, cy), heading (dx, dy), `scale` device pixels a metre, as
 * pixels `u` device pixels square on the grid every other sprite uses. `shadow` (device pixels)
 * offsets its shadow on the ground; only pixels inside `w` × `h` are drawn. Very large sprites
 * (a ship close up) use coarser pixels, so no frame has to sample more than about 12 000.
 */
export function drawSprite(
  sp: Sprite,
  cx: number,
  cy: number,
  dx: number,
  dy: number,
  scale: number,
  u: number,
  put: PutPx,
  outline: boolean,
  w: number,
  h: number,
  shadow = 0
) {
  const shapes = sp.shapes;
  // Device box of the turned sprite
  const corners = [sp.a0, sp.b0, sp.a1, sp.b0, sp.a1, sp.b1, sp.a0, sp.b1];
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (let k = 0; k < 8; k += 2) {
    const x = cx + (corners[k] * dx - corners[k + 1] * dy) * scale;
    const y = cy + (corners[k] * dy + corners[k + 1] * dx) * scale;
    x0 = Math.min(x0, x);
    x1 = Math.max(x1, x);
    y0 = Math.min(y0, y);
    y1 = Math.max(y1, y);
  }
  x1 += shadow;
  y1 += shadow;
  const area = ((x1 - x0) * (y1 - y0)) / (u * u);
  const cell = area > 12000 ? u * Math.ceil(Math.sqrt(area / 12000)) : u;
  const i0 = Math.floor(Math.max(0, x0) / cell);
  const i1 = Math.ceil(Math.min(w, x1) / cell);
  const j0 = Math.floor(Math.max(0, y0) / cell);
  const j1 = Math.ceil(Math.min(h, y1) / cell);
  const inv = 1 / scale;
  for (let j = j0; j < j1; j++)
    for (let i = i0; i < i1; i++) {
      const ox = (i + 0.5) * cell - cx;
      const oy = (j + 0.5) * cell - cy;
      const a = (ox * dx + oy * dy) * inv;
      const b = (-ox * dy + oy * dx) * inv;
      let hit: Shape | null = null;
      for (let k = shapes.length - 1; k >= 0; k--)
        if (inside(shapes[k], a, b)) {
          hit = shapes[k];
          break;
        }
      if (hit) {
        // A coarse cell is one square, not (cell / u)² sprite pixels
        put(i * cell, j * cell, hit.c, outline && !hit.soft, cell);
        continue;
      }
      if (!shadow) continue;
      // The ground shadow: the silhouette, offset down and to the right on the screen
      const sa = ((ox - shadow) * dx + (oy - shadow) * dy) * inv;
      const sb = (-(ox - shadow) * dy + (oy - shadow) * dx) * inv;
      for (let k = 0; k < shapes.length; k++)
        if (shapes[k].solid && inside(shapes[k], sa, sb)) {
          put(i * cell, j * cell, SHADOW, false, cell);
          break;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Designs
// ---------------------------------------------------------------------------------------------

const cache = new Map<string, Sprite>();
const memo = (key: string, make: () => Sprite) => {
  let s = cache.get(key);
  if (!s) {
    s = make();
    if (cache.size > 3000) cache.clear();
    cache.set(key, s);
  }
  return s;
};

/** A colour a little lighter (k > 0) or darker (k < 0), for hex colours. */
export function shade(hex: string, k: number) {
  const n = parseInt(hex.slice(1, 7), 16);
  const f = (v: number) => Math.round(Math.max(0, Math.min(255, k >= 0 ? v + (255 - v) * k : v * (1 + k))));
  const r = f(n >> 16);
  const g = f((n >> 8) & 255);
  const b = f(n & 255);
  return "#" + ((1 << 24) | (r << 16) | (g << 8) | b).toString(16).slice(1);
}

const GLASS = "#22303d";
const LIT = "#ffd36a";
const COOL = "#f4f6ff";
const ROOF = "#b9bcc2";
const ROOF_DARK = "#8e9298";
const FRAME = "#2a2c30";
const WHITE = "#f4f1ea";
const LAMP = "#fff3c0";
const CARGO = ["#c8502e", "#2f7d9a", "#d9a82a", "#5c8a3e", "#a33a5a", "#e6e1d6", "#3d4a66", "#8a8f96"];

/**
 * A passenger carriage (or the leading car), `L` × `B` metres: livery along its sides, a band of
 * windows (lit at night), a grey roof with air-conditioning boxes, and dark gangways at the ends.
 */
export function carriage(
  colours: [string, string, string],
  lead: boolean,
  tail: boolean,
  service: string,
  dark: boolean,
  L = 26,
  B = 3
): Sprite {
  return memo(`car|${colours.join()}|${lead}|${tail}|${service}|${dark}|${L}|${B}`, () => {
    const [front, body, stripe] = colours;
    const h = L / 2;
    const s: Shape[] = [];
    const nose = lead && (service === "high-speed" || service === "intercity") ? Math.min(6, L * 0.25) : 0;
    const tailNose = tail && service === "high-speed" ? Math.min(6, L * 0.25) : 0;
    // The body: square ends, or a long tapered nose on a high-speed train
    const outline = [
      -h + tailNose,
      -B / 2,
      h - nose,
      -B / 2,
      ...(nose
        ? [h - nose * 0.3, -B * 0.32, h, -B * 0.12, h, B * 0.12, h - nose * 0.3, B * 0.32]
        : [h, -B / 2, h, B / 2]),
      h - nose,
      B / 2,
      -h + tailNose,
      B / 2,
      ...(tailNose
        ? [-h + tailNose * 0.3, B * 0.32, -h, B * 0.12, -h, -B * 0.12, -h + tailNose * 0.3, -B * 0.32]
        : [-h, B / 2, -h, -B / 2]),
    ];
    s.push(poly(outline, shade(lead ? front : body, -0.35), true));
    // Livery: the body colour inside a darker edge, the stripe along both sides
    s.push(rect(-h + tailNose + 0.3, -B / 2 + 0.15, h - nose - 0.3, B / 2 - 0.15, lead ? front : body));
    if (nose)
      s.push(
        poly(
          [
            h - nose,
            -B / 2 + 0.15,
            h - nose * 0.3,
            -B * 0.28,
            h - 0.3,
            -B * 0.1,
            h - 0.3,
            B * 0.1,
            h - nose * 0.3,
            B * 0.28,
            h - nose,
            B / 2 - 0.15,
          ],
          front
        )
      );
    if (tailNose)
      s.push(
        poly(
          [
            -h + tailNose,
            -B / 2 + 0.15,
            -h + tailNose * 0.3,
            -B * 0.28,
            -h + 0.3,
            -B * 0.1,
            -h + 0.3,
            B * 0.1,
            -h + tailNose * 0.3,
            B * 0.28,
            -h + tailNose,
            B / 2 - 0.15,
          ],
          front
        )
      );
    s.push(rect(-h + tailNose + 0.3, -B / 2 + 0.15, h - nose - 0.3, -B / 2 + 0.4, stripe));
    s.push(rect(-h + tailNose + 0.3, B / 2 - 0.4, h - nose - 0.3, B / 2 - 0.15, stripe));
    // Windows: panes and pillars along both sides
    const win = dark ? COOL : GLASS;
    for (let a = -h + tailNose + 1.4; a < h - nose - 1.4; a += 2.2) {
      s.push(rect(a, -B / 2 + 0.4, a + 1.6, -B / 2 + 0.7, win));
      s.push(rect(a, B / 2 - 0.7, a + 1.6, B / 2 - 0.4, win));
    }
    // The roof between them
    s.push(rect(-h + tailNose + 0.6, -B / 2 + 0.75, h - nose - 0.6, B / 2 - 0.75, ROOF));
    // Air-conditioning boxes, with a dark grille
    for (const a of [-h * 0.62, h * 0.48]) {
      s.push(rect(a - 1.2, -0.55, a + 1.2, 0.55, ROOF_DARK));
      s.push(rect(a - 0.5, -0.25, a + 0.5, 0.25, FRAME));
    }
    if (lead) {
      // Pantograph: a folded diamond of struts on its base
      const a = -h * 0.15;
      s.push(rect(a - 1.2, -0.5, a + 1.2, 0.5, ROOF_DARK));
      s.push(poly([a - 1.6, 0, a, -0.7, a + 1.6, 0, a, 0.7], "#3a3d44"));
      s.push(poly([a - 1, 0, a, -0.35, a + 1, 0, a, 0.35], ROOF_DARK));
      // The cab: windscreen across the front
      const wa = h - nose - 0.2;
      s.push(rect(wa - 1.1, -B / 2 + 0.35, wa, B / 2 - 0.35, GLASS));
      if (dark) {
        s.push(rect(h - 0.25, -B * 0.32, h + 0.1, -B * 0.16, LAMP));
        s.push(rect(h - 0.25, B * 0.16, h + 0.1, B * 0.32, LAMP));
        s.push(
          poly(
            [h + 0.1, -B * 0.3, h + 16, -B * 1.4, h + 16, B * 1.4, h + 0.1, B * 0.3],
            "rgba(255,240,190,0.18)",
            false,
            true
          )
        );
      }
    }
    if (tail && dark) {
      s.push(rect(-h - 0.1, -B * 0.32, -h + 0.2, -B * 0.18, "#ff3a2a"));
      s.push(rect(-h - 0.1, B * 0.18, -h + 0.2, B * 0.32, "#ff3a2a"));
    }
    // Gangways to the next car
    if (!lead) s.push(rect(h - 0.1, -0.8, h + 0.45, 0.8, FRAME));
    if (!tail) s.push(rect(-h - 0.45, -0.8, -h + 0.1, 0.8, FRAME));
    return sprite(s);
  });
}

/** A freight locomotive: cab at each end, roof fans and grilles, in its operator's colour. */
export function locomotive(colour: string, stripe: string, dark: boolean, L = 20, B = 3): Sprite {
  return memo(`loco|${colour}|${stripe}|${dark}|${L}`, () => {
    const h = L / 2;
    const s: Shape[] = [
      rect(-h, -B / 2, h, B / 2, shade(colour, -0.4), true),
      rect(-h + 0.25, -B / 2 + 0.15, h - 0.25, B / 2 - 0.15, colour),
      rect(-h + 0.25, -B / 2 + 0.15, h - 0.25, -B / 2 + 0.4, stripe),
      rect(-h + 0.25, B / 2 - 0.4, h - 0.25, B / 2 - 0.15, stripe),
      rect(-h + 3, -B / 2 + 0.6, h - 3, B / 2 - 0.6, shade(colour, -0.18)),
    ];
    // Fans in a row along the roof
    for (let a = -h + 4.2; a < h - 4; a += 2.4) {
      s.push(oval(a - 0.85, -0.85, a + 0.85, 0.85, FRAME));
      s.push(oval(a - 0.35, -0.35, a + 0.35, 0.35, ROOF_DARK));
    }
    // Cabs: windscreens front and back
    s.push(rect(h - 1.4, -B / 2 + 0.35, h - 0.5, B / 2 - 0.35, GLASS));
    s.push(rect(-h + 0.5, -B / 2 + 0.35, -h + 1.4, B / 2 - 0.35, GLASS));
    if (dark) {
      s.push(rect(h - 0.2, -B * 0.3, h + 0.1, -B * 0.15, LAMP));
      s.push(rect(h - 0.2, B * 0.15, h + 0.1, B * 0.3, LAMP));
      s.push(
        poly(
          [h + 0.1, -B * 0.3, h + 16, -B * 1.4, h + 16, B * 1.4, h + 0.1, B * 0.3],
          "rgba(255,240,190,0.18)",
          false,
          true
        )
      );
    }
    s.push(rect(-h - 0.4, -0.7, -h, 0.7, FRAME));
    return sprite(s);
  });
}

/** A freight wagon: containers, a tank, an open wagon of coal, ore or gravel, or timber. */
export function wagon(look: number, dark: boolean, L = 18, B = 3): Sprite {
  // Everything below comes from the low 7 bits, so equal keys are equal wagons
  look %= 128;
  const kind = look % 5;
  return memo(`wagon|${look}|${dark}|${L}`, () => {
    const h = L / 2;
    const c = CARGO[(look >>> 3) % CARGO.length];
    const night = (x: string) => (dark ? shade(x, -0.35) : x);
    const s: Shape[] = [rect(-h, -B / 2 + 0.2, h, B / 2 - 0.2, FRAME, true)];
    if (kind <= 1) {
      // Two 20-foot boxes or one 40-foot, ribbed across, corner castings dark
      const boxes =
        kind === 0
          ? [[-h + 0.4, h - 0.4]]
          : [
              [-h + 0.4, -0.2],
              [0.2, h - 0.4],
            ];
      boxes.forEach(([a0, a1], n) => {
        const col = night(n === 0 ? c : CARGO[(look >>> 5) % CARGO.length]);
        s.push(rect(a0, -B / 2 + 0.1, a1, B / 2 - 0.1, shade(col, -0.25)));
        s.push(rect(a0 + 0.15, -B / 2 + 0.25, a1 - 0.15, B / 2 - 0.25, col));
        for (let a = a0 + 0.8; a < a1 - 0.5; a += 0.9)
          s.push(rect(a, -B / 2 + 0.25, a + 0.2, B / 2 - 0.25, shade(col, -0.12)));
      });
    } else if (kind === 2) {
      // A tank: a cylinder lit along its top, a walkway in the middle
      const col = night(look & 64 ? "#2a2c30" : "#9aa0a8");
      s.push(rect(-h + 0.6, -B / 2 + 0.2, h - 0.6, B / 2 - 0.2, shade(col, -0.3)));
      s.push(rect(-h + 0.8, -B / 2 + 0.6, h - 0.8, B / 2 - 0.6, col));
      s.push(rect(-h + 0.8, -0.25, h - 0.8, 0.25, shade(col, 0.3)));
      s.push(rect(-0.8, -B / 2 + 0.3, 0.8, B / 2 - 0.3, "#5a5f66"));
      s.push(oval(-0.45, -0.45, 0.45, 0.45, FRAME));
    } else if (kind === 3) {
      // An open wagon: a dark rim round its load, ribs across
      const load = night(["#2b2b2e", "#8a4a32", "#b5a58a"][(look >>> 4) % 3]);
      s.push(rect(-h + 0.3, -B / 2 + 0.1, h - 0.3, B / 2 - 0.1, night("#5a4a3e")));
      s.push(rect(-h + 0.6, -B / 2 + 0.4, h - 0.6, B / 2 - 0.4, load));
      for (let a = -h + 3; a < h - 2; a += 3) s.push(rect(a, -B / 2 + 0.1, a + 0.25, B / 2 - 0.1, night("#3e342c")));
      // A heaped load catches the light along its crest
      s.push(rect(-h + 1, -0.15, h - 1, 0.15, shade(load, 0.25)));
    } else {
      // Timber: logs lengthwise between stakes
      const wood = night("#8a6a42");
      s.push(rect(-h + 0.5, -B / 2 + 0.25, h - 0.5, B / 2 - 0.25, wood));
      for (let b = -B / 2 + 0.55; b < B / 2 - 0.4; b += 0.5)
        s.push(rect(-h + 0.6, b, h - 0.6, b + 0.12, shade(wood, -0.3)));
      for (const a of [-h + 0.5, -0.1, h - 0.7]) s.push(rect(a, -B / 2 + 0.1, a + 0.2, B / 2 - 0.1, FRAME));
    }
    s.push(rect(h - 0.1, -0.5, h + 0.4, 0.5, FRAME));
    return sprite(s);
  });
}

/** A tram: two articulated sections in its colours, a pantograph and lit windows at night. */
export function tram(colours: [string, string, string], dark: boolean, L = 10, B = 2.6): Sprite {
  return carriage(colours, true, true, "regional", dark, L, B);
}

/** The hull outline of a ship of length L and beam B: a square stern and a pointed bow. */
const hullPts = (L: number, B: number, bow = 0.18) => [
  -L / 2,
  -B / 2 + 0.5,
  -L / 2 + 1,
  -B / 2,
  L * (0.5 - bow),
  -B / 2,
  L * (0.5 - bow * 0.35),
  -B * 0.3,
  L / 2,
  0,
  L * (0.5 - bow * 0.35),
  B * 0.3,
  L * (0.5 - bow),
  B / 2,
  -L / 2 + 1,
  B / 2,
  -L / 2,
  B / 2 - 0.5,
];

/** Inset a hull outline by d metres (roughly: scaled about its middle). */
const inset = (pts: number[], L: number, B: number, d: number) =>
  pts.map((v, i) => (i % 2 === 0 ? v * ((L - 2 * d) / L) : v * ((B - 2 * d) / B)));

/** Foam behind a moving boat: a V widening astern. */
const wake = (L: number, B: number, k = 1) => [
  poly(
    [
      -L / 2,
      -B / 2,
      -L / 2 - L * 0.75 * k,
      -B * (0.5 + 1.1 * k),
      -L / 2 - L * 0.75 * k,
      -B * (0.5 + 0.6 * k),
      -L / 2 - 1,
      -B * 0.15,
    ],
    "rgba(238,247,242,0.32)",
    false,
    true
  ),
  poly(
    [
      -L / 2,
      B / 2,
      -L / 2 - L * 0.75 * k,
      B * (0.5 + 1.1 * k),
      -L / 2 - L * 0.75 * k,
      B * (0.5 + 0.6 * k),
      -L / 2 - 1,
      B * 0.15,
    ],
    "rgba(238,247,242,0.32)",
    false,
    true
  ),
  rect(-L / 2 - L * 0.4 * k, -B * 0.25, -L / 2, B * 0.25, "rgba(238,247,242,0.22)", false, true),
];

/** A superstructure block aft: white decks, a dark band of bridge windows facing forward, a funnel. */
function bridge(s: Shape[], at: number, len: number, B: number, funnel: string, dark: boolean) {
  s.push(rect(at - len / 2, -B * 0.42, at + len / 2, B * 0.42, "#d9d6cf"));
  s.push(rect(at - len / 2 + 0.6, -B * 0.38, at + len / 2 - 0.6, B * 0.38, WHITE));
  // Bridge wings out to the sides, the windows along the front
  s.push(rect(at + len / 2 - 1.6, -B / 2 + 0.3, at + len / 2 - 0.4, B / 2 - 0.3, WHITE));
  s.push(rect(at + len / 2 - 1.1, -B * 0.36, at + len / 2 - 0.6, B * 0.36, dark ? LIT : GLASS));
  // Funnel behind it, a black top
  const fa = at - len / 2 - 2.2;
  s.push(rect(fa - 2.2, -B * 0.14, fa + 1.6, B * 0.14, funnel));
  s.push(rect(fa - 2.2, -B * 0.06, fa - 1.2, B * 0.06, "#1a1c20"));
  if (dark) for (let b = -B * 0.3; b < B * 0.3; b += 1.6) s.push(rect(at - len * 0.2, b, at + len * 0.1, b + 0.5, LIT));
}

/** A cargo ship: container ship, tanker or bulk carrier, by its look; `big` for the largest. */
export function ship(look: number, big: boolean, dark: boolean, moving: boolean): Sprite {
  look %= 64;
  return memo(`ship|${look}|${big}|${dark}|${moving}`, () => {
    const type = (look >>> 2) % 3;
    const L = big ? 290 : type === 0 ? 180 : 160 + (look % 4) * 15;
    const B = big ? 46 : L / 6.5;
    const hull = ["#7a2620", "#22283a", "#2f4f7a", "#3a3d44"][look % 4];
    const s: Shape[] = moving ? wake(L, B) : [];
    const pts = hullPts(L, B);
    s.push(poly(pts, shade(hull, -0.3), true));
    s.push(poly(inset(pts, L, B, 0.9), hull));
    const deck = type === 1 ? "#6e3a2c" : type === 2 ? "#5d6168" : "#4a4e55";
    s.push(poly(inset(pts, L, B, 2.2), deck));
    // The forecastle and a mast near the bow
    s.push(rect(L * 0.36, -B * 0.25, L * 0.38, B * 0.25, "#d9a82a"));
    s.push(oval(L * 0.4, -1, L * 0.4 + 2, 1, "#e8c547"));
    if (type === 0) {
      // Bays of 40-foot boxes, rows across, each box its own colour
      const rows = Math.max(4, Math.floor((B - 5) / 2.6));
      for (let a = -L * 0.27; a < L * 0.34; a += 13.6) {
        const bay = Math.round(a);
        for (let r = 0; r < rows; r++) {
          const b = -((rows * 2.6) / 2) + r * 2.6;
          const hc = hash(bay + look * 31, r + 7);
          if ((hc & 15) === 0) continue; // a gap in the stack
          const col = CARGO[hc % CARGO.length];
          s.push(rect(a, b, a + 12.6, b + 2.4, dark ? shade(col, -0.4) : col));
          s.push(rect(a, b, a + 12.6, b + 0.35, shade(col, dark ? -0.55 : -0.2)));
        }
      }
    } else if (type === 1) {
      // A tanker's deck: the pipe run along the middle, the manifold across, a catwalk
      s.push(rect(-L * 0.34, -1.2, L * 0.38, 1.2, "#8a8f96"));
      s.push(rect(-L * 0.34, -0.4, L * 0.38, 0.4, "#b9bcc2"));
      s.push(rect(-2.5, -B * 0.42, 2.5, B * 0.42, "#8a8f96"));
      for (const a of [-L * 0.22, L * 0.15]) s.push(oval(a - 2.5, -2.5, a + 2.5, 2.5, "#c9c2b0"));
      s.push(rect(-L * 0.34, B * 0.18, L * 0.38, B * 0.18 + 0.8, "#c8502e"));
    } else {
      // A bulk carrier: big hatch covers in a row, deck cranes between them
      const hatch = look & 8 ? "#8a2f2a" : "#3a5a7a";
      const n = big ? 9 : 7;
      const span = (L * 0.66) / n;
      for (let k = 0; k < n; k++) {
        const a = -L * 0.3 + k * span;
        s.push(rect(a + 1.5, -B * 0.32, a + span - 1.5, B * 0.32, shade(hatch, -0.25)));
        s.push(rect(a + 2, -B * 0.3, a + span - 2, B * 0.3, hatch));
        s.push(rect(a + span / 2 - 0.4, -B * 0.3, a + span / 2 + 0.4, B * 0.3, shade(hatch, -0.15)));
        if (k % 2 === 1) {
          s.push(rect(a - 1.3, -1.3, a + 1.3, 1.3, "#e8c547"));
          s.push(rect(a - 0.4, -B * 0.38, a + 0.4, 0, "#d9a82a"));
        }
      }
    }
    bridge(s, -L * 0.37, Math.max(10, L * 0.07), B, look & 16 ? "#c8281e" : "#1f4fa0", dark);
    if (dark) {
      s.push(rect(L / 2 - 1.5, -0.6, L / 2, 0.6, LAMP));
      s.push(rect(-L / 2, -0.6, -L / 2 + 1, 0.6, LAMP));
    }
    return sprite(s);
  });
}

/**
 * A ferry, `L` × `B`: white decks stepping up, rows of windows along both sides (lit at night),
 * orange lifeboats in their davits, funnels in the line's colours.
 */
export function ferry(colours: [string, string, string], dark: boolean, moving: boolean, L = 60, B = 14): Sprite {
  return memo(`ferry|${colours.join()}|${dark}|${moving}|${L}`, () => {
    const [hull, upper, funnel] = colours;
    const s: Shape[] = moving ? wake(L, B, 0.8) : [];
    const pts = hullPts(L, B, 0.14);
    s.push(poly(pts, shade(hull, -0.35), true));
    s.push(poly(inset(pts, L, B, 0.5), hull));
    s.push(poly(inset(pts, L, B, 1.4), "#d9d6cf"));
    // The upper decks
    s.push(rect(-L * 0.42, -B * 0.4, L * 0.3, B * 0.4, upper));
    s.push(rect(-L * 0.4, -B * 0.32, L * 0.26, B * 0.32, shade(upper, 0.12)));
    // Windows along both sides
    const win = dark ? LIT : GLASS;
    for (let a = -L * 0.4; a < L * 0.28; a += 2.2) {
      s.push(rect(a, -B * 0.4, a + 1.4, -B * 0.34, win));
      s.push(rect(a, B * 0.34, a + 1.4, B * 0.4, win));
    }
    // Lifeboats down each side
    for (let a = -L * 0.3; a < L * 0.2; a += Math.max(5, L * 0.08)) {
      s.push(rect(a, -B * 0.46, a + 3.2, -B * 0.41, "#e8732a"));
      s.push(rect(a, B * 0.41, a + 3.2, B * 0.46, "#e8732a"));
    }
    // The bridge forward, its windows across, and the funnels aft
    s.push(rect(L * 0.24, -B * 0.44, L * 0.29, B * 0.44, WHITE));
    s.push(rect(L * 0.27, -B * 0.36, L * 0.29, B * 0.36, dark ? LIT : GLASS));
    for (const b of B > 18 ? [-B * 0.16, B * 0.16] : [0]) {
      s.push(oval(-L * 0.28, b - B * 0.1, -L * 0.18, b + B * 0.1, funnel));
      s.push(oval(-L * 0.26, b - B * 0.05, -L * 0.21, b + B * 0.05, "#1a1c20"));
    }
    // A sun deck at the stern
    s.push(rect(-L * 0.42, -B * 0.25, -L * 0.33, B * 0.25, "#4f7fa8"));
    if (dark) s.push(rect(L / 2 - 1.2, -0.5, L / 2, 0.5, LAMP));
    return sprite(s);
  });
}

/** A river barge: a long low hull, a hold of coal, sand or containers, the wheelhouse aft. */
export function barge(look: number, dark: boolean, moving: boolean, L = 85, B = 10): Sprite {
  look %= 16;
  return memo(`barge|${look}|${dark}|${moving}`, () => {
    const s: Shape[] = moving ? wake(L, B, 0.45) : [];
    const pts = hullPts(L, B, 0.06);
    s.push(poly(pts, "#1e2126", true));
    s.push(poly(inset(pts, L, B, 0.5), "#2e3238"));
    const cargo = look % 3;
    const h0 = -L * 0.36;
    const h1 = L * 0.44;
    if (cargo === 0) {
      for (let a = h0; a < h1 - 6; a += 6.4)
        for (const b of [-B * 0.35, -B * 0.05 + 0.2]) {
          const col = CARGO[hash(Math.round(a) + look, b > 0 ? 3 : 1) % CARGO.length];
          s.push(rect(a, b, a + 6, b + B * 0.28, dark ? shade(col, -0.4) : col));
        }
    } else {
      const load = cargo === 1 ? "#2b2b2e" : "#c9b27e";
      s.push(rect(h0, -B * 0.36, h1, B * 0.36, "#4a4036"));
      s.push(rect(h0 + 0.6, -B * 0.3, h1 - 0.6, B * 0.3, load));
      s.push(rect(h0 + 1, -0.3, h1 - 1, 0.3, shade(load, 0.25)));
    }
    // The wheelhouse and the skipper's car on deck
    s.push(rect(-L * 0.47, -B * 0.4, -L * 0.39, B * 0.4, WHITE));
    s.push(rect(-L * 0.41, -B * 0.34, -L * 0.39, B * 0.34, dark ? LIT : GLASS));
    s.push(rect(-L * 0.485, -B * 0.32, -L * 0.47, -B * 0.1, CARGO[(look >>> 2) % CARGO.length]));
    if (dark) s.push(rect(L / 2 - 1, -0.5, L / 2, 0.5, LAMP));
    return sprite(s);
  });
}

/** A canal tour boat: a long glass roof over the seats, a dark hull. */
export function canalBoat(dark: boolean, moving: boolean, L = 22, B = 4.4): Sprite {
  return memo(`canal|${dark}|${moving}`, () => {
    // (a canal is narrow: the wake must not spill over its banks)
    const s: Shape[] = moving ? wake(L, B, 0.3) : [];
    const pts = hullPts(L, B, 0.1);
    s.push(poly(pts, "#1e2126", true));
    s.push(poly(inset(pts, L, B, 0.25), "#3b4b5c"));
    s.push(rect(-L * 0.4, -B * 0.32, L * 0.32, B * 0.32, dark ? "#e8c46a" : "#8fb0c8"));
    for (let a = -L * 0.38; a < L * 0.3; a += 1.6) s.push(rect(a, -B * 0.32, a + 0.2, B * 0.32, "#3b4b5c"));
    return sprite(s);
  });
}

/** A yacht: a white hull, teak deck and cockpit, the mast and a sail filled by the wind. */
export function yacht(tack: 1 | -1, dark: boolean, moving: boolean, L = 10, B = 3.4): Sprite {
  return memo(`yacht|${tack}|${dark}|${moving}`, () => {
    const s: Shape[] = moving ? wake(L, B, 0.5) : [];
    s.push(
      poly([L / 2, 0, L * 0.1, -B / 2, -L / 2, -B * 0.4, -L / 2, B * 0.4, L * 0.1, B / 2], shade(WHITE, -0.2), true)
    );
    s.push(
      poly(
        [
          L / 2 - 0.4,
          0,
          L * 0.1,
          -B / 2 + 0.25,
          -L / 2 + 0.25,
          -B * 0.32,
          -L / 2 + 0.25,
          B * 0.32,
          L * 0.1,
          B / 2 - 0.25,
        ],
        WHITE
      )
    );
    s.push(rect(-L * 0.42, -B * 0.25, -L * 0.12, B * 0.25, "#b88a5a"));
    // The sail seen from above: a thin curved wedge from the mast out over the lee side
    s.push(
      poly(
        [
          L * 0.16,
          -tack * 0.15,
          L * 0.02,
          tack * B * 0.32,
          -L * 0.36,
          tack * B * 0.62,
          -L * 0.36,
          tack * B * 0.42,
          L * 0.02,
          tack * B * 0.1,
          L * 0.12,
          tack * 0.25,
        ],
        "#ffffff"
      )
    );
    s.push(rect(L * 0.1, -0.25, L * 0.18, 0.25, "#3a3d44"));
    if (dark) s.push(rect(L * 0.1, -0.25, L * 0.18, 0.25, LIT));
    return sprite(s);
  });
}

/** A car from above: body, roof, windscreen and rear window; lamps and beams at night. */
export function car(colour: string, dark: boolean, L = 4.5, B = 1.9): Sprite {
  return memo(`carv|${colour}|${dark}|${L}|${B}`, () => {
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(colour, -0.35), true),
      rect(-L / 2 + 0.15, -B / 2 + 0.12, L / 2 - 0.15, B / 2 - 0.12, colour),
      rect(-L * 0.2, -B / 2 + 0.25, L * 0.18, B / 2 - 0.25, shade(colour, 0.15)),
      rect(L * 0.18, -B / 2 + 0.2, L * 0.34, B / 2 - 0.2, GLASS),
      rect(-L * 0.38, -B / 2 + 0.25, -L * 0.25, B / 2 - 0.25, GLASS),
    ];
    if (dark) {
      s.push(
        poly(
          [L / 2, -B * 0.35, L / 2 + 14, -B * 1.6, L / 2 + 14, B * 1.6, L / 2, B * 0.35],
          "rgba(255,236,170,0.16)",
          false,
          true
        )
      );
      s.push(rect(L / 2 - 0.25, -B / 2 + 0.15, L / 2, -B / 2 + 0.5, LAMP));
      s.push(rect(L / 2 - 0.25, B / 2 - 0.5, L / 2, B / 2 - 0.15, LAMP));
      s.push(rect(-L / 2, -B / 2 + 0.15, -L / 2 + 0.25, -B / 2 + 0.5, "#ff3a2a"));
      s.push(rect(-L / 2, B / 2 - 0.5, -L / 2 + 0.25, B / 2 - 0.15, "#ff3a2a"));
    }
    return sprite(s);
  });
}

/**
 * A lift from above, hanging under its rope: a cable car's big cabin (`type` 0), a gondola's small
 * one (1) or a chair with its riders (2). `look` picks the cabin's colour and the riders' coats.
 */
export function cabin(type: number, look: number, dark: boolean): Sprite {
  const COATS = ["#c8281e", "#1f4fa0", "#f0c419", "#2a2c33", "#5c7a52", "#d94f8a"];
  const colour = type === 0 ? ["#d9a82a", "#c8281e"][look & 1] : ["#c8281e", "#e6e1d6", "#2f7d9a", "#2a2c33"][look & 3];
  return memo(`cabin|${type}|${colour}|${look % 6}|${dark}`, () => {
    if (type === 2) {
      // The seat across the rope's line, a rider or two in their coats
      const s: Shape[] = [rect(-0.5, -1.3, 0.5, 1.3, "#3a3d44", true)];
      for (let k = 0; k < 2; k++) {
        const b = -0.65 + k * 1.3;
        if (k && look & 8) continue;
        s.push(rect(-0.35, b - 0.4, 0.35, b + 0.4, COATS[(look + k * 3) % COATS.length]));
      }
      return sprite(s);
    }
    const L = type === 0 ? 9 : 2.6;
    const B = type === 0 ? 4 : 2.2;
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(colour, -0.35), true),
      rect(-L / 2 + 0.15, -B / 2 + 0.15, L / 2 - 0.15, B / 2 - 0.15, colour),
      // The roof's hanger onto the rope
      rect(-L * 0.12, -0.25, L * 0.12, 0.25, "#4a4c52"),
    ];
    if (dark) s.push(rect(-L / 2 + 0.3, -B / 2 + 0.3, -L * 0.2, B / 2 - 0.3, LAMP));
    return sprite(s);
  });
}

/** An airliner from above: fuselage, swept wings with their engines, tailplane, the tail's colour. */
export function plane(tail: string, dark: boolean, L = 45, S = 40): Sprite {
  return memo(`plane|${tail}|${dark}|${L}|${S}`, () => {
    const body = "#f7f5ef";
    const s: Shape[] = [
      // Wings
      poly([L * 0.06, -L * 0.05, -L * 0.12, -S / 2, -L * 0.22, -S / 2, -L * 0.12, -L * 0.05], shade(body, -0.06), true),
      poly([L * 0.06, L * 0.05, -L * 0.12, S / 2, -L * 0.22, S / 2, -L * 0.12, L * 0.05], shade(body, -0.06), true),
      // Engines under the wings
      rect(-L * 0.02, -S * 0.24, L * 0.07, -S * 0.17, "#8a8f96"),
      rect(-L * 0.02, S * 0.17, L * 0.07, S * 0.24, "#8a8f96"),
      // Tailplane
      poly(
        [
          -L * 0.38,
          -L * 0.04,
          -L * 0.47,
          -S * 0.18,
          -L * 0.5,
          -S * 0.18,
          -L * 0.5,
          S * 0.18,
          -L * 0.47,
          S * 0.18,
          -L * 0.38,
          L * 0.04,
        ],
        shade(body, -0.06),
        true
      ),
      // Fuselage, nose to tail, the fin in the airline's colour
      poly(
        [L / 2, 0, L * 0.44, -L * 0.05, -L * 0.46, -L * 0.04, -L / 2, 0, -L * 0.46, L * 0.04, L * 0.44, L * 0.05],
        body,
        true
      ),
      rect(-L / 2, -L * 0.015, -L * 0.36, L * 0.015, tail),
      rect(L * 0.42, -L * 0.03, L * 0.46, L * 0.03, GLASS),
    ];
    if (dark) {
      s.push(rect(-L * 0.2, -S / 2, -L * 0.16, -S / 2 + 0.8, "#ff3a2a"));
      s.push(rect(-L * 0.2, S / 2 - 0.8, -L * 0.16, S / 2, "#3aff6a"));
    }
    return sprite(s);
  });
}

/**
 * A helicopter from above (the rotor is drawn turning on top of it): cabin, tail boom, tail rotor,
 * skids; a police one in dark blue and white.
 */
export function heli(colour: string, dark: boolean): Sprite {
  return memo(`heli|${colour}|${dark}`, () => {
    const s: Shape[] = [
      // Skids either side
      rect(-1.6, -1.3, 1.8, -1.1, "#2a2c33", true),
      rect(-1.6, 1.1, 1.8, 1.3, "#2a2c33", true),
      // Cabin, a rounded nose of glass
      rect(-1.8, -0.9, 1.6, 0.9, shade(colour, -0.3), true),
      rect(-1.6, -0.75, 1.4, 0.75, colour),
      poly([1.4, -0.75, 2.4, -0.35, 2.4, 0.35, 1.4, 0.75], GLASS, true),
      rect(-0.6, -0.75, 0.4, 0.75, "#e6e8ec"),
      // Tail boom and its rotor
      rect(-6, -0.22, -1.8, 0.22, shade(colour, -0.15), true),
      rect(-6.3, -0.9, -5.9, 0.9, "#3a3d44"),
    ];
    if (dark) s.push(rect(2.2, -0.2, 2.5, 0.2, LAMP));
    return sprite(s);
  });
}

/** A van from above: a long roof over the load, the cab's windscreen ahead. */
export function van(colour: string, dark: boolean, L = 5.6, B = 2.1): Sprite {
  return memo(`van|${colour}|${dark}`, () => {
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(colour, -0.35), true),
      rect(-L / 2 + 0.12, -B / 2 + 0.12, L / 2 - 0.15, B / 2 - 0.12, colour),
      rect(L * 0.22, -B / 2 + 0.2, L * 0.36, B / 2 - 0.2, GLASS),
      rect(-L / 2 + 0.4, -B / 2 + 0.35, L * 0.15, B / 2 - 0.35, shade(colour, 0.12)),
    ];
    if (dark) {
      s.push(rect(L / 2 - 0.2, -B / 2 + 0.15, L / 2, -B / 2 + 0.5, LAMP));
      s.push(rect(L / 2 - 0.2, B / 2 - 0.5, L / 2, B / 2 - 0.15, LAMP));
    }
    return sprite(s);
  });
}

/** A taxi: a car with its roof sign. */
export function taxi(colour: string, sign: string, dark: boolean): Sprite {
  return memo(`taxi|${colour}|${sign}|${dark}`, () => {
    const base = car(colour, dark, 4.7, 1.9);
    return sprite([...base.shapes, rect(-0.35, -0.45, 0.15, 0.45, dark ? LAMP : sign)]);
  });
}

/**
 * An articulated lorry from above: the cab ahead with its windscreen, a gap, and the long trailer
 * (a box, or a curtain-sider with its ribs).
 */
export function truck(cab: string, trailer: string, ribs: boolean, dark: boolean, L = 16.5, B = 2.55): Sprite {
  return memo(`truck|${cab}|${trailer}|${ribs}|${dark}`, () => {
    const cabL = 2.4;
    const front = L / 2;
    const s: Shape[] = [
      // Cab
      rect(front - cabL, -B / 2 + 0.05, front, B / 2 - 0.05, shade(cab, -0.35), true),
      rect(front - cabL + 0.1, -B / 2 + 0.15, front - 0.1, B / 2 - 0.15, cab),
      rect(front - 0.55, -B / 2 + 0.25, front - 0.15, B / 2 - 0.25, GLASS),
      // Trailer
      rect(-L / 2, -B / 2, front - cabL - 0.4, B / 2, shade(trailer, -0.3), true),
      rect(-L / 2 + 0.1, -B / 2 + 0.1, front - cabL - 0.5, B / 2 - 0.1, trailer),
    ];
    if (ribs)
      for (let a = -L / 2 + 1.2; a < front - cabL - 1; a += 1.4)
        s.push(rect(a, -B / 2 + 0.1, a + 0.15, B / 2 - 0.1, shade(trailer, -0.12)));
    if (dark) {
      s.push(rect(front - 0.2, -B / 2 + 0.2, front, -B / 2 + 0.55, LAMP));
      s.push(rect(front - 0.2, B / 2 - 0.55, front, B / 2 - 0.2, LAMP));
      s.push(rect(-L / 2, -B / 2 + 0.1, -L / 2 + 0.2, B / 2 - 0.1, "#ff3a2a"));
    }
    return sprite(s);
  });
}

/**
 * A lorry of another kind than the box trailer: a tanker (1), a container on its chassis (2), a
 * flatbed with its load strapped down (3), a tipper full of sand or gravel (4).
 */
export function lorry(cab: string, body: string, kind: number, dark: boolean, L = 16.5, B = 2.55): Sprite {
  return memo(`lorry|${cab}|${body}|${kind}|${dark}`, () => {
    const cabL = 2.4;
    const front = L / 2;
    const back = kind === 4 ? front - 8.5 : -L / 2;
    const s: Shape[] = [
      rect(front - cabL, -B / 2 + 0.05, front, B / 2 - 0.05, shade(cab, -0.35), true),
      rect(front - cabL + 0.1, -B / 2 + 0.15, front - 0.1, B / 2 - 0.15, cab),
      rect(front - 0.55, -B / 2 + 0.25, front - 0.15, B / 2 - 0.25, GLASS),
      // The chassis under the load
      rect(back, -B / 2 + 0.3, front - cabL - 0.3, B / 2 - 0.3, "#2a2c33", true),
    ];
    const a0 = back + 0.1;
    const a1 = front - cabL - 0.45;
    if (kind === 1) {
      // A long round tank: lit along its top, darker down its sides, a walkway on top
      s.push(rect(a0, -B / 2 + 0.1, a1, B / 2 - 0.1, shade(body, -0.35), true));
      s.push(rect(a0 + 0.1, -B / 2 + 0.35, a1 - 0.1, B / 2 - 0.35, body));
      s.push(rect(a0 + 0.1, -0.35, a1 - 0.1, 0.05, shade(body, 0.25)));
      s.push(rect(a0 + 1, 0.15, a1 - 1, 0.3, "#5a5e66"));
    } else if (kind === 2) {
      // A container: its roof ridged across
      s.push(rect(a0, -B / 2, a1, B / 2, shade(body, -0.3), true));
      s.push(rect(a0 + 0.1, -B / 2 + 0.1, a1 - 0.1, B / 2 - 0.1, body));
      for (let a = a0 + 0.5; a < a1 - 0.3; a += 0.6)
        s.push(rect(a, -B / 2 + 0.1, a + 0.12, B / 2 - 0.1, shade(body, -0.15)));
    } else if (kind === 3) {
      // A flatbed: planks or pipes in bundles, strapped every couple of metres
      s.push(rect(a0, -B / 2 + 0.05, a1, B / 2 - 0.05, "#6a5a48", true));
      for (let b = -B / 2 + 0.25; b < B / 2 - 0.2; b += 0.45) s.push(rect(a0 + 0.4, b, a1 - 0.6, b + 0.32, body));
      for (let a = a0 + 1.5; a < a1 - 0.5; a += 2.4) s.push(rect(a, -B / 2 + 0.05, a + 0.12, B / 2 - 0.05, "#e8862a"));
    } else {
      // A tipper: a steel box heaped with sand or gravel
      s.push(rect(a0, -B / 2 + 0.05, a1, B / 2 - 0.05, shade(cab, -0.25), true));
      s.push(rect(a0 + 0.25, -B / 2 + 0.3, a1 - 0.25, B / 2 - 0.3, body));
      s.push(rect(a0 + 1, -0.4, a1 - 1.2, 0.3, shade(body, 0.15)));
    }
    if (dark) {
      s.push(rect(front - 0.2, -B / 2 + 0.2, front, -B / 2 + 0.55, LAMP));
      s.push(rect(front - 0.2, B / 2 - 0.55, front, B / 2 - 0.2, LAMP));
      s.push(rect(back, -B / 2 + 0.2, back + 0.2, B / 2 - 0.2, "#ff3a2a"));
    }
    return sprite(s);
  });
}

/** A farm tractor from above: the bonnet and cab, big back wheels, a trailer behind now and then. */
export function tractor(colour: string, trailer: boolean, dark: boolean): Sprite {
  return memo(`tractor|${colour}|${trailer}|${dark}`, () => {
    const s: Shape[] = [
      // Big rear tyres, small front ones
      rect(-1.6, -1.15, -0.3, -0.7, "#1e1f22", true),
      rect(-1.6, 0.7, -0.3, 1.15, "#1e1f22", true),
      rect(1.0, -0.95, 1.6, -0.65, "#1e1f22", true),
      rect(1.0, 0.65, 1.6, 0.95, "#1e1f22", true),
      // Bonnet and cab
      rect(-1.4, -0.65, 2.0, 0.65, shade(colour, -0.35), true),
      rect(0.1, -0.5, 1.9, 0.5, colour),
      rect(-1.3, -0.6, 0.1, 0.6, shade(colour, 0.1)),
      rect(-1.1, -0.45, -0.1, 0.45, GLASS),
    ];
    if (trailer) {
      s.push(rect(-6.2, -1.1, -2.1, 1.1, "#6a4a2e", true));
      s.push(rect(-6.0, -0.9, -2.3, 0.9, "#c9a85a"));
      s.push(rect(-2.1, -0.08, -1.6, 0.08, "#2a2c33"));
    }
    if (dark) s.push(rect(1.9, -0.45, 2.05, 0.45, LAMP));
    return sprite(s);
  });
}

/**
 * A bus from above: a long roof with its vents, a stripe along the side, the windscreen ahead; a
 * double-decker's upper deck windows round the roof.
 */
export function bus(colour: string, stripe: string, double: boolean, dark: boolean, L = 12, B = 2.55): Sprite {
  return memo(`bus|${colour}|${stripe}|${double}|${dark}`, () => {
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(colour, -0.35), true),
      rect(-L / 2 + 0.12, -B / 2 + 0.12, L / 2 - 0.12, B / 2 - 0.12, colour),
      rect(-L / 2 + 0.4, B / 2 - 0.32, L / 2 - 0.4, B / 2 - 0.12, stripe),
      rect(L / 2 - 0.6, -B / 2 + 0.2, L / 2 - 0.12, B / 2 - 0.2, GLASS),
      rect(-L * 0.1, -0.4, L * 0.1, 0.4, shade(colour, -0.15)),
    ];
    if (double) {
      // The upper deck's windows all round
      s.push(rect(-L / 2 + 0.5, -B / 2 + 0.15, L / 2 - 0.8, -B / 2 + 0.35, dark ? LAMP : GLASS));
      s.push(rect(-L / 2 + 0.5, B / 2 - 0.55, L / 2 - 0.8, B / 2 - 0.35, dark ? LAMP : GLASS));
    } else if (dark) s.push(rect(-L / 2 + 0.5, -B / 2 + 0.15, L / 2 - 0.8, -B / 2 + 0.3, LAMP));
    if (dark) {
      s.push(rect(L / 2 - 0.2, -B / 2 + 0.2, L / 2, -B / 2 + 0.55, LAMP));
      s.push(rect(L / 2 - 0.2, B / 2 - 0.55, L / 2, B / 2 - 0.2, LAMP));
    }
    return sprite(s);
  });
}

/** A blue light bar, lit on one side or the other as it flashes. */
const beacons = (a: number, B: number, flash: boolean): Shape[] => [
  rect(a - 0.25, -B * 0.4, a + 0.25, -0.05, flash ? "#5aa8ff" : "#1c3c8a"),
  rect(a - 0.25, 0.05, a + 0.25, B * 0.4, flash ? "#1c3c8a" : "#5aa8ff"),
];

/**
 * A two-wheeler from above with its rider: a scooter or motorbike (`motor`), or a bicycle. The
 * rider's shoulders in `shirt`, a helmet (or bare head, `head`) over them.
 */
export function rider(motor: boolean, colour: string, shirt: string, head: string, dark: boolean): Sprite {
  return memo(`rider|${motor}|${colour}|${shirt}|${head}|${dark}`, () => {
    const L = motor ? 2.1 : 1.8;
    const s: Shape[] = motor
      ? [
          rect(-L / 2, -0.32, L / 2, 0.32, shade(colour, -0.35), true),
          rect(-L / 2 + 0.1, -0.24, L / 2 - 0.25, 0.24, colour),
          rect(L / 2 - 0.35, -0.38, L / 2 - 0.2, 0.38, "#2a2c30"),
        ]
      : [
          rect(-L / 2, -0.06, L / 2, 0.06, "#2a2c30", true),
          rect(L / 2 - 0.45, -0.3, L / 2 - 0.35, 0.3, "#2a2c30"),
          rect(-0.15, -0.12, 0.25, 0.12, colour),
        ];
    // The rider: shoulders across, the head on top
    s.push(oval(-0.45, -0.36, 0.15, 0.36, shirt, true));
    s.push(oval(-0.3, -0.17, 0.05, 0.17, head));
    if (dark && motor) s.push(rect(L / 2 - 0.15, -0.12, L / 2, 0.12, LAMP));
    return sprite(s);
  });
}

/** A three-wheeler: a rounded nose, a canopy over the back seat, the driver under its front. */
export function rickshaw(body: string, canopy: string, dark: boolean): Sprite {
  return memo(`rick|${body}|${canopy}|${dark}`, () => {
    const L = 2.8;
    const B = 1.4;
    const s: Shape[] = [
      poly(
        [L / 2, -0.3, L / 2 - 0.5, -B / 2, -L / 2, -B / 2, -L / 2, B / 2, L / 2 - 0.5, B / 2, L / 2, 0.3],
        shade(body, -0.35),
        true
      ),
      poly(
        [
          L / 2 - 0.1,
          -0.25,
          L / 2 - 0.55,
          -B / 2 + 0.1,
          -L / 2 + 0.1,
          -B / 2 + 0.1,
          -L / 2 + 0.1,
          B / 2 - 0.1,
          L / 2 - 0.55,
          B / 2 - 0.1,
          L / 2 - 0.1,
          0.25,
        ],
        body
      ),
      rect(-L / 2 + 0.1, -B / 2 + 0.08, L * 0.12, B / 2 - 0.08, canopy),
      rect(L * 0.12, -B / 2 + 0.25, L * 0.22, B / 2 - 0.25, GLASS),
    ];
    if (dark) s.push(rect(L / 2 - 0.15, -0.12, L / 2, 0.12, LAMP));
    return sprite(s);
  });
}

/**
 * A shared minibus: a van with roof rails and luggage, a band along its side; `chrome` for a
 * Philippine-style jeep with its long bonnet.
 */
export function minibus(body: string, band: string, look: number, dark: boolean): Sprite {
  const bags = ["#8a5a3a", "#2f6fa8", "#c8452f", "#e9c64a"];
  return memo(`mini|${body}|${band}|${look & 7}|${dark}`, () => {
    const L = 5.4;
    const B = 2;
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(body, -0.35), true),
      rect(-L / 2 + 0.12, -B / 2 + 0.12, L / 2 - 0.12, B / 2 - 0.12, body),
      rect(-L / 2 + 0.2, B / 2 - 0.35, L / 2 - 0.3, B / 2 - 0.15, band),
      rect(-L / 2 + 0.2, -B / 2 + 0.15, L / 2 - 0.3, -B / 2 + 0.35, band),
      rect(L * 0.28, -B / 2 + 0.2, L * 0.4, B / 2 - 0.2, GLASS),
      // Roof rails, a bag or two on the rack
      rect(-L * 0.35, -B / 2 + 0.45, L * 0.2, -B / 2 + 0.55, "#4a4c52"),
      rect(-L * 0.35, B / 2 - 0.55, L * 0.2, B / 2 - 0.45, "#4a4c52"),
    ];
    if (look & 1) s.push(rect(-L * 0.3, -0.35, -L * 0.05, 0.3, bags[(look >> 1) & 3]));
    if (look & 2) s.push(rect(0, -0.25, L * 0.15, 0.35, bags[(look >> 3) & 3]));
    if (dark) {
      s.push(rect(L / 2 - 0.2, -B / 2 + 0.15, L / 2, -B / 2 + 0.5, LAMP));
      s.push(rect(L / 2 - 0.2, B / 2 - 0.5, L / 2, B / 2 - 0.15, LAMP));
    }
    return sprite(s);
  });
}

/**
 * A fire engine from above: the cab with its light bar, the pump body behind with its lockers,
 * the ladder along the roof.
 */
export function fireEngine(colour: string, flash: boolean, dark: boolean): Sprite {
  return memo(`fire|${colour}|${flash}|${dark}`, () => {
    const L = 9.5;
    const B = 2.5;
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(colour, -0.4), true),
      rect(-L / 2 + 0.12, -B / 2 + 0.12, L / 2 - 0.12, B / 2 - 0.12, colour),
      rect(L / 2 - 0.55, -B / 2 + 0.2, L / 2 - 0.15, B / 2 - 0.2, GLASS),
      // The ladder: two rails and its rungs
      rect(-L / 2 + 0.3, -0.55, L / 2 - 2.6, -0.45, "#d8dade"),
      rect(-L / 2 + 0.3, 0.45, L / 2 - 2.6, 0.55, "#d8dade"),
      // Lockers down each side
      rect(-L / 2 + 0.4, -B / 2 + 0.12, L / 2 - 2.8, -B / 2 + 0.3, shade(colour, -0.18)),
      rect(-L / 2 + 0.4, B / 2 - 0.3, L / 2 - 2.8, B / 2 - 0.12, shade(colour, -0.18)),
      ...beacons(L / 2 - 1.1, B, flash),
    ];
    for (let a = -L / 2 + 0.6; a < L / 2 - 2.6; a += 0.6) s.push(rect(a, -0.45, a + 0.1, 0.45, "#b9bcc2"));
    if (dark) {
      s.push(rect(L / 2 - 0.2, -B / 2 + 0.2, L / 2, -B / 2 + 0.55, LAMP));
      s.push(rect(L / 2 - 0.2, B / 2 - 0.55, L / 2, B / 2 - 0.2, LAMP));
    }
    return sprite(s);
  });
}

/**
 * A bin lorry from above: the cab up front, the compactor body ribbed down its length, the dark
 * hopper at the back, amber lights on the cab roof (turning when `flash`).
 */
export function refuseTruck(body: string, flash: boolean, dark: boolean): Sprite {
  return memo(`refuse|${body}|${flash}|${dark}`, () => {
    const L = 9.2;
    const B = 2.5;
    const cab = L / 2 - 2.1;
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(body, -0.4), true),
      // The compactor body, ribbed
      rect(-L / 2 + 0.9, -B / 2 + 0.12, cab - 0.15, B / 2 - 0.12, body),
      // The hopper at the back, where the bins are tipped
      rect(-L / 2 + 0.1, -B / 2 + 0.2, -L / 2 + 0.9, B / 2 - 0.2, "#3a3d44"),
      // The cab, white, with its windscreen
      rect(cab, -B / 2 + 0.12, L / 2 - 0.12, B / 2 - 0.12, "#eef0ec"),
      rect(L / 2 - 0.55, -B / 2 + 0.25, L / 2 - 0.15, B / 2 - 0.25, GLASS),
      rect(cab + 0.5, -0.5, cab + 0.8, -0.2, flash ? "#ffb02e" : "#a8641c"),
      rect(cab + 0.5, 0.2, cab + 0.8, 0.5, flash ? "#a8641c" : "#ffb02e"),
    ];
    for (let a = -L / 2 + 1.3; a < cab - 0.4; a += 0.9)
      s.push(rect(a, -B / 2 + 0.12, a + 0.12, B / 2 - 0.12, shade(body, -0.2)));
    if (dark) {
      s.push(rect(L / 2 - 0.2, -B / 2 + 0.2, L / 2, -B / 2 + 0.55, LAMP));
      s.push(rect(L / 2 - 0.2, B / 2 - 0.55, L / 2, B / 2 - 0.2, LAMP));
    }
    return sprite(s);
  });
}

/** A police car from above: its body, a stripe down each side, the light bar across the roof. */
export function policeCar(body: string, stripe: string, flash: boolean, lit: boolean, dark: boolean): Sprite {
  return memo(`police|${body}|${stripe}|${flash}|${lit}|${dark}`, () => {
    const L = 4.8;
    const B = 1.9;
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(body, -0.4), true),
      rect(-L / 2 + 0.1, -B / 2 + 0.1, L / 2 - 0.1, B / 2 - 0.1, body),
      rect(-L / 2 + 0.3, -B / 2 + 0.1, L / 2 - 0.4, -B / 2 + 0.28, stripe),
      rect(-L / 2 + 0.3, B / 2 - 0.28, L / 2 - 0.4, B / 2 - 0.1, stripe),
      // Windscreen and rear window
      rect(L * 0.12, -B / 2 + 0.25, L * 0.28, B / 2 - 0.25, GLASS),
      rect(-L * 0.36, -B / 2 + 0.3, -L * 0.26, B / 2 - 0.3, GLASS),
      // The light bar: dark when off, the blue lights turning when out on a call
      rect(-0.15, -B / 2 + 0.25, 0.15, 0, lit && flash ? "#5aa8ff" : lit ? "#1f3f9a" : "#2b3946"),
      rect(-0.15, 0, 0.15, B / 2 - 0.25, lit && !flash ? "#5aa8ff" : lit ? "#1f3f9a" : "#2b3946"),
    ];
    if (dark) {
      s.push(rect(L / 2 - 0.2, -B / 2 + 0.15, L / 2, -B / 2 + 0.45, LAMP));
      s.push(rect(L / 2 - 0.2, B / 2 - 0.45, L / 2, B / 2 - 0.15, LAMP));
    }
    return sprite(s);
  });
}

/** An ambulance from above: a box van in its body colour, a stripe along it, its light bar and a cross. */
export function ambulance(body: string, stripe: string, flash: boolean, dark: boolean): Sprite {
  return memo(`amb|${body}|${stripe}|${flash}|${dark}`, () => {
    const L = 6.2;
    const B = 2.2;
    const s: Shape[] = [
      rect(-L / 2, -B / 2, L / 2, B / 2, shade(body, -0.35), true),
      rect(-L / 2 + 0.12, -B / 2 + 0.12, L / 2 - 0.12, B / 2 - 0.12, body),
      rect(-L / 2 + 0.2, -B / 2 + 0.12, L / 2 - 0.3, -B / 2 + 0.32, stripe),
      rect(-L / 2 + 0.2, B / 2 - 0.32, L / 2 - 0.3, B / 2 - 0.12, stripe),
      rect(L * 0.3, -B / 2 + 0.2, L * 0.42, B / 2 - 0.2, GLASS),
      // A blue cross on the roof
      rect(-L * 0.22, -0.12, L * 0.02, 0.12, "#2f5fb8"),
      rect(-L * 0.16, -0.38, -L * 0.04, 0.38, "#2f5fb8"),
      ...beacons(L * 0.22, B, flash),
    ];
    if (dark) {
      s.push(rect(L / 2 - 0.2, -B / 2 + 0.15, L / 2, -B / 2 + 0.5, LAMP));
      s.push(rect(L / 2 - 0.2, B / 2 - 0.5, L / 2, B / 2 - 0.15, LAMP));
    }
    return sprite(s);
  });
}

/** What a person is dressed for: everyday clothes, or a job's (office, school, hospital, fire, police). */
export const ROLE = { Folk: 0, Office: 1, Pupil: 2, Nurse: 3, Fire: 4, Police: 5, Shopper: 6, Cook: 7 } as const;
const SKIN = ["#f3d6bd", "#e6bb95", "#cf9b6e", "#a8724a", "#7c4f31", "#553522"];
const SHIRTS = [
  "#c8281e",
  "#1f4fa0",
  "#f0c419",
  "#2a2c33",
  "#e6e1d6",
  "#5c7a52",
  "#d94f8a",
  "#e8913a",
  "#6a4c93",
  "#2f9a9a",
];
const HAIRS = ["#2a1f18", "#5a3a22", "#c89a4a", "#1a1a1e", "#8a8f96", "#8a3a22"];
const LEGS = ["#2a3a5c", "#3a3d44", "#5c4a3a", "#b8ad94", "#1f2a44"];
const BAGS = ["#8a5a3a", "#c8452f", "#2f6fa8", "#e9c64a", "#f1eee6", "#3f8a54"];

/**
 * A person from above, about life size (half a metre across the shoulders): head and hair (a hat,
 * a helmet or a cap for some jobs), shoulders in their shirt, arms swinging and legs stepping
 * (`step` 0 – 3 through a stride), shoes; a backpack, shopping bag or briefcase by `look` and role.
 * Children (`Pupil`) are smaller.
 */
/** A person's shirt, hair (or hat) and trousers, by `look` and the job's clothes. */
export function personColours(look: number, role: number): [string, string, string] {
  const v = look & 255;
  let shirt = SHIRTS[(v >>> 1) % SHIRTS.length];
  let legs = LEGS[(v >>> 3) % LEGS.length];
  let head = HAIRS[(v >>> 2) % HAIRS.length];
  if (role === ROLE.Office) {
    shirt = ["#2a2c33", "#3a4256", "#5a5e66", "#e9e6de"][v & 3];
    legs = shirt === "#e9e6de" ? "#2a2c33" : shirt;
  } else if (role === ROLE.Pupil) {
    shirt = ["#1f3a6a", "#7a1f2a", "#2f5a3a", "#e9e6de"][(v >> 4) & 3];
    legs = "#2a2c33";
  } else if (role === ROLE.Nurse) {
    shirt = ["#e9eef0", "#5fb4c0", "#2f7f9a"][v % 3];
    legs = shirt;
  } else if (role === ROLE.Fire) [shirt, legs, head] = ["#2a2c33", "#2a2c33", "#f0c419"];
  else if (role === ROLE.Police) [shirt, legs, head] = ["#1f2a44", "#1f2a44", "#141a2a"];
  else if (role === ROLE.Cook) [shirt, head] = ["#f4f1ea", "#f4f1ea"];
  return [shirt, head, legs];
}

/** How a person looks as a little figure: skin, hair or hat, clothes, what they carry. */
export interface Figure {
  skin: string;
  hair: string;
  shirt: string;
  legs: string;
  shoes: string;
  /** A helmet, cap or chef's hat (null: their hair). */
  hat: string | null;
  tall: boolean;
  /** Reflective stripes on a jacket. */
  trim: string | null;
  /** 0 nothing, 1 backpack, 2 bag in hand, 3 briefcase. */
  carry: number;
  bag: string;
  child: boolean;
}

/** The figure for `look` dressed for `role`. */
export function figureOf(look: number, role: number): Figure {
  const v = look & 1023;
  const [shirt, , legs] = personColours(look, role);
  const hat = role === ROLE.Fire ? "#f0c419" : role === ROLE.Police ? "#141a2a" : role === ROLE.Cook ? "#f4f1ea" : null;
  return {
    skin: SKIN[v % SKIN.length],
    hair: HAIRS[(v >>> 2) % HAIRS.length],
    shirt,
    legs,
    shoes: ["#1a1a1e", "#3a2a1e", "#e9e6de", "#6a4a32"][(v >> 6) & 3],
    hat,
    tall: role === ROLE.Cook,
    trim: role === ROLE.Fire || role === ROLE.Police ? "#e9ff5a" : null,
    carry:
      role === ROLE.Pupil
        ? 1
        : role === ROLE.Shopper
          ? 2
          : role === ROLE.Office
            ? (v >> 5) & 1
              ? 3
              : 0
            : role === ROLE.Folk && (v >> 7) & 1
              ? 1 + ((v >> 5) & 1)
              : 0,
    bag: BAGS[(v >>> 3) % BAGS.length],
    child: role === ROLE.Pupil || (role === ROLE.Folk && (v & 15) === 0),
  };
}

const FIG_SHADOW = "rgba(10,12,20,0.28)";

/**
 * A person as a little standing figure (seen from the side, front or back by which way they head
 * on screen), feet at (x, y), `q` device pixels a figure pixel: head and face, shirt and arms with
 * hands swinging, trousers, shoes stepping (`step` 0 – 3 through a stride, −1 standing), their bag
 * or backpack, a job's hat; a shadow at their feet. About nine figure pixels tall (seven a child).
 */
export function drawFigure(
  put: PutPx,
  x: number,
  y: number,
  q: number,
  dx: number,
  dy: number,
  f: Figure,
  step: number,
  outline = false,
  aim = false
) {
  const side = Math.abs(dx) >= Math.abs(dy) * 0.7;
  const m = dx < 0 ? -1 : 1;
  const front = !side && dy > 0;
  const P = (c: number, r: number, col: string) => put(x + (side ? c * m : c) * q, y + r * q, col, outline, q);
  const walking = step >= 0;
  const open = walking && (step & 1) === 0;
  const swing = !walking ? 0 : step === 0 ? 1 : step === 2 ? -1 : 0;
  // A child is a row shorter in the body
  const k = f.child ? 1 : 0;
  const top = -8 + k;
  // Shadow under the feet
  for (const c of [-1, 0, 1]) put(x + c * q, y, FIG_SHADOW, false, q);
  // Legs and shoes
  if (side) {
    P(0, -3, f.legs);
    if (open) {
      P(-1, -2, f.legs);
      P(1, -2, f.legs);
      P(-1, -1, f.shoes);
      P(1, -1, f.shoes);
    } else {
      P(0, -2, f.legs);
      P(0, -1, f.shoes);
      P(1, -1, f.shoes);
    }
  } else {
    P(-1, -3, f.legs);
    P(0, -3, f.legs);
    P(1, -3, f.legs);
    // Mid-stride one foot is lifted
    const lift = walking ? (step & 2 ? -1 : 1) : 0;
    P(-1, -2, f.legs);
    P(1, -2, f.legs);
    P(-1, lift === -1 ? -2 : -1, f.shoes);
    P(1, lift === 1 ? -2 : -1, f.shoes);
  }
  // Body: shirt, a stripe on a jacket
  for (let r = top + 2; r <= -4; r++) for (const c of [-1, 0, 1]) P(c, r, f.trim && r === top + 3 ? f.trim : f.shirt);
  // Backpack: behind (to the side, or over the back seen from behind)
  if (f.carry === 1) {
    if (side) for (let r = top + 2; r <= -4; r++) P(-2, r, f.bag);
    else if (!front) for (let r = top + 2; r <= -5; r++) for (const c of [-1, 0, 1]) P(c, r, f.bag);
  }
  // Arms and hands, swinging against the stride
  if (side) {
    const hand = aim ? 2 : swing;
    if (aim) {
      P(1, top + 3, f.shirt);
      P(2, top + 3, f.skin);
      P(3, top + 3, "#1a1a1e");
    } else {
      P(0, top + 3, shade(f.shirt, -0.2));
      P(hand, -4, f.skin);
      if (f.carry === 2) P(hand, -3, f.bag);
      if (f.carry === 3) P(hand, -3, "#3a2a1e");
    }
  } else {
    for (const c of [-2, 2]) {
      const up = walking && (c < 0 ? swing > 0 : swing < 0) ? 1 : 0;
      P(c, top + 2, f.shirt);
      P(c, top + 3 - up, f.shirt);
      P(c, top + 4 - up, f.skin);
      if (c === 2 && f.carry >= 2) P(c, top + 5 - up, f.carry === 2 ? f.bag : "#3a2a1e");
    }
  }
  // Head: hair (or hat) on top, the face toward the way they look
  const hairTop = f.hat ?? f.hair;
  P(-1, top, hairTop);
  P(0, top, hairTop);
  P(1, top, hairTop);
  if (f.hat && f.tall) {
    P(0, top - 1, f.hat);
    P(-1, top - 1, f.hat);
  }
  if (f.hat === "#f0c419") {
    // A fire helmet's brim
    P(-2, top + 1, f.hat);
    P(2, top + 1, f.hat);
  }
  if (side) {
    P(-1, top + 1, f.hair);
    P(0, top + 1, f.skin);
    P(1, top + 1, f.skin);
    if (f.hat === "#141a2a") P(2, top, f.hat); // a cap's peak
  } else if (front) {
    P(-1, top + 1, f.skin);
    P(0, top + 1, f.skin);
    P(1, top + 1, f.skin);
  } else {
    P(-1, top + 1, f.hair);
    P(0, top + 1, f.hair);
    P(1, top + 1, f.hair);
  }
}
