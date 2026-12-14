/**
 * The map's own bitmap font: capitals 7 pixels tall, x-height 5, descenders 2. Accented letters are
 * built from a base glyph plus a mark (after Unicode NFD decomposition), so every European name
 * renders: ä, å, č, ď, ė, ę, ğ, ī, ķ, ł, ő, ș, ț, ž and the rest.
 *
 * Glyph rows are listed from the cap line down; "#" is ink. Lower-case letters without an
 * ascender start with two blank rows.
 */

const RAW: Record<string, string> = {
  A: ".##.|#..#|#..#|####|#..#|#..#|#..#",
  B: "###.|#..#|#..#|###.|#..#|#..#|###.",
  C: ".##.|#..#|#...|#...|#...|#..#|.##.",
  D: "###.|#..#|#..#|#..#|#..#|#..#|###.",
  E: "####|#...|#...|###.|#...|#...|####",
  F: "####|#...|#...|###.|#...|#...|#...",
  G: ".##.|#..#|#...|#.##|#..#|#..#|.###",
  H: "#..#|#..#|#..#|####|#..#|#..#|#..#",
  I: "###|.#.|.#.|.#.|.#.|.#.|###",
  J: "..##|...#|...#|...#|#..#|#..#|.##.",
  K: "#..#|#..#|#.#.|##..|#.#.|#..#|#..#",
  L: "#...|#...|#...|#...|#...|#...|####",
  M: "#...#|##.##|#.#.#|#.#.#|#...#|#...#|#...#",
  N: "#..#|##.#|##.#|#.##|#.##|#..#|#..#",
  O: ".##.|#..#|#..#|#..#|#..#|#..#|.##.",
  P: "###.|#..#|#..#|###.|#...|#...|#...",
  Q: ".##.|#..#|#..#|#..#|#..#|#.#.|.#.#",
  R: "###.|#..#|#..#|###.|#.#.|#..#|#..#",
  S: ".###|#...|#...|.##.|...#|...#|###.",
  T: "#####|..#..|..#..|..#..|..#..|..#..|..#..",
  U: "#..#|#..#|#..#|#..#|#..#|#..#|.##.",
  V: "#...#|#...#|#...#|#...#|.#.#.|.#.#.|..#..",
  W: "#...#|#...#|#...#|#.#.#|#.#.#|##.##|#...#",
  X: "#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#",
  Y: "#...#|#...#|.#.#.|..#..|..#..|..#..|..#..",
  Z: "####|...#|..#.|..#.|.#..|#...|####",
  Æ: ".####|#.#..|#.#..|#####|#.#..|#.#..|#.###",
  Œ: ".####|#.#..|#.#..|#.###|#.#..|#.#..|.####",
  a: "|..|.##.|...#|.###|#..#|.###",
  b: "#...|#...|###.|#..#|#..#|#..#|###.",
  c: "|..|.###|#...|#...|#...|.###",
  d: "...#|...#|.###|#..#|#..#|#..#|.###",
  e: "|..|.##.|#..#|####|#...|.###",
  f: ".##|.#.|###|.#.|.#.|.#.|.#.",
  g: "|..|.###|#..#|#..#|#..#|.###|...#|.##.",
  h: "#...|#...|###.|#..#|#..#|#..#|#..#",
  i: "#|.|#|#|#|#|#",
  ı: ".|.|#|#|#|#|#",
  j: ".#|..|.#|.#|.#|.#|.#|.#|#.",
  ȷ: "..|..|.#|.#|.#|.#|.#|.#|#.",
  k: "#...|#...|#..#|#.#.|##..|#.#.|#..#",
  l: "#.|#.|#.|#.|#.|#.|.#",
  m: "|..|####.|#.#.#|#.#.#|#.#.#|#.#.#",
  n: "|..|###.|#..#|#..#|#..#|#..#",
  o: "|..|.##.|#..#|#..#|#..#|.##.",
  p: "|..|###.|#..#|#..#|#..#|###.|#...|#...",
  q: "|..|.###|#..#|#..#|#..#|.###|...#|...#",
  r: "|..|#.##|##..|#...|#...|#...",
  s: "|..|.###|#...|.##.|...#|###.",
  t: ".#.|.#.|###|.#.|.#.|.#.|..#",
  u: "|..|#..#|#..#|#..#|#..#|.###",
  v: "|..|#...#|#...#|.#.#.|.#.#.|..#..",
  w: "|..|#...#|#...#|#.#.#|#.#.#|.#.#.",
  x: "|..|#..#|#..#|.##.|#..#|#..#",
  y: "|..|#..#|#..#|#..#|#..#|.###|...#|.##.",
  z: "|..|####|..#.|.#..|#...|####",
  ß: ".##.|#..#|#.#.|#.#.|#..#|#..#|#.#.",
  æ: "|..|##.#.|..#.#|.####|#.#..|.#.##",
  œ: "|..|.#.#.|#.#.#|#.###|#.#..|.#.##",
  "0": ".##.|#..#|#..#|#..#|#..#|#..#|.##.",
  Ø: ".##.|#..#|#.##|#.##|##.#|#..#|.##.",
  ø: "|..|.##.|#.##|##.#|#..#|.##.",
  "1": ".#.|##.|.#.|.#.|.#.|.#.|###",
  "2": ".##.|#..#|...#|..#.|.#..|#...|####",
  "3": "###.|...#|...#|.##.|...#|...#|###.",
  "4": "#..#|#..#|#..#|####|...#|...#|...#",
  "5": "####|#...|###.|...#|...#|#..#|.##.",
  "6": ".##.|#...|#...|###.|#..#|#..#|.##.",
  "7": "####|...#|..#.|..#.|.#..|.#..|.#..",
  "8": ".##.|#..#|#..#|.##.|#..#|#..#|.##.",
  "9": ".##.|#..#|#..#|.###|...#|...#|.##.",
  " ": "..|..",
  "-": "...|...|...|###",
  ".": ".|.|.|.|.|.|#",
  ",": "..|..|..|..|..|..|.#|#.",
  ":": ".|.|#|.|.|#|.",
  "'": "#|#",
  "’": "#|#",
  "(": ".#|#.|#.|#.|#.|#.|.#",
  ")": "#.|.#|.#|.#|.#|.#|#.",
  "/": "..#|..#|.#.|.#.|.#.|#..|#..",
  "&": ".#..|#.#.|.#..|#.#.|#..#|#.#.|.#.#",
  "?": ".##.|#..#|...#|..#.|.#..|....|.#..",
  "!": "#|#|#|#|#|.|#",
  ";": ".|.|#|.|.|#|#",
  '"': "#.#|#.#",
  "+": "...|...|.#.|###|.#.",
  "=": "...|...|###|...|###",
  "*": "...|#.#|.#.|#.#",
  "#": ".#.#.|.#.#.|#####|.#.#.|#####|.#.#.|.#.#.",
  "%": "#...#|#..#.|...#.|..#..|.#...|.#..#|#...#",
  "@": ".###.|#...#|#.###|#.#.#|#.###|#....|.###.",
  "€": "..##|.#..|####|.#..|####|.#..|..##",
  "£": "..##.|.#..#|.#...|####.|.#...|.#...|#####",
  $: ".#.|###|#..|###|..#|###|.#.",
  "[": "##|#.|#.|#.|#.|#.|##",
  "]": "##|.#|.#|.#|.#|.#|##",
  "<": "...|..#|.#.|#..|.#.|..#",
  ">": "...|#..|.#.|..#|.#.|#..",
  "|": "#|#|#|#|#|#|#",
  _: "...|...|...|...|...|...|###",
  "~": "....|....|.#.#|#.#.",
  "^": ".#.|#.#",
  Ω: ".###.|#...#|#...#|#...#|.#.#.|.#.#.|##.##",
};

/** Characters drawn with another glyph. */
const ALIAS: Record<string, string> = {
  "‘": "'",
  "`": "'",
  "´": "'",
  ʼ: "'",
  "\u2013": "-",
  "\u2014": "-",
  "\u2010": "-",
  "\u201c": '"',
  "\u201d": '"',
  "\u201e": '"',
  "«": '"',
  "»": '"',
  "{": "(",
  "}": ")",
  "\\": "/",
  "\u2026": ".",
  Ð: "Đ",
};

export interface Glyph {
  w: number;
  rows: string[];
  /** First row with ink. */
  top: number;
}

const GLYPHS = new Map<string, Glyph>();
for (const [ch, def] of Object.entries(RAW)) {
  const rows = def.split("|").map((r) => r.replace(/ /g, "."));
  const w = Math.max(...rows.map((r) => r.length));
  const padded = rows.map((r) => (r.length ? r.padEnd(w, ".") : ".".repeat(w)));
  const top = padded.findIndex((r) => r.includes("#"));
  GLYPHS.set(ch, { w, rows: padded, top: top < 0 ? 7 : top });
}

/** Marks, as [rows for odd-width bases, rows for even-width bases]; `below` marks hang under the baseline. */
const MARKS: Record<string, { odd: string[]; even: string[]; below?: boolean; right?: boolean }> = {
  "\u0301": { odd: ["..#", ".#."], even: ["..#.", ".#.."] }, // acute
  "\u0300": { odd: ["#..", ".#."], even: [".#..", "..#."] }, // grave
  "\u0302": { odd: [".#.", "#.#"], even: [".##.", "#..#"] }, // circumflex
  "\u0308": { odd: ["#.#"], even: ["#..#"] }, // diaeresis
  "\u030A": { odd: [".#.", "#.#", ".#."], even: [".##.", "#..#", ".##."] }, // ring
  "\u030C": { odd: ["#.#", ".#."], even: ["#..#", ".##."] }, // caron
  "\u0306": { odd: ["#.#", "###"], even: ["#..#", ".##."] }, // breve
  "\u0303": { odd: [".##", "##."], even: [".#.#", "#.#."] }, // tilde
  "\u0304": { odd: ["###"], even: ["####"] }, // macron
  "\u0307": { odd: [".#."], even: [".#.."] }, // dot above
  "\u030B": { odd: [".##", "#.#"], even: [".#.#", "#.#."] }, // double acute
  "\u0327": { odd: [".#.", "##."], even: [".#..", "##.."], below: true }, // cedilla
  "\u0326": { odd: [".#.", "#.."], even: [".#..", "#..."], below: true }, // comma below
  "\u0328": { odd: ["..#.", "...#"], even: ["..#.", "...##"], below: true, right: true }, // ogonek
};

/** Letters whose caron is written as an apostrophe beside them (ď, ľ, Ľ, ť). */
const APOSTROPHE_CARON = new Set(["d", "l", "L", "t"]);
/** Letters that are a base plus a stroke rather than a combining mark. */
const STROKED: Record<string, { base: string; row: number; from: number; to: number }> = {
  Ł: { base: "L", row: 3, from: 0, to: 2 },
  ł: { base: "l", row: 3, from: 0, to: 2 },
  Đ: { base: "D", row: 3, from: 0, to: 1 },
  đ: { base: "d", row: 1, from: 2, to: 4 },
  Ħ: { base: "H", row: 1, from: 0, to: 3 },
  ħ: { base: "h", row: 1, from: 0, to: 2 },
};

export interface Bitmap {
  w: number;
  h: number;
  /** 1 where there is ink. */
  bits: Uint8Array;
}

const TOP = 4; // rows reserved above the cap line for marks
const HEIGHT = TOP + 7 + 3;

/** Lay out `text` as a bitmap, cropped to its ink. `spacing` is the gap between letters. */
export function renderText(text: string, spacing = 1): Bitmap {
  const parts: { glyph: Glyph; marks: string[]; extra?: (put: (x: number, y: number) => void) => void }[] = [];
  for (const c of text) {
    const ch = ALIAS[c] ?? c;
    const stroked = STROKED[ch];
    if (stroked) {
      const glyph = GLYPHS.get(stroked.base)!;
      parts.push({
        glyph,
        marks: [],
        extra: (put) => {
          for (let x = stroked.from; x <= stroked.to; x++) put(x, stroked.row);
        },
      });
      continue;
    }
    const direct = GLYPHS.get(ch);
    if (direct) {
      parts.push({ glyph: direct, marks: [] });
      continue;
    }
    const [base, ...marks] = [...ch.normalize("NFD")];
    let b = base;
    if (marks.length && (b === "i" || b === "j") && !marks.every((m) => MARKS[m]?.below)) b = b === "i" ? "ı" : "ȷ";
    const glyph = GLYPHS.get(b) ?? GLYPHS.get(b.toLowerCase()) ?? GLYPHS.get("?")!;
    parts.push({ glyph, marks: marks.filter((m) => MARKS[m] || m === "\u030C") });
    if (APOSTROPHE_CARON.has(b) && marks.includes("\u030C")) {
      parts[parts.length - 1].marks = marks.filter((m) => m !== "\u030C");
      parts[parts.length - 1].extra = (put) => {
        put(glyph.w + 1, 0);
        put(glyph.w + 1, 1);
      };
    }
  }

  let width = 2;
  for (const p of parts) width += p.glyph.w + (p.extra ? 2 : 0) + spacing;
  width += 2;
  const H = HEIGHT + 2;
  const bits = new Uint8Array(width * H);
  let x = 2;
  for (const p of parts) {
    const ox = x;
    const put = (gx: number, gy: number) => {
      const xx = ox + gx;
      const yy = 1 + TOP + gy;
      if (xx >= 0 && yy >= 0 && xx < width && yy < H) bits[yy * width + xx] = 1;
    };
    p.glyph.rows.forEach((row, gy) => [...row].forEach((c, gx) => c === "#" && put(gx, gy)));
    let above = p.glyph.top;
    let below = 7;
    for (const m of p.marks) {
      const mark = MARKS[m];
      if (!mark) continue;
      const rows = p.glyph.w % 2 ? mark.odd : mark.even;
      const mw = rows[0].length;
      const mx = mark.right ? p.glyph.w - mw + 1 : Math.floor((p.glyph.w - mw) / 2);
      const my = mark.below ? below : above - rows.length - 1;
      rows.forEach((row, ry) => [...row].forEach((c, rx) => c === "#" && put(mx + rx, my + ry)));
      if (mark.below) below += rows.length;
      else above = my;
    }
    p.extra?.(put);
    x += p.glyph.w + (p.extra ? 2 : 0) + spacing;
  }
  return crop({ w: width, h: H, bits });
}

/** Trim empty rows and columns, keeping a one-pixel margin for the halo. */
export function crop(b: Bitmap): Bitmap {
  let x0 = b.w;
  let y0 = b.h;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < b.h; y++)
    for (let x = 0; x < b.w; x++)
      if (b.bits[y * b.w + x]) {
        x0 = Math.min(x0, x);
        x1 = Math.max(x1, x);
        y0 = Math.min(y0, y);
        y1 = Math.max(y1, y);
      }
  if (x1 < 0) return { w: 2, h: 2, bits: new Uint8Array(4) };
  const w = x1 - x0 + 3;
  const h = y1 - y0 + 3;
  const bits = new Uint8Array(w * h);
  for (let y = y0; y <= y1; y++)
    for (let x = x0; x <= x1; x++) bits[(y - y0 + 1) * w + (x - x0 + 1)] = b.bits[y * b.w + x];
  return { w, h, bits };
}

export const hasGlyph = (ch: string) => GLYPHS.has(ch) || ch in STROKED;

/**
 * Whether the font can draw every letter of `text` (accented letters by their base and marks):
 * names in scripts it has no letters for (Chinese, Arabic, Thai…) would come out as rows of "?".
 */
export function canDraw(text: string) {
  for (const c of text) {
    if (c === " ") continue;
    const ch = ALIAS[c] ?? c;
    if (GLYPHS.has(ch) || ch in STROKED) continue;
    const base = ch.normalize("NFD")[0];
    if (!GLYPHS.has(base) && !GLYPHS.has(base.toLowerCase())) return false;
  }
  return true;
}
