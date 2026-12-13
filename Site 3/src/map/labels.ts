/**
 * Pixel labels and markers drawn over the tiles. Text is drawn once per name in the map's own
 * bitmap font (font.ts), given a one-pixel ink halo and scaled up nearest-neighbour, so labels
 * share the map's chunky look. Placement is greedy by priority:
 * a label is dropped when its box would overlap one already placed.
 */
import { renderText } from "./font";
import { INK, type LabelTheme } from "./palette";
import { LabelKind, PlaceKind, type Place } from "./types";

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export const overlaps = (a: Box, b: Box) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

/** Boxes already taken on screen, bucketed on a coarse grid for quick overlap tests. */
export class Collider {
  private cells = new Map<number, Box[]>();
  constructor(private cell = 64) {}

  private keys(b: Box) {
    const out: number[] = [];
    for (let gx = Math.floor(b.x0 / this.cell); gx <= Math.floor(b.x1 / this.cell); gx++)
      for (let gy = Math.floor(b.y0 / this.cell); gy <= Math.floor(b.y1 / this.cell); gy++) out.push(gx * 65536 + gy);
    return out;
  }

  fits(b: Box) {
    for (const k of this.keys(b)) for (const o of this.cells.get(k) ?? []) if (overlaps(o, b)) return false;
    return true;
  }

  add(b: Box) {
    for (const k of this.keys(b)) {
      const list = this.cells.get(k);
      if (list) list.push(b);
      else this.cells.set(k, [b]);
    }
  }

  /** Add `b` if it fits; reports whether it did. */
  tryAdd(b: Box) {
    if (!this.fits(b)) return false;
    this.add(b);
    return true;
  }
}

export interface LabelStyle {
  color: string;
  halo: string;
  uppercase?: boolean;
  /** Gap between letters, in art pixels. */
  spacing?: number;
}

export function placeStyle(p: Place, theme: LabelTheme, highlight = false): LabelStyle {
  const color = highlight
    ? theme.highlight
    : p.kind === PlaceKind.Capital
      ? theme.capital
      : p.kind === PlaceKind.City
        ? theme.city
        : p.kind === PlaceKind.Town
          ? theme.town
          : theme.village;
  return { color, halo: theme.halo };
}

export const countryStyle = (eu: boolean, theme: LabelTheme): LabelStyle => ({
  color: eu ? theme.country : theme.countryMuted,
  halo: theme.halo,
  uppercase: true,
  spacing: 2,
});

/** Seas and mountain ranges in spaced capitals, regions in small capitals, the rest as written. */
export function featureStyle(kind: LabelKind, theme: LabelTheme): LabelStyle {
  switch (kind) {
    case LabelKind.Sea:
      return { color: theme.water, halo: theme.halo, uppercase: true, spacing: 2 };
    case LabelKind.Lake:
    case LabelKind.River:
      return { color: theme.water, halo: theme.halo };
    case LabelKind.Mountains:
      return { color: theme.mountains, halo: theme.halo, uppercase: true, spacing: 2 };
    case LabelKind.Region:
      return { color: theme.region, halo: theme.halo, uppercase: true };
    default:
      return { color: theme.poi, halo: theme.halo };
  }
}

export interface Sprite {
  canvas: HTMLCanvasElement;
  /** Size in art pixels. */
  w: number;
  h: number;
}

const sprites = new Map<string, Sprite | null>();

/** Text in the map's bitmap font with a one-pixel halo, or null where there is no 2D canvas. */
export function textSprite(text: string, style: LabelStyle): Sprite | null {
  const key = `${style.color}|${style.halo}|${style.uppercase ? 1 : 0}|${style.spacing ?? 1}|${text}`;
  const hit = sprites.get(key);
  if (hit !== undefined) return hit;
  if (sprites.size > 6000) sprites.clear();
  const bmp = renderText(style.uppercase ? text.toUpperCase() : text, style.spacing ?? 1);
  const canvas = document.createElement("canvas");
  canvas.width = bmp.w;
  canvas.height = bmp.h;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    sprites.set(key, null);
    return null;
  }
  const img = ctx.createImageData(bmp.w, bmp.h);
  const ink = hexRgb(style.halo);
  const fg = hexRgb(style.color);
  const { w, h, bits } = bmp;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      let px: number[] | null = bits[i] ? fg : null;
      for (let dy = -1; dy <= 1 && !px; dy++)
        for (let dx = -1; dx <= 1 && !px; dx++) {
          const xx = x + dx;
          const yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < w && yy < h && bits[yy * w + xx]) px = ink;
        }
      if (px) img.data.set([...px, 255], i * 4);
    }
  ctx.putImageData(img, 0, 0);
  const sprite = { canvas, w, h };
  sprites.set(key, sprite);
  return sprite;
}

function hexRgb(hex: string) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Marker art: rows of palette keys (. clear, k ink, others below). */
const MARKERS: Record<string, string[]> = {
  [PlaceKind.Capital]: ["...k...", "..kyk..", "kkyyykk", "kyyyyyk", ".kyyyk.", "kyykyyk", "kk...kk"],
  [PlaceKind.City]: [".kkk.", "krrrk", "kwwwk", "kwkwk", "kkkkk"],
  // A town is a house with windows, a village a little cottage
  [PlaceKind.Town]: ["...k...", "..krk..", ".krrrk.", "krrrrrk", ".kwkwk.", ".kkkkk."],
  [PlaceKind.Village]: ["..k..", ".krk.", "krrrk", ".kwk.", ".kkk."],
  /** The pin over a searched-for place. */
  pin: [".kkkkk.", "khhhhhk", "khhwhhk", "khhhhhk", ".khhhk.", "..khk..", "...k..."],
  airport: ["...k...", "..kbk..", "kkkbkkk", "kbbbbbk", "kkkbkkk", "..kbk..", ".kkbkk.", ".kbbbk.", ".kkkkk."],
  port: [".kkk.", "kbwbk", ".kbk.", "kkbkk", "kbbbk", "k.b.k", "kbbbk", ".kkk."],
  /** Mountain peaks: a snow-capped triangle. */
  peak: ["...k...", "..kwk..", ".kwwgk.", ".kgggk.", "kgggggk", "kkkkkkk"],
  // Points of interest, by kind: a little sign in a coloured tile
  food: ["kkkkk", "kowok", "kowok", "koook", "kkkkk"],
  shop: ["kkkkk", "kmwmk", "kwwwk", "kwwwk", "kkkkk"],
  culture: ["kkkkk", "kpwpk", "kwwwk", "kpwpk", "kkkkk"],
  worship: ["kkkkk", "kswsk", "kwwwk", "kswsk", "kkkkk"],
  health: ["kkkkk", "krwrk", "kwwwk", "krwrk", "kkkkk"],
  school: ["kkkkk", "kcwck", "kwwwk", "kcwck", "kkkkk"],
  transit: ["kkkkk", "kbwbk", "kwbwk", "kbwbk", "kkkkk"],
  hotel: ["kkkkk", "kgggk", "kwwgk", "kwwwk", "kkkkk"],
  poi: [".kkk.", "kwwwk", "kwwwk", ".kkk."],
  /** A bus stop: the green-and-yellow sign on its pole. */
  bus: ["kkkkk", "kgygk", "kgggk", "kgygk", "kkkkk", "..k..", "..k.."],
};
const MARKER_COLORS: Record<string, string> = {
  k: INK,
  y: "#ffcc33",
  r: "#e8573a",
  w: "#f4ecd8",
  h: "#ff7a2a",
  b: "#7fb8ff",
  g: "#6fae4f",
  o: "#e8913a",
  m: "#d94f8a",
  p: "#9a6ae0",
  s: "#8a8f9c",
  c: "#3fa9b8",
};

export type MarkerKind =
  | PlaceKind
  | "pin"
  | "airport"
  | "port"
  | "peak"
  | "food"
  | "shop"
  | "culture"
  | "worship"
  | "health"
  | "school"
  | "transit"
  | "hotel"
  | "poi"
  | "bus";

const markerCache = new Map<string, Sprite | null>();
/** A place marker by kind, or a named one: "pin", "airport", "port", "peak", a kind of place. */
export function markerSprite(kind: MarkerKind): Sprite | null {
  const key = String(kind);
  const hit = markerCache.get(key);
  if (hit !== undefined) return hit;
  const rows = MARKERS[key];
  const canvas = document.createElement("canvas");
  canvas.width = rows[0].length;
  canvas.height = rows.length;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    markerCache.set(key, null);
    return null;
  }
  rows.forEach((row, y) =>
    [...row].forEach((ch, x) => {
      if (ch === ".") return;
      ctx.fillStyle = MARKER_COLORS[ch];
      ctx.fillRect(x, y, 1, 1);
    })
  );
  const sprite = { canvas, w: canvas.width, h: canvas.height };
  markerCache.set(key, sprite);
  return sprite;
}

/** Placement candidates around a marker of half-size (mw, mh), label w × h (screen px): right, left, above, below. */
export function labelSpots(x: number, y: number, mw: number, mh: number, w: number, h: number, gap: number): Box[] {
  return [
    { x0: x + mw + gap, y0: y - h / 2, x1: x + mw + gap + w, y1: y + h / 2 },
    { x0: x - mw - gap - w, y0: y - h / 2, x1: x - mw - gap, y1: y + h / 2 },
    { x0: x - w / 2, y0: y - mh - gap - h, x1: x + w / 2, y1: y - mh - gap },
    { x0: x - w / 2, y0: y + mh + gap, x1: x + w / 2, y1: y + mh + gap + h },
  ];
}

/** Draw order for places: the searched place, then capitals, then by kind and population. */
export function byPriority(a: Place, b: Place) {
  return b.kind - a.kind || b.pop - a.pop;
}
