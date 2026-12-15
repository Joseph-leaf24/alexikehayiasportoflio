/** Web Mercator in [0, 1] units (x east, y south), and the view maths built on it. */

export const lonToX = (lon: number) => (lon + 180) / 360;
export const latToY = (lat: number) => (1 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) / 2;
export const xToLon = (x: number) => x * 360 - 180;
export const yToLat = (y: number) => (Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180) / Math.PI;

/** Kilometres per Mercator unit at latitude `lat` (the equator is 40 075 km round). */
export const kmPerUnit = (lat: number) => 40075 * Math.cos((lat * Math.PI) / 180);

export interface View {
  /** Centre in Mercator units. */
  cx: number;
  cy: number;
  /** Continuous zoom: the world is tilePx · 2^zoom CSS pixels wide. */
  zoom: number;
  /** Viewport in CSS pixels. */
  width: number;
  height: number;
}

export interface Bounds {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

export const worldPx = (zoom: number, tilePx: number) => tilePx * 2 ** zoom;

/** View zooms over which tiles are drawn a level finer than the zoom, so whole cities show sooner. */
const FINE_FROM = 11.5;
const FINE_TO = 15;
/** Fewest device pixels an art pixel may cover there, so the pixel art stays crisp. */
const MIN_DEVICE_PX = 2;

/**
 * The tile zoom a view draws from. Over the city zooms it runs up to one level ahead of the view
 * (as far as the screen has the pixels for), so the real streets and buildings of zoom 13 show from
 * zoom 12 rather than a blown-up zoom-12 tile; elsewhere it is the view's own whole zoom.
 * `artPerTile`: art pixels across a tile.
 */
export function tileZoom(zoom: number, tilePx: number, artPerTile: number, dpr = 1, max = 22) {
  const z = Math.max(0, zoom + 1e-6);
  let ahead = 0;
  if (z >= FINE_FROM && z < FINE_TO) {
    const devicePerArt = (tilePx / artPerTile) * dpr;
    ahead = Math.min(1, Math.max(0, Math.log2(devicePerArt / MIN_DEVICE_PX)));
  }
  return Math.min(max, Math.floor(z + ahead));
}

/** The world repeats east and west: x brought back into [0, 1). */
export const wrapX = (x: number) => x - Math.floor(x);
/** The shortest way east (+) or west (−) between two x, round the back of the world if nearer. */
export const wrapDx = (dx: number) => dx - Math.round(dx);
/** A span of x (possibly past the edges of the world) as one or two spans inside [0, 1]. */
export function wrapSpans(x0: number, x1: number): [number, number][] {
  if (x1 - x0 >= 1) return [[0, 1]];
  const a = wrapX(x0);
  const b = a + (x1 - x0);
  return b <= 1
    ? [[a, b]]
    : [
        [a, 1],
        [0, b - 1],
      ];
}

export function screenToWorld(v: View, tilePx: number, sx: number, sy: number) {
  const w = worldPx(v.zoom, tilePx);
  return { x: v.cx + (sx - v.width / 2) / w, y: v.cy + (sy - v.height / 2) / w };
}

/** Screen point of a world point: of its copies east and west, the one nearest the centre. */
export function worldToScreen(v: View, tilePx: number, x: number, y: number) {
  const w = worldPx(v.zoom, tilePx);
  return { x: wrapDx(x - v.cx) * w + v.width / 2, y: (y - v.cy) * w + v.height / 2 };
}

/** The zoom at which `b` just fits the viewport. */
export function fitZoom(b: Bounds, width: number, height: number, tilePx: number) {
  return Math.log2(Math.min(width / ((b.x1 - b.x0) * tilePx), height / ((b.y1 - b.y0) * tilePx)));
}

/** Zoom to `zoom`, keeping the world point under screen point (sx, sy) where it is. */
export function zoomAround(v: View, tilePx: number, zoom: number, sx: number, sy: number): View {
  const p = screenToWorld(v, tilePx, sx, sy);
  const w = worldPx(zoom, tilePx);
  return { ...v, zoom, cx: p.x - (sx - v.width / 2) / w, cy: p.y - (sy - v.height / 2) / w };
}

/**
 * Keep the view inside the bounds north and south (east and west it wraps round without end) and
 * the zoom inside [minZoom, maxZoom]. Given `tilePx`, the whole window stays on the map: its top
 * and bottom edges never pass the edges of the world (or, when the world is shorter than the
 * window, it is centred); without, only the centre is kept inside.
 */
export function clampView(v: View, b: Bounds, minZoom: number, maxZoom: number, tilePx = 0): View {
  const zoom = Math.min(maxZoom, Math.max(minZoom, v.zoom));
  const half = tilePx ? v.height / 2 / worldPx(zoom, tilePx) : 0;
  const lo = b.y0 + half;
  const hi = b.y1 - half;
  return {
    ...v,
    zoom,
    cx: wrapX(v.cx),
    cy: lo > hi ? (b.y0 + b.y1) / 2 : Math.min(hi, Math.max(lo, v.cy)),
  };
}

/** The zoom at which the world (its north–south bounds) fills the window both ways. */
export function fillZoom(b: Bounds, width: number, height: number, tilePx: number) {
  return Math.log2(Math.max(width / tilePx, height / ((b.y1 - b.y0) * tilePx)));
}

/** Tiles (at integer zoom tz) that cover the view; x runs on past the edges (take it modulo 2^tz). */
export function visibleTiles(v: View, tilePx: number, tz: number) {
  const n = 2 ** tz;
  const tl = screenToWorld(v, tilePx, 0, 0);
  const br = screenToWorld(v, tilePx, v.width, v.height);
  const clampT = (t: number) => Math.min(n - 1, Math.max(0, t));
  return {
    x0: Math.floor(tl.x * n),
    x1: Math.floor(br.x * n),
    y0: clampT(Math.floor(tl.y * n)),
    y1: clampT(Math.floor(br.y * n)),
  };
}
