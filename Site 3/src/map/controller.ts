/**
 * The map engine behind <MapView>: view state, mouse / wheel / touch / keyboard input, the tile
 * cache and the frame loop that draws tiles, markers and labels onto one canvas.
 */
import {
  Collider,
  byPriority,
  countryStyle,
  featureStyle,
  labelSpots,
  markerSprite,
  placeStyle,
  textSprite,
  type Box,
  type LabelStyle,
  type MarkerKind,
} from "./labels";
import {
  clampView,
  fillZoom,
  kmPerUnit,
  fitZoom,
  screenToWorld,
  tileZoom,
  visibleTiles,
  worldPx,
  worldToScreen,
  wrapDx,
  wrapSpans,
  wrapX,
  xToLon,
  yToLat,
  zoomAround,
  type View,
} from "./mercator";
import { LABELS_DARK, LABELS_LIGHT, STYLES, css, night, type LabelTheme, type StyleName } from "./palette";
import { OSM_LABEL } from "./osmCodes";
import { FEAT, LIFT_ZOOM, METRO_ZOOM, TOWN_ZOOM, bayer, renderTile, townRadiusKm } from "./render";
import { DETAIL_FROM, type ColourStore } from "./colour";
import { BIOME_NAMES, NO_BIOME, biomeAt } from "./biome";
import type { Elevation } from "./dem";
import { osmLevel, type OsmLabel, type OsmStore, type OsmTile } from "./osm";
import { LANDFILL_ZOOM, landfillAt, landfillsFor, parseLandfills, type Landfills } from "./landfills";
import { inflate } from "./terrain";
import type { TilePool, TileJob } from "./tilePool";
import type { MapData, PlaceStore } from "./store";
import { darkness, subsolarPoint, sunAltitude } from "./sun";
import { LabelKind, PlaceKind, type LabelRec, type Place } from "./types";

export const MAX_ZOOM = 22;

/** Markers for the kinds of place in the streamed tiles (OSM_LABEL order). */
const POI_MARKERS: MarkerKind[] = ["food", "shop", "culture", "worship", "health", "school", "transit", "hotel", "poi"];
/** CSS pixels per art pixel of labels and markers. */
export const LABEL_SCALE = 2;
/** Milliseconds of tile drawing allowed per frame before the rest wait (parents stand in meanwhile). */
const FRAME_BUDGET = 12;
/** Drawn tiles kept (about 220 kB each with their night pixels): a 4K screen shows about 80. */
const TILE_CACHE = 300;
/**
 * How long a new tile with a stand-in on screen may wait for its OpenStreetMap tile before it is
 * drawn without it: drawn at once it would be drawn again as soon as the streets arrive.
 */
const OSM_WAIT = 1500;

/** Day, night, or the real sky right now (with a time offset). */
export type TimeMode = "day" | "night" | "live";

export interface Theme {
  style: StyleName;
  time: TimeMode;
  /** Minutes added to the clock in live mode. */
  offset: number;
}

export interface TileEntry {
  canvas: HTMLCanvasElement;
  day: Uint32Array;
  night: Uint32Array | null;
  /** What stands on each pixel (FEAT codes): the moving traffic reads water and roads from it. */
  feat: Uint16Array | null;
  /** Elevation zoom the hill shading was drawn from (-1 for none). */
  dem: number;
  /** How wintry the tile was drawn (0 none – 1 deep winter), and the month (-1 outside live). */
  winter: number;
  month: number;
  /** How much OpenStreetMap detail was drawn in (osmLevel), and which true-colour raster (0 none, 1 overview, 2 8K). */
  osm: number;
  colour: number;
  /** Bumped each time the tile is drawn again. */
  rev: number;
  lod: number;
  /** PlaceStore version the tile's settlements were drawn from (deep zooms only). */
  places: number;
  /** Whether the city-lights raster had arrived when the night pixels were drawn. */
  lit: boolean;
  /** What the canvas currently shows: "d", "n" or the live minute. */
  shown: string;
  used: number;
}

interface Fly {
  start: number;
  duration: number;
  at: (t: number) => { cx: number; cy: number; zoom: number };
}

/** van Wijk & Nuij smooth zoom-and-pan between two views (as in d3-interpolate's zoom). */
export function flyPath(
  from: { cx: number; cy: number; w: number },
  to: { cx: number; cy: number; w: number }
): { duration: number; at: (t: number) => { cx: number; cy: number; w: number } } {
  const rho = Math.SQRT2;
  const rho2 = 2;
  const rho4 = 4;
  // East or west, whichever is shorter (the world wraps round)
  const dx = wrapDx(to.cx - from.cx);
  const dy = to.cy - from.cy;
  const d2 = dx * dx + dy * dy;
  const d1 = Math.sqrt(d2);
  const w0 = from.w;
  const w1 = to.w;
  if (d1 < 1e-9) {
    const S = Math.log(w1 / w0) / rho;
    return {
      duration: Math.min(2000, Math.max(300, Math.abs(S) * 800)),
      at: (t) => ({ cx: from.cx + dx * t, cy: from.cy + dy * t, w: w0 * Math.exp(rho * t * S) }),
    };
  }
  const b0 = (w1 * w1 - w0 * w0 + rho4 * d2) / (2 * w0 * rho2 * d1);
  const b1 = (w1 * w1 - w0 * w0 - rho4 * d2) / (2 * w1 * rho2 * d1);
  const r0 = Math.log(Math.sqrt(b0 * b0 + 1) - b0);
  const r1 = Math.log(Math.sqrt(b1 * b1 + 1) - b1);
  const S = (r1 - r0) / rho;
  return {
    duration: Math.min(2600, Math.max(400, S * 700)),
    at: (t) => {
      const s = t * S;
      const u = (w0 / (rho2 * d1)) * (Math.cosh(r0) * Math.tanh(rho * s + r0) - Math.sinh(r0));
      return { cx: from.cx + u * dx, cy: from.cy + u * dy, w: (w0 * Math.cosh(r0)) / Math.cosh(rho * s + r0) };
    },
  };
}

const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);

/** The Mercator box of the places near enough for their built-up area to reach into a tile. */
function townBox(z: number, x: number, y: number) {
  const n = 2 ** z;
  const m = 0.0012;
  return [x / n - m, y / n - m, (x + 1) / n + m, (y + 1) / n + m] as const;
}

export class MapController {
  view: View;
  minZoom = 1;
  highlight: Place | null = null;
  theme: Theme = { style: "map", time: "day", offset: 0 };
  /** Called after each frame that changed the view. */
  onView: (v: View) => void = () => {};

  protected ctx: CanvasRenderingContext2D | null;
  protected dpr = 1;
  protected tiles = new Map<string, TileEntry>();
  protected frameNo = 0;
  private raf = 0;
  private last = 0;
  private pixels: ImageData | null = null;
  protected sun = subsolarPoint(new Date());
  private liveKey = "";
  protected zoomTarget: { zoom: number; sx: number; sy: number } | null = null;
  protected velocity = { x: 0, y: 0 };
  protected fly: Fly | null = null;
  protected pointers = new Map<number, { x: number; y: number }>();
  private pinch: { d: number; mx: number; my: number; a: number } | null = null;
  private moves: { x: number; y: number; t: number }[] = [];
  protected detachers: (() => void)[] = [];
  /** OpenStreetMap detail streamed by zoom, the 8K true-colour land and the heights (set by the view). */
  osm: OsmStore | null = null;
  colour: ColourStore | null = null;
  elevation: Elevation | null = null;
  /** Workers that draw tiles off the page's thread (set by the view; null draws them here). */
  pool: TilePool | null = null;
  /** Whether names are drawn (the wallpaper can go without). */
  showLabels = true;
  /** Tiles being drawn by the workers right now. */
  private inFlight = new Set<string>();
  /** When each tile still waiting for its OpenStreetMap tile was first wanted. */
  private osmWait = new Map<string, number>();

  constructor(
    protected canvas: HTMLCanvasElement,
    readonly data: MapData,
    readonly places: PlaceStore
  ) {
    this.ctx = canvas.getContext("2d");
    const b = data.meta.home ?? data.meta.bounds;
    this.view = { cx: (b.x0 + b.x1) / 2, cy: (b.y0 + b.y1) / 2, zoom: 3, width: 1, height: 1 };
    data.onChange = () => this.requestFrame();
    places.onChange = () => this.requestFrame();
  }

  get tilePx() {
    return this.data.meta.tilePx;
  }

  /** The tile zoom the view draws from (see tileZoom in mercator.ts). */
  get tileZoom() {
    const tz = tileZoom(this.view.zoom, this.tilePx, this.data.meta.art, this.dpr, MAX_ZOOM);
    return this.detailCap === null ? tz : Math.min(tz, this.detailCap);
  }

  /** The finest tile zoom drawn while play mode moves very fast (null: no limit). */
  protected detailCap: number | null = null;

  /** Draw no finer than tile zoom `z` (null: as the view wants): coarser tiles keep up at speed. */
  setDetailCap(z: number | null) {
    if (z === this.detailCap) return;
    this.detailCap = z;
    this.requestFrame();
  }

  /** The zoom that shows the whole world (the home view) in the current viewport. */
  homeZoom() {
    return fitZoom(this.data.meta.home ?? this.data.meta.bounds, this.view.width, this.view.height, this.tilePx);
  }

  resize(width: number, height: number, dpr: number) {
    const first = this.view.width <= 1;
    this.dpr = dpr;
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.view = { ...this.view, width, height };
    // Never so far out that the map leaves an empty band: east and west it repeats round the world,
    // north and south it fills the window, windowed or full screen
    this.minZoom = Math.max(1, fillZoom(this.data.meta.bounds, width, height, this.tilePx));
    if (first) this.view = { ...this.view, zoom: this.homeZoom() };
    this.view = clampView(this.view, this.data.meta.bounds, this.minZoom, MAX_ZOOM, this.tilePx);
    // A zoom still easing out past the new minimum would never arrive (and never stop asking for frames)
    if (this.zoomTarget) this.zoomTarget.zoom = Math.max(this.minZoom, this.zoomTarget.zoom);
    this.requestFrame();
  }

  /** Whether a flight (search, overview map, home) is under way. */
  get flying() {
    return this.fly !== null;
  }

  /** Move the centre without cancelling a running zoom: the view gliding after a followed train. */
  glideTo(cx: number, cy: number) {
    this.view = clampView({ ...this.view, cx, cy }, this.data.meta.bounds, this.minZoom, MAX_ZOOM, this.tilePx);
    this.requestFrame();
  }

  setView(v: Partial<View>) {
    this.stop();
    this.view = clampView({ ...this.view, ...v }, this.data.meta.bounds, this.minZoom, MAX_ZOOM, this.tilePx);
    this.requestFrame();
  }

  /** Cancel running animations. */
  stop() {
    this.fly = null;
    this.zoomTarget = null;
    this.velocity = { x: 0, y: 0 };
  }

  /** Animated zoom by `dz` levels around a screen point (the centre by default). */
  zoomBy(dz: number, sx = this.view.width / 2, sy = this.view.height / 2) {
    this.fly = null;
    const from = this.zoomTarget?.zoom ?? this.view.zoom;
    this.zoomTarget = { zoom: Math.min(MAX_ZOOM, Math.max(this.minZoom, from + dz)), sx, sy };
    this.requestFrame();
  }

  flyTo(cx: number, cy: number, zoom: number) {
    this.stop();
    const z = Math.min(MAX_ZOOM, Math.max(this.minZoom, zoom));
    const span = (zz: number) => this.view.width / worldPx(zz, this.tilePx);
    const path = flyPath({ cx: this.view.cx, cy: this.view.cy, w: span(this.view.zoom) }, { cx, cy, w: span(z) });
    this.fly = {
      start: performance.now(),
      duration: path.duration,
      at: (t) => {
        const p = path.at(t);
        return { cx: p.cx, cy: p.cy, zoom: Math.log2(this.view.width / (p.w * this.tilePx)) };
      },
    };
    this.requestFrame();
  }

  /** Fly to a Mercator box with a margin. */
  flyToBox(x0: number, y0: number, x1: number, y1: number) {
    const zoom = fitZoom({ x0, y0, x1, y1 }, this.view.width * 0.8, this.view.height * 0.8, this.tilePx);
    this.flyTo((x0 + x1) / 2, (y0 + y1) / 2, Math.min(zoom, 9));
  }

  home() {
    const b = this.data.meta.home ?? this.data.meta.bounds;
    this.flyTo((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, this.homeZoom());
  }

  requestFrame() {
    if (!this.raf && typeof requestAnimationFrame === "function")
      this.raf = requestAnimationFrame((t) => {
        this.raf = 0;
        this.frame(t);
      });
  }

  /** Draw now, not at the next frame: play mode moves the view and draws the car over it at once. */
  renderNow() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.frame(performance.now());
  }

  destroy() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.detachers.forEach((d) => d());
    this.detachers = [];
  }

  // -------------------------------------------------------------------------------------------
  // Frame
  // -------------------------------------------------------------------------------------------

  /** Advance animations to time `t` (ms); true while any is still running. */
  step(t: number) {
    const dt = this.last ? Math.min(64, t - this.last) : 16;
    this.last = t;
    let moving = false;
    const before = this.view;
    if (this.fly) {
      const k = Math.min(1, (t - this.fly.start) / this.fly.duration);
      const p = this.fly.at(ease(k));
      this.view = { ...this.view, ...p };
      if (k >= 1) this.fly = null;
      else moving = true;
    }
    if (this.zoomTarget) {
      const { zoom, sx, sy } = this.zoomTarget;
      const a = 1 - Math.exp(-dt / 70);
      const next = Math.abs(zoom - this.view.zoom) < 0.002 ? zoom : this.view.zoom + (zoom - this.view.zoom) * a;
      this.view = this.zoomAt(next, sx, sy);
      if (next === zoom) this.zoomTarget = null;
      else moving = true;
    }
    if (this.velocity.x || this.velocity.y) {
      this.view = this.movePx(this.velocity.x * dt, this.velocity.y * dt);
      const decay = Math.exp(-dt / 260);
      this.velocity = { x: this.velocity.x * decay, y: this.velocity.y * decay };
      if (Math.hypot(this.velocity.x, this.velocity.y) < 0.01) this.velocity = { x: 0, y: 0 };
      else moving = true;
    }
    this.view = clampView(this.view, this.data.meta.bounds, this.minZoom, MAX_ZOOM, this.tilePx);
    if (this.view !== before) this.onView(this.view);
    return moving;
  }

  /** The view zoomed to `zoom` with the ground under screen point (sx, sy) kept in place. */
  protected zoomAt(zoom: number, sx: number, sy: number): View {
    return zoomAround(this.view, this.tilePx, zoom, sx, sy);
  }

  /** The view after dragging the map by (dx, dy) CSS pixels, from screen point (sx, sy). */
  protected movePx(dx: number, dy: number, _sx = this.view.width / 2, _sy = this.view.height / 2): View {
    const w = worldPx(this.view.zoom, this.tilePx);
    return { ...this.view, cx: this.view.cx - dx / w, cy: this.view.cy - dy / w };
  }

  /** The static labels by kind, then by cell of a 64 × 64 grid over the world (indices into labels). */
  private labelGrid: { of: LabelRec[]; cells: Map<number, number[]>[] } | null = null;
  /**
   * Indices of the labels of one kind in a Mercator box, in the data's order: the whole world has
   * some 17,000, too many to look through for every kind every frame.
   */
  private labelsIn(kind: LabelKind, x0: number, y0: number, x1: number, y1: number) {
    const labels = this.data.labels;
    if (this.labelGrid?.of !== labels) {
      const cells: Map<number, number[]>[] = [];
      labels.forEach(([, x, y, k], i) => {
        const g = (cells[k] ??= new Map());
        const c = Math.min(63, Math.max(0, Math.floor(y * 64))) * 64 + Math.min(63, Math.max(0, Math.floor(x * 64)));
        const list = g.get(c);
        if (list) list.push(i);
        else g.set(c, [i]);
      });
      this.labelGrid = { of: labels, cells };
    }
    const g = this.labelGrid.cells[kind];
    if (!g) return [];
    const out: number[] = [];
    // Past the edges of the world the cells wrap round
    const cx0 = Math.floor(x0 * 64);
    const cx1 = Math.min(cx0 + 63, Math.floor(x1 * 64));
    const cy0 = Math.max(0, Math.floor(y0 * 64));
    const cy1 = Math.min(63, Math.floor(y1 * 64));
    for (let cy = cy0; cy <= cy1; cy++)
      for (let cx = cx0; cx <= cx1; cx++) {
        const list = g.get(cy * 64 + (cx & 63));
        if (list) for (const i of list) out.push(i);
      }
    return out.sort((a, b) => a - b);
  }

  /** The zoom the map is shown at around a Mercator point (in 3D, lower towards the horizon). */
  protected labelZoomAt(_x: number, _y: number) {
    return this.view.zoom;
  }

  /** Screen position (CSS pixels) of a Mercator point, or null when it is not in view. */
  protected project(x: number, y: number): { x: number; y: number } | null {
    return worldToScreen(this.view, this.tilePx, x, y);
  }

  frame(t: number) {
    this.frameNo++;
    const moving = this.step(t);
    const v = this.view;
    const tl = screenToWorld(v, this.tilePx, -64, -64);
    const br = screenToWorld(v, this.tilePx, v.width + 64, v.height + 64);
    // Fetch the next level of detail under the view a little before it is needed
    for (const [x0, x1] of wrapSpans(tl.x, br.x)) {
      this.data.ensureView(this.data.lodFor(v.zoom + 0.4), x0, tl.y, x1, br.y).catch(() => {});
      this.places.request(v.zoom, x0, tl.y, x1, br.y);
    }
    let pending = false;
    if (this.ctx) {
      pending = this.drawTiles(this.ctx);
      if (this.showLabels) this.drawLabels(this.ctx, tl, br);
    }
    if (moving || pending) this.requestFrame();
  }

  protected tileKey(z: number, x: number, y: number) {
    return `${z}/${x}/${y}`;
  }

  /** Change style or time of day; a new style redraws every tile. */
  setTheme(next: Partial<Theme>) {
    const style = next.style && next.style !== this.theme.style;
    this.theme = { ...this.theme, ...next };
    if (style) this.tiles.clear();
    this.requestFrame();
  }

  /**
   * How wintry it is (0 – 1): only in the live view, where the season is real; December to
   * February is full winter, November and March half. The day and night views stay in summer.
   */
  /** The month the live view shows (0 – 11), or -1 in the timeless day and night views. */
  month() {
    return this.theme.time === "live" ? this.liveDate().getUTCMonth() : -1;
  }

  winter() {
    if (this.theme.time !== "live") return 0;
    const month = this.liveDate().getUTCMonth();
    return month === 11 || month <= 1 ? 1 : month === 10 || month === 2 ? 0.5 : 0;
  }

  /** The moment the live view shows. */
  liveDate() {
    return new Date(Date.now() + this.theme.offset * 60000);
  }

  /** What tiles should show now: "d", "n", or "l" plus the minute for the live sky. */
  protected showKey() {
    if (this.theme.time !== "live") return this.theme.time === "day" ? "d" : "n";
    const minute = Math.floor(this.liveDate().getTime() / 60000);
    if (this.liveKey !== `l${minute}`) {
      this.liveKey = `l${minute}`;
      this.sun = subsolarPoint(new Date(minute * 60000));
    }
    return this.liveKey;
  }

  /** How dark it is at a Mercator point for the current theme (0 day – 1 night). */
  darkAt(x: number, y: number) {
    if (this.theme.time === "day") return 0;
    if (this.theme.time === "night") return 1;
    return darkness(sunAltitude(this.sun, yToLat(y), xToLon(x)));
  }

  /**
   * What lies under a Mercator point, for the readout under the mouse: water (null where no tile
   * is drawn yet), the height in metres (null without elevation) and the painted land's biome.
   */
  describeAt(x: number, y: number) {
    x = wrapX(x);
    const water = this.waterAt(x, y);
    const elev = this.elevation;
    const metres = elev?.info ? Math.round(elev.heightAt(x, y, Math.floor(this.view.zoom))) : null;
    let biome: string | null = null;
    // What is drawn there first (a street, a building, a town): the satellite's kilometre-wide
    // biome would call the middle of Paris farmland
    const drawn = water === false ? this.drawnKindAt(x, y) : -1;
    const BUILT: Record<number, string> = {
      [FEAT.Road]: "Street",
      [FEAT.Rail]: "Railway",
      [FEAT.Station]: "Underground station",
      [FEAT.Paved]: "Paving",
      [FEAT.Roof]: "Building",
      [FEAT.Facade]: "Building",
      [FEAT.Door]: "Building",
      [FEAT.Urban]: "Built-up area",
    };
    if (drawn >= 0 && BUILT[drawn]) biome = BUILT[drawn];
    else if (water === false && this.landfills && this.view.zoom >= LANDFILL_ZOOM && landfillAt(this.landfills, x, y))
      biome = "Landfill";
    else if (water === false && this.colour?.info) {
      const at = this.colour.sampler(this.view.zoom >= DETAIL_FROM);
      const b = at ? biomeAt(at(x, y), yToLat(y), xToLon(x), Math.max(0, metres ?? 0)) : NO_BIOME;
      if (b !== NO_BIOME) biome = BIOME_NAMES[b];
    }
    return { water, metres, biome };
  }

  /** The kind (FEAT) of what the drawn map shows at a Mercator point, -1 where no tile is drawn yet. */
  private drawnKindAt(x: number, y: number) {
    x -= Math.floor(x);
    const tz = this.tileZoom;
    const art = this.data.meta.art;
    const n = 2 ** tz;
    const tx = Math.floor(x * n);
    const ty = Math.floor(y * n);
    const e = this.tiles.get(this.tileKey(tz, tx, ty));
    if (!e?.feat || e.lod < 0) return -1;
    const i = Math.min(art - 1, Math.floor((x * n - tx) * art));
    const j = Math.min(art - 1, Math.floor((y * n - ty) * art));
    return e.feat[j * art + i] & 15;
  }

  /** Whether the drawn map shows water at a Mercator point (null where no tile is drawn yet). */
  waterAt(x: number, y: number): boolean | null {
    // Tiles are keyed in [0, 1): a ship or a spawn just past the date line is round the world
    x -= Math.floor(x);
    const tz = this.tileZoom;
    const art = this.data.meta.art;
    for (let up = 0; up <= 4 && tz - up >= 0; up++) {
      const n = 2 ** (tz - up);
      const tx = Math.floor(x * n);
      const ty = Math.floor(y * n);
      const e = this.tiles.get(this.tileKey(tz - up, tx, ty));
      if (!e?.feat || e.lod < 0) continue;
      const i = Math.min(art - 1, Math.floor((x * n - tx) * art));
      const j = Math.min(art - 1, Math.floor((y * n - ty) * art));
      const k = e.feat[j * art + i] & 15;
      return k === FEAT.Sea || k === FEAT.Lake;
    }
    return null;
  }

  /**
   * The people of the biggest town or city whose built-up area reaches a Mercator point (0 out in
   * the country), from the places loaded so far.
   */
  populationAt(x: number, y: number): number {
    const r = 0.0012;
    const km = kmPerUnit(yToLat(y));
    let best = 0;
    for (const p of this.places.visible(99, x - r, y - r, x + r, y + r)) {
      const d = Math.hypot(wrapDx(p.x - x), p.y - y) * km;
      if (p.pop > best && d < townRadiusKm(p.pop) * 1.3) best = p.pop;
    }
    return best;
  }

  /** Whether the drawn map shows a tree's crown at a Mercator point (people walk unseen under it). */
  treeAt(x: number, y: number): boolean {
    x -= Math.floor(x);
    const tz = this.tileZoom;
    const art = this.data.meta.art;
    const n = 2 ** tz;
    const tx = Math.floor(x * n);
    const ty = Math.floor(y * n);
    const e = this.tiles.get(this.tileKey(tz, tx, ty));
    if (!e?.feat || e.lod < 0) return false;
    const i = Math.min(art - 1, Math.floor((x * n - tx) * art));
    const j = Math.min(art - 1, Math.floor((y * n - ty) * art));
    return (e.feat[j * art + i] & 15) === FEAT.Tree;
  }

  /**
   * Whether the drawn map shows a building's raised roof or wall at a Mercator point, close up where
   * buildings stand up: who is there is behind it, out of sight.
   */
  stationAt(x: number, y: number): boolean {
    if (this.tileZoom < METRO_ZOOM) return false;
    return this.drawnKindAt(x, y) === FEAT.Station;
  }

  behindBuildingAt(x: number, y: number): boolean {
    if (this.tileZoom < LIFT_ZOOM) return false;
    x -= Math.floor(x);
    const tz = this.tileZoom;
    const art = this.data.meta.art;
    const n = 2 ** tz;
    const tx = Math.floor(x * n);
    const ty = Math.floor(y * n);
    const e = this.tiles.get(this.tileKey(tz, tx, ty));
    if (!e?.feat || e.lod < 0) return false;
    const i = Math.min(art - 1, Math.floor((x * n - tx) * art));
    const j = Math.min(art - 1, Math.floor((y * n - ty) * art));
    const k = e.feat[j * art + i] & 15;
    return k === FEAT.Facade || k === FEAT.Roof;
  }

  /** The level of the raised deck the drawn map shows at a Mercator point (0: none, or not drawn). */
  deckAt(x: number, y: number): number {
    if (this.tileZoom < 15) return 0;
    x -= Math.floor(x);
    const tz = this.tileZoom;
    const art = this.data.meta.art;
    const n = 2 ** tz;
    const tx = Math.floor(x * n);
    const ty = Math.floor(y * n);
    const e = this.tiles.get(this.tileKey(tz, tx, ty));
    if (!e?.feat || e.lod < 0) return 0;
    const i = Math.min(art - 1, Math.floor((x * n - tx) * art));
    const j = Math.min(art - 1, Math.floor((y * n - ty) * art));
    const v = e.feat[j * art + i];
    return (v & 15) === FEAT.Road ? v >> 4 : 0;
  }

  /** Everything drawing tile (z, x, y) at `lod` needs, as the workers take it. */
  protected tileJob(z: number, x: number, y: number, lod: number): TileJob {
    const art = this.data.meta.art;
    const elev = this.elevation;
    let relief: Float32Array | null = null;
    if (elev?.info) relief = elev.cellHeights(z, x, y, art, new Float32Array((art + 2) ** 2));
    let towns: Place[] = [];
    if (z >= TOWN_ZOOM) {
      const [x0, y0, x1, y1] = townBox(z, x, y);
      towns = this.places.visible(99, x0, y0, x1, y1);
    }
    if (z >= LANDFILL_ZOOM) this.wantLandfills();
    return {
      z,
      x,
      y,
      lod,
      style: this.theme.style,
      towns,
      landfills: z >= LANDFILL_ZOOM && this.landfills ? landfillsFor(this.landfills, z, x, y) : null,
      osm: this.osm?.get(z, x, y) ?? null,
      osmLevel: osmLevel(this.osm?.get(z, x, y)),
      colourLevel: this.colourLevel(z, x, y, false),
      relief,
      winter: this.winter(),
      month: this.month(),
      wantNight: this.theme.time !== "day",
    };
  }

  /** The world's landfills, once their file is in (asked for when a tile close enough first needs them). */
  protected landfills: Landfills | null = null;
  private landfillsAsked = false;

  private wantLandfills() {
    if (this.landfillsAsked || typeof this.data.file !== "function") return;
    this.landfillsAsked = true;
    this.data
      .file("extras/landfills.bin")
      .then(async (r) => {
        if (!r.ok) return;
        this.landfills = parseLandfills(await inflate(await r.arrayBuffer()));
        // Tiles drawn before it came in are drawn again, now with their landfills
        for (const key of [...this.tiles.keys()])
          if (Number(key.split("/")[0]) >= LANDFILL_ZOOM) this.tiles.delete(key);
        this.requestFrame();
      })
      .catch(() => {});
  }

  /** The cache entry for a tile, made when first needed. */
  protected entryFor(z: number, x: number, y: number) {
    const key = this.tileKey(z, x, y);
    let entry = this.tiles.get(key);
    if (!entry) {
      const art = this.data.meta.art;
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = art;
      entry = {
        canvas,
        day: new Uint32Array(art * art),
        night: null,
        feat: null,
        dem: -1,
        winter: 0,
        month: -1,
        osm: 0,
        colour: 0,
        rev: 0,
        lod: -1,
        places: -1,
        lit: false,
        shown: "",
        used: this.frameNo,
      };
      this.tiles.set(key, entry);
    }
    return entry;
  }

  /** Store a drawn tile's pixels and what they were drawn from. */
  protected applyTile(
    job: TileJob,
    placesVersion: number,
    day: Uint32Array,
    night: Uint32Array | null,
    feat: Uint16Array,
    lit: boolean,
    dem: number
  ) {
    const entry = this.entryFor(job.z, job.x, job.y);
    entry.day = day;
    entry.night = night;
    entry.feat = feat;
    entry.lod = job.lod;
    entry.places = placesVersion;
    entry.lit = lit;
    entry.osm = job.osmLevel;
    entry.rev++;
    entry.colour = job.colourLevel;
    entry.winter = job.winter;
    entry.month = job.month;
    entry.dem = dem;
    entry.shown = "";
    return entry;
  }

  /** The elevation zoom a tile's job was drawn with (-1 without relief). */
  protected demOf(job: TileJob) {
    return job.relief ? this.elevation!.reliefStamp(job.z, job.x, job.y) : -1;
  }

  /** Draw a tile here on the page (when there are no workers), straight into the cache. */
  protected renderTileEntry(z: number, x: number, y: number, lod: number) {
    const job = this.tileJob(z, x, y, lod);
    // The page's colour store may not hold decoded chunks (workers do): the overview, then a redraw
    if (job.colourLevel === 2 && this.colour?.light) job.colourLevel = 1;
    const art = this.data.meta.art;
    const day = new Uint32Array(art * art);
    const night = job.wantNight ? new Uint32Array(art * art) : null;
    const feat = new Uint16Array(art * art);
    const sampler = job.colourLevel ? this.colour!.sampler(job.colourLevel === 2) : null;
    renderTile(
      this.data,
      z,
      x,
      y,
      lod,
      {
        style: job.style,
        places: job.towns,
        osm: job.osm,
        colour: sampler ? { at: sampler, px: this.colour!.pixelSize(job.colourLevel === 2) } : null,
        relief: job.relief,
        winter: job.winter,
        month: job.month,
      },
      day,
      night,
      feat
    );
    return this.applyTile(
      job,
      this.placesVersion(z, x, y),
      day,
      night,
      feat,
      this.data.lights !== null,
      this.demOf(job)
    );
  }

  /** Ask the workers for a tile (once at a time per tile); the frame after it arrives shows it. */
  protected requestTile(z: number, x: number, y: number, lod: number) {
    const key = this.tileKey(z, x, y);
    if (this.inFlight.has(key) || !this.pool?.hasRoom) return;
    const job = this.tileJob(z, x, y, lod);
    const style = this.theme.style;
    const placesVersion = this.placesVersion(z, x, y);
    // The heights the job was given, not those loaded by the time it comes back (or the finer ones never show)
    const dem = this.demOf(job);
    const done = this.pool.render(job);
    if (!done) return;
    this.inFlight.add(key);
    void done.then((r) => {
      this.inFlight.delete(key);
      // A style change since redraws everything anyway
      if (r.error || !r.day || !r.feat || style !== this.theme.style) return;
      this.applyTile(job, placesVersion, r.day, r.night ?? null, r.feat, !!r.lit, dem);
      this.requestFrame();
    });
  }

  /** Which true-colour raster a tile should use (terrain style only); `ask` fetches missing 8K chunks. */
  protected colourLevel(z: number, x: number, y: number, ask: boolean) {
    const c = this.colour;
    if (!c?.info || !c.overview || this.theme.style !== "terrain") return 0;
    if (z < DETAIL_FROM) return 1;
    const n = 2 ** z;
    return c.ready(x / n, y / n, (x + 1) / n, (y + 1) / n, ask) ? 2 : 1;
  }

  /** The version of the settlements a tile is drawn with (only those near enough to reach into it). */
  protected placesVersion(z: number, x: number, y: number) {
    if (z < TOWN_ZOOM) return 0;
    const [x0, y0, x1, y1] = townBox(z, x, y);
    return this.places.versionIn(x0, y0, x1, y1);
  }

  /** Whether a cached tile needs drawing again: new data, a new time of day, OSM or colour arrived. */
  protected tileStale(e: TileEntry, z: number, x: number, y: number, wantNight: boolean) {
    const n = 2 ** z;
    const want = this.data.readyLod(this.data.lodFor(z), (x + 0.5) / n, (y + 0.5) / n);
    return (
      e.lod !== want ||
      (wantNight && !e.night) ||
      (z >= TOWN_ZOOM && e.places !== this.placesVersion(z, x, y)) ||
      (wantNight && !e.lit && this.data.lights !== null) ||
      osmLevel(this.osm?.get(z, x, y)) > e.osm ||
      e.colour !== this.colourLevel(z, x, y, true) ||
      e.winter !== this.winter() ||
      e.month !== this.month() ||
      (e.dem >= 0 && e.dem !== this.elevation!.reliefStamp(z, x, y))
    );
  }

  /** Paint a tile's canvas for the current time: day, night, or the two split by the live terminator. */
  protected compose(entry: TileEntry, z: number, x: number, y: number, show: string) {
    const ctx = entry.canvas.getContext("2d");
    if (!ctx) return;
    const art = this.data.meta.art;
    if (!this.pixels) this.pixels = ctx.createImageData(art, art);
    const out = new Uint32Array(this.pixels.data.buffer);
    if (show === "d" || !entry.night) out.set(entry.day);
    else if (show === "n") out.set(entry.night);
    else {
      const scale = art * 2 ** z;
      const sun = this.sun;
      const RAD = Math.PI / 180;
      const sinD = Math.sin(sun.lat * RAD);
      const cosD = Math.cos(sun.lat * RAD);
      const cosH = new Float64Array(art);
      for (let i = 0; i < art; i++) {
        const lon = ((x * art + i + 0.5) / scale) * 360 - 180;
        cosH[i] = Math.cos((lon - sun.lon) * RAD);
      }
      for (let j = 0; j < art; j++) {
        const gy = y * art + j;
        const lat = yToLat((gy + 0.5) / scale) * RAD;
        const a = Math.sin(lat) * sinD;
        const b = Math.cos(lat) * cosD;
        for (let i = 0; i < art; i++) {
          const alt = Math.asin(Math.max(-1, Math.min(1, a + b * cosH[i]))) / RAD;
          const o = j * art + i;
          // Twilight is a dithered band: more night pixels the lower the sun
          out[o] = darkness(alt) > bayer(x * art + i, gy) + 1 / 32 ? entry.night[o] : entry.day[o];
        }
      }
    }
    ctx.putImageData(this.pixels, 0, 0);
    entry.shown = show;
  }

  /** Draw every visible tile; true when some were left for the next frame. */
  private drawTiles(ctx: CanvasRenderingContext2D) {
    const v = this.view;
    const dpr = this.dpr;
    const st = STYLES[this.theme.style];
    const show = this.showKey();
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = css(show === "n" ? night(st.depth[2]) : st.depth[2]);
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    const tz = this.tileZoom;
    const n = 2 ** tz;
    const range = visibleTiles(v, this.tilePx, tz);
    const lodWant = this.data.lodFor(tz);
    const W = worldPx(v.zoom, this.tilePx);
    // x: the tile's data (wrapped round the world); px: where it is drawn, past the edges too
    const list: { x: number; px: number; y: number; d: number }[] = [];
    for (let x = range.x0; x <= range.x1; x++)
      for (let y = range.y0; y <= range.y1; y++)
        list.push({ x: ((x % n) + n) % n, px: x, y, d: Math.hypot((x + 0.5) / n - v.cx, (y + 0.5) / n - v.cy) });
    list.sort((a, b) => a.d - b.d);
    const t0 = performance.now();
    const wantNight = show !== "d";
    let pending = false;
    const place = (x: number, y: number) => {
      const sx0 = Math.round(((x / n - v.cx) * W + v.width / 2) * dpr);
      const sy0 = Math.round(((y / n - v.cy) * W + v.height / 2) * dpr);
      const sx1 = Math.round((((x + 1) / n - v.cx) * W + v.width / 2) * dpr);
      const sy1 = Math.round((((y + 1) / n - v.cy) * W + v.height / 2) * dpr);
      return [sx0, sy0, sx1 - sx0, sy1 - sy0] as const;
    };
    this.osm?.resetQueue();
    this.elevation?.resetQueue();
    // The queues serve the newest request first: ask for the centre last
    for (let i = list.length - 1; i >= 0; i--) {
      this.osm?.request(tz, list[i].x, list[i].y);
      this.elevation?.request(tz, list[i].x, list[i].y);
    }
    const busy = () => performance.now() - t0 >= FRAME_BUDGET;
    for (const { x, px, y } of list) {
      const key = this.tileKey(tz, x, y);
      let entry = this.tiles.get(key);
      // Whether the tile is out of date, worked out once a frame (it looks through several stores)
      let stale = !entry || this.tileStale(entry, tz, x, y, wantNight);
      if (stale && !this.inFlight.has(key) && !this.holdForOsm(key, entry, tz, x, y)) {
        const want = this.data.readyLod(lodWant, (x + 0.5) / n, (y + 0.5) / n);
        if (this.pool?.ready) this.requestTile(tz, x, y, want);
        else if (!busy()) {
          entry = this.renderTileEntry(tz, x, y, want);
          stale = false;
        }
      }
      if (entry && entry.lod >= 0 && entry.shown !== show && !busy()) this.compose(entry, tz, x, y, show);
      const [dx, dy, dw, dh] = place(px, y);
      if (entry && entry.shown) {
        entry.used = this.frameNo;
        ctx.drawImage(entry.canvas, dx, dy, dw, dh);
        // (a tile on its way from a worker asks for a frame when it arrives)
        if ((stale && !this.inFlight.has(key)) || entry.shown !== show) pending = true;
        continue;
      }
      pending = true;
      // Stand-in: the nearest cached ancestor, cropped to this tile
      for (let up = 1; up <= 5 && tz - up >= 0; up++) {
        const k = 2 ** up;
        const parent = this.tiles.get(this.tileKey(tz - up, Math.floor(x / k), Math.floor(y / k)));
        if (!parent || !parent.shown) continue;
        const art = this.data.meta.art;
        const sub = art / k;
        parent.used = this.frameNo;
        ctx.drawImage(parent.canvas, (x % k) * sub, (y % k) * sub, sub, sub, dx, dy, dw, dh);
        break;
      }
    }
    // Room for three screens of tiles (a big screen over the city zooms shows well over a hundred)
    const keep = Math.max(TILE_CACHE, list.length * 3);
    if (this.tiles.size > keep) {
      const old = [...this.tiles.entries()].sort((a, b) => a[1].used - b[1].used);
      for (const [k] of old.slice(0, this.tiles.size - keep)) this.tiles.delete(k);
    }
    if (this.osmWait.size > 4 * list.length) this.osmWait.clear();
    return pending;
  }

  /**
   * Whether a tile not drawn yet should wait for its OpenStreetMap tile (on its way) rather than be
   * drawn now and again in a moment. Only while a parent stands in for it, and for OSM_WAIT at most.
   */
  private holdForOsm(key: string, entry: TileEntry | undefined, z: number, x: number, y: number) {
    // A drawn tile whose streets have left the OSM cache (and are on their way back) keeps its
    // picture: drawn again now it would lose its roads and buildings until they arrive
    if (entry?.shown && entry.osm > 0 && this.osm?.waiting(z, x, y) && osmLevel(this.osm.get(z, x, y)) < entry.osm)
      return true;
    if ((entry && entry.shown) || !this.osm?.waiting(z, x, y)) {
      this.osmWait.delete(key);
      return false;
    }
    let parent = false;
    for (let up = 1; up <= 5 && z - up >= 0 && !parent; up++)
      parent = !!this.tiles.get(this.tileKey(z - up, Math.floor(x / 2 ** up), Math.floor(y / 2 ** up)))?.shown;
    if (!parent) return false;
    const now = performance.now();
    const since = this.osmWait.get(key);
    if (since === undefined) this.osmWait.set(key, now);
    return since === undefined || now - since < OSM_WAIT;
  }

  // -------------------------------------------------------------------------------------------
  // Labels
  // -------------------------------------------------------------------------------------------

  /** Label colours at a point: dark text on white for the map style by day, light on dark otherwise. */
  protected labelTheme(x: number, y: number): LabelTheme {
    return this.theme.style === "map" && this.darkAt(x, y) < 0.5 ? LABELS_LIGHT : LABELS_DARK;
  }

  protected drawLabels(ctx: CanvasRenderingContext2D, tl: { x: number; y: number }, br: { x: number; y: number }) {
    const v = this.view;
    const L = LABEL_SCALE;
    const dpr = this.dpr;
    const snap = (css: number) => Math.round(css * dpr);
    const collider = new Collider();
    const draws: (() => void)[] = [];
    // A label budget: past about 14% of the screen covered, only the essential names go on
    // (people find maps most readable at 12 – 15% label cover)
    let covered = 0;
    const budget = v.width * v.height * 0.14;
    let essential = true;
    const full = () => !essential && covered > budget;
    const blit = (img: HTMLCanvasElement, x: number, y: number, w: number, h: number) => {
      covered += w * h * L * L;
      draws.push(() => ctx.drawImage(img, snap(x), snap(y), Math.round(w * L * dpr), Math.round(h * L * dpr)));
    };
    const onScreen = (b: Box) => b.x1 > 0 && b.y1 > 0 && b.x0 < v.width && b.y0 < v.height;

    /** A marker with its label beside it; `force` places it whatever it overlaps (the searched place). */
    const tryMarked = (
      name: string,
      x: number,
      y: number,
      markerKind: Parameters<typeof markerSprite>[0],
      style: Parameters<typeof textSprite>[1],
      force = false
    ) => {
      if (!force && full()) return;
      const s = this.project(x, y);
      if (!s) return;
      const marker = markerSprite(markerKind);
      if (!marker) return;
      const mw = (marker.w * L) / 2;
      const mh = (marker.h * L) / 2;
      // A pin stands on its point; other markers are centred on it
      const cy = markerKind === "pin" ? s.y - mh : s.y;
      const mbox: Box = { x0: s.x - mw, y0: cy - mh, x1: s.x + mw, y1: cy + mh };
      // Only draw the name's bitmap once its marker has room (thousands of names pass through here)
      if (!force && (!onScreen(mbox) || !collider.fits(mbox))) return;
      const text = textSprite(name, style);
      if (!text) return;
      const spots = labelSpots(s.x, cy, mw, mh, text.w * L, text.h * L, 0);
      const spot = spots.find((b) => collider.fits(b)) ?? (force ? spots[0] : null);
      if (!spot) return;
      collider.add(mbox);
      collider.add(spot);
      blit(marker.canvas, mbox.x0, mbox.y0, marker.w, marker.h);
      blit(text.canvas, spot.x0, spot.y0, text.w, text.h);
    };

    /** A label centred on its point, with no marker. */
    const tryCentred = (name: string, x: number, y: number, style: Parameters<typeof textSprite>[1]) => {
      if (full()) return;
      const s = this.project(x, y);
      if (!s) return;
      // A rough box first (about five art pixels a letter): no bitmap for names that cannot fit
      const ew = (name.length * 5 * L) / 2;
      const rough = { x0: s.x - ew * 0.6, y0: s.y - 4 * L, x1: s.x + ew * 0.6, y1: s.y + 4 * L };
      if (!onScreen(rough) || !collider.fits(rough)) return;
      const text = textSprite(name, style);
      if (!text) return;
      const w = text.w * L;
      const h = text.h * L;
      const box = { x0: s.x - w / 2, y0: s.y - h / 2, x1: s.x + w / 2, y1: s.y + h / 2 };
      if (onScreen(box) && collider.tryAdd(box)) blit(text.canvas, box.x0, box.y0, text.w, text.h);
    };

    const named = new Set<string>();
    const tryPlace = (p: Place) => {
      if (p.minZoom > this.labelZoomAt(p.x, p.y)) return;
      named.add(p.name);
      tryMarked(p.name, p.x, p.y, p.kind, placeStyle(p, this.labelTheme(p.x, p.y)));
    };

    /** Country names, the biggest first; small ones wait for their zoom. */
    const countries = (big: boolean) => {
      if (v.zoom >= 7.5) return;
      const list = this.data.meta.countries
        .filter((c) => c.label && c.labelRank < 4 === big && v.zoom + 1.5 >= c.labelRank)
        .sort((a, b) => a.labelRank - b.labelRank);
      for (const c of list)
        tryCentred(c.name, c.label![0], c.label![1], countryStyle(true, this.labelTheme(c.label![0], c.label![1])));
    };

    // (x taken to its copy just east of the view's left edge: the world wraps round)
    const inBox = (x: number, y: number) => x - Math.floor(x - tl.x) <= br.x && y >= tl.y && y <= br.y;
    /** Names of seas, rivers, regions… of one kind, shown between their zoom and `upTo`. */
    const features = (kind: LabelKind, upTo = 99) => {
      if (v.zoom > upTo) return;
      for (const i of this.labelsIn(kind, tl.x, tl.y, br.x, br.y)) {
        const [name, x, y, k, minZoom] = this.data.labels[i];
        // Regions wait a zoom level longer than their data says, so they don't crowd the cities
        const from = k === LabelKind.Region ? minZoom + 1 : minZoom;
        if (k !== kind || from > v.zoom || !inBox(x, y) || from > this.labelZoomAt(x, y)) continue;
        // A port named after its town adds nothing beside the town's own label
        if (k === LabelKind.Port && named.has(name)) continue;
        const theme = this.labelTheme(x, y);
        if (k === LabelKind.Airport || k === LabelKind.Port)
          tryMarked(name, x, y, k === LabelKind.Airport ? "airport" : "port", featureStyle(k, theme));
        else tryCentred(name, x, y, featureStyle(k, theme));
      }
    };

    const visible = wrapSpans(tl.x, br.x)
      .flatMap(([x0, x1]) => this.places.visible(v.zoom, x0, tl.y, x1, br.y))
      .sort(byPriority);
    const hl = this.highlight;
    const of = (kind: PlaceKind) => visible.filter((p) => p.kind === kind && p !== hl);

    // Priority: the searched place, big countries, capitals, seas, small countries, cities, regions,
    // mountains, lakes, towns, airports, rivers, villages, ports
    if (hl) tryMarked(hl.name, hl.x, hl.y, "pin", placeStyle(hl, this.labelTheme(hl.x, hl.y), true), true);
    countries(true);
    of(PlaceKind.Capital).forEach(tryPlace);
    features(LabelKind.Sea);
    countries(false);
    of(PlaceKind.City).forEach(tryPlace);
    essential = false;
    this.roadShields(tryCentred, inBox);
    features(LabelKind.Region, 9.5);
    features(LabelKind.Mountains, 10);
    features(LabelKind.Lake);
    of(PlaceKind.Town).slice(0, 1500).forEach(tryPlace);
    features(LabelKind.Airport);
    features(LabelKind.River);
    of(PlaceKind.Village).slice(0, 2500).forEach(tryPlace);
    features(LabelKind.Port);
    this.osmLabels(tryMarked, tryCentred, inBox);

    ctx.imageSmoothingEnabled = false;
    for (const d of draws) d();
  }

  /** The OpenStreetMap tiles that have arrived for the view. */
  osmTilesInView(): OsmTile[] {
    if (!this.osm) return [];
    const v = this.view;
    const tz = this.tileZoom;
    const r = visibleTiles(v, this.tilePx, tz);
    const n = 2 ** tz;
    const seen = new Set<OsmTile>();
    for (let x = r.x0; x <= r.x1; x++)
      for (let y = r.y0; y <= r.y1; y++) {
        const t = this.osm.get(tz, ((x % n) + n) % n, y);
        if (t) seen.add(t);
      }
    return [...seen];
  }

  /** Road-number shields on the main roads, placed right after the cities so they always find room. */
  protected roadShields(
    centred: (name: string, x: number, y: number, style: LabelStyle) => void,
    inBox: (x: number, y: number) => boolean
  ) {
    const z = this.view.zoom;
    if (z < 8 || z >= 16 || !this.osm) return;
    const refs: OsmLabel[] = [];
    for (const t of this.osmTilesInView())
      for (const l of t.labels) if (l.kind === OSM_LABEL.RoadRef && inBox(l.x, l.y)) refs.push(l);
    // White on blue (motorways), red (trunk roads) or green (primary roads), each number twice at most
    const SHIELD = ["#1f4fa0", "#b0302a", "#2f7d4f"];
    const seen = new Map<string, number>();
    refs.sort((a, b) => a.rank - b.rank);
    for (const l of refs) {
      if (z < 8 + l.rank * 1.5) continue;
      const n = seen.get(l.name) ?? 0;
      if (n >= 2) continue;
      seen.set(l.name, n + 1);
      centred(l.name, l.x, l.y, { color: "#ffffff", halo: SHIELD[l.rank] });
    }
  }

  /**
   * Names from the streamed tiles: peaks with their heights from zoom 10, and close up the shops,
   * cafés, churches, schools, stations and hotels, and the streets (each name once).
   */
  protected osmLabels(
    marked: (name: string, x: number, y: number, kind: MarkerKind, style: LabelStyle) => void,
    centred: (name: string, x: number, y: number, style: LabelStyle) => void,
    inBox: (x: number, y: number) => boolean
  ) {
    const z = this.view.zoom;
    if (z < 8 || !this.osm) return;
    const peaks: OsmLabel[] = [];
    const pois: OsmLabel[] = [];
    const streets: OsmLabel[] = [];
    const numbers: OsmLabel[] = [];
    const stops: OsmLabel[] = [];
    const areas: OsmLabel[] = [];
    const parks: OsmLabel[] = [];
    const waters: OsmLabel[] = [];
    for (const t of this.osmTilesInView())
      for (const l of t.labels) {
        if (!inBox(l.x, l.y)) continue;
        if (l.kind === OSM_LABEL.Peak) peaks.push(l);
        else if (l.kind === OSM_LABEL.Street) streets.push(l);
        else if (l.kind === OSM_LABEL.HouseNumber) numbers.push(l);
        else if (l.kind === OSM_LABEL.BusStop) stops.push(l);
        else if (l.kind === OSM_LABEL.Neighbourhood) areas.push(l);
        else if (l.kind === OSM_LABEL.Park) parks.push(l);
        else if (l.kind === OSM_LABEL.Water) waters.push(l);
        // Road numbers are shields (below zoom 16), never markers; car parks are only for the lots
        else if (l.kind !== OSM_LABEL.RoadRef && l.kind !== OSM_LABEL.Parking && l.kind !== OSM_LABEL.Thing)
          pois.push(l);
      }
    const style = (color: keyof LabelTheme, l: OsmLabel) => {
      const th = this.labelTheme(l.x, l.y);
      return { color: th[color], halo: th.halo };
    };
    // Only the high peaks further out (rank is minus the height): 2000 m at zoom 10, every peak at 14
    const minEle = z >= 14 ? -Infinity : 2000 / 2 ** (z - 10);
    peaks.sort((a, b) => a.rank - b.rank);
    let shown = 0;
    for (const l of peaks) {
      if (-l.rank < minEle || shown >= 12 + (z - 10) * 8) break;
      marked(l.name, l.x, l.y, "peak", style("mountains", l));
      shown++;
    }
    // Lakes and rivers from zoom 11; neighbourhoods from 13 (suburbs first), park names from 13
    const once = new Set<string>();
    const each = (list: OsmLabel[], from: (l: OsmLabel) => number, draw: (l: OsmLabel) => void) => {
      list.sort((a, b) => a.rank - b.rank);
      for (const l of list) {
        if (z < from(l) || once.has(l.name)) continue;
        once.add(l.name);
        draw(l);
      }
    };
    each(
      waters,
      (l) => 11 + l.rank,
      (l) => centred(l.name, l.x, l.y, style("water", l))
    );
    if (z < 17)
      each(
        areas,
        (l) => 13 + l.rank,
        (l) =>
          centred(l.name, l.x, l.y, { ...style("region", l), uppercase: l.rank <= 1, spacing: l.rank <= 1 ? 2 : 1 })
      );
    each(
      parks,
      () => 13,
      (l) => {
        const th = this.labelTheme(l.x, l.y);
        centred(l.name, l.x, l.y, { color: th === LABELS_DARK ? "#a8d890" : "#3d7a33", halo: th.halo });
      }
    );
    if (z < 16) return;
    // More of them the closer you look: the main ones at 16, all of them from 19
    const maxRank = z >= 19 ? Infinity : (z - 15) * 16;
    // Each name once in view (a square, its tram stop and the street share one), until zoom 19
    // where every shop of a chain shows
    const named = new Set<string>();
    pois.sort((a, b) => a.rank - b.rank);
    for (const l of pois) {
      if (l.rank > maxRank || (z < 19 && named.has(l.name))) continue;
      named.add(l.name);
      marked(l.name, l.x, l.y, POI_MARKERS[l.kind] ?? "poi", style("poi", l));
    }
    streets.sort((a, b) => a.rank - b.rank);
    for (const l of streets) {
      if (named.has(l.name)) continue;
      named.add(l.name);
      centred(l.name, l.x, l.y, style("village", l));
    }
    // Bus stops from zoom 18 (each stop's name once), house numbers from zoom 19, quietly
    if (z >= 18) {
      const stopNames = new Set<string>();
      for (const l of stops) {
        if (stopNames.has(l.name)) continue;
        stopNames.add(l.name);
        marked(l.name, l.x, l.y, "bus", style("poi", l));
      }
    }
    if (z >= 19) for (const l of numbers) centred(l.name, l.x, l.y, style("region", l));
  }

  // -------------------------------------------------------------------------------------------
  // Input
  // -------------------------------------------------------------------------------------------

  /** Listen to an input event on the canvas until destroy(). */
  protected on<K extends keyof HTMLElementEventMap>(
    type: K,
    fn: (e: HTMLElementEventMap[K]) => void,
    opts?: AddEventListenerOptions
  ) {
    this.canvas.addEventListener(type, fn, opts);
    this.detachers.push(() => this.canvas.removeEventListener(type, fn, opts));
  }

  /** One pointer dragged from `prev` to `p` (CSS pixels): pan. The 3D view also turns and tilts. */
  protected onDrag(p: { x: number; y: number }, prev: { x: number; y: number }, _e: PointerEvent) {
    this.panBy(p.x - prev.x, p.y - prev.y, prev.x, prev.y);
    return true;
  }

  /** Two fingers turned by `da` radians (only the 3D view rotates). */
  protected onTwist(_da: number) {}

  /** Keys beyond the shared ones, for subclasses. */
  protected extraKeys(_e: KeyboardEvent): Record<string, () => void> {
    return {};
  }

  attach() {
    const el = this.canvas;
    const on = this.on.bind(this);
    const local = (e: { clientX: number; clientY: number }) => {
      const r = el.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };

    on(
      "wheel",
      (e) => {
        e.preventDefault();
        const p = local(e);
        const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
        // Trackpad pinches arrive as ctrl+wheel with small deltas
        const rate = e.ctrlKey ? 0.012 : 0.0022;
        this.zoomBy(-e.deltaY * unit * rate, p.x, p.y);
      },
      { passive: false }
    );

    on("pointerdown", (e) => {
      el.focus({ preventScroll: true });
      el.setPointerCapture?.(e.pointerId);
      this.stop();
      this.pointers.set(e.pointerId, local(e));
      this.moves = [];
      this.pinch = this.pinchState();
    });

    on("pointermove", (e) => {
      const prev = this.pointers.get(e.pointerId);
      if (!prev) return;
      const p = local(e);
      this.pointers.set(e.pointerId, p);
      if (this.pointers.size === 1) {
        // Only a plain pan keeps momentum
        if (this.onDrag(p, prev, e)) {
          this.moves.push({ x: p.x, y: p.y, t: performance.now() });
          if (this.moves.length > 6) this.moves.shift();
        } else this.moves = [];
      } else if (this.pinch) {
        const next = this.pinchState()!;
        const zoom = this.view.zoom + Math.log2(next.d / Math.max(1, this.pinch.d));
        this.view = this.zoomAt(zoom, this.pinch.mx, this.pinch.my);
        let da = next.a - this.pinch.a;
        if (da > Math.PI) da -= 2 * Math.PI;
        if (da < -Math.PI) da += 2 * Math.PI;
        this.onTwist(da);
        this.panBy(next.mx - this.pinch.mx, next.my - this.pinch.my, this.pinch.mx, this.pinch.my);
        this.pinch = next;
      }
    });

    const end = (e: PointerEvent) => {
      if (!this.pointers.delete(e.pointerId)) return;
      if (this.pointers.size === 0 && this.moves.length >= 2) {
        const a = this.moves[0];
        const b = this.moves[this.moves.length - 1];
        const dt = b.t - a.t;
        if (dt > 0 && performance.now() - b.t < 60) {
          this.velocity = { x: (b.x - a.x) / dt, y: (b.y - a.y) / dt };
          this.requestFrame();
        }
      }
      this.moves = [];
      this.pinch = this.pinchState();
    };
    on("pointerup", end);
    on("pointercancel", end);

    on("dblclick", (e) => {
      const p = local(e);
      this.zoomBy(e.shiftKey ? -1 : 1, p.x, p.y);
    });

    on("keydown", (e) => {
      // Ctrl/Cmd with + - 0 is the browser's own page zoom
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const step = 120;
      const keys: Record<string, () => void> = {
        "+": () => this.zoomBy(1),
        "=": () => this.zoomBy(1),
        "-": () => this.zoomBy(-1),
        _: () => this.zoomBy(-1),
        ArrowLeft: () => this.nudge(step, 0),
        ArrowRight: () => this.nudge(-step, 0),
        ArrowUp: () => this.nudge(0, step),
        ArrowDown: () => this.nudge(0, -step),
        Home: () => this.home(),
        "0": () => this.home(),
        ...this.extraKeys(e),
      };
      const fn = keys[e.key];
      if (fn) {
        e.preventDefault();
        fn();
      }
    });
  }

  private pinchState() {
    if (this.pointers.size < 2) return null;
    const [a, b] = [...this.pointers.values()];
    return {
      d: Math.hypot(a.x - b.x, a.y - b.y),
      mx: (a.x + b.x) / 2,
      my: (a.y + b.y) / 2,
      a: Math.atan2(b.y - a.y, b.x - a.x),
    };
  }

  /** Move the map by (dx, dy) CSS pixels, dragged from screen point (sx, sy). */
  panBy(dx: number, dy: number, sx?: number, sy?: number) {
    this.view = clampView(this.movePx(dx, dy, sx, sy), this.data.meta.bounds, this.minZoom, MAX_ZOOM, this.tilePx);
    this.onView(this.view);
    this.requestFrame();
  }

  protected nudge(dx: number, dy: number) {
    this.fly = null;
    this.velocity = { x: dx / 260, y: dy / 260 };
    this.requestFrame();
  }
}
