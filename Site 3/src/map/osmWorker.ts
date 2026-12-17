/**
 * Web worker: fetches one OpenStreetMap vector tile (OpenMapTiles schema), decodes it and packs
 * what the pixel renderer draws into geometry layers in the public/data format, in tile units.
 * Decoding a dense city tile takes tens of milliseconds, so it stays off the main thread.
 */
import { VectorTile, type VectorTileLayer } from "@mapbox/vector-tile";
import { PbfReader } from "pbf";
import { canDraw } from "./font";
import {
  LAND,
  LANDCOVER,
  LAND_SUBCLASS,
  colour565,
  estimateHeight,
  HEIGHTS_GRID,
  roofWord,
  OSM_LABEL,
  OSM_ROAD,
  PLACE_RANK,
  POI_KIND,
  POI_SKIP,
  LANDUSE,
  PARKLIKE,
  RAIL,
  MAIN_RAIL,
  STATION,
  STATION_CLASS,
  ROAD_BRIDGE,
  ROAD_CLASS,
  ROAD_AISLE,
  BORDER_DISPUTED,
  ROAD_BUILD,
  ROAD_STEPS,
  SPORT_BASE,
  SPORT_CLASS,
  THING,
  THING_CLASS,
  ROAD_CYCLE,
  ROAD_LAYER_SHIFT,
  ROAD_ONEWAY,
  ROAD_RAMP,
  ROAD_REVERSE,
  ROAD_RANK,
  WATER,
  WATERWAY,
  AERIAL,
  AERIAL_CLASS,
  type OsmLayerName,
} from "./osmCodes";

/** A name to show: where (tile units), what, and how important (lower rank first). */
export interface OsmLabelRec {
  x: number;
  y: number;
  name: string;
  kind: number;
  rank: number;
}

interface Feat {
  attr: number;
  rank: number;
  rings: number[][];
  /** A second word (buildings: the roof, see ROOF_SHAPE); a layer has them if any feature does. */
  more?: number;
}

/** Pack features into the geometry.ts layout: u32 header, per-feature and per-ring words, f32 coords. */
export function packLayer(feats: Feat[]): ArrayBuffer {
  let nr = 0;
  let nf = 0;
  for (const f of feats) {
    nr += f.rings.length;
    for (const r of f.rings) nf += r.length;
  }
  const words = 3 + feats.length * 2 + nr;
  // The second words, if any, after the coordinates (one per feature)
  const more = feats.some((f) => f.more);
  const buf = new ArrayBuffer(words * 4 + nf * 4 + (more ? feats.length * 4 : 0));
  const u = new Uint32Array(buf, 0, words);
  const c = new Float32Array(buf, words * 4, nf);
  u[0] = feats.length;
  u[1] = nr;
  u[2] = nf;
  let w = 3;
  feats.forEach((f) => {
    u[w++] = f.attr;
    u[w++] = f.rings.length;
  });
  let o = 0;
  for (const f of feats)
    for (const r of f.rings) {
      u[w++] = r.length / 2;
      c.set(r, o);
      o += r.length;
    }
  if (more) new Uint32Array(buf, (words + nf) * 4, feats.length).set(feats.map((f) => f.more ?? 0));
  return buf;
}

type Props = Record<string, number | string | boolean>;

/** Twice the signed area of a ring of [x, y, …]; outer rings and holes have opposite signs. */
function ringArea(r: number[]) {
  let a = 0;
  for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) a += (r[j] - r[i]) * (r[i + 1] + r[j + 1]);
  return a;
}

/**
 * Split a multipolygon's rings into polygons: each outer ring with the holes that follow it. The
 * first ring is an outer one, so its winding tells outer rings from holes (as vector-tile does).
 */
export function splitPolygons(rings: number[][]): number[][][] {
  const polys: number[][][] = [];
  let outer = 0;
  for (const r of rings) {
    const a = Math.sign(ringArea(r));
    if (!a) continue;
    if (!outer) outer = a;
    if (a === outer || !polys.length) polys.push([r]);
    else polys[polys.length - 1].push(r);
  }
  return polys;
}

function eachFeature(
  layer: VectorTileLayer | undefined,
  fn: (props: Props, type: number, rings: number[][]) => void,
  points = false
) {
  if (!layer) return;
  // Tile-local coordinates (0 – 1 across the tile, a little beyond in the buffer): the store
  // places them, and 32-bit floats keep them exact to a fraction of a pixel at street level
  const k = 1 / layer.extent;
  for (let i = 0; i < layer.length; i++) {
    const f = layer.feature(i);
    if (f.type !== 2 && f.type !== 3 && !(points && f.type === 1)) continue;
    const rings = f.loadGeometry().map((ring) => {
      const out = new Array<number>(ring.length * 2);
      ring.forEach((p, j) => {
        out[j * 2] = p.x * k;
        out[j * 2 + 1] = p.y * k;
      });
      return out;
    });
    fn(f.properties, f.type, rings);
  }
}

/** A tile's average building heights (GHSL, metres by cell, 0 where none) and its metres per unit. */
export interface TileHeights {
  grid: Uint8Array;
  /** Metres across the tile (its coordinates run 0 – 1). */
  metres: number;
}

/** The average height under tile point (x, y), or 0. */
function averageAt(t: TileHeights, x: number, y: number) {
  const N = HEIGHTS_GRID;
  const i = Math.max(0, Math.min(N - 1, Math.floor(x * N)));
  const j = Math.max(0, Math.min(N - 1, Math.floor(y * N)));
  return t.grid[j * N + i];
}

/** A building with no mapped height: estimated from where it stands, when the heights are in. */
function unmappedHeight(poly: number[][], heights: TileHeights | null) {
  if (!heights) return 7;
  const r = poly[0];
  let x = 0;
  let y = 0;
  for (let i = 0; i < r.length; i += 2) {
    x += r[i];
    y += r[i + 1];
  }
  x /= r.length / 2;
  y /= r.length / 2;
  const area = (Math.abs(ringArea(r)) / 2) * heights.metres * heights.metres;
  // Fixed to the place (not the tile), so a building keeps its height from load to load
  const rnd = (Math.imul(Math.round(x * 1e6) ^ Math.imul(Math.round(y * 1e6), 0x9e3779b1), 0x85ebca6b) >>> 0) / 2 ** 32;
  return estimateHeight(averageAt(heights, x, y), area, rnd);
}

/** Overture's mapped height for a building or part (metres), or its floors at about 3.2 m; 0 if neither. */
const overtureHeight = (p: Props) => Number(p.height) || (Number(p.num_floors) || 0) * 3.2;

/** Height (decimetres) and wall colour, as the building layer's first word. */
const buildingAttr = (h: number, colour: unknown) =>
  (Math.min(60000, Math.round(h * 10)) | (colour565(colour) << 16)) >>> 0;

/**
 * All of a tile's buildings from Overture, in place of OpenStreetMap's: OSM's own (with their
 * parts, roof shapes, materials and colours, which the map tiles leave out) and the outlines OSM
 * lacks (Microsoft's, Google's and Esri's, traced from aerial imagery). An outline that has parts
 * comes down to its lowest part, so a tower stands stepped on its podium rather than as one block
 * at its full height. Returns whether the tile had any.
 */
export function overtureBuildings(data: ArrayBuffer, into: Feat[], heights: TileHeights | null = null): boolean {
  if (!data.byteLength) return false;
  const tile = new VectorTile(new PbfReader(new Uint8Array(data)));
  // The parts first, bucketed by the middle of each (a 64 × 64 grid over the tile) with its height
  const GRID = 64;
  const cells = new Map<number, number[]>();
  const cellOf = (x: number, y: number) =>
    Math.max(-1, Math.min(GRID, Math.floor(x * GRID))) * 1000 + Math.max(-1, Math.min(GRID, Math.floor(y * GRID)));
  const boxOf = (r: number[]) => {
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (let i = 0; i < r.length; i += 2) {
      x0 = Math.min(x0, r[i]);
      x1 = Math.max(x1, r[i]);
      y0 = Math.min(y0, r[i + 1]);
      y1 = Math.max(y1, r[i + 1]);
    }
    return [x0, y0, x1, y1];
  };
  let any = false;
  eachFeature(tile.layers.building_part, (p, type, rings) => {
    if (type !== 3 || p.is_underground === true) return;
    const mapped = overtureHeight(p);
    const more = roofWord(p.roof_shape, p.roof_material, p.roof_color);
    for (const poly of splitPolygons(rings)) {
      const h = mapped || unmappedHeight(poly, heights);
      into.push({ attr: buildingAttr(h, p.facade_color), rank: 0, rings: poly, more });
      const [x0, y0, x1, y1] = boxOf(poly[0]);
      const c = cellOf((x0 + x1) / 2, (y0 + y1) / 2);
      const list = cells.get(c);
      if (list) list.push((x0 + x1) / 2, (y0 + y1) / 2, h);
      else cells.set(c, [(x0 + x1) / 2, (y0 + y1) / 2, h]);
      any = true;
    }
  });
  eachFeature(tile.layers.building, (p, type, rings) => {
    if (type !== 3 || p.is_underground === true) return;
    const mapped = overtureHeight(p);
    const more = roofWord(p.roof_shape, p.roof_material, p.roof_color);
    for (const poly of splitPolygons(rings)) {
      let hh = mapped || unmappedHeight(poly, heights);
      if (p.has_parts === true) {
        // The lowest part standing on it (by its middle, within the outline's box)
        const [x0, y0, x1, y1] = boxOf(poly[0]);
        let low = Infinity;
        const i0 = Math.max(-1, Math.floor(x0 * GRID));
        const i1 = Math.min(GRID, Math.floor(x1 * GRID));
        const j0 = Math.max(-1, Math.floor(y0 * GRID));
        const j1 = Math.min(GRID, Math.floor(y1 * GRID));
        for (let i = i0; i <= i1; i++)
          for (let j = j0; j <= j1; j++) {
            const list = cells.get(i * 1000 + j);
            if (!list) continue;
            for (let k = 0; k < list.length; k += 3)
              if (list[k] >= x0 && list[k] <= x1 && list[k + 1] >= y0 && list[k + 1] <= y1)
                low = Math.min(low, list[k + 2]);
          }
        if (low < hh) hh = low;
      }
      into.push({ attr: buildingAttr(hh, p.facade_color), rank: 0, rings: poly, more });
      any = true;
    }
  });
  return any;
}

/** Decode one tile into packed layers (with Overture's buildings for it, when there are any). */
export function decodeTile(
  data: ArrayBuffer,
  extra: ArrayBuffer | null = null,
  heights: TileHeights | null = null
): { layers: Record<OsmLayerName, ArrayBuffer>; labels: OsmLabelRec[] } {
  const tile = new VectorTile(new PbfReader(new Uint8Array(data)));
  const L = tile.layers;
  /** Things on the ground (see THING), passed on with the labels. */
  const things: OsmLabelRec[] = [];
  const out: Record<OsmLayerName, Feat[]> = {
    water: [],
    land: [],
    building: [],
    road: [],
    rail: [],
    waterway: [],
    aerial: [],
    border: [],
  };

  eachFeature(L.water, (p, type, rings) => {
    if (type !== 3 || p.brunnel === "tunnel") return;
    const cls = String(p.class);
    const attr = cls === "ocean" ? WATER.Ocean : cls === "swimming_pool" ? WATER.Pool : WATER.Lake;
    for (const poly of splitPolygons(rings)) out.water.push({ attr, rank: attr, rings: poly });
  });

  eachFeature(L.landcover, (p, type, rings) => {
    if (type !== 3) return;
    let code = LAND_SUBCLASS[String(p.subclass)] ?? LANDCOVER[String(p.class)];
    if (code === LAND.Grass && PARKLIKE.has(String(p.subclass))) code = LAND.Park;
    if (code) for (const poly of splitPolygons(rings)) out.land.push({ attr: code, rank: 0, rings: poly });
  });
  eachFeature(L.landuse, (p, type, rings) => {
    const code = type === 3 ? (LAND_SUBCLASS[String(p.class)] ?? LANDUSE[String(p.class)]) : 0;
    // Residential areas go first so the specific uses inside them show
    // One feature per area (the tiles merge all areas of a kind): smoke, pitches and the like need each
    if (code)
      for (const poly of splitPolygons(rings))
        out.land.push({ attr: code, rank: code === LAND.Residential ? 1 : 2, rings: poly });
  });
  eachFeature(
    L.aeroway,
    (p, type, rings) => {
      const cls = String(p.class);
      const code = cls === "runway" ? LAND.Runway : cls === "taxiway" ? LAND.Taxiway : cls === "apron" ? LAND.Apron : 0;
      if (cls === "helipad" && rings[0]?.length) {
        // A helipad (on the ground or a roof) at its point, or the middle of its outline
        const r = rings[0];
        let x0 = Infinity,
          y0 = Infinity,
          x1 = -Infinity,
          y1 = -Infinity;
        for (let i = 0; i < r.length; i += 2) {
          x0 = Math.min(x0, r[i]);
          x1 = Math.max(x1, r[i]);
          y0 = Math.min(y0, r[i + 1]);
          y1 = Math.max(y1, r[i + 1]);
        }
        things.push({ x: (x0 + x1) / 2, y: (y0 + y1) / 2, name: "", kind: OSM_LABEL.Thing, rank: THING.Helipad });
      }
      if (!code || type === 1) return;
      // Runway and taxiway centrelines arrive as lines; the renderer strokes them (high bit)
      out.land.push({ attr: code | (type === 2 ? 1 << 8 : 0), rank: 3 + code, rings });
    },
    true
  );

  // Overture's buildings when its tile came (OSM's own among them, in more detail), else OSM's
  const overture = extra !== null && overtureBuildings(extra, out.building, heights);
  if (!overture)
    eachFeature(L.building, (p, type, rings) => {
      if (type !== 3) return;
      const h = Number(p.render_height ?? 0) || 0;
      // Height in decimetres; untagged buildings read as a two-storey house
      // Height in the low 16 bits; the building's own colour (if OSM has one) as RGB565 above it
      // The tiles merge every building of one height into one feature: split it back into one per
      // building (an outer ring and its courtyards), so each gets its own roof and colour
      for (const poly of splitPolygons(rings))
        out.building.push({
          attr: buildingAttr(h > 0 ? h : unmappedHeight(poly, heights), p.colour),
          rank: 0,
          rings: poly,
        });
    });

  eachFeature(L.transportation, (p, type, rings) => {
    if (type === 3) {
      // Areas: squares and pedestrian zones, platforms, piers, bridge decks
      const sub = String(p.subclass ?? "");
      const cls = String(p.class);
      const code =
        sub === "platform"
          ? LAND.Platform
          : cls === "pier"
            ? LAND.Pier
            : cls === "bridge"
              ? LAND.Bridge
              : sub === "pedestrian" || cls === "pedestrian"
                ? LAND.Plaza
                : 0;
      if (code) for (const poly of splitPolygons(rings)) out.land.push({ attr: code, rank: 10 + code, rings: poly });
      return;
    }
    if (type !== 2) return;
    const cls = String(p.class);
    const brunnel = String(p.brunnel ?? "");
    if (brunnel === "tunnel") {
      // Railways underground (metros, city tunnels): kept for the trains that run under the city
      if ((cls === "rail" || cls === "transit") && !(p.service && p.service !== ""))
        out.rail.push({ attr: RAIL.Subway, rank: -RAIL.Subway, rings });
      return;
    }
    if (cls === "aerialway") {
      // Zip lines and goods lifts carry no one; any lift not named above is a drag lift
      const sub = String(p.subclass ?? "");
      if (sub === "zip_line" || sub === "goods" || sub === "pylon" || sub === "station") return;
      const attr = AERIAL_CLASS[sub] ?? AERIAL.Drag;
      out.aerial.push({ attr, rank: attr, rings });
      return;
    }
    if (cls === "rail" || cls === "transit") {
      const sub = String(p.subclass ?? "rail");
      // (a metro out of its tunnel, on a viaduct or in a cutting: light rail)
      const attr =
        p.service && p.service !== ""
          ? RAIL.Siding
          : sub === "tram"
            ? RAIL.Tram
            : MAIN_RAIL.has(sub)
              ? RAIL.Main
              : RAIL.Light;
      out.rail.push({ attr, rank: -attr, rings });
      return;
    }
    // A road being built is drawn as its class would be, as bare earth and barriers
    const building = cls.endsWith("_construction");
    const code = ROAD_CLASS[building ? cls.slice(0, -13) : cls];
    if (code === undefined) return;
    const oneway = Number(p.oneway ?? 0);
    // A bridge's level: the flyovers of an interchange stack one above another
    const bridge = brunnel === "bridge";
    const layer = bridge ? Math.max(1, Math.min(7, Math.round(Number(p.layer ?? 1)) || 1)) : 0;
    const attr =
      code |
      (p.ramp ? ROAD_RAMP : 0) |
      (bridge ? ROAD_BRIDGE : 0) |
      (layer << ROAD_LAYER_SHIFT) |
      (cls === "service" && p.service === "parking_aisle" ? ROAD_AISLE : 0) |
      (oneway ? ROAD_ONEWAY : 0) |
      (oneway < 0 ? ROAD_REVERSE : 0) |
      (cls === "path" && p.subclass === "cycleway" ? ROAD_CYCLE : 0) |
      (cls === "path" && p.subclass === "steps" ? ROAD_STEPS : 0) |
      (building ? ROAD_BUILD : 0);
    // Level by level, so a bridge is drawn over whatever it crosses, then big roads over small ones
    out.road.push({ attr, rank: layer * 100 + ROAD_RANK[code], rings });
  });

  // Borders of countries, states and provinces as OSM has them, on land (not out to sea)
  eachFeature(L.boundary, (p, type, rings) => {
    const level = Number(p.admin_level ?? 99);
    if (type !== 2 || level > 4 || Number(p.maritime ?? 0)) return;
    out.border.push({ attr: level | (Number(p.disputed ?? 0) ? BORDER_DISPUTED : 0), rank: -level, rings });
  });

  eachFeature(L.waterway, (p, type, rings) => {
    if (type !== 2 || p.brunnel === "tunnel") return;
    const cls = String(p.class);
    const attr =
      cls === "river"
        ? WATERWAY.River
        : cls === "canal"
          ? WATERWAY.Canal
          : cls === "stream"
            ? WATERWAY.Stream
            : WATERWAY.Ditch;
    out.waterway.push({ attr, rank: -attr, rings });
  });

  const packed = {} as Record<OsmLayerName, ArrayBuffer>;
  for (const k of Object.keys(out) as OsmLayerName[]) {
    out[k].sort((a, b) => a.rank - b.rank);
    packed[k] = packLayer(out[k]);
  }

  // Names: points of interest, peaks with their heights, streets at the middle of their longest run
  const labels: OsmLabelRec[] = [];
  // The Latin name where the tile has one (the map's font has no Chinese, Arabic or Thai letters);
  // a name it cannot draw is left out rather than shown as a row of "?"
  const nameOf = (p: Props) => {
    for (const k of ["name:latin", "name_en", "name:en", "name_int", "name"]) {
      const v = p[k];
      if (v === undefined || v === null) continue;
      const s = String(v).trim();
      if (s && canDraw(s)) return s;
    }
    return "";
  };
  eachFeature(
    L.poi,
    (p, type, rings) => {
      const cls = String(p.class ?? "");
      const name = nameOf(p);
      if (type === 1 && cls === "parking" && p.subclass !== "bicycle_parking" && rings[0]) {
        labels.push({ x: rings[0][0], y: rings[0][1], name: "", kind: OSM_LABEL.Parking, rank: 99 });
        return;
      }
      // Things on the ground, named or not: furniture, barriers, racks, chargers, the sport of a pitch
      if (type === 1 && rings[0]) {
        const sub = String(p.subclass ?? "");
        const sport = cls === "pitch" || cls === "stadium" || cls === "sports_centre" ? sub.split(";")[0] : cls;
        const t =
          cls === "pitch" || SPORT_CLASS[cls] !== undefined
            ? SPORT_BASE + (SPORT_CLASS[sport] ?? 0)
            : (THING_CLASS[sub] ?? THING_CLASS[cls]);
        if (t !== undefined) things.push({ x: rings[0][0], y: rings[0][1], name: "", kind: OSM_LABEL.Thing, rank: t });
      }
      if (type !== 1 || !name || POI_SKIP.has(cls) || !rings[0]) return;
      const kind =
        cls === "bus" ? OSM_LABEL.BusStop : (POI_KIND[cls] ?? POI_KIND[String(p.subclass ?? "")] ?? OSM_LABEL.Poi);
      labels.push({
        x: rings[0][0],
        y: rings[0][1],
        name,
        kind,
        rank: Number(p.rank ?? 50),
        // Which trains stop at a station: a tram stop is no station for an express
        ...(kind === OSM_LABEL.Transit
          ? { sub: cls === "railway" ? (STATION_CLASS[String(p.subclass ?? "")] ?? STATION.Other) : STATION.Other }
          : {}),
      });
    },
    true
  );
  // Neighbourhoods and hamlets (the bigger places come from GeoNames)
  eachFeature(
    L.place,
    (p, type, rings) => {
      const rank = PLACE_RANK[String(p.class)];
      const name = nameOf(p);
      if (type !== 1 || rank === undefined || !name || !rings[0]) return;
      labels.push({ x: rings[0][0], y: rings[0][1], name, kind: OSM_LABEL.Neighbourhood, rank });
    },
    true
  );
  // Parks and nature reserves by name (their label points)
  eachFeature(
    L.park,
    (p, type, rings) => {
      const name = nameOf(p);
      if (type !== 1 || !name || !rings[0]) return;
      labels.push({ x: rings[0][0], y: rings[0][1], name, kind: OSM_LABEL.Park, rank: Number(p.rank ?? 10) });
    },
    true
  );
  // Lakes, bays and rivers by name: label points, or the middle of a line
  eachFeature(
    L.water_name,
    (p, _type, rings) => {
      const name = nameOf(p);
      const r = rings[0];
      if (!name || !r) return;
      const mid = Math.floor(r.length / 4) * 2;
      const cls = String(p.class);
      labels.push({
        x: r[mid],
        y: r[mid + 1],
        name,
        kind: OSM_LABEL.Water,
        rank: cls === "lake" ? 1 : cls === "bay" ? 0 : 2,
      });
    },
    true
  );
  // House numbers, for the closest zooms
  eachFeature(
    L.housenumber,
    (p, type, rings) => {
      const num = String(p.housenumber ?? "").trim();
      if (type !== 1 || !num || num.length > 6 || !rings[0]) return;
      labels.push({ x: rings[0][0], y: rings[0][1], name: num, kind: OSM_LABEL.HouseNumber, rank: 99 });
    },
    true
  );
  eachFeature(
    L.mountain_peak,
    (p, type, rings) => {
      const name = nameOf(p);
      const ele = Number(p.ele ?? 0);
      if (type !== 1 || !name || !rings[0] || (p.class && p.class !== "peak" && p.class !== "volcano")) return;
      labels.push({
        x: rings[0][0],
        y: rings[0][1],
        name: ele ? `${name} ${Math.round(ele)} m` : name,
        kind: OSM_LABEL.Peak,
        rank: -ele,
      });
    },
    true
  );
  eachFeature(L.transportation_name, (p, type, rings) => {
    // Road numbers on the main roads, for their shields
    const ref = String(p.ref ?? "")
      .split(";")[0]
      .trim();
    const refRank = p.class === "motorway" ? 0 : p.class === "trunk" ? 1 : p.class === "primary" ? 2 : -1;
    if (type === 2 && ref && refRank >= 0 && ref.length <= 8) {
      const r = rings[0];
      const mid = Math.floor(r.length / 4) * 2;
      labels.push({ x: r[mid], y: r[mid + 1], name: ref, kind: OSM_LABEL.RoadRef, rank: refRank });
    }
    const name = nameOf(p) || ref;
    if (type !== 2 || !name) return;
    let best: number[] | null = null;
    let bestLen = 0;
    for (const r of rings) {
      let len = 0;
      for (let i = 2; i < r.length; i += 2) len += Math.hypot(r[i] - r[i - 2], r[i + 1] - r[i - 1]);
      if (len > bestLen) {
        bestLen = len;
        best = r;
      }
    }
    if (!best) return;
    // The point half-way along
    let walked = 0;
    for (let i = 2; i < best.length; i += 2) {
      const seg = Math.hypot(best[i] - best[i - 2], best[i + 1] - best[i - 1]);
      if (walked + seg >= bestLen / 2) {
        const t = (bestLen / 2 - walked) / (seg || 1);
        const cls = String(p.class ?? "minor");
        labels.push({
          x: best[i - 2] + (best[i] - best[i - 2]) * t,
          y: best[i - 1] + (best[i + 1] - best[i - 1]) * t,
          name,
          kind: OSM_LABEL.Street,
          // Main roads first
          rank: 9 - (ROAD_RANK[ROAD_CLASS[cls] ?? OSM_ROAD.Minor] ?? 0),
        });
        break;
      }
      walked += seg;
    }
  });
  for (const t of things) labels.push(t);
  return { layers: packed, labels };
}

interface Job {
  id: number;
  url: string;
  /** Overture's buildings tile for the same place, if wanted. */
  extra?: string;
  /** The average building heights over it (a HEIGHTS_GRID² grid of bytes), if wanted. */
  heights?: string;
  z: number;
  x: number;
  y: number;
}

// Only when running as a worker (tests import the functions above directly)
const scope = globalThis as unknown as { WorkerGlobalScope?: unknown };
if (typeof scope.WorkerGlobalScope !== "undefined") {
  const post = (msg: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(msg, transfer);
  self.onmessage = async (e: MessageEvent<Job>) => {
    const { id, url, extra, z, y } = e.data;
    // Overture's buildings come side by side with the tile; without them (offline, say) it is drawn as before
    const more = extra
      ? fetch(extra)
          .then((r) => (r.ok && r.status !== 204 ? r.arrayBuffer() : null))
          .catch(() => null)
      : Promise.resolve(null);
    // The heights likewise: without them a building with none mapped is a two-storey house
    const lat = Math.atan(Math.sinh(Math.PI * (1 - (2 * (y + 0.5)) / 2 ** z)));
    const tall: Promise<TileHeights | null> = e.data.heights
      ? fetch(e.data.heights)
          .then((r) => (r.ok ? r.arrayBuffer() : null))
          .then((b) =>
            b && b.byteLength === HEIGHTS_GRID * HEIGHTS_GRID
              ? { grid: new Uint8Array(b), metres: (40075016.686 * Math.cos(lat)) / 2 ** z }
              : null
          )
          .catch(() => null)
      : Promise.resolve(null);
    try {
      const heights = await tall;
      const res = await fetch(url);
      if (res.status === 204 || res.status === 404) {
        // No data here (open sea): an empty tile
        const { layers, labels } = decodeTile(new ArrayBuffer(0), await more, heights);
        post({ id, layers, labels, heights: heights?.grid }, Object.values(layers));
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const { layers, labels } = decodeTile(await res.arrayBuffer(), await more, heights);
      post({ id, layers, labels, heights: heights?.grid }, Object.values(layers));
    } catch (err) {
      post({ id, error: String(err) });
    }
  };
}
