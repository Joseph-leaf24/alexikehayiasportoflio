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
  OSM_LABEL,
  OSM_ROAD,
  PLACE_RANK,
  POI_KIND,
  POI_SKIP,
  LANDUSE,
  PARKLIKE,
  RAIL,
  ROAD_BRIDGE,
  ROAD_CLASS,
  ROAD_CYCLE,
  ROAD_ONEWAY,
  ROAD_RAMP,
  ROAD_REVERSE,
  ROAD_RANK,
  WATER,
  WATERWAY,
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
  const buf = new ArrayBuffer(words * 4 + nf * 4);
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

/** Decode one tile into packed layers. */
export function decodeTile(data: ArrayBuffer): { layers: Record<OsmLayerName, ArrayBuffer>; labels: OsmLabelRec[] } {
  const tile = new VectorTile(new PbfReader(new Uint8Array(data)));
  const L = tile.layers;
  const out: Record<OsmLayerName, Feat[]> = { water: [], land: [], building: [], road: [], rail: [], waterway: [] };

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
  eachFeature(L.aeroway, (p, type, rings) => {
    const cls = String(p.class);
    const code = cls === "runway" ? LAND.Runway : cls === "taxiway" ? LAND.Taxiway : cls === "apron" ? LAND.Apron : 0;
    if (!code) return;
    // Runway and taxiway centrelines arrive as lines; the renderer strokes them (high bit)
    out.land.push({ attr: code | (type === 2 ? 1 << 8 : 0), rank: 3 + code, rings });
  });

  eachFeature(L.building, (p, type, rings) => {
    if (type !== 3) return;
    const h = Number(p.render_height ?? 0) || 0;
    // Height in decimetres; untagged buildings read as a two-storey house
    // Height in the low 16 bits; the building's own colour (if OSM has one) as RGB565 above it
    const attr = (Math.min(60000, Math.round((h > 0 ? h : 7) * 10)) | (colour565(p.colour) << 16)) >>> 0;
    // The tiles merge every building of one height into one feature: split it back into one per
    // building (an outer ring and its courtyards), so each gets its own roof and colour
    for (const poly of splitPolygons(rings)) out.building.push({ attr, rank: 0, rings: poly });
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
    if (brunnel === "tunnel") return;
    if (cls === "rail" || cls === "transit") {
      const sub = String(p.subclass ?? "rail");
      if (sub === "subway") return;
      const attr =
        p.service && p.service !== ""
          ? RAIL.Siding
          : sub === "tram"
            ? RAIL.Tram
            : sub === "rail"
              ? RAIL.Main
              : RAIL.Light;
      out.rail.push({ attr, rank: -attr, rings });
      return;
    }
    const code = ROAD_CLASS[cls];
    if (code === undefined) return;
    const oneway = Number(p.oneway ?? 0);
    const attr =
      code |
      (p.ramp ? ROAD_RAMP : 0) |
      (brunnel === "bridge" ? ROAD_BRIDGE : 0) |
      (oneway ? ROAD_ONEWAY : 0) |
      (oneway < 0 ? ROAD_REVERSE : 0) |
      (cls === "path" && p.subclass === "cycleway" ? ROAD_CYCLE : 0);
    out.road.push({ attr, rank: ROAD_RANK[code] * 2 + (brunnel === "bridge" ? 1 : 0), rings });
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
      if (type !== 1 || !name || POI_SKIP.has(cls) || !rings[0]) return;
      labels.push({
        x: rings[0][0],
        y: rings[0][1],
        name,
        kind:
          cls === "bus" ? OSM_LABEL.BusStop : (POI_KIND[cls] ?? POI_KIND[String(p.subclass ?? "")] ?? OSM_LABEL.Poi),
        rank: Number(p.rank ?? 50),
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
  return { layers: packed, labels };
}

interface Job {
  id: number;
  url: string;
  z: number;
  x: number;
  y: number;
}

// Only when running as a worker (tests import the functions above directly)
const scope = globalThis as unknown as { WorkerGlobalScope?: unknown };
if (typeof scope.WorkerGlobalScope !== "undefined") {
  const post = (msg: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(msg, transfer);
  self.onmessage = async (e: MessageEvent<Job>) => {
    const { id, url } = e.data;
    try {
      const res = await fetch(url);
      if (res.status === 204 || res.status === 404) {
        // No data here (open sea): an empty tile
        const { layers, labels } = decodeTile(new ArrayBuffer(0));
        post({ id, layers, labels }, Object.values(layers));
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const { layers, labels } = decodeTile(await res.arrayBuffer());
      post({ id, layers, labels }, Object.values(layers));
    } catch (err) {
      post({ id, error: String(err) });
    }
  };
}
