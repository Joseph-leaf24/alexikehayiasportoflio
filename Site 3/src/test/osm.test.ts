// @vitest-environment node
import { describe, expect, it } from "vitest";
import { PbfWriter } from "pbf";
import { parseLayer } from "../map/geometry";
import { mergeBuildings, OsmStore, withNeighbours, osmLevel, osmTileFor, OSM_FROM, OSM_MAX } from "../map/osm";
import {
  LAND,
  OSM_LABEL,
  OSM_LAYERS,
  OSM_ROAD,
  ROAD_BRIDGE,
  ROAD_LAYER_SHIFT,
  ROAD_ONEWAY,
  ROAD_REVERSE,
  ROOF_MAT,
  ROOF_SHAPE,
  estimateHeight,
  HEIGHTS_GRID,
} from "../map/osmCodes";
import { decodeTile, packLayer, splitPolygons } from "../map/osmWorker";
import { osmRoadWidth } from "../map/render";

const zigzag = (n: number) => (n << 1) ^ (n >> 31);

/** Geometry commands for a path of absolute tile points (closed for polygons). */
function geometry(points: [number, number][], closed: boolean) {
  const out: number[] = [];
  let px = 0;
  let py = 0;
  points.forEach(([x, y], i) => {
    if (i === 0) out.push(1 | (1 << 3));
    else if (i === 1) out.push(2 | ((points.length - 1) << 3));
    out.push(zigzag(x - px), zigzag(y - py));
    px = x;
    py = y;
  });
  if (closed) out.push(7 | (1 << 3));
  return out;
}

interface TestFeature {
  type: 1 | 2 | 3;
  props: Record<string, string | number | boolean>;
  points: [number, number][];
}

/** A minimal Mapbox Vector Tile with the given layers. */
function vectorTile(layers: Record<string, TestFeature[]>) {
  const pbf = new PbfWriter();
  for (const [name, feats] of Object.entries(layers)) {
    const keys: string[] = [];
    const values: (string | number | boolean)[] = [];
    const index = <T>(list: T[], v: T) => {
      const i = list.indexOf(v);
      return i >= 0 ? i : list.push(v) - 1;
    };
    const tagged = feats.map((f) => ({
      ...f,
      tags: Object.entries(f.props).flatMap(([k, v]) => [index(keys, k), index(values, v)]),
    }));
    pbf.writeMessage(
      3,
      () => {
        pbf.writeVarintField(15, 2);
        pbf.writeStringField(1, name);
        for (const f of tagged)
          pbf.writeMessage(
            2,
            (t: typeof f) => {
              pbf.writePackedVarint(2, t.tags);
              pbf.writeVarintField(3, t.type);
              pbf.writePackedVarint(4, geometry(t.points, t.type === 3));
            },
            f
          );
        for (const k of keys) pbf.writeStringField(3, k);
        for (const v of values)
          pbf.writeMessage(
            4,
            (val: string | number | boolean) => {
              if (typeof val === "string") pbf.writeStringField(1, val);
              else if (typeof val === "boolean") pbf.writeBooleanField(7, val);
              else if (val < 0) pbf.writeSVarintField(6, val);
              else pbf.writeVarintField(5, val);
            },
            v
          );
        pbf.writeVarintField(5, 4096);
      },
      null
    );
  }
  const bytes = pbf.finish();
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

describe("Overture buildings", () => {
  const square = (x: number): [number, number][] => [
    [x, 0],
    [x + 50, 0],
    [x + 50, 50],
    [x, 50],
  ];
  it("takes every building from Overture, with heights, roofs and stepped parts", () => {
    const osm = vectorTile({ building: [{ type: 3, props: { render_height: 20 }, points: square(0) }] });
    const box = (x: number, w: number): [number, number][] => [
      [x, 0],
      [x + w, 0],
      [x + w, w],
      [x, w],
    ];
    const extra = vectorTile({
      building: [
        {
          type: 3,
          props: { "@geometry_source": "OpenStreetMap", height: 20, roof_shape: "gabled", roof_material: "roof_tiles" },
          points: square(0),
        },
        { type: 3, props: { "@geometry_source": "Microsoft ML Buildings", num_floors: 4 }, points: square(100) },
        { type: 3, props: { "@geometry_source": "Google Open Buildings", height: 9 }, points: square(200) },
        { type: 3, props: { "@geometry_source": "Google Open Buildings" }, points: square(300) },
        // A tower of 140 m on a 30 m podium: the outline comes down to the podium
        { type: 3, props: { height: 140, has_parts: true, roof_color: "#ff0000" }, points: box(1000, 400) },
      ],
      building_part: [
        { type: 3, props: { height: 30 }, points: box(1000, 400) },
        { type: 3, props: { height: 140, roof_shape: "flat" }, points: box(1100, 100) },
      ],
    });
    const plain = parseLayer(decodeTile(osm).layers.building);
    const both = parseLayer(decodeTile(osm, extra).layers.building);
    expect(plain.attrs.length).toBe(1);
    expect(plain.more).toBeUndefined();
    // Four floors are about 12.8 m; no height, a house; the outline with parts at its lowest part
    const heights = [...both.attrs].map((a) => a & 0xffff);
    expect([...heights].sort((a, b) => a - b)).toEqual([70, 90, 128, 200, 300, 300, 1400]);
    const roofOf = (h: number) => both.more![heights.indexOf(h)];
    expect(roofOf(200) & 7).toBe(ROOF_SHAPE.Gable);
    expect((roofOf(200) >> 3) & 15).toBe(ROOF_MAT.Tiles);
    expect(roofOf(1400) & 7).toBe(ROOF_SHAPE.Flat);
    expect(roofOf(90)).toBe(0);
    // Without Overture's tile (offline, say) OSM's buildings are drawn as before
    expect(parseLayer(decodeTile(osm, new ArrayBuffer(0)).layers.building).attrs.length).toBe(1);
  });

  it("gives buildings with no height the average where they stand, small ones kept low", () => {
    const extra = vectorTile({
      building: [
        { type: 3, props: { "@geometry_source": "Google Open Buildings" }, points: square(0) },
        { type: 3, props: { "@geometry_source": "Google Open Buildings" }, points: square(3000) },
        { type: 3, props: { "@geometry_source": "Google Open Buildings", height: 9 }, points: square(1000) },
      ],
    });
    // 40 m everywhere but the westernmost column of cells, where nothing is built
    const grid = new Uint8Array(HEIGHTS_GRID * HEIGHTS_GRID).fill(40);
    for (let j = 0; j < HEIGHTS_GRID; j++) grid[j * HEIGHTS_GRID] = 0;
    // A tile 2 km across: each 50-unit square is about 600 m², so it takes 70 – 130% of 40 m
    const layer = parseLayer(decodeTile(new ArrayBuffer(0), extra, { grid, metres: 2000 }).layers.building);
    const h = [...layer.attrs].map((a) => (a & 0xffff) / 10);
    expect(h[0]).toBe(7);
    expect(h[1]).toBeGreaterThanOrEqual(28);
    expect(h[1]).toBeLessThanOrEqual(40);
    expect(h[2]).toBe(9);
  });

  it("estimates a height from the average, the footprint and its own share", () => {
    expect(estimateHeight(0, 500, 0.5)).toBe(7);
    expect(estimateHeight(30, 40, 1)).toBe(6);
    expect(estimateHeight(30, 5000, 0)).toBeCloseTo(21);
    expect(estimateHeight(30, 5000, 1)).toBeCloseTo(39);
    expect(estimateHeight(2, 5000, 0)).toBe(3);
  });

  it("keeps the roofs when four children are merged", () => {
    const a = packLayer([{ attr: 70, rank: 0, rings: [[0, 0, 1, 0, 1, 1]], more: 5 }]);
    const b = packLayer([{ attr: 80, rank: 0, rings: [[0, 0, 1, 0, 1, 1]] }]);
    const merged = parseLayer(
      mergeBuildings([
        { buf: a, dx: 0, dy: 0 },
        { buf: b, dx: 1, dy: 0 },
      ])
    );
    expect([...merged.attrs]).toEqual([70, 80]);
    expect([...merged.more!]).toEqual([5, 0]);
  });

  it("borrows the tall buildings near the edge from the neighbouring tiles, after its own", () => {
    const own = packLayer([{ attr: 60, rank: 0, rings: [[0.1, 0.1, 0.2, 0.1, 0.2, 0.2]] }]);
    const south = packLayer([
      // A tower just over the edge, a low house, and a tower far from it
      { attr: 2000, rank: 0, rings: [[0.4, 0.05, 0.5, 0.05, 0.5, 0.1]], more: 7 },
      { attr: 60, rank: 0, rings: [[0.4, 0.02, 0.5, 0.02, 0.5, 0.04]] },
      { attr: 2000, rank: 0, rings: [[0.4, 0.8, 0.5, 0.8, 0.5, 0.9]] },
    ]);
    const l = parseLayer(withNeighbours(own, [{ buf: south, dx: 0, dy: 1 }]));
    expect([...l.attrs]).toEqual([60, 2000]);
    expect([...l.more!]).toEqual([0, 7]);
    expect(l.coords[7]).toBeCloseTo(1.05);
    // Nothing to borrow: the layer as it was
    expect(withNeighbours(own, [])).toBe(own);
  });
});

describe("OpenStreetMap tiles", () => {
  it("packs features into the layer format the renderer reads", () => {
    const layer = parseLayer(
      packLayer([
        { attr: 7, rank: 0, rings: [[0.1, 0.2, 0.3, 0.2, 0.3, 0.4]] },
        {
          attr: 9,
          rank: 0,
          rings: [
            [0.5, 0.5, 0.6, 0.6],
            [0.7, 0.7, 0.8, 0.8],
          ],
        },
      ])
    );
    expect([...layer.attrs]).toEqual([7, 9]);
    expect([...layer.featRings]).toEqual([1, 2]);
    expect([...layer.ringPoints]).toEqual([3, 2, 2]);
    expect(layer.featBox[0]).toBeCloseTo(0.1, 6);
    expect(layer.featBox[3]).toBeCloseTo(0.4, 6);
  });

  it("decodes buildings with heights and bridges in tile units, skipping tunnels", () => {
    const data = vectorTile({
      building: [
        {
          type: 3,
          props: { render_height: 20 },
          points: [
            [0, 0],
            [100, 0],
            [100, 100],
            [0, 100],
          ],
        },
      ],
      transportation: [
        {
          type: 2,
          props: { class: "motorway", brunnel: "bridge" },
          points: [
            [0, 0],
            [4096, 4096],
          ],
        },
        {
          type: 2,
          props: { class: "primary", brunnel: "tunnel" },
          points: [
            [0, 0],
            [10, 10],
          ],
        },
      ],
    });
    const { layers } = decodeTile(data);
    // Coordinates come tile-local; the store places tile (1, 1, 0) at x 0.5, half the world wide
    const origin = { ox: 0.5, oy: 0, k: 0.5 };
    const bld = parseLayer(layers.building, origin);
    expect([...bld.attrs]).toEqual([200]);
    expect(bld.featBox[0]).toBeCloseTo(0.5, 6);
    expect(bld.featBox[2]).toBeCloseTo(0.5 + 100 / (4096 * 2), 6);
    const road = parseLayer(layers.road, origin);
    // A bridge is a raised deck, one level up unless OSM says otherwise
    expect([...road.attrs]).toEqual([OSM_ROAD.Motorway | ROAD_BRIDGE | (1 << ROAD_LAYER_SHIFT)]);
    expect(road.featBox[3]).toBeCloseTo(0.5, 6);
  });

  it("reads the names of places, peaks and streets", () => {
    const data = vectorTile({
      poi: [
        { type: 1, props: { class: "cafe", name: "Het Hoekje", rank: 3 }, points: [[2048, 1024]] },
        { type: 1, props: { class: "parking", name: "P1", rank: 1 }, points: [[10, 10]] },
      ],
      mountain_peak: [{ type: 1, props: { class: "peak", name: "Zugspitze", ele: 2962 }, points: [[100, 100]] }],
      transportation_name: [
        {
          type: 2,
          props: { class: "primary", name: "Coolsingel" },
          points: [
            [0, 0],
            [4000, 0],
          ],
        },
      ],
    });
    const { labels } = decodeTile(data);
    const byName = Object.fromEntries(labels.map((l) => [l.name, l]));
    expect(byName["P1"]).toBeUndefined();
    expect(byName["Het Hoekje"]).toMatchObject({ kind: OSM_LABEL.Food, rank: 3, x: 0.5, y: 0.25 });
    expect(byName["Zugspitze 2962 m"].kind).toBe(OSM_LABEL.Peak);
    expect(byName["Coolsingel"].kind).toBe(OSM_LABEL.Street);
    expect(byName["Coolsingel"].x).toBeCloseTo(2000 / 4096, 6);
    // The store places them in Mercator units
    const store = new OsmStore(() => null);
    store.accept(OSM_MAX, 8, 4, decodeTile(new ArrayBuffer(0)).layers, labels);
    const cafe = store.get(OSM_MAX, 8, 4)?.labels.find((l) => l.name === "Het Hoekje");
    expect(cafe?.x).toBeCloseTo(8.5 / 2 ** OSM_MAX, 12);
    expect(cafe?.y).toBeCloseTo(4.25 / 2 ** OSM_MAX, 12);
  });

  it("keeps one-way streets' direction and splits merged land use into separate areas", () => {
    const square = (x: number): [number, number][] => [
      [x, 0],
      [x + 100, 0],
      [x + 100, 100],
      [x, 100],
    ];
    const data = vectorTile({
      transportation: [
        {
          type: 2,
          props: { class: "primary", oneway: 1 },
          points: [
            [0, 0],
            [100, 0],
          ],
        },
        {
          type: 2,
          props: { class: "minor", oneway: -1 },
          points: [
            [0, 50],
            [100, 50],
          ],
        },
      ],
      landuse: [{ type: 3, props: { class: "industrial" }, points: [...square(0), ...square(300)] }],
    });
    const { layers } = decodeTile(data);
    const road = parseLayer(layers.road);
    expect(road.attrs.some((a) => (a & 255) === OSM_ROAD.Primary && a & ROAD_ONEWAY && !(a & ROAD_REVERSE))).toBe(true);
    expect(road.attrs.some((a) => (a & 255) === OSM_ROAD.Minor && a & ROAD_REVERSE)).toBe(true);
    // One polygon written as two rings far apart is still drawn; split, each has its own box
    const land = parseLayer(layers.land);
    expect([...land.attrs].every((a) => a === LAND.Industrial)).toBe(true);
  });

  it("splits buildings the tiles merged back into one per building, courtyards kept", () => {
    const outer = (x: number) => [x, 0, x + 10, 0, x + 10, 10, x, 10];
    const hole = [2, 2, 2, 8, 8, 8, 8, 2];
    const polys = splitPolygons([outer(0), hole, outer(20), outer(40)]);
    expect(polys.length).toBe(3);
    expect(polys[0]).toEqual([outer(0), hole]);
    expect(polys[2]).toEqual([outer(40)]);
  });

  it("reads house numbers and bus stops", () => {
    const data = vectorTile({
      housenumber: [{ type: 1, props: { housenumber: "12a" }, points: [[100, 100]] }],
      poi: [{ type: 1, props: { class: "bus", name: "Centraal Station" }, points: [[200, 200]] }],
    });
    const { labels } = decodeTile(data);
    expect(labels.find((l) => l.name === "12a")?.kind).toBe(OSM_LABEL.HouseNumber);
    expect(labels.find((l) => l.name === "Centraal Station")?.kind).toBe(OSM_LABEL.BusStop);
  });

  it("gives an empty tile for no data (open sea)", () => {
    const { layers, labels } = decodeTile(new ArrayBuffer(0));
    expect(labels).toEqual([]);
    for (const name of OSM_LAYERS) expect(parseLayer(layers[name]).attrs.length).toBe(0);
  });

  it("maps deep zooms onto the deepest OSM tile and nothing below OSM_FROM", () => {
    expect(osmTileFor(OSM_FROM - 1, 0, 0)).toBeNull();
    expect(osmTileFor(OSM_MAX, 5, 6)).toEqual({ z: OSM_MAX, x: 5, y: 6 });
    expect(osmTileFor(OSM_MAX + 2, 21, 9)).toEqual({ z: OSM_MAX, x: 5, y: 2 });
  });

  it("serves an accepted tile to every map tile inside it", () => {
    const store = new OsmStore(() => null);
    let changed = 0;
    store.onChange = () => changed++;
    const empty = decodeTile(new ArrayBuffer(0)).layers;
    store.accept(OSM_MAX, 5, 6, empty);
    expect(changed).toBe(1);
    expect(store.get(OSM_MAX + 1, 11, 13)?.z).toBe(OSM_MAX);
    expect(store.get(OSM_MAX, 6, 6)).toBeNull();
  });

  it("widens roads with zoom and keeps motorways widest", () => {
    for (const cls of [OSM_ROAD.Motorway, OSM_ROAD.Primary, OSM_ROAD.Minor])
      expect(osmRoadWidth(cls, 16)).toBeGreaterThanOrEqual(osmRoadWidth(cls, 10));
    expect(osmRoadWidth(OSM_ROAD.Motorway, 15)).toBeGreaterThanOrEqual(osmRoadWidth(OSM_ROAD.Minor, 15));
    expect(osmRoadWidth(OSM_ROAD.Motorway, 15, true)).toBeLessThanOrEqual(osmRoadWidth(OSM_ROAD.Motorway, 15));
  });
});

describe("every building at zoom 13", () => {
  it("joins the four zoom-14 children's footprints into the parent's tile units", () => {
    // One ring, flat x, y pairs
    const square = (x: number, y: number) => [[x, y, x + 0.1, y, x + 0.1, y + 0.1, x, y + 0.1]];
    const kid = (n: number) =>
      packLayer(Array.from({ length: n }, (_, i) => ({ attr: 70 + i, rank: 0, rings: square(0.2 * i, 0.5) })));
    const merged = parseLayer(
      mergeBuildings([
        { buf: kid(1), dx: 0, dy: 0 },
        { buf: kid(2), dx: 1, dy: 0 },
        { buf: kid(0), dx: 0, dy: 1 },
        { buf: kid(1), dx: 1, dy: 1 },
      ])
    );
    expect([...merged.attrs]).toEqual([70, 70, 71, 70]);
    // The second child's second square sat at (0.2, 0.5) of the east half: (0.6, 0.25) of the parent
    expect(merged.featBox[2 * 4]).toBeCloseTo(0.6, 6);
    expect(merged.featBox[2 * 4 + 1]).toBeCloseTo(0.25, 6);
    expect(merged.featBox[3 * 4 + 1]).toBeCloseTo(0.75, 6);
  });

  it("serves a zoom-13 tile with its children's buildings once they are all in", () => {
    const store = new OsmStore(() => null);
    const empty = () => decodeTile(new ArrayBuffer(0)).layers;
    const z = OSM_MAX - 1;
    store.accept(z, 10, 20, empty());
    expect(osmLevel(store.get(z, 10, 20))).toBe(1);
    store.accept(z + 1, 20, 40, empty());
    store.accept(z + 1, 21, 40, empty());
    store.accept(z + 1, 20, 41, empty());
    expect(store.get(z, 10, 20)?.full).toBeFalsy();
    store.accept(z + 1, 21, 41, empty());
    const t = store.get(z, 10, 20);
    expect(t?.full).toBe(true);
    expect(osmLevel(t)).toBe(2);
    expect(t?.key).toBe(`${z}/10/20f`);
  });
});

describe("building colours", () => {
  it("reads hex and named colours, and gives none for anything else", async () => {
    const { colour565, from565 } = await import("../map/osmCodes");
    expect(colour565(undefined)).toBe(0);
    expect(colour565("not a colour")).toBe(0);
    const brick = from565(colour565("#bd8161"));
    expect([brick & 255, (brick >> 8) & 255, (brick >> 16) & 255].map((v) => Math.round(v / 8))).toEqual([
      Math.round(0xbd / 8),
      Math.round(0x81 / 8),
      Math.round(0x61 / 8),
    ]);
    expect(colour565("white")).toBe(colour565("#fff"));
    // A colour of pure black still counts as a colour
    expect(colour565("#000")).toBeGreaterThan(0);
  });
});
