// @vitest-environment node
import zlib from "node:zlib";
import { describe, expect, it } from "vitest";
import { parseLayer } from "../map/geometry";
import type { OsmTile } from "../map/osm";
import { LAND, OSM_LABEL, OSM_LAYERS, SPORT, SPORT_BASE, THING } from "../map/osmCodes";
import { packLayer } from "../map/osmWorker";
import { rgba } from "../map/palette";
import { renderTile } from "../map/render";
import { MapData } from "../map/store";
import { fakeFetch, fakeMeta, layerBuffer, square } from "./helpers";

const meta = fakeMeta({ art: 256 });
const files = {
  "meta.json": meta,
  "terrain.bin": new Uint8Array(zlib.deflateSync(new Uint8Array(meta.terrain.w * meta.terrain.h))),
  "countries-0.bin": layerBuffer([[1, [square(0.55, 0.3, 0.15)]]]),
  ...Object.fromEntries(
    ["lakes", "rivers", "regions", "urban", "glaciers", "depth", "roads", "rails"].map((n) => [
      `${n}-0.bin`,
      layerBuffer([]),
    ])
  ),
  "places/base.json": [],
};

// A zoom-18 tile inside the country, its OSM tile (zoom 14) placing tile-local coordinates
const Z = 18;
const TX = Math.floor(0.6 * 2 ** Z);
const TY = Math.floor(0.35 * 2 ** Z);
const OX = Math.floor(TX / 16) / 2 ** 14;
const OY = Math.floor(TY / 16) / 2 ** 14;
const K = 1 / 2 ** 14;
/** Tile-local (zoom 14) coordinates of a point a fraction (u, v) across the zoom-18 tile. */
const local = (u: number, v: number): [number, number] => [((TX + u) / 2 ** Z - OX) / K, ((TY + v) / 2 ** Z - OY) / K];
const box = (u: number, v: number, s: number) => {
  const [x0, y0] = local(u, v);
  const [x1, y1] = local(u + s, v + s);
  return [x0, y0, x1, y0, x1, y1, x0, y1];
};

function tileWith(
  buildings: { attr: number; rings: number[][] }[],
  land: { attr: number; rings: number[][] }[],
  things: [number, number, number][]
): OsmTile {
  const origin = { ox: OX, oy: OY, k: K };
  const t = { z: 14, x: OX / K, y: OY / K, labels: [] } as unknown as OsmTile;
  for (const name of OSM_LAYERS) {
    const feats = name === "building" ? buildings : name === "land" ? land : [];
    t[name] = parseLayer(packLayer(feats.map((f) => ({ ...f, rank: 0 }))), origin);
  }
  t.labels = things.map(([u, v, rank]) => {
    const [x, y] = local(u, v);
    return { x: OX + x * K, y: OY + y * K, name: "", kind: OSM_LABEL.Thing, rank };
  });
  return t;
}

describe("things on the ground", () => {
  it("draws a rooftop helipad, a fuel canopy, a bin and a basketball court close up", async () => {
    const data = await MapData.load("", fakeFetch(files));
    const osm = tileWith(
      // A low block (6 m) in the middle of the tile
      [{ attr: 60, rings: [box(0.3, 0.3, 0.4)] }],
      // A sports ground in the south-west corner
      [{ attr: LAND.Sport, rings: [box(0.02, 0.8, 0.15)] }],
      [
        [0.5, 0.5, THING.Helipad],
        [0.15, 0.15, THING.Fuel],
        [0.85, 0.15, THING.Bin],
        [0.095, 0.875, SPORT_BASE + SPORT.Basketball],
      ]
    );
    const day = new Uint32Array(256 * 256);
    renderTile(data, Z, TX, TY, 0, { style: "terrain", osm }, day);
    const colours = new Set(day);
    expect(colours.has(rgba("#4a4d52"))).toBe(true); // the pad
    expect(colours.has(rgba("#e8c547"))).toBe(true); // its yellow ring (on a roof)
    expect(colours.has(rgba("#eceae4"))).toBe(true); // the fuel canopy
    expect(colours.has(rgba("#2f4a3a"))).toBe(true); // the bin
    // The court: concrete, blue or green, with white lines
    expect([rgba("#a3a19c"), rgba("#4f7fa8"), rgba("#3f7a5a")].some((c) => colours.has(c))).toBe(true);
    // A tower standing south of the tile: its raised roof reaches into it, the helipad with it
    const tower = tileWith([{ attr: 2000, rings: [box(0.35, 1.05, 0.3)] }], [], [[0.5, 1.2, THING.Helipad]]);
    renderTile(data, Z, TX, TY, 0, { style: "terrain", osm: tower }, day);
    expect(new Set(day).has(rgba("#e8c547"))).toBe(true);
    // Further out the small things are left out
    renderTile(data, 16, TX >> 2, TY >> 2, 0, { style: "terrain", osm }, day);
    expect(new Set(day).has(rgba("#2f4a3a"))).toBe(false);
  });

  it("draws a subway entrance, a bike-share dock, a kiosk and a parcel locker", async () => {
    const data = await MapData.load("", fakeFetch(files));
    const osm = tileWith(
      [],
      [],
      [
        [0.2, 0.2, THING.Subway],
        [0.7, 0.2, THING.BikeShare],
        [0.2, 0.7, THING.Kiosk],
        [0.7, 0.7, THING.Locker],
      ]
    );
    const day = new Uint32Array(256 * 256);
    renderTile(data, Z, TX, TY, 0, { style: "terrain", osm }, day);
    const colours = new Set(day);
    expect(colours.has(rgba("#3a3632"))).toBe(true); // the stairs
    expect(colours.has(rgba("#2c4f7a"))).toBe(true); // the sign
    expect([rgba("#2a9aa6"), rgba("#7ab03a"), rgba("#e0782a")].some((c) => colours.has(c))).toBe(true); // shared bikes
    expect(colours.has(rgba("#c8503a"))).toBe(true); // the kiosk's awning
    expect(colours.has(rgba("#c9a43a"))).toBe(true); // the lockers
  });
});
