// @vitest-environment node
import zlib from "node:zlib";
import { describe, expect, it } from "vitest";
import { latToY, lonToX } from "../map/mercator";
import { CITY_LIGHTS, STYLES, night, unpack } from "../map/palette";
import { fieldAt, hash, renderTile, townRadiusKm } from "../map/render";
import { MapData, PlaceStore } from "../map/store";
import { lightLevels } from "../map/terrain";
import { fakeFetch, fakeMeta, layerBuffer, square } from "./helpers";

const meta = fakeMeta();
const terrain = zlib.deflateSync(new Uint8Array(meta.terrain.w * meta.terrain.h)); // all class 0, darkest shade
// One square country covering most of tile (z=2, 2, 1): x ∈ [0.5, 0.75), y ∈ [0.25, 0.5)
const files = {
  "meta.json": meta,
  "terrain.bin": new Uint8Array(terrain),
  "countries-0.bin": layerBuffer([[1, [square(0.55, 0.3, 0.15)]]]),
  "lakes-0.bin": layerBuffer([]),
  "rivers-0.bin": layerBuffer([]),
  "regions-0.bin": layerBuffer([]),
  "urban-0.bin": layerBuffer([]),
  "glaciers-0.bin": layerBuffer([]),
  "depth-0.bin": layerBuffer([]),
  "roads-0.bin": layerBuffer([]),
  "rails-0.bin": layerBuffer([]),
  "places/base.json": [["Capitol", 0.6, 0.35, 500000, 3, 3, "AA"]],
  "places/6-32-22.json": [["Hamlet", 0.501, 0.345, 600, 0, 12, "AA"]],
};

describe("map data", () => {
  it("loads meta, terrain and the first level of detail", async () => {
    const data = await MapData.load("", fakeFetch(files));
    expect(data.terrain.cells.length).toBe(meta.terrain.w * meta.terrain.h);
    expect(data.layer("countries", 0)?.attrs[0]).toBe(1);
    expect(data.lodFor(10)).toBe(0);
    expect(data.readyLod(0)).toBe(0);
  });

  it("draws sea, coast and land from the palette only in the map style", async () => {
    const data = await MapData.load("", fakeFetch(files));
    for (const name of ["map"] as const) {
      const st = STYLES[name];
      const out = new Uint32Array(16 * 16);
      renderTile(data, 2, 2, 1, 0, { style: name }, out);
      const colours = new Set(out);
      expect(st.depth.some((c) => colours.has(c)) || colours.has(st.shallow)).toBe(true);
      expect(colours.has(st.coast)).toBe(true);
      expect(st.land.some((c) => colours.has(c))).toBe(true);
      // A tile far from the country is all water
      renderTile(data, 2, 0, 1, 0, { style: name }, out);
      const sea = [...st.depth, st.shallow, st.glint, st.edge, st.edgeDot];
      expect([...new Set(out)].every((c) => sea.includes(c))).toBe(true);
    }
  });

  it("gives the terrain style shallows, a shore and open sea", async () => {
    const data = await MapData.load("", fakeFetch(files));
    const st = STYLES.terrain;
    const out = new Uint32Array(16 * 16);
    renderTile(data, 2, 2, 1, 0, { style: "terrain" }, out);
    const colours = new Set(out);
    expect(st.land.some((c) => colours.has(c))).toBe(true);
    // A tile far from the country is all open sea: the deep bands, lightened by wave crests
    renderTile(data, 2, 0, 1, 0, { style: "terrain" }, out);
    const lum = (c: number) => unpack(c).reduce((a, v) => a + v, 0);
    const deepest = Math.min(...st.depth.map(lum));
    for (const c of new Set(out)) {
      const [r, , b] = unpack(c);
      expect(b).toBeGreaterThan(r);
      expect(lum(c)).toBeGreaterThanOrEqual(deepest);
    }
  });

  it("draws a darker night version alongside the day", async () => {
    const data = await MapData.load("", fakeFetch(files));
    const day = new Uint32Array(16 * 16);
    const dark = new Uint32Array(16 * 16);
    renderTile(data, 2, 2, 1, 0, { style: "map" }, day, dark);
    const lum = (c: number) => unpack(c).reduce((s, v, i) => (i < 3 ? s + v : s), 0);
    const avg = (a: Uint32Array) => [...a].reduce((s, c) => s + lum(c), 0) / a.length;
    expect(avg(dark)).toBeLessThan(avg(day) / 2);
    expect(dark).toContain(night(STYLES.map.coast));
  });

  it("keeps a city's lights to scattered points, even where the most people live", async () => {
    const data = await MapData.load("", fakeFetch(files));
    data.lights = new Uint8Array(data.terrain.cells.length).fill(255);
    const day = new Uint32Array(16 * 16);
    const dark = new Uint32Array(16 * 16);
    // Inside the country, away from its coast
    renderTile(data, 6, 39, 22, 0, { style: "terrain" }, day, dark);
    const lit = [...dark].filter((c) => CITY_LIGHTS.includes(c)).length / dark.length;
    expect(lit).toBeGreaterThan(0.25);
    expect(lit).toBeLessThan(0.65);
  });

  it("loads place tiles once the zoom reaches them", async () => {
    const fetcher = fakeFetch(files);
    const data = await MapData.load("", fetcher);
    const places = new PlaceStore(data.meta, fetcher);
    await places.loadBase();
    expect(places.visible(4, 0, 0, 1, 1).map((p) => p.name)).toEqual(["Capitol"]);
    let changed = 0;
    places.onChange = () => changed++;
    places.request(4, 0.4, 0.3, 0.6, 0.4);
    places.request(12, 0.4, 0.3, 0.6, 0.4);
    places.request(12, 0.4, 0.3, 0.6, 0.4);
    await new Promise((r) => setTimeout(r, 10));
    expect(changed).toBe(1);
    expect(places.version).toBe(1);
    expect(
      places
        .visible(12, 0.4, 0.3, 0.6, 0.4)
        .map((p) => p.name)
        .sort()
    ).toEqual(["Capitol", "Hamlet"]);
    expect(places.visible(11, 0.4, 0.3, 0.6, 0.4).map((p) => p.name)).toEqual(["Capitol"]);
    // Only map tiles over the place tile that arrived are out of date (6-32-22: x 0.5 – 0.516)
    expect(places.versionIn(0.5, 0.34, 0.51, 0.35)).toBe(1);
    expect(places.versionIn(0.1, 0.1, 0.2, 0.2)).toBe(0);
    expect(places.visible(12, 0.1, 0.1, 0.2, 0.2)).toEqual([]);
  });
});

describe("night lights", () => {
  it("averages the light of four cells into one, a level at a time", () => {
    const t = { cells: new Uint8Array(16), west: -180, north: 85, res: 1, w: 4, h: 4 };
    const lights = new Uint8Array(16);
    lights[0] = 255; // one bright cell (10 000 people / km²) among dark ones
    const [l0, l1, l2] = lightLevels(t, lights);
    expect(l0.cells).toBe(lights);
    expect([l1.w, l1.h, l1.res]).toEqual([2, 2, 0.5]);
    // A quarter of the people over the larger cell: still lit, dimmer than the bright cell
    expect(l1.cells[0]).toBeGreaterThan(150);
    expect(l1.cells[0]).toBeLessThan(255);
    expect(l1.cells[1]).toBe(0);
    expect(l2.cells[0]).toBeLessThan(l1.cells[0]);
    // Built once per grid
    expect(lightLevels(t, lights)[1]).toBe(l1);
  });
});

describe("render helpers", () => {
  it("hashes deterministically", () => {
    expect(hash(3, 4)).toBe(hash(3, 4));
    expect(hash(3, 4)).not.toBe(hash(4, 3));
  });

  it("sizes towns by population", () => {
    expect(townRadiusKm(500)).toBeCloseTo(0.267, 2);
    expect(townRadiusKm(50000)).toBeGreaterThan(2.5);
    expect(townRadiusKm(0)).toBe(townRadiusKm(300));
  });

  it("lays out fields of three kinds with meadows between", () => {
    const kinds = new Set<number>();
    for (let i = 0; i < 400; i++) kinds.add(fieldAt(i * 16, i * 12));
    expect([...kinds].sort()).toEqual([-1, 0, 1, 2]);
  });

  it("places Europe sensibly in Mercator", () => {
    expect(lonToX(10)).toBeGreaterThan(0.5);
    expect(latToY(50)).toBeLessThan(0.35);
  });
});
