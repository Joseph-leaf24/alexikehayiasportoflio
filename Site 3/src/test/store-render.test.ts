// @vitest-environment node
import zlib from "node:zlib";
import { describe, expect, it } from "vitest";
import { latToY, lonToX } from "../map/mercator";
import { STYLES, night, unpack } from "../map/palette";
import { fieldAt, hash, renderTile, townRadiusKm } from "../map/render";
import { MapData, PlaceStore } from "../map/store";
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
