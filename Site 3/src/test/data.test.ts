// @vitest-environment node
/** Checks the world data scripts/build-data.mjs wrote to public/data. */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { parseLayer } from "../map/geometry";
import { LabelKind, type LabelRec, type Meta, type PlaceRec } from "../map/types";

const DIR = path.resolve(__dirname, "../../public/data");
const read = (f: string) => fs.readFileSync(path.join(DIR, f));
const meta = JSON.parse(read("meta.json").toString()) as Meta;
const EU =
  "AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE";
const EU_ISO2 = "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE";
/** A spread of countries from every inhabited continent. */
const WORLD = "USA CAN MEX BRA ARG CHL CHN JPN KOR IND IDN AUS NZL ZAF NGA EGY KEN SAU IRN RUS";
const LAYER_NAMES = ["countries", "depth", "lakes", "rivers", "regions", "urban", "glaciers", "roads", "rails"];

/** Every layer of one chunk file of a finer level of detail. */
function chunk(lod: number, key: string) {
  const buf = new Uint8Array(read(`chunks/${lod}/${key}.bin`)).buffer;
  const n = new Uint32Array(buf, 0, 1)[0];
  const dir = new Uint32Array(buf, 4, n * 2);
  const out: Record<string, ReturnType<typeof parseLayer>> = {};
  let o = 4 + n * 8;
  for (let j = 0; j < n; j++) {
    out[LAYER_NAMES[dir[j * 2]]] = parseLayer(buf.slice(o, o + dir[j * 2 + 1]));
    o += dir[j * 2 + 1];
  }
  return out;
}
/** The ids of every country at a level of detail (across its chunks). */
function countryIds(lod: number) {
  if (lod === 0) return new Set(parseLayer(new Uint8Array(read("countries-0.bin")).buffer).attrs);
  const ids = new Set<number>();
  for (const k of meta.chunks!.have[lod]) for (const a of chunk(lod, k).countries?.attrs ?? []) ids.add(a);
  return ids;
}

describe("built map data", () => {
  it("has every country of the world, with land at every level of detail", () => {
    const eu = meta.countries.filter((c) => c.eu).map((c) => c.a3);
    expect(eu.sort()).toEqual(EU.split(" ").sort());
    expect(meta.countries.length).toBeGreaterThan(230);
    meta.lods.forEach((_, lod) => {
      const ids = countryIds(lod);
      for (const a3 of [...EU.split(" "), ...WORLD.split(" ")])
        expect(ids.has(meta.countries.findIndex((c) => c.a3 === a3) + 1), `${a3} at level ${lod}`).toBe(true);
    });
  });

  it("cuts the finer levels into chunks that exist, with whole-world routing files", () => {
    for (const [lod, keys] of Object.entries(meta.chunks!.have)) {
      expect(keys.length).toBeGreaterThan(8);
      for (const k of keys.slice(0, 20)) expect(fs.existsSync(path.join(DIR, "chunks", lod, `${k}.bin`))).toBe(true);
    }
    for (const f of ["rails-2", "countries-1", "countries-2", "lakes-2"])
      expect(parseLayer(new Uint8Array(read(`net/${f}.bin`)).buffer).attrs.length).toBeGreaterThan(10);
  });

  it("shows every EU capital from the first zoom", () => {
    const base = JSON.parse(read("places/base.json").toString()) as PlaceRec[];
    const capitals = new Set(base.filter((p) => p[4] === 3).map((p) => p[6]));
    for (const cc of EU_ISO2.split(" ")) expect(capitals.has(cc)).toBe(true);
    for (const cc of "US BR CN JP IN AU ZA NG EG AR CA MX".split(" ")) expect(capitals.has(cc), cc).toBe(true);
  });

  it("lists only place tiles and search shards that exist", () => {
    for (const [z, keys] of Object.entries(meta.placeTiles))
      for (const k of keys.slice(0, 50)) expect(fs.existsSync(path.join(DIR, "places", `${z}-${k}.json`))).toBe(true);
    for (const k of meta.searchShards) expect(fs.existsSync(path.join(DIR, "search", `${k}.json`))).toBe(true);
  });

  it("covers villages down to a few hundred people", () => {
    const shard = JSON.parse(read("search/ob.json").toString()) as PlaceRec[];
    expect(shard.some((p) => p[3] < 1000 && p[4] === 0 && p[5] >= 10)).toBe(true);
  });

  it("names seas, mountains, rivers and airports", () => {
    const labels = JSON.parse(read("labels.json").toString()) as LabelRec[];
    const names = (k: number) => new Set(labels.filter((l) => l[3] === k).map((l) => l[0].toLowerCase()));
    expect(names(LabelKind.Sea).has("mediterranean sea")).toBe(true);
    expect(names(LabelKind.Mountains).has("alps")).toBe(true);
    expect(names(LabelKind.River).has("danube")).toBe(true);
    for (const sea of ["north pacific", "south atlantic", "indian"])
      expect(names(LabelKind.Sea).has(sea), sea).toBe(true);
    expect(names(LabelKind.Mountains).has("andes")).toBe(true);
    expect(names(LabelKind.River).has("amazonas")).toBe(true);
    expect(names(LabelKind.River).has("mississippi")).toBe(true);
    expect(names(LabelKind.Airport).size).toBeGreaterThan(400);
  });

  it("has roads, railways, sea depth and city lights", () => {
    // Around Tokyo, Chicago and Paris, at the finest level
    for (const [lon, lat] of [
      [139.7, 35.7],
      [-87.6, 41.9],
      [2.35, 48.85],
    ]) {
      const n = 2 ** meta.chunks!.zoom[3];
      const y = (1 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) / 2;
      const c = chunk(3, `${Math.floor(((lon + 180) / 360) * n)}-${Math.floor(y * n)}`);
      for (const layer of ["roads", "rails", "depth"])
        expect(c[layer]?.attrs.length, `${layer} at ${lon}`).toBeGreaterThan(10);
    }
    expect(read("lights.bin").length).toBeGreaterThan(1000);
  });
});
