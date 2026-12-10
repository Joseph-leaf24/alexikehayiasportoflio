// @vitest-environment node
/** Checks the data scripts/build-data.mjs wrote to public/data. */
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

describe("built map data", () => {
  it("has every EU member state, with land at every level of detail", () => {
    const eu = meta.countries.filter((c) => c.eu).map((c) => c.a3);
    expect(eu.sort()).toEqual(EU.split(" ").sort());
    meta.lods.forEach((_, lod) => {
      const layer = parseLayer(new Uint8Array(read(`countries-${lod}.bin`)).buffer);
      const ids = new Set(layer.attrs);
      for (const a3 of EU.split(" ")) expect(ids.has(meta.countries.findIndex((c) => c.a3 === a3) + 1)).toBe(true);
    });
  });

  it("shows every EU capital from the first zoom", () => {
    const base = JSON.parse(read("places/base.json").toString()) as PlaceRec[];
    const capitals = new Set(base.filter((p) => p[4] === 3).map((p) => p[6]));
    for (const cc of EU_ISO2.split(" ")) expect(capitals.has(cc)).toBe(true);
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
    expect(names(LabelKind.Airport).size).toBeGreaterThan(50);
  });

  it("has roads, railways, sea depth and city lights", () => {
    for (const layer of ["roads", "rails", "depth"]) {
      const lod = meta.layers[layer]?.at(-1) ?? 3;
      expect(parseLayer(read(`${layer}-${lod}.bin`).buffer).attrs.length).toBeGreaterThan(10);
    }
    expect(read("lights.bin").length).toBeGreaterThan(1000);
  });
});
