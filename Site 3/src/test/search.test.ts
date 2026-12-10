import { describe, expect, it, vi } from "vitest";
import { Search, fold, letters, placeZoom, shardKey } from "../map/search";
import { toPlace, type PlaceRec } from "../map/types";
import { fakeFetch, fakeMeta } from "./helpers";

const rec = (name: string, pop: number, kind = 0): PlaceRec => [name, 0.5, 0.33, pop, kind, 9, "NL"];

describe("search", () => {
  it("folds accents and punctuation the way the build script does", () => {
    expect(fold("Łódź")).toBe("lodz");
    expect(fold("Straße")).toBe("strasse");
    expect(fold("Næstved")).toBe("naestved");
    expect(letters("'s-Hertogenbosch")).toBe("shertogenbosch");
    expect(shardKey("Århus")).toBe("ar");
    expect(shardKey("Y")).toBe("y_");
  });

  it("finds countries and places by prefix, biggest first", async () => {
    const meta = fakeMeta({
      countries: [
        { a3: "AMS", name: "Amsterland", eu: false, label: [0.5, 0.3], labelRank: 3 },
        { a3: "AMX", name: "Amerland", eu: true, label: [0.5, 0.3], labelRank: 3 },
      ],
    });
    const files = {
      "search/am.json": [rec("Amersfoort", 150000, 2), rec("Amsterdam", 900000, 3), rec("Ammerzoden", 3000)],
    };
    const fetcher = vi.fn(fakeFetch(files));
    const s = new Search(meta, fetcher);
    const r = await s.query("Ams");
    expect(r.map((x) => (x.type === "country" ? x.country.name : x.place.name))).toEqual(["Amsterland", "Amsterdam"]);
    const all = await s.query("am");
    expect(all[0]).toMatchObject({ type: "country", country: { name: "Amerland" } });
    expect(all.filter((x) => x.type === "place").map((x) => (x.type === "place" ? x.place.name : ""))).toEqual([
      "Amsterdam",
      "Amersfoort",
      "Ammerzoden",
    ]);
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(await s.query("zz")).toEqual([]);
    expect(await s.query("  ")).toEqual([]);
  });

  it("zooms deep enough for the place's label", () => {
    expect(placeZoom(toPlace(rec("A", 1)))).toBe(10.5);
    expect(placeZoom({ ...toPlace(rec("A", 1)), minZoom: 3 })).toBe(8);
    expect(placeZoom({ ...toPlace(rec("A", 1)), minZoom: 14 })).toBe(13.5);
  });
});
