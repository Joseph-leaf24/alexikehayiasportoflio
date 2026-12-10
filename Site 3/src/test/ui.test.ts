import { describe, expect, it } from "vitest";
import { parseLayer } from "../map/geometry";
import { countryBox, formatHash, parseHash, resultDetail, resultLabel, scaleBar } from "../map/ui";
import { layerBuffer, square } from "./helpers";

describe("ui helpers", () => {
  it("writes and reads the view in the address bar", () => {
    const h = formatHash({ cx: 0.5, cy: 0.5, zoom: 7.25, width: 1, height: 1 });
    expect(h).toBe("#7.25/0.0000/0.0000");
    expect(parseHash("#7.25/48.5/9")).toEqual({ zoom: 7.25, lat: 48.5, lon: 9 });
    expect(parseHash("#nope")).toBeNull();
    expect(parseHash("")).toBeNull();
  });

  it("picks a round scale-bar length that fits", () => {
    const v = { cx: 0.5, cy: 0.5, zoom: 6, width: 800, height: 600 };
    const b = scaleBar(v, 384, 110);
    expect(b.px).toBeLessThanOrEqual(110);
    expect(b.px).toBeGreaterThan(40);
    expect(b.label).toMatch(/^(1|2|5)0* k?m$/);
    expect(scaleBar({ ...v, zoom: 14 }, 384).label).toMatch(/ m$/);
  });

  it("describes search results", () => {
    const country = { a3: "PRT", name: "Portugal", eu: true, label: null, labelRank: 3 };
    expect(resultLabel({ type: "country", country, id: 1 })).toBe("Portugal");
    expect(resultDetail({ type: "country", country, id: 1 })).toBe("EU member state");
    const place = { name: "Porto", x: 0, y: 0, pop: 250000, kind: 2 as const, minZoom: 4, cc: "PT" };
    expect(resultDetail({ type: "place", place })).toBe("City, PT · 250,000 people");
  });

  it("flies to a country's main land, not its far islands", () => {
    const l = parseLayer(
      layerBuffer([
        [5, [square(0.47, 0.37, 0.01), square(0.43, 0.36, 0.002)]],
        [6, [square(0.5, 0.3, 0.05)]],
        [5, [square(0.475, 0.375, 0.001)]],
      ])
    );
    const b = countryBox(l, 5)!;
    expect(b[0]).toBeCloseTo(0.47, 6);
    expect(b[2]).toBeCloseTo(0.48, 6);
    expect(countryBox(l, 9)).toBeNull();
  });
});
