// @vitest-environment node
import { describe, expect, it } from "vitest";
import { parseHash, formatHash } from "../map/ui";
import { decodeTerrarium, Elevation, undelta } from "../map/dem";
import { reliefExaggeration, shadeAt, shadeStep } from "../map/relief";

describe("elevation", () => {
  it("undoes the row-wise deltas of the bundled grid", () => {
    const packed = new Int16Array([5, 2, -3, 10, 0, -10]);
    expect([...undelta(packed, 3, 2)]).toEqual([5, 7, 4, 10, 10, 0]);
  });

  it("decodes terrarium colours to metres, the sea at zero", () => {
    // 32768 + 1000.5 m = 33768.5 → R 131, G 232, B 128
    const rgba = new Uint8Array([131, 232, 128, 255, 120, 0, 0, 255]);
    const out = decodeTerrarium(rgba, new Float32Array(2));
    expect(out[0]).toBeCloseTo(1000.5, 3);
    expect(out[1]).toBe(0);
  });

  it("samples the bundled grid bilinearly and fills a tile's cells", () => {
    const info = { x0: 0, y0: 0, x1: 1, y1: 1, w: 2, h: 2 };
    const e = new Elevation(info, new Int16Array([0, 100, 0, 100]), false);
    expect(e.baseAt(0.5, 0.5)).toBeCloseTo(50, 5);
    expect(e.baseAt(0.25, 0.25)).toBeCloseTo(0, 5);
    const cells = e.cellHeights(0, 0, 0, 2);
    expect(cells.length).toBe(16);
    expect(cells[1 * 4 + 1]).toBeLessThan(cells[1 * 4 + 2]);
    expect(e.loadedZoom(10, 0, 0)).toBe(0);
  });

  it("is flat when there is no grid", () => {
    expect(new Elevation(null, null, false).heightAt(0.5, 0.3)).toBe(0);
  });
});

describe("hill shading", () => {
  const grid = (f: (i: number, j: number) => number) => {
    const N = 3;
    const h = new Float32Array((N + 2) ** 2);
    for (let j = -1; j <= N; j++) for (let i = -1; i <= N; i++) h[(j + 1) * (N + 2) + i + 1] = f(i, j);
    return h;
  };

  it("leaves flat ground as it is and lights slopes facing the north-west", () => {
    expect(
      shadeAt(
        grid(() => 120),
        3,
        1,
        1,
        100,
        1
      )
    ).toBeCloseTo(1, 6);
    // Rising to the east faces west: lit; rising to the west faces east: in shadow
    expect(
      shadeAt(
        grid((i) => i * 50),
        3,
        1,
        1,
        100,
        1
      )
    ).toBeGreaterThan(1);
    expect(
      shadeAt(
        grid((i) => -i * 50 + 500),
        3,
        1,
        1,
        100,
        1
      )
    ).toBeLessThan(1);
  });

  it("does not shade the drop from the coast into the sea", () => {
    expect(
      shadeAt(
        grid((i) => (i < 1 ? -800 : 0)),
        3,
        1,
        1,
        100,
        1
      )
    ).toBeCloseTo(1, 6);
  });

  it("exaggerates the continent more than the close-up, in pixel-art steps", () => {
    expect(reliefExaggeration(4)).toBeGreaterThan(reliefExaggeration(9));
    expect(reliefExaggeration(14)).toBe(1);
    expect(shadeStep(1, 0)).toBe(1);
    expect(shadeStep(0.2, 0.5)).toBeGreaterThanOrEqual(0.5);
    // Lowlands get a gentler version of the same slope
    expect(shadeStep(0.6, 0.5, 0.4)).toBeGreaterThan(shadeStep(0.6, 0.5, 0.9));
  });
});

describe("address bar", () => {
  it("reads old links that carried a bearing and pitch", () => {
    expect(formatHash({ cx: 0.5, cy: 0.5, zoom: 7.25, width: 1, height: 1 })).toBe("#7.25/0.0000/0.0000");
    expect(parseHash("#7.25/0.0000/0.0000/-20.0/55.0")).toMatchObject({ zoom: 7.25, lat: 0, lon: 0 });
  });
});

describe("winter snow", () => {
  it("lies on the Alps and the continental east, not on the mild Atlantic lowlands", async () => {
    const { snowLine } = await import("../map/render");
    // Alps around 47°N: snow above roughly a kilometre
    expect(snowLine(47, 10, 1)).toBeGreaterThan(700);
    expect(snowLine(47, 10, 1)).toBeLessThan(1200);
    // Moscow and Stockholm: down to the ground; Paris and London: none on the lowlands
    expect(snowLine(55.75, 37.6, 1)).toBeLessThan(0);
    expect(snowLine(59.3, 18, 1)).toBeLessThan(0);
    expect(snowLine(48.85, 2.35, 1)).toBeGreaterThan(500);
    expect(snowLine(51.5, -0.1, 1)).toBeGreaterThan(300);
    // Half winter: the line is much higher
    expect(snowLine(47, 10, 0.5)).toBeGreaterThan(snowLine(47, 10, 1) * 1.9);
  });
});

describe("seasons", () => {
  it("colours the year: autumn leaves, bare winter trees, spring blossom, harvest gold", async () => {
    const { seasonOf } = await import("../map/render");
    expect(seasonOf(-1)).toEqual({ autumn: 0, bare: 0, spring: 0, harvest: 0, ploughed: 0 });
    expect(seasonOf(9).autumn).toBe(1); // October
    expect(seasonOf(0).bare).toBe(1); // January
    expect(seasonOf(4).spring).toBe(1); // May
    expect(seasonOf(6).harvest).toBe(1); // July
    expect(seasonOf(6).bare).toBe(0);
  });

  it("turns the other way in the south and fades out across the tropics", async () => {
    const { seasonAt } = await import("../map/render");
    // July: summer in Europe, winter in New Zealand and Patagonia
    expect(seasonAt(6, 48).winter).toBe(0);
    expect(seasonAt(6, -45).winter).toBe(1);
    expect(seasonAt(6, -45).season.bare).toBe(1);
    // April: spring in the north, autumn in the south
    expect(seasonAt(3, -38).season.autumn).toBeGreaterThan(0.5);
    expect(seasonAt(3, -38).season.spring).toBe(0);
    // January: winter in the north, none in the tropics, a little at their edge
    expect(seasonAt(0, 50).winter).toBe(1);
    expect(seasonAt(0, 5).winter).toBe(0);
    expect(seasonAt(0, -5).season.bare).toBe(0);
    expect(seasonAt(0, 25).winter).toBeGreaterThan(0);
    expect(seasonAt(0, 25).winter).toBeLessThan(1);
  });
});
