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
  });
});

describe("address bar", () => {
  it("reads old links that carried a bearing and pitch", () => {
    expect(formatHash({ cx: 0.5, cy: 0.5, zoom: 7.25, width: 1, height: 1 })).toBe("#7.25/0.0000/0.0000");
    expect(parseHash("#7.25/0.0000/0.0000/-20.0/55.0")).toMatchObject({ zoom: 7.25, lat: 0, lon: 0 });
  });
});
