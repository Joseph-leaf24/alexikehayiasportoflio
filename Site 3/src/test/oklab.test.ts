import { describe, expect, it } from "vitest";
import { fromOklab, mixOklab, rgba, toOklab, unpack } from "../map/palette";

describe("Oklab blending", () => {
  it("round-trips colours through the two matrices", () => {
    for (const hex of ["#000000", "#ffffff", "#3d7a33", "#c8281e", "#8f6a45", "#1f4fa0"]) {
      const c = rgba(hex);
      const [L, a, b] = toOklab(c);
      const back = unpack(fromOklab(L, a, b));
      unpack(c).forEach((v, k) => expect(Math.abs(back[k] - v)).toBeLessThanOrEqual(1));
    }
  });

  it("keeps the ends and blends perceptually in between", () => {
    const black = rgba("#000000");
    const white = rgba("#ffffff");
    expect(mixOklab(black, white, 0, 4)).toBe(black);
    expect(mixOklab(black, white, 4, 4)).toBe(white);
    // Half way in Oklab lightness is a mid grey near sRGB 99, not the byte average 128
    const [r, g, b] = unpack(mixOklab(black, white, 2, 4));
    expect(r).toBe(g);
    expect(g).toBe(b);
    expect(r).toBeGreaterThan(90);
    expect(r).toBeLessThan(110);
  });
});
