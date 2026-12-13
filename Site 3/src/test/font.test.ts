import { describe, expect, it } from "vitest";
import { crop, hasGlyph, renderText } from "../map/font";

const ink = (b: { bits: Uint8Array }) => b.bits.reduce((n, v) => n + v, 0);
const same = (a: ReturnType<typeof renderText>, b: ReturnType<typeof renderText>) =>
  a.w === b.w && a.h === b.h && a.bits.every((v, i) => v === b.bits[i]);

describe("bitmap font", () => {
  it("draws text cropped to its ink with a halo margin", () => {
    const b = renderText("Paris");
    expect(ink(b)).toBeGreaterThan(20);
    expect(b.h).toBe(7 + 2);
    for (let x = 0; x < b.w; x++) expect(b.bits[x]).toBe(0);
  });

  it("puts marks above and below letters", () => {
    expect(renderText("Å").h).toBeGreaterThan(renderText("A").h);
    expect(renderText("ș").h).toBeGreaterThan(renderText("s").h);
    expect(ink(renderText("é"))).toBeGreaterThan(ink(renderText("e")));
    expect(renderText("ď").w).toBeGreaterThan(renderText("d").w);
  });

  it("has a glyph for every letter in EU place names", () => {
    const unknown = renderText("?");
    const letters = "ăâîșțşţąćęłńóśźżčďěňřšťůžőűäöüßåøæœéèêëàíìóòúùñçõãāēīūļķņģėĖÆŁŚŻŹĄĘÓĆŃŠŽČŘÉÖÜÄÅØŐĐđħĦ’`'-.()/";
    const missing = [...letters].filter((ch) => same(renderText(ch), unknown));
    expect(missing).toEqual([]);
  });

  it("widens with letter spacing", () => {
    expect(renderText("EU", 3).w).toBe(renderText("EU", 1).w + 2);
  });

  it("crops an empty bitmap to a tiny one", () => {
    expect(crop({ w: 5, h: 5, bits: new Uint8Array(25) })).toMatchObject({ w: 2, h: 2 });
  });

  it("has the symbols shop and street names use", () => {
    for (const ch of '+!;#%*=@€£$[]<>|_~^Ω"') expect(hasGlyph(ch)).toBe(true);
    // Quotes and the like are drawn with a similar glyph rather than a question mark
    expect(same(renderText("“Café”"), renderText('"Café"'))).toBe(true);
    expect(same(renderText("F+U"), renderText("F?U"))).toBe(false);
  });
});
