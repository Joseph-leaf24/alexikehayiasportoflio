import { describe, expect, it } from "vitest";
import { lightOf, ROTATION, THEMES, themeDeck, variant, WEATHER } from "@/battle/level/themes";

/** A small seeded generator, so both deals see the same numbers. */
const seeded = (seed: number) => () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;

describe("battle themes", () => {
  it("every theme has a name, a palette and at least one feature", () => {
    for (const [key, t] of Object.entries(THEMES)) {
      expect(t.key).toBe(key);
      expect(t.name).toBeTruthy();
      expect(t.sky).toHaveLength(3);
      for (const c of t.sky) expect(c).toMatch(/^#[0-9a-f]{6}$/);
      expect(Object.values(t.features).some((w) => (w ?? 0) > 0)).toBe(true);
      expect(WEATHER[t.ambient]).toBeTruthy();
      expect(lightOf(t)).toBeTruthy();
    }
  });

  it("deals themes and variants the same way from the same seed, never one theme twice in a row", () => {
    const deal = () => {
      const rand = seeded(7);
      const next = themeDeck(rand);
      let key: string | undefined;
      return Array.from({ length: 40 }, () => {
        const t = variant(next(key), rand);
        key = t.key;
        return t;
      });
    };
    const dealt = deal();
    expect(dealt).toEqual(deal());
    expect(new Set(dealt.map((t) => t.key)).size).toBeGreaterThan(ROTATION.length / 2);
    expect(dealt.every((t, i) => i === 0 || t.key !== dealt[i - 1].key)).toBe(true);
  });
});
