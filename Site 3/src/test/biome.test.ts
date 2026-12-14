// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  BIOME,
  NO_BIOME,
  biomeAt,
  lightLevel,
  paintBiomes,
  terraceAt,
  terraceStep,
  treeLine,
  vnoise,
} from "../map/biome";
import { pack } from "../map/palette";

/** Satellite colours (as the colour store serves them) sampled at places of known land cover. */
const at = (rgb: [number, number, number], lat: number, lon: number, hgt = 100) => biomeAt(pack(rgb), lat, lon, hgt);

describe("biomes", () => {
  it("classes the calibration places", () => {
    expect(at([53, 72, 25], 48.2, 8.2, 700)).toBe(BIOME.Broadleaf); // Black Forest
    expect(at([43, 64, 15], 63.5, 27)).toBe(BIOME.Conifer); // Finnish taiga
    expect(at([66, 97, 30], 53, -8)).toBe(BIOME.Pasture); // Ireland
    expect(at([155, 134, 77], 48.2, 1.6)).toBe(BIOME.Farmland); // Beauce
    expect(at([169, 147, 102], 37.4, -4.5)).toBe(BIOME.Scrub); // Andalusia
    expect(at([161, 142, 102], 48, 55)).toBe(BIOME.Steppe); // Kazakh steppe
    expect(at([238, 194, 145], 30, 5)).toBe(BIOME.Desert); // Sahara
    expect(at([75, 81, 38], 69, 24)).toBe(BIOME.Tundra); // Lapland
    expect(at([208, 208, 203], 73, 55)).toBe(BIOME.Snow); // Novaya Zemlya
    expect(at([116, 127, 95], 46.5, 8, 2600)).toBe(BIOME.Rock); // the Alps above the trees
  });

  it("classes the world's biomes (colours sampled from the raster)", () => {
    expect(at([49, 75, 22], -3.5, -62)).toBe(BIOME.Jungle); // Amazon
    expect(at([51, 73, 25], 0.5, 22, 400)).toBe(BIOME.Jungle); // Congo basin
    expect(at([45, 64, 21], 1, 114)).toBe(BIOME.Jungle); // Borneo
    expect(at([138, 114, 79], -2.3, 34.8, 1500)).toBe(BIOME.Savanna); // Serengeti
    expect(at([192, 171, 125], 14, 0, 300)).toBe(BIOME.Savanna); // Sahel
    expect(at([176, 111, 70], -25, 133, 500)).toBe(BIOME.Desert); // Outback
    expect(at([228, 199, 158], 22, 47, 600)).toBe(BIOME.Desert); // Arabian desert
    expect(at([51, 67, 23], 55, -100, 300)).toBe(BIOME.Conifer); // Canadian taiga
    expect(at([51, 72, 25], 60, 100, 400)).toBe(BIOME.Conifer); // Siberian taiga
    expect(at([135, 114, 75], -46, -69, 500)).toBe(BIOME.Steppe); // Patagonia
    expect(at([113, 110, 67], -35, -61, 50)).toBe(BIOME.Farmland); // Pampas
    expect(at([133, 137, 92], 26.5, 81, 100)).toBe(BIOME.Farmland); // the Ganges plain
    expect(at([255, 255, 255], 72, -40, 2500)).toBe(BIOME.Snow); // Greenland
    expect(treeLine(0)).toBeGreaterThan(3500);
    expect(treeLine(-46)).toBeCloseTo(treeLine(46));
  });

  it("has no biome where there is no colour", () => {
    expect(biomeAt(0, 50, 10, 0)).toBe(NO_BIOME);
  });

  it("puts the tree line high in the south and at sea level in the Arctic", () => {
    expect(treeLine(45)).toBeGreaterThan(1900);
    expect(treeLine(70)).toBe(0);
  });

  it("makes smooth noise in range", () => {
    for (let k = 0; k < 200; k++) {
      const v = vnoise(k * 0.37, k * 0.21, 3);
      expect(v).toBeGreaterThanOrEqual(-0.5);
      expect(v).toBeLessThanOrEqual(0.5);
    }
    // Continuous: a small step changes it a little
    expect(Math.abs(vnoise(10.5, 3.2, 1) - vnoise(10.51, 3.2, 1))).toBeLessThan(0.05);
  });

  it("merges stray pixels into broad areas when zoomed out", () => {
    const art = 8;
    // Pasture everywhere but one lone forest pixel
    const forest = pack([43, 64, 15]);
    const grass = pack([66, 97, 30]);
    // Tile (3, 4, 2) lies at about 41 – 66°N; its pixel (3, 3) is centred at x 35.5 / 64, y 19.5 / 64
    const lone = (x: number, y: number) =>
      Math.abs(x - 35.5 / 64) < 1e-3 && Math.abs(y - 19.5 / 64) < 1e-3 ? forest : grass;
    const out = new Uint8Array(art * art);
    paintBiomes(lone, 1e-6, 3, 4, 2, art, null, out);
    expect([...new Set(out)]).toEqual([BIOME.Pasture]);
  });
});

describe("terraces", () => {
  const N = 4;
  // Heights rising to the east: 0, 0, 300, 300 m (each row), with the one-pixel ring
  const grid = new Float32Array((N + 2) ** 2);
  for (let j = 0; j < N + 2; j++) for (let i = 0; i < N + 2; i++) grid[j * (N + 2) + i] = i >= 3 ? 300 : 0;

  it("bands the height and marks the edges", () => {
    const step = 200;
    const lowFlat = terraceAt(grid, N, 0, 1, step);
    const highEdge = terraceAt(grid, N, 2, 1, step); // its western neighbour is lower: the lit edge
    expect(lowFlat >> 2).toBe(0);
    expect((lowFlat & 3) - 1).toBe(0);
    expect(highEdge >> 2).toBe(1);
    expect((highEdge & 3) - 1).toBe(1);
  });

  it("stops the terraces close up", () => {
    expect(terraceStep(5)).toBeGreaterThan(0);
    expect(terraceStep(14)).toBe(0);
  });

  it("lights in three steps plus the rim", () => {
    expect(lightLevel(1, 0, 100)).toBe(0);
    expect(lightLevel(0.5, -1, 1000)).toBe(-2);
    expect(lightLevel(1.5, 1, 1000)).toBe(2);
  });
});
