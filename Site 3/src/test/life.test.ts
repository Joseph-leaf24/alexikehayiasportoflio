// @vitest-environment node
import { describe, expect, it } from "vitest";
import { Network, Path, dir8 } from "../map/life";
import { TOWN_REGIONS, coniferShare, shallowsAt, townColours } from "../map/regional";

describe("moving along tracks", () => {
  it("measures a path and finds points and headings along it", () => {
    const p = new Path(new Float64Array([0, 0, 3, 0, 3, 4]));
    expect(p.length).toBeCloseTo(7, 9);
    const a = p.at(1.5, 1);
    expect([a.x, a.y, a.dx, a.dy]).toEqual([1.5, 0, 1, 0]);
    const b = p.at(5, -1);
    expect(b.x).toBeCloseTo(3, 9);
    expect(b.y).toBeCloseTo(2, 9);
    expect(b.dy).toBeCloseTo(-1, 9);
    // Past either end it stays at the end
    expect(p.at(99, 1).y).toBeCloseTo(4, 9);
  });

  it("carries on along the next piece of track, keeping its heading", () => {
    // Two pieces cut at a tile edge, overlapping a little, and a branch going back
    const a = new Path(new Float64Array([0, 0, 10, 0]));
    const b = new Path(new Float64Array([9, 0.1, 20, 0.1]));
    const back = new Path(new Float64Array([10, 0, 0, 5]));
    const net = new Network([a, b, back], 2);
    const next = net.continueFrom(10, 0, 1, 0, 0.5, a);
    expect(next?.path).toBe(b);
    expect(next?.dir).toBe(1);
    expect(next?.s).toBeCloseTo(1, 1);
    // Nothing near the far end of b: the line ends there
    expect(net.continueFrom(20, 0.1, 1, 0, 0.5, b)).toBeNull();
  });

  it("keeps a train on its own track: no turning onto a crossing line", () => {
    const a = new Path(new Float64Array([0, 0, 10, 0]));
    // A line crossing where a ends, and one alongside a little off
    const cross = new Path(new Float64Array([10, -5, 10, 5]));
    const beside = new Path(new Float64Array([9.5, 0.4, 20, 0.4]));
    // Any way on at all: with only the crossing line there, round the corner onto it
    expect(new Network([a, cross], 2).continueFrom(10, 0, 1, 0, 0.5, a)?.path).toBe(cross);
    expect(new Network([a, cross], 2).continueFrom(10, 0, 1, 0, 0.5, a, undefined, undefined, 0.94)).toBeNull();
    const net = new Network([a, cross, beside], 2);
    // Nearly straight on only: the line alongside, the crossing one never
    expect(net.continueFrom(10, 0, 1, 0, 0.5, a, undefined, undefined, 0.94)?.path).toBe(beside);
    expect(net.continueFrom(10, 0, 1, 0, 0.1, a, undefined, undefined, 0.82)).toBeNull();
    // A track running past alongside (not starting here) is not taken in place of one that ends
    const passing = new Path(new Float64Array([0, 0.4, 20, 0.4]));
    const net2 = new Network([a, passing], 2);
    expect(net2.continueFrom(10, 0, 1, 0, 0.5, a, undefined, undefined, 0.94, true)).toBeNull();
    expect(net.continueFrom(10, 0, 1, 0, 0.5, a, undefined, undefined, 0.94, true)?.path).toBe(beside);
  });

  it("draws sprites in eight directions", () => {
    expect(dir8(1, 0)).toEqual([1, 0]);
    expect(dir8(0.7, 0.7)).toEqual([1, 1]);
    expect(dir8(0, -1)).toEqual([0, -1]);
    expect(dir8(-1, 0.1)).toEqual([-1, 0]);
  });
});

describe("regional colours", () => {
  it("gives towns the roofs of their region", () => {
    expect(townColours(14.4, 40.85)).toBe(TOWN_REGIONS.italy); // Naples
    expect(townColours(-3.7, 40.4)).toBe(TOWN_REGIONS.iberia); // Madrid
    expect(townColours(-0.1, 51.5)).toBe(TOWN_REGIONS.britain); // London
    expect(townColours(18.07, 59.33)).toBe(TOWN_REGIONS.nordic); // Stockholm
    expect(townColours(37.6, 55.75)).toBe(TOWN_REGIONS.east); // Moscow
    expect(townColours(13.4, 52.5)).toBe(TOWN_REGIONS.central); // Berlin
    expect(townColours(28.97, 41.0)).toBe(TOWN_REGIONS.aegean); // Istanbul
    expect(townColours(4.36, 52.01)).toBe(TOWN_REGIONS.lowlands); // Delft
    expect(townColours(2.35, 48.86)).toBe(TOWN_REGIONS.north); // Paris
  });

  it("turns forests to conifers in the north and up the mountains", () => {
    expect(coniferShare(45, 200)).toBeLessThan(0.3);
    expect(coniferShare(62, 100)).toBe(1);
    expect(coniferShare(46, 1500)).toBe(1);
  });

  it("colours warm shallows turquoise", () => {
    expect(shallowsAt(37)).not.toBe(shallowsAt(55));
  });
});
