import { describe, expect, it } from "vitest";
import { canDraw } from "../map/font";
import { permanentSnow } from "../map/render";
import { fillSettled, settle, settleStyle, type SettleInput } from "../map/settle";
import { carriage, drawSprite, ship } from "../map/sprites";

/** A zoom-z tile over Handan, every pixel built over, with a street every 20 and 24 pixels. */
function input(z: number, over: Partial<SettleInput> = {}): SettleInput {
  const art = 128;
  const M = z >= 15 ? 24 : 3;
  const S = art + 2 * M;
  const tx = Math.floor(((114.49 + 180) / 360) * 2 ** z);
  const ty = Math.floor(0.39 * 2 ** z);
  const road = new Uint8Array(S * S);
  for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) if (i % 20 === 0 || j % 24 === 0) road[j * S + i] = 4;
  return {
    g: { size: S, scale: art * 2 ** z, ox: tx * art - M, oy: ty * art - M },
    z,
    lon: 114.49,
    lat: 36.6,
    mPerPx: (40075000 * 0.8) / (art * 2 ** z),
    builtAt: () => 230,
    people: () => 600,
    lu: new Uint8Array(S * S),
    road,
    rail: new Uint8Array(S * S),
    wet: () => false,
    bld: new Uint16Array(S * S),
    roads: null,
    ...over,
  };
}

describe("buildings where OSM has none", () => {
  it("builds on the built-up ground, clear of the streets", () => {
    const inp = input(16);
    const st = settle(inp);
    expect(st.count).toBeGreaterThan(20);
    const S = inp.g.size;
    const out = new Uint16Array(S * S);
    for (let k = 0; k < st.count; k++) fillSettled(st, k, S, out, k + 1, null, 0);
    let onRoad = 0;
    let built = 0;
    for (let q = 0; q < S * S; q++)
      if (out[q]) {
        built++;
        if (inp.road[q]) onRoad++;
      }
    expect(built).toBeGreaterThan(S * S * 0.15);
    expect(onRoad / built).toBeLessThan(0.02);
  });

  it("leaves alone ground the footprint says is open, and a district OSM has mapped", () => {
    expect(settle(input(15, { builtAt: () => 0 })).count).toBe(0);
    expect(settle(input(15, { builtAt: null })).count).toBe(0);
    const mapped = input(15);
    mapped.bld.fill(1);
    expect(settle(mapped).count).toBe(0);
  });

  it("lays the same houses out whichever tile draws them", () => {
    // Two overlapping grids over the same ground: a house in both is in the same place
    const a = input(16);
    const b = input(16, {});
    b.g = { ...a.g, ox: a.g.ox + 40, oy: a.g.oy + 30 };
    const sa = settle({ ...a, road: new Uint8Array(a.road.length) });
    const sb = settle({ ...b, road: new Uint8Array(b.road.length) });
    const key = (x: number, y: number) => `${Math.round(x * 10)},${Math.round(y * 10)}`;
    const inA = new Set<string>();
    for (let k = 0; k < sa.count; k++) inA.add(key(sa.cx[k] + a.g.ox, sa.cy[k] + a.g.oy));
    let shared = 0;
    for (let k = 0; k < sb.count; k++) if (inA.has(key(sb.cx[k] + b.g.ox, sb.cy[k] + b.g.oy))) shared++;
    expect(shared).toBeGreaterThan(sb.count * 0.4);
  });

  it("builds the way each region does", () => {
    expect(settleStyle(114.49, 36.61)).toBe("slab"); // Handan
    expect(settleStyle(74.34, 31.55)).toBe("compact"); // Lahore
    expect(settleStyle(8.52, 12.0)).toBe("tin"); // Kano
    expect(settleStyle(-94.6, 38.9)).toBe("detached"); // Kansas City
    expect(settleStyle(82.92, 55.03)).toBe("panel"); // Novosibirsk
    expect(settleStyle(-77.04, -12.05)).toBe("compact"); // Lima
  });

  it("raises blocks of flats in a dense Chinese city, houses in its villages", () => {
    const city = settle(input(16, { people: () => 1500 }));
    const village = settle(input(16, { people: () => 200 }));
    const flat = (s: typeof city) => s.flat.reduce((n, v) => n + v, 0) / Math.max(1, s.count);
    expect(flat(city)).toBeGreaterThan(0.9);
    expect(Math.max(...city.height)).toBeGreaterThan(150);
    expect(Math.max(...village.height)).toBeLessThan(150);
  });
});

describe("mountains", () => {
  it("puts the permanent snow line where it really is", () => {
    expect(permanentSnow(46)).toBeGreaterThan(2800);
    expect(permanentSnow(46)).toBeLessThan(3200);
    expect(permanentSnow(28)).toBeGreaterThan(5200);
    expect(permanentSnow(0)).toBeGreaterThan(4500);
    expect(permanentSnow(60)).toBeLessThan(1700);
    expect(permanentSnow(-46)).toBe(permanentSnow(46));
  });
});

describe("names the font can draw", () => {
  it("keeps Latin names (accents and all) and drops other scripts", () => {
    expect(canDraw("Handan")).toBe(true);
    expect(canDraw("Hándān Shì")).toBe(true);
    expect(canDraw("Kraków")).toBe(true);
    expect(canDraw("邯郸市")).toBe(false);
    expect(canDraw("القاهرة")).toBe(false);
  });
});

describe("pixel sprites", () => {
  const gather = (draw: (put: (x: number, y: number) => void) => void) => {
    const px: [number, number][] = [];
    draw((x, y) => px.push([x, y]));
    return px;
  };

  it("draws on the map's pixel grid, turned to the heading", () => {
    const u = 3;
    const sp = carriage(["#f2f2ee", "#1f5fa8", "#c8281e"], true, false, "high-speed", false);
    const flat = gather((put) => drawSprite(sp, 300, 300, 1, 0, 6, u, put, false, 600, 600));
    const turned = gather((put) => drawSprite(sp, 300, 300, Math.SQRT1_2, Math.SQRT1_2, 6, u, put, false, 600, 600));
    for (const [x, y] of [...flat, ...turned]) {
      expect(x % u).toBe(0);
      expect(y % u).toBe(0);
    }
    // 26 m × 3 m at 6 px a metre, in 3 px pixels: about 26 × 6 / 3 by 3 × 6 / 3
    expect(flat.length).toBeGreaterThan(0.8 * 52 * 6);
    expect(flat.length).toBeLessThan(1.2 * 52 * 6);
    expect(Math.abs(turned.length - flat.length) / flat.length).toBeLessThan(0.2);
    const xs = flat.map(([x]) => x);
    expect(Math.max(...xs) - Math.min(...xs)).toBeGreaterThan(140);
  });

  it("keeps a huge sprite to a bounded number of samples", () => {
    const sp = ship(0, true, false, true);
    let n = 0;
    drawSprite(sp, 1000, 1000, 1, 0, 20, 3, () => n++, false, 4000, 4000);
    expect(n).toBeGreaterThan(1000);
    expect(n).toBeLessThan(400000);
  });
});
