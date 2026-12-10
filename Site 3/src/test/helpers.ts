/** Builders for synthetic map data in the binary layout scripts/build-data.mjs writes. */
import type { Meta } from "../map/types";

/** features: [attr, rings as flat [x0, y0, x1, y1, ...] arrays][] */
export function layerBuffer(features: [number, number[][]][]): ArrayBuffer {
  const rings = features.flatMap(([, r]) => r);
  const floats = rings.reduce((n, r) => n + r.length, 0);
  const words = 3 + features.length * 2 + rings.length;
  const buf = new ArrayBuffer(words * 4 + floats * 4);
  const u = new Uint32Array(buf, 0, words);
  const f = new Float32Array(buf, words * 4, floats);
  u.set([features.length, rings.length, floats]);
  let o = 3;
  for (const [attr, r] of features) u.set([attr, r.length], (o += 2) - 2);
  for (const r of rings) u[o++] = r.length / 2;
  f.set(rings.flat());
  return buf;
}

/** A closed square ring (x, y, size) in Mercator units. */
export const square = (x: number, y: number, s: number) => [x, y, x + s, y, x + s, y + s, x, y + s];

export function fakeMeta(over: Partial<Meta> = {}): Meta {
  return {
    art: 16,
    tilePx: 384,
    lods: [0],
    bounds: { x0: 0.4, x1: 0.6, y0: 0.3, y1: 0.4 },
    terrain: { west: -180, north: 85, res: 0.1, w: 36, h: 17 },
    countries: [{ a3: "AAA", name: "Aland", eu: true, label: [0.5, 0.35], labelRank: 2 }],
    placeTiles: { "6": ["32-22"] },
    baseMaxZoom: 5,
    maxPlaceZoom: 14,
    searchShards: ["am"],
    layers: {},
    ...over,
  };
}

/** A fetch stand-in serving the given paths. */
export const fakeFetch =
  (files: Record<string, unknown>) =>
  async (path: string): Promise<Response> => {
    if (!(path in files)) return new Response("missing", { status: 404 });
    const body = files[path];
    if (body instanceof Uint8Array) return new Response(body.slice().buffer as ArrayBuffer);
    return new Response(body instanceof ArrayBuffer ? body : JSON.stringify(body));
  };
