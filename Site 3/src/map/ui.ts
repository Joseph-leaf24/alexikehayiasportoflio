/** Small pure helpers behind the map's UI: address-bar state, the scale bar, search result text. */
import { kmPerUnit, worldPx, xToLon, yToLat, type View } from "./mercator";
import type { Layer } from "./geometry";
import type { Result } from "./search";

export const DATA_BASE = `${import.meta.env.BASE_URL}data/`;

/** Read "#zoom/lat/lon" from the address bar (older links may carry a bearing and pitch after it). */
export function parseHash(hash: string) {
  const m = /^#(-?[\d.]+)\/(-?[\d.]+)\/(-?[\d.]+)(?:\/-?[\d.]+\/-?[\d.]+)?$/.exec(hash);
  if (!m) return null;
  const [zoom, lat, lon] = m.slice(1, 4).map(Number);
  if (!Number.isFinite(zoom + lat + lon)) return null;
  // The map ends at about 85° north and south: a latitude past 90° has no Mercator y at all (NaN)
  return { zoom, lat: Math.max(-85, Math.min(85, lat)), lon };
}

export const formatHash = (v: View) => `#${v.zoom.toFixed(2)}/${yToLat(v.cy).toFixed(4)}/${xToLon(v.cx).toFixed(4)}`;

/** A round distance that fits in about `maxPx` pixels. */
export function scaleBar(v: View, tilePx: number, maxPx = 110) {
  const kmPerPx = kmPerUnit(yToLat(v.cy)) / worldPx(v.zoom, tilePx);
  const maxKm = kmPerPx * maxPx;
  const steps = [1, 2, 5];
  // From 1 m: at zoom 22 even 10 m is several hundred pixels wide
  let best = 0.001;
  for (let e = -3; e <= 4; e++) for (const s of steps) if (s * 10 ** e <= maxKm) best = s * 10 ** e;
  return { px: best / kmPerPx, label: best >= 1 ? `${best} km` : `${Math.round(best * 1000)} m` };
}

const KIND = ["Village", "Town", "City", "Capital"];

export const resultLabel = (r: Result) => (r.type === "country" ? r.country.name : r.place.name);
export const resultDetail = (r: Result) =>
  r.type === "country"
    ? r.country.eu
      ? "EU member state"
      : "Country"
    : `${KIND[r.place.kind]}, ${r.place.cc}${r.place.pop ? ` · ${r.place.pop.toLocaleString("en")} people` : ""}`;

/**
 * The part of a country worth flying to: its largest ring plus every ring near it, so Portugal
 * means the mainland rather than a box reaching out to the Azores.
 */
export function countryBox(layer: Layer, id: number): [number, number, number, number] | null {
  const rings: number[] = [];
  for (let f = 0; f < layer.attrs.length; f++)
    if (layer.attrs[f] === id)
      for (let r = layer.featRing[f]; r < layer.featRing[f] + layer.featRings[f]; r++) rings.push(r);
  if (!rings.length) return null;
  const box = (r: number) => layer.ringBox.subarray(r * 4, r * 4 + 4);
  const area = (r: number) => (box(r)[2] - box(r)[0]) * (box(r)[3] - box(r)[1]);
  const main = rings.reduce((a, b) => (area(b) > area(a) ? b : a));
  const [x0, y0, x1, y1] = box(main);
  const mx = (x1 - x0) * 0.5;
  const my = (y1 - y0) * 0.5;
  const out: [number, number, number, number] = [x0, y0, x1, y1];
  for (const r of rings) {
    const b = box(r);
    if (b[2] < x0 - mx || b[0] > x1 + mx || b[3] < y0 - my || b[1] > y1 + my) continue;
    out[0] = Math.min(out[0], b[0]);
    out[1] = Math.min(out[1], b[1]);
    out[2] = Math.max(out[2], b[2]);
    out[3] = Math.max(out[3], b[3]);
  }
  return out;
}
