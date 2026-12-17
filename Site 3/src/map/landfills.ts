/**
 * The world's landfills (OpenStreetMap's landuse=landfill areas, packed by
 * scripts/build-landfills.mjs): their outlines, found by tile, for the tile renderer to draw as
 * tips, capped mounds and haul roads (the base map's tiles leave them out).
 */
import { latToY, lonToX } from "./mercator";

/** From this tile zoom landfills are drawn (smaller ones would be a pixel or two). */
export const LANDFILL_ZOOM = 12;

/** Cells across the index (each a 1/256 of the world). */
const CELLS = 256;

export interface Landfills {
  /** Each outline as Mercator x, y pairs. */
  rings: Float32Array[];
  /** Its box: x0, y0, x1, y1 per ring. */
  box: Float32Array;
  /** Ring indices by index cell. */
  cells: Map<number, number[]>;
}

/** Reads the packed file: u32 rings, then per ring u32 points and f32 lon/lat pairs. */
export function parseLandfills(buf: Uint8Array): Landfills {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const n = dv.getUint32(0, true);
  const rings: Float32Array[] = [];
  const box = new Float32Array(n * 4);
  const cells = new Map<number, number[]>();
  let at = 4;
  for (let k = 0; k < n && at + 4 <= buf.byteLength; k++) {
    const m = dv.getUint32(at, true);
    at += 4;
    const r = new Float32Array(m * 2);
    let x0 = 1;
    let y0 = 1;
    let x1 = 0;
    let y1 = 0;
    for (let i = 0; i < m; i++) {
      const x = lonToX(dv.getFloat32(at, true));
      const y = latToY(Math.max(-85, Math.min(85, dv.getFloat32(at + 4, true))));
      at += 8;
      r[i * 2] = x;
      r[i * 2 + 1] = y;
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
    rings.push(r);
    box.set([x0, y0, x1, y1], k * 4);
    for (let cy = Math.floor(y0 * CELLS); cy <= Math.floor(y1 * CELLS); cy++)
      for (let cx = Math.floor(x0 * CELLS); cx <= Math.floor(x1 * CELLS); cx++) {
        const key = cy * CELLS + cx;
        const list = cells.get(key);
        if (list) list.push(k);
        else cells.set(key, [k]);
      }
  }
  return { rings, box, cells };
}

/** The outlines reaching into tile (z, x, y), with `pad` tiles to spare round it. */
export function landfillsFor(lf: Landfills, z: number, x: number, y: number, pad = 0.2): Float32Array[] {
  const n = 2 ** z;
  const x0 = (x - pad) / n;
  const y0 = (y - pad) / n;
  const x1 = (x + 1 + pad) / n;
  const y1 = (y + 1 + pad) / n;
  const out = new Set<number>();
  for (let cy = Math.floor(y0 * CELLS); cy <= Math.floor(y1 * CELLS); cy++)
    for (let cx = Math.floor(x0 * CELLS); cx <= Math.floor(x1 * CELLS); cx++)
      for (const k of lf.cells.get(cy * CELLS + cx) ?? []) {
        const b = k * 4;
        if (lf.box[b] <= x1 && lf.box[b + 2] >= x0 && lf.box[b + 1] <= y1 && lf.box[b + 3] >= y0) out.add(k);
      }
  return [...out].map((k) => lf.rings[k]);
}

/** Whether a Mercator point lies inside a landfill outline. */
export function landfillAt(lf: Landfills, x: number, y: number): boolean {
  for (const k of lf.cells.get(Math.floor(y * CELLS) * CELLS + Math.floor(x * CELLS)) ?? []) {
    const b = k * 4;
    if (x < lf.box[b] || x > lf.box[b + 2] || y < lf.box[b + 1] || y > lf.box[b + 3]) continue;
    const r = lf.rings[k];
    let inside = false;
    for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2)
      if (r[i + 1] > y !== r[j + 1] > y && x < ((r[j] - r[i]) * (y - r[i + 1])) / (r[j + 1] - r[i + 1]) + r[i])
        inside = !inside;
    if (inside) return true;
  }
  return false;
}
