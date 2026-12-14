/**
 * Night lights: every place's people spread over the terrain grid as a Gaussian, then the density
 * in people per km² stored as a byte on a log scale, from LIGHT_MIN (byte 0) to LIGHT_MAX (255).
 *
 * The range is wide on purpose: the countryside of the Low Countries (~100 / km²) sits in the
 * middle, a city's core near the top and only the densest conurbations reach it, so the map can
 * tell a city from the farmland around it (a narrower range saturated whole regions).
 *
 * Shared by build-data.mjs and build-lights.mjs. The renderer reads it back in render.ts.
 */

/** People per km² at byte 0 and at byte 255 (log scale between). */
export const LIGHT_MIN = 3;
export const LIGHT_MAX = 10000;

/**
 * @param {{x: number, y: number, pop: number}[]} places Mercator x, y in [0, 1)
 * @param {{west: number, north: number, res: number, w: number, h: number}} grid
 */
export function buildLights(places, grid) {
  const { west, north, res, w, h } = grid;
  const cellKm = 111.32 / res;
  const sum = new Float32Array(w * h);
  for (const p of places) {
    const lonDeg = p.x * 360 - 180;
    const latDeg = (Math.atan(Math.sinh(Math.PI * (1 - 2 * p.y))) * 180) / Math.PI;
    const col = (lonDeg - west) * res;
    const row = (north - latDeg) * res;
    const pop = Math.max(p.pop, 300);
    // A town's people spread over a few km, a big city's over tens of km
    const sigma = Math.max(0.55, Math.sqrt(pop / 7000) / cellKm);
    const reach = Math.ceil(sigma * 3);
    const norm = pop / (2 * Math.PI * sigma * sigma);
    for (let dy = -reach; dy <= reach; dy++)
      for (let dx = -reach; dx <= reach; dx++) {
        const c = Math.floor(col) + dx;
        const r = Math.floor(row) + dy;
        if (c < 0 || r < 0 || c >= w || r >= h) continue;
        const d2 = (c + 0.5 - col) ** 2 + (r + 0.5 - row) ** 2;
        sum[r * w + c] += norm * Math.exp(-d2 / (2 * sigma * sigma));
      }
  }
  const lo = Math.log10(LIGHT_MIN);
  const span = Math.log10(LIGHT_MAX) - lo;
  const bytes = new Uint8Array(w * h);
  for (let r = 0; r < h; r++) {
    // People per km²: cells are a fixed size in degrees, so they shrink east–west towards the poles
    const area = cellKm * cellKm * Math.max(0.05, Math.cos(((north - (r + 0.5) / res) * Math.PI) / 180));
    for (let c = 0; c < w; c++) {
      const d = sum[r * w + c] / area;
      if (d <= LIGHT_MIN) continue;
      bytes[r * w + c] = Math.min(255, Math.round((255 * (Math.log10(d) - lo)) / span));
    }
  }
  return bytes;
}
