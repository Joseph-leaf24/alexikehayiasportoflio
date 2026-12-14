/**
 * Tile benchmark (dev only: open /bench.html on the dev server). Times renderTile, day and night,
 * in the terrain style with the real data: satellite colour and the bundled relief, no
 * OpenStreetMap. Nine tiles around six places at each of zooms 3, 6, 9 and 12; the result is
 * also left on window.benchResult for scripts.
 */
import { ColourStore } from "./map/colour";
import { Elevation } from "./map/dem";
import { latToY, lonToX } from "./map/mercator";
import { renderTile } from "./map/render";
import { MapData } from "./map/store";
import { DATA_BASE } from "./map/ui";

const SPOTS = [
  [4.9, 52.37],
  [9.5, 46.6],
  [2.35, 48.85],
  [-3.7, 40.4],
  [24, 61],
  [14, 37.5],
];

async function run() {
  const [data, colour, elev] = await Promise.all([
    MapData.load(DATA_BASE),
    ColourStore.load(DATA_BASE),
    Elevation.load(DATA_BASE),
  ]);
  const art = data.meta.art;
  const day = new Uint32Array(art * art);
  const night = new Uint32Array(art * art);
  const feat = new Uint16Array(art * art);
  const result: Record<string, number> = {};
  // ?z=12 times one zoom only (for profiling)
  const only = Number(new URLSearchParams(location.search).get("z"));
  for (const z of only ? [only] : [3, 6, 9, 12]) {
    const lod = data.lodFor(z);
    const n = 2 ** z;
    const tiles: [number, number][] = [];
    for (const [lon, lat] of SPOTS) {
      const tx = Math.floor(lonToX(lon) * n);
      const ty = Math.floor(latToY(lat) * n);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) tiles.push([tx + dx, ty + dy]);
    }
    for (const [x, y] of tiles) await data.ensureLod(lod, (x + 0.5) / n, (y + 0.5) / n);
    const detail = z >= 6;
    if (detail) for (const [x, y] of tiles) await colour.whenReady(x / n, y / n, (x + 1) / n, (y + 1) / n, 8000);
    const at = colour.sampler(detail);
    const px = colour.pixelSize(detail);
    const reliefs = tiles.map(([x, y]) => (elev.info ? elev.cellHeights(z, x, y, art) : null));
    const once = () =>
      tiles.forEach(([x, y], i) =>
        renderTile(
          data,
          z,
          x,
          y,
          lod,
          { style: "terrain", places: [], osm: null, colour: at ? { at, px } : null, relief: reliefs[i] },
          day,
          night,
          feat
        )
      );
    once();
    const t0 = performance.now();
    for (let k = 0; k < 3; k++) once();
    result[`z${z}`] = +((performance.now() - t0) / (3 * tiles.length)).toFixed(2);
  }
  return result;
}

const out = document.getElementById("out")!;
run().then(
  (r) => {
    (window as unknown as { benchResult: unknown }).benchResult = r;
    out.textContent =
      "ms per tile (day + night)\n" +
      Object.entries(r)
        .map(([z, ms]) => `${z}  ${ms}`)
        .join("\n");
  },
  (e: unknown) => (out.textContent = `Failed: ${String(e)}`)
);
