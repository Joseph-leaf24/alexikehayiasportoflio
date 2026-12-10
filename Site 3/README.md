# Site 3 — Pixel EU

A pan-and-zoom map of the European Union in our own pixel-art style, from the whole EU down to its
villages. Local only, not deployed.

```bash
cd "Site 3"
npm install
npm run dev          # http://localhost:8082
```

Drag to pan, scroll or pinch to zoom, double-click to zoom in (shift for out). With the map focused,
arrow keys pan, `+`/`-` zoom and `0` returns to the whole EU. The search box finds every EU country
and every settlement of 500+ people. The address bar keeps the view (`#zoom/lat/lon`), so a link
opens the same spot.

The panel at the top right switches between two styles and three times of day, and remembers the
choice:

- **Map**: a clean road-map look (pale land, blue water, orange motorways) and **Terrain**: the
  original relief-coloured pixel look with fields and forests.
- **Day**, **Night** (city lights, lit windows and street lamps, glowing roads, moonlit sea) and
  **Live**: the real day/night line for the current moment, with a slider to shift the clock by up
  to 12 hours.

| Command | What it does |
| --- | --- |
| `npm run build` / `npm run preview` | Build the static site / serve it on port 4175 |
| `npm test` | Unit tests (Vitest) |
| `npm run lint` / `npm run typecheck` | ESLint / TypeScript |
| `npm run format` / `npm run format:check` | Prettier |
| `npm run build:data` | Rebuild `public/data` from the open data |

## How it works

No map tiles are downloaded. Every tile is drawn in the browser, pixel by pixel, from compact
geometry (`src/map/render.ts`): 128 × 128 art pixels per tile, scaled up nearest-neighbour, so the
map stays crisp at every zoom. Countries, lakes and urban areas are filled with a scanline
rasteriser, rivers and region lines with Bresenham lines, and coastlines, borders and shallows come
from the filled pixels. The sea is shaded by depth bands. Motorways, trunk and primary roads (with
casings), minor roads, ferries and railways appear as you zoom in. Land colour and relief come from a terrain grid, dithered where it is
coarser than the pixels. From zoom 10, towns are drawn as house clusters sized by population, with
fields and trees around them. Labels use the map's own bitmap font (`src/map/font.ts`, accents
included) and are placed by priority without overlapping: countries, capitals, seas, cities,
regions, mountain ranges, lakes, towns, airports, rivers, villages and ports.

Each tile is drawn once by day and once by night. Night lights come from a population raster built
from the place data. In Live mode the sun's position (`src/map/sun.ts`) picks day or night per pixel,
with a dithered twilight band.

Detail loads with the zoom: four levels of simplified geometry, and settlements in a base file plus
quadtree tiles (zoom 6 and 8), so village data arrives only when you zoom in.

## Data

`scripts/build-data.mjs` downloads the sources into `.cache/` (git-ignored) and writes
`public/data/` (about 25 MB):

- [Natural Earth](https://www.naturalearthdata.com/) 1:10m countries, lakes, rivers (with the Europe
  supplements), region lines, urban areas, glaciers, roads, railways, ports, airports, bathymetry
  and geographic names, and the 1:50m hypsometric relief raster.
  Public domain.
- [GeoNames](https://www.geonames.org/) `cities500`: places of 500+ people in the 27 member states.
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credited on the page.

The art (palette, terrain, houses, fields, markers and font) is original to this site.
