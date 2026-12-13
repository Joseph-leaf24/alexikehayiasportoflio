# Site 3 — Pixel Europe

A living pan-and-zoom map of Europe in our own pixel-art style, made to work as a wallpaper: from the
whole continent down to about 5 cm a pixel, with trains, ships, planes, traffic and people on the
move.
Local only, not deployed.

```bash
cd "Site 3"
npm install
npm run dev          # http://localhost:8082
```

Drag to pan, scroll or pinch to zoom, double-click to zoom in (shift for out). With the map focused,
arrow keys pan, `+`/`-` zoom and `0` returns to the whole of Europe. The search box finds every
country and every settlement of 500+ people. The address bar keeps the view (`#zoom/lat/lon`), so a
link opens the same spot.

The map covers the continent of Europe, with Turkey, Russia west of the Urals, the Caucasus,
western Kazakhstan, Cyprus, Iceland and the Arctic islands, and North Africa from Morocco to
Egypt, all in the same detail. Land of Asia inside the frame (the Middle East) is drawn as open sea.

The panel at the top right picks a style, the time of day, what shows (Life, Sky, Names) and the
view (Wallpaper, full screen, the overview map, help), and remembers the choice. The overview map in
the bottom left frames where you are; click it to go somewhere. Press `?` for the keyboard
shortcuts and a legend of every marker. The credits are a short line with an `i` for the full list.

**Wallpaper mode** (`W`, or open the page with `?wallpaper`) hides everything but the map and a
pixel clock, and tours Europe slowly: it flies between about twenty views (Amsterdam's canals, the
Alps, Monaco, Venice, the fjords, Istanbul…), drifting gently while it holds each one. Touching the
map pauses the tour for a minute; a small bar at the top (on hover) switches the tour, the clock and
names, and `Esc` leaves.

Tiles are drawn by a pool of background workers (`src/map/tileWorker.ts`, `src/map/tilePool.ts`),
one per spare core, so panning and zooming never wait for a dense city: a full screen of central
Amsterdam at zoom 16 fills in in about a second.

The styles:

- **Terrain** (the default): true satellite colour (NASA Blue Marble at 8K) turned into pixel art,
  with hill shading from real elevation, so mountains, valleys and plateaus read at every zoom.
  Woods show as canopies of crowns, spruce and pine in the north and the mountains, oak and beech
  below; beaches as pale sand, rocky shores dark; shallows turquoise in warm seas and grey-green in
  the north, with surf on the shore and wave crests out at sea. Roofs and walls follow the region:
  terracotta and white around the Mediterranean, slate in Britain and northern France, red clay in
  central Europe, painted metal in the Nordics, grey and green tin further east.
- **Map**: a clean road-map look (pale land, blue water, orange motorways).
- **Day**, **Night** (city lights, lit windows and street lamps, glowing roads, headlights, moonlit
  sea) and **Live**: the real day/night line for the current moment, with a slider to shift the
  clock by up to 12 hours.
- **Sky on/off**: clouds drift over the map with the wind, their shadows sliding across the ground
  (weather systems over the continent, single clouds over a town; close up only their shadows
  pass); sunlight glints on the water; flocks of birds cross in V formation and gulls wheel over
  harbours; smoke drifts from industrial sites; at night the northern lights sway over the far
  north.
- **Life on/off**: planes fly between the airports (with contrails and shadows), ships cross the
  open sea and turn away from land, ferries run their routes, trains follow the real railways (and
  carry on across tile edges and junctions), barges go up the rivers, from zoom 12 cars and trams
  fill the streets and from zoom 17 people walk the footpaths and pavements. Close up everything is
  drawn at its real size and moves at its real speed: cars keep to the right with headlights at
  night, trains are 26 m carriages with lit windows, container ships carry rows of boxes, and yachts sail along the coasts. Off by
  default when the system asks for reduced motion.
- **Trains of every country**: each country has its own fleet in its operators' liveries:
  - high-speed, intercity, regional, night and freight trains, from NS Sprinters and ICEs to Railjets,
    Frecciarossas, AVEs, Sapsans, YHTs and Al Boraq;
  - local trains pick from the country they are in, with now and then a visitor from across the border
    (an ICE in Belgium, a Nightjet in Italy).
- **Timetabled trains across the continent** (zoom 5 to 10):
  - about 200 real services, national and international, run on the actual railway network to a timetable
    on a sped-up clock (an hour of timetable a minute), stopping at their stations;
  - they include the Eurostar under the Channel, Nightjets from Vienna to Amsterdam and Rome, the iron-ore
    trains from Kiruna to Narvik, the Orient Express heritage run to Istanbul, and the Trans-Siberian over
    the Urals into Asia;
  - YHT trains from Istanbul to Ankara cross under the Bosphorus by the Marmaray.
- **Timetabled ferries** (zoom 5 to 12): 55 real lines, routed around the coasts across open water:
  - the Channel, the North Sea and the Baltic;
  - from Spain, France and Italy to Morocco, Algeria and Tunisia;
  - out to the Faroes, Iceland and the Canaries, and across the Caspian.
- **Train and ferry cards**: rest the mouse on a timetabled train or ferry to see its service,
  operator, next stop and destination, with a swatch of its livery.

Close up (zoom 15 to 22) everything is drawn at its real size in metres:

- Roads at their true width in asphalt (coarse grain and drain covers right up close), with kerbs,
  pavements and street lamps (pools of light at night) in towns, cars parked along side streets,
  zebra crossings where footpaths cross, lane lines and edge lines on motorways and dashed centre
  lines on main roads; footpaths paved, tracks dirt. Railways as ballast, sleepers and two steel rails; trams as rails in
  the street.
- Buildings with their real roof shapes: plain rectangles get a gable (or hipped ends), and L-, T-
  and U-shaped buildings a hipped roof that follows their outline (from a distance-to-edge map of
  each footprint). Roofs carry tile rows, chimneys, dormers, skylights and solar panels on
  south-facing slopes; churches (any building with a place of worship in it) are slate or copper
  with a gold cross; flat roofs are gravel, bitumen, membrane or sedum with plant boxes and solar
  rows. The building's own colour from OSM (brick, plaster) shows along its shaded edges, and every
  building casts a shadow to the south-east as long as it is tall. At night the light shows at
  the walls and in skylights.
- Orchards in rows of fruit trees, vineyards in rows of vines, allotments as a patchwork of plots
  and sheds, and glasshouses as panes in white frames (glowing orange at night, as in Westland).
- Street lamps along every town street from zoom 13 (at night the street grid glows as it does
  from the air; close up each lamp has a pool of light, and by day a post and its shadow).
- Town squares and pedestrian streets paved in slabs, station platforms with their yellow safety
  line, wooden piers, and bridge decks over the water.
- Bridges rise over what they cross (parapets, and a shadow on the road, rail or water below);
  one-way streets have white arrows; round tanks and silos are drawn as cylinders; some towers
  carry a helipad; marinas fill with moored boats along their piers; southern beaches have rows
  of parasols near the water.
- Names as on a street map: neighbourhoods and hamlets, parks, lakes and rivers, and road-number
  shields (white on blue for motorways, red for trunk roads, green for primary roads).
- Airports with their runway markings (dashed centrelines, threshold bars), yellow taxi lines and
  planes parked at the stands; rail yards with strings of freight wagons on the sidings; golf
  courses with fairways, greens and bunkers; playgrounds; vineyards whose rows follow the
  contours of the slope.
- In the **Live** view the colours follow the real season: autumn leaves in October, bare grey
  branches and ploughed fields in winter, fresh green and blossom in the orchards in spring, golden
  grain at harvest. In winter snow lies above a snow line that drops with
  latitude and towards the continental east (about 1000 m in the Alps, the ground in Scandinavia
  and Russia), covering fields, dusting trees and whitening roofs.
- Hospitals with a helipad and its red H on the roof, school grounds with asphalt yards and
  painted courts, cliffs where the land rises steeply from the sea, and container stacks along
  port quays.
- Stone quays along town canals and harbours, swimming pools with their coping, cemeteries in
  rows of graves, tennis courts in clay or hard court with their lines, house numbers from zoom
  19 and bus stops from zoom 18; canals, rivers and lakes in their real muted teal close up.
- Rows of street trees along town pavements, and sports pitches with their lines (football
  pitches get the centre circle, penalty and goal areas at their real size).
- Woods, parks, gardens and open country as individual trees, each crown lit from the north-west
  with its shadow beside it; lawns with tufts; fields with crop rows, tramlines and hedgerows.
- Names: mountain peaks with their heights from zoom 10 (the highest first), and from zoom 16
  cafés and restaurants, shops, museums and sights, churches, hospitals and pharmacies, schools,
  stations and hotels, each with its own marker, and street names.

| Command | What it does |
| --- | --- |
| `npm run build` / `npm run preview` | Build the static site / serve it on port 4175 |
| `npm test` | Unit tests (Vitest) |
| `npm run lint` / `npm run typecheck` | ESLint / TypeScript |
| `npm run format` / `npm run format:check` | Prettier |
| `npm run build:data` | Rebuild `public/data` (vectors, places, labels) from the open data |
| `npm run build:elevation` | Rebuild the relief grid (`elevation.bin`) from Terrain Tiles |
| `npm run build:colour` | Rebuild the 8K true-colour raster (`colour/`) from NASA GIBS |

Run `build:data` first: the other two read the map's box from its `meta.json`.

## Design: calm by default, detail where you look

The map follows a few cartographic rules so it stays readable as a wallpaper:

- **One focus per zoom.** Zoomed out: coastlines, countries, capitals and motorways. Mid zooms:
  main roads and towns. Close up: every street, building and tree. Fields, woods and towns are
  flat colour until the zoom where their real detail can be drawn.
- **A quiet base.** The satellite colour is smoothed when zoomed out, slightly desaturated and
  lightened, and posterised into flat areas; there is no dithering on land, sea or relief. Hill
  shading is gentle in the lowlands and strongest in the mountains, with blue-grey shadows.
- **Roads by rank.** Motorways stand out; minor roads are thin and blend into the land until you
  zoom in; outlines are a darker shade of each road rather than black.
- **A label budget.** Countries, capitals, seas and cities always show; other names stop once
  about 14% of the screen is covered, the share people find most readable.
- **Real densities.** Traffic is counted from the roads, tracks and waterways in view times a
  real number per kilometre (busy motorways, the odd car in a side street, a few tour boats on a
  canal; fewer by night), ships gather round the real ports, and every kind is capped per screen
  so streets and water never flood.
- **Gentle motion.** Clouds are sparse and translucent (only their shadows pass close up), lights
  never blink, and traffic follows the real rules: one-way roads in their direction, cars in
  their lane, parked cars in parking strips, and similar speeds on the same road.

## How it works

Every tile is drawn in the browser, pixel by pixel (`src/map/render.ts`): 128 × 128 art pixels per
tile, scaled up nearest-neighbour, so the map stays crisp at every zoom (1 to 22). Countries, lakes
and urban areas are filled with a scanline rasteriser, rivers and region lines with Bresenham lines,
and coastlines, borders and shallows come from the filled pixels. Land colour comes from the 8K
satellite raster (`src/map/colour.ts`, dithered), relief from elevation (`src/map/dem.ts`,
`src/map/relief.ts`): stepped, dithered light from the north-west, exaggerated more when zoomed out.
Labels use the map's own bitmap font (`src/map/font.ts`, accents included) and are placed by
priority without overlapping.

Detail streams in and out with the zoom:

- Natural Earth geometry at four levels of detail, and settlements in a base file plus quadtree
  tiles (zoom 6 and 8), so village data arrives only when you zoom in.
- From zoom 4 the browser streams elevation tiles (Terrain Tiles on AWS), finer as you zoom in.
- From zoom 7 the browser streams OpenStreetMap vector tiles from OpenFreeMap (`src/map/osm.ts`,
  decoded in a worker, `src/map/osmWorker.ts`): motorways first, then every road class down to
  paths, railways, trams, rivers and canals, land use (woods, fields, parks, industry, airports,
  beaches), every building footprint from zoom 13, and the names of places, peaks and streets. The
  centre of the view loads first; tiles that leave the view are dropped from the queue. Past
  zoom 14 (OpenFreeMap's deepest) the same tiles are drawn ever larger; their coordinates are kept
  local to the tile, so they stay exact to a fraction of a pixel at zoom 22. The tiles merge every
  building of one height into one feature; the worker splits them back into one per building.

Each tile is drawn once by day and once by night. Night lights come from a population raster built
from the place data. In Live mode the sun's position (`src/map/sun.ts`) picks day or night per pixel,
with a dithered twilight band.

The moving things (`src/map/life.ts`) live on their own canvas over the tiles, redrawn 30 times a
second. Their tracks are the map's own data in view: OpenStreetMap railways, streets and rivers close
up, Natural Earth railways and ferry routes further out, the airports for planes, and the drawn
tiles' water for ships.

The timetabled services build on that:
- `src/map/railways.ts` joins Natural Earth's main lines into one graph and lays each route on it
  with Dijkstra, station to station.
  - A leg with no line between its stations, or only by a long way round, runs out of sight: a
    tunnel, a train ferry or a gap in the data.
  - Trains leave every so often from each end, accelerate, brake and wait at each stop.
- `src/map/ferries.ts` routes each ferry line across the water with A* on a grid of land cells
  around each leg: fine on short legs (fjords, harbours), coarse on long crossings.
- `src/map/trains.ts` holds each country's fleet and liveries.
- `src/test/railways.test.ts` checks that the routes stay on the rails and the ferries off the land.

## Data

`scripts/build-data.mjs` downloads the sources into `.cache/` (git-ignored) and writes
`public/data/`:

- [Natural Earth](https://www.naturalearthdata.com/) 1:10m countries, lakes, rivers (with the Europe
  supplements), region lines, urban areas, glaciers, roads, railways, ports, airports, bathymetry
  and geographic names, and the 1:50m hypsometric relief raster. Public domain.
- [GeoNames](https://www.geonames.org/) `cities500`: places of 500+ people in every country on the
  map. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credited on the page.
- [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) on AWS (SRTM, EU-DEM, GMTED2010,
  ETOPO1 and others): `scripts/build-elevation.mjs` mosaics zoom-6 tiles into a 3072-wide grid
  (about 4.7 MB); the browser streams finer tiles straight from AWS.
- [NASA Blue Marble Next Generation](https://visibleearth.nasa.gov/collection/1484/blue-marble) via
  NASA GIBS: `scripts/build-colour.mjs` mosaics zoom-8 tiles into an 8192 × 9230 raster in WebP
  chunks (about 6 MB). Public domain.
- [OpenStreetMap](https://www.openstreetmap.org/copyright) via
  [OpenFreeMap](https://openfreemap.org/) (OpenMapTiles schema), streamed at run time. ODbL;
  credited on the page.

The art (palette, terrain, houses, fields, trains, ships, planes, markers and font) is original to
this site.
