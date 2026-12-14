# Site 3 — Pixel World

A living pan-and-zoom map of the whole world in our own pixel-art style, made to work as a
wallpaper: from the globe down to about 5 cm a pixel, with trains, ships, planes, traffic and
people on the move.
Local only, not deployed.

```bash
cd "Site 3"
npm install          # again after pulling, if package.json changed
npm run dev          # http://localhost:8082
```

Drag to pan, scroll or pinch to zoom, double-click to zoom in (shift for out). As on Google Maps the
world goes on round: pan east or west past 180° and it comes back again, without end. North and
south the map always fills the window, windowed or full screen: zoomed out as far as it goes the
world is as tall as the window, and the poles stop at its edges rather than leaving an empty band. With the map focused,
arrow keys pan, `+`/`-` zoom and `0` returns to the whole world. The search box finds every
country and every settlement of 500+ people on Earth (about 227 000). The address bar keeps the view (`#zoom/lat/lon`), so a
link opens the same spot.

The map covers the whole world in Web Mercator, from 85°S to 85°N (Antarctica and the Arctic
included), every continent in the same detail. It opens on the whole globe.

The panel at the top right picks a style, the time of day, a train to follow, filters and looks,
what shows (Life, Sky, Names) and the
view (Wallpaper, full screen, save as PNG, the overview map, help), and remembers the choice. The
camera button (or `P`) saves exactly what the map shows, names and traffic included, as a PNG at
the screen's resolution, ready to use as a desktop wallpaper. With the mouse on the map, the status
line under the overview map gives the height of the ground and the land there (farmland, conifer
forest, steppe…). The overview map in
the bottom left frames where you are; click it to go somewhere. Press `?` for the keyboard
shortcuts and a legend of every marker. The eye button at the end of the settings (or `H`) hides
every panel, leaving only the map and a faint eye in the corner to bring them back. The sources
and their licences sit behind the small `i` in the bottom corner.

**Wallpaper mode** (`W`, or open the page with `?wallpaper`) hides everything but the map and a
pixel clock, and tours the world slowly: it flies between about forty views (Amsterdam's canals,
the Alps, Venice, Manhattan, Tokyo, Rio, Sydney Harbour, the Himalaya, the Grand Canyon…), drifting gently while it holds each one. Touching the
map pauses the tour for a minute; a small bar at the top (on hover) switches the tour, the clock and
names, and `Esc` leaves.

Tiles are drawn by a pool of background workers (`src/map/tileWorker.ts`, `src/map/tilePool.ts`),
one per spare core, so panning and zooming never wait for a dense city. The page loads the data
once and hands each worker its terrain, lights and colour overview, so they start in about 30 ms;
a tile goes to the worker that already holds its OpenStreetMap tile; a building is filled once
(its shadow swept down the diagonal in one pass), and houses smaller than a pixel cost next to
nothing: a full screen of central
Amsterdam at zoom 16 fills in in about a second. Zooming stays smooth (about 120 frames a second, the
slowest frame around 20 ms, over New York or Tokyo):
- the world's train and ferry routes are laid in a worker of their own (`src/map/railWorker.ts`,
  `src/map/railFeed.ts`), so building the railway graph never holds up a frame;
- the page only notes which true-colour chunks have arrived (the workers decode their own copies);
- only the trains on routes through the view are worked out each frame;
- the census of local traffic waits until a zoom settles, and the address bar is rewritten at most
  every 300 ms.

The styles:

- **Terrain** (the default): a painted pixel map, like the overworld of a classic strategy game.
  The satellite colour (NASA Blue Marble, 32 768 pixels round the world) only says what grows
  where: every pixel is one of twelve biomes (farmland, pasture, broadleaf wood, conifer forest,
  Mediterranean scrub, steppe, desert, tundra and alpine meadow, bare rock, snow, tropical
  rainforest, savanna), each painted in its own flat colours, by climate belt: rainforest in the
  Amazon, the Congo and Borneo, savanna across Africa, northern Australia and the cerrado, the
  boreal forest of Canada and Siberia, the dry steppes of Central Asia, the High Plains and
  Patagonia, Mediterranean scrub in California, Chile, the Cape and southern Australia. Hills
  rise in stepped terraces from real elevation, each a little paler, with a lit edge on the
  north-west and a shaded one below, and slopes take three flat steps of light. The mountains
  come from the real heights too: snow that lies all year above the climate's snow line (about
  3000 m in the Alps, 5000 m and more in the Himalaya and the Andes, 1300 m in Norway), grey
  crags on the steepest slopes with scree below, a dark thread down every gully, ravine and coulee
  and a pale one along every ridge, only in hilly country so the plains stay calm. Woods show as
  canopies of round crowns, spruce and pine in the north and the mountains, oak and beech below;
  beaches as pale sand, rocky shores dark; shallows turquoise in warm seas and grey-green in
  the north, with surf on the shore and wave crests out at sea. Roofs and walls follow the region:
  terracotta and white around the Mediterranean, slate in Britain and northern France, red clay in
  central Europe, painted metal in the Nordics, grey and green tin further east; shingle and
  metal in North America, terracotta in Latin America, grey and blue glazed tiles in East Asia,
  pale flat roofs from North Africa to India, corrugated tin across Africa and Oceania.
- **Map**: a clean road-map look (pale land, blue water, orange motorways).
- **Day**, **Night** (city lights, lit windows and street lamps, glowing roads, headlights, moonlit
  sea) and **Live**: the real day/night line for the current moment, with a slider to shift the
  clock by up to 12 hours.
- **Sky on/off**: clouds drift over the map with the wind, their shadows sliding across the ground
  (weather systems over the continent, single clouds over a town; close up only their shadows
  pass); sunlight glints on the water; flocks of birds cross in V formation and gulls wheel over
  harbours; smoke drifts from industrial sites; at night the northern lights sway over the far
  north and the southern lights over the Southern Ocean.
- **Life on/off**: planes fly between the airports (with contrails and shadows), ships cross the
  open sea and turn away from land, ferries run their routes, trains follow the real railways (and
  carry on across tile edges and junctions), barges go up the rivers, from zoom 12 cars and trams
  fill the streets and from zoom 17 people walk the footpaths and pavements. Close up everything is
  drawn at its real size and moves at its real speed, as pixel art on the map's own pixel grid
  (`src/map/sprites.ts`), turning in crisp steps like the coast it passes:
  - trains are 26 m carriages with their livery along the sides, a band of windows (lit at night),
    grey roofs with air-conditioning boxes, a pantograph and a cab or the long nose of a high-speed
    train; freight trains have a locomotive with its roof fans and wagons of containers, tanks,
    coal, ore or timber; further out a train is as long as it really is, with a dark coupling
    between carriages;
  - container ships carry bays of boxes in every colour, tankers their pipe run and manifold, bulk
    carriers their hatches and deck cranes, each with its bridge and funnel aft and a foaming wake;
    ferries (the timetabled ones too, in their line's colours) show their decks, windows,
    lifeboats and funnels; barges their hold and wheelhouse; yachts their sail;
  - cars keep to the right with headlights at night, and planes cast their shadow far below.

  Off by default when the system asks for reduced motion.
- **Trains of every country**: each country has its own fleet in its operators' liveries:
  - high-speed, intercity, regional, night and freight trains, from NS Sprinters and ICEs to Railjets,
    Frecciarossas, AVEs, Sapsans, YHTs and Al Boraq;
  - local trains pick from the country they are in, with now and then a visitor from across the border
    (an ICE in Belgium, a Nightjet in Italy).
- **Timetabled trains across the world** (zoom 5 to 10):
  - about 725 real services on every continent with railways, national and international, run on the
    actual railway network to a timetable
    on a sped-up clock (an hour of timetable a minute), stopping at their stations, half as often again
    as the timetable says so the lines stay busy (daily trains stay daily);
  - long runs cross the continent: freight from Hamburg to Budapest, Gdańsk to Trieste and Antwerp to
    Barcelona, the European Sleeper from Brussels to Prague, TGVs from Lille to Marseille, AVEs to
    Seville, Italo from Turin to Naples;
  - they include the Eurostar under the Channel, Nightjets from Vienna to Amsterdam and Rome, the iron-ore
    trains from Kiruna to Narvik, the Orient Express heritage run to Istanbul, and the Trans-Siberian all
    the way from Moscow to Vladivostok;
  - YHT trains from Istanbul to Ankara cross under the Bosphorus by the Marmaray;
  - beyond Europe: Shinkansen, Fuxing and KTX trains, China Railway Express freight to Duisburg; Vande
    Bharat, Rajdhani and freight-corridor trains across India; Amtrak, VIA Rail's Canadian, Rocky
    Mountaineer and the American freight lines; the Tren Maya, Carajás ore trains and the Tren a las
    Nubes; Rovos Rail via Polokwane, the Indian Pacific and the Ghan from Adelaide to Darwin;
  - lines newer than the railway data run too: the Haramain high-speed railway, Saudi Arabia's
    north–south line, Etihad Rail, the Laos–China railway, Whoosh to Bandung, the Gautrain and
    Nigeria's standard-gauge lines;
  - some fleets have no route where no service runs today (Syria, Nepal, parts of Central America).
- **Timetabled ferries** (zoom 5 to 12): about 120 real lines, routed around the coasts across open water:
  - the Channel, the North Sea and the Baltic;
  - from Spain, France and Italy to Morocco, Algeria and Tunisia;
  - out to the Faroes, Iceland and the Canaries, and across the Caspian;
  - beyond Europe: Japan, Korea and China, Indonesia and the Philippines, the Gulf, New Zealand's Cook
    Strait, Tasmania, Zanzibar, Puget Sound, the Inside Passage and the River Plate.
- **Train and ferry cards**: rest the mouse on a timetabled train or ferry to see its service,
  operator, next stop and destination, with a swatch of its livery.
- **Follow a train** (`T`, the Follow button, or click a timetabled train): the camera rides
  along with it across the world, marked by gold corner brackets, while a card shows its route,
  operator, next stop and how far along it is. Clicking near a train follows that one, `T` picks
  a long run in view; at its terminus the camera hops to another train setting off nearby. Change
  train picks another, Stop (or `Esc`, or dragging the map) lets go.
- **Filters**: show or hide trains, ships, planes, cars and people, and give the whole map a look:
  Normal, Vintage, Noir, Vivid, Pastel or Blueprint (saved PNGs keep the look).

Towns and villages before the real footprints arrive:

- From zoom 10 every village and suburb is rows of little gabled houses in the region's roof
  colours, each with its wall and windows (lit at night), gardens and garden trees along the
  streets, and a church at its heart (nave, tower, spire and gold cross; slate or copper). Where
  they stand is real: OpenStreetMap's housing areas, and everywhere the
  [World Settlement Footprint 2019](https://geoservice.dlr.de/web/maps/eoc:wsf2019) (DLR, mapped at
  10 m from Sentinel-1 and -2) sees built-up ground, so cities whose land use OSM lacks (Lagos,
  Kinshasa, Dhaka) are built up as far as they really are, and as densely. At these zooms a house
  is smaller than a pixel (a pixel is 40 – 150 m), so the houses themselves are a pattern; side
  streets come in at zoom 13 so they do not paint over them at 12.
- From zoom 13 every real building is drawn from its OpenStreetMap footprint: a zoom-13 tile takes
  the buildings of its four zoom-14 tiles (OpenMapTiles thins them at 13), and every house smaller
  than a pixel keeps the pixel it stands in. From zoom 14 every roof has its own colour and a lit
  and shaded side, so even a small house reads as a gable, and gardens fill with trees. Buildings
  are as complete as OpenStreetMap is: most of Europe, North America and Japan, and much of the
  rest, is mapped house by house.
- Where it is not (whole cities in China, India, Pakistan, Nigeria, Peru…), the buildings are laid
  out from the real data the map does have (`src/map/settle.ts`): the World Settlement Footprint
  at its own 10 m says which ground is built over, and OSM's streets where they run. Buildings
  stand on a lattice fixed to the world (so each stays put from zoom to zoom and across tile
  edges), only on built ground clear of streets, rails, water and mapped buildings, each turned
  to face its nearest street, and as densely as the footprint says. Their kind follows the region
  and how many people live there: long east–west slab blocks of flats in Chinese cities, panel
  blocks across the former Soviet Union, packed flat-roofed houses from Morocco to Bangladesh and
  in Latin America, tin roofs across Africa, detached houses with yards in North America and
  Oceania, mid-rise blocks in every dense core, sheds on industrial land. Most roofs of a district
  share a colour, as on a real estate. A district OSM has already mapped is left alone. Where flat
  roofs are the rule (Egypt to India, Latin America) mapped buildings get them too.
- Close up the roofs carry what real ones do: a plant room (and on the tallest an antenna) on
  towers; a stair and lift housing over each entrance of a long block of flats; north-light
  skylight strips on big sheds; air-handling units with their fans on large flat roofs; black and
  white water tanks, a satellite dish and the stair head on the flat roofs of warm countries;
  corrugated tin with the odd rusty sheet in Africa and the east; weathered patches on old tiles.
  Each casts its own small shadow. Solar panels are common in Europe and North America, rarer
  elsewhere. Building shadows start at zoom 14.
- Back gardens where houses have them: swimming pools in the sunbelt and the Mediterranean (lit
  turquoise at night), garden sheds, a trampoline now and then, each only where it fits clear of
  houses and streets. Cycle paths are red asphalt in the Netherlands and Belgium; main-line
  railways have their overhead-line masts (and from zoom 18 the arms out over the track); at
  harvest some cut fields are dotted with round straw bales.

Close up (zoom 15 to 22) everything is drawn at its real size in metres:

- Roads at their true width in asphalt (coarse grain and drain covers right up close), with kerbs,
  pavements and street lamps (pools of light at night) in towns, cars parked along side streets,
  zebra crossings where footpaths cross, lane lines and edge lines on motorways and dashed centre
  lines on main roads; footpaths paved, tracks dirt. Railways as ballast, sleepers and two steel rails; trams as rails in
  the street.
- Buildings with their real roof shapes (from zoom 15): plain rectangles get a gable (or hipped ends), and L-, T-
  and U-shaped buildings a hipped roof that follows their outline (from a distance-to-edge map of
  each footprint). Roofs carry tile rows, chimneys, dormers, skylights and solar panels on
  south-facing slopes; churches (any building with a place of worship in it) are slate or copper
  with a gold cross; flat roofs are gravel, bitumen, membrane or sedum with plant boxes and solar
  rows. The building's own colour from OSM (brick, plaster) shows along its shaded edges, and every
  building casts a shadow to the south-east as long as it is tall. At night the light shows at
  the walls (one window in four, so a dense old town twinkles rather than glows solid) and in
  skylights.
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
  grain at harvest. The seasons run the other way south of the equator (snow on the Southern Alps
  and the Andes in July, autumn leaves in Patagonia in April) and fade out across the tropics, set
  row by row so a tile across the equator turns both ways. In winter snow lies above a snow line that drops with latitude in both hemispheres and
  towards the continental interiors (about 1000 m in the Alps, the ground in Scandinavia, Siberia
  and the Prairies, over 5000 m near the equator), covering fields, dusting trees and whitening
  roofs.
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
| `node scripts/build-lights.mjs` | Rebuild only the night lights (`lights.bin`) from the place files already built |
| `npm run build:elevation` | Rebuild the relief grid (`elevation.bin`) from Terrain Tiles |
| `npm run build:colour` | Rebuild the 8K true-colour raster (`colour/`) from NASA GIBS |
| `/bench.html` (with `npm run dev`) | Time tile drawing with the real data (ms per tile, zooms 3 – 12) |

Run `build:data` first: the other two read the map's box from its `meta.json`.

## Design: calm by default, detail where you look

The map follows a few cartographic rules so it stays readable as a wallpaper:

- **One focus per zoom.** Zoomed out: coastlines, countries, capitals and motorways. Mid zooms:
  main roads and towns. Close up: every street, building and tree. Fields, woods and towns are
  flat colour until the zoom where their real detail can be drawn.
- **A quiet base.** Land is a handful of flat biome colours: zoomed out each pixel takes the
  commonest biome around it, so the map shows broad regions rather than satellite noise; close up
  the edges of the satellite's kilometre pixels are bent by smooth noise into organic outlines.
  The sea is flat depth bands with a pale contour line where the floor steps down. There is no
  dithering on land, sea or relief. Light comes in three steps, gentle in the lowlands and
  strongest in the mountains, with blue-grey shadows.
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
and urban areas are filled with a scanline rasteriser; roads, rails, rivers and region lines are
walked as whole lines with Bresenham, dropping the doubled pixel at each stair-step corner, and
drawn 2 – 3 pixels thick across their direction so a diagonal road is no heavier than a straight
one. Coastlines, borders and shallows come from the filled pixels. Zoomed out, rivers whose banks
are narrower than a pixel keep their outline so they stay whole, and ponds under two pixels are
left out. The land's biomes come from the
8K satellite raster (`src/map/colour.ts`) in `src/map/biome.ts`: a 64K-entry table sorts every
colour into a class (snow, rock, forest, lush, olive, tan, sand), and latitude, longitude and height
then decide the biome (the tan of harvested fields in the Beauce, of Andalusian scrub and of the
Kazakh steppe is the same colour). The classes were calibrated on colours sampled at known places
(`src/test/biome.test.ts`). The same module paints the terraces and the stepped light from the
elevation (`src/map/dem.ts`, `src/map/relief.ts`); `src/map/sea.ts` paints the sea.
Labels use the map's own bitmap font (`src/map/font.ts`, accents included) and are placed by
priority without overlapping.

Detail streams in and out with the zoom:

- Natural Earth geometry at four levels of detail: the coarsest is one file for the whole world,
  the finer three come in chunks (Web Mercator tiles at zoom 2, 3 and 4, each clipped with a
  margin wider than half a map tile), so a view loads only the chunk or two under it. Whole-world
  copies of the railways and coasts (`public/data/net/`) are what the trains and ferries route on.
- Settlements in a base file plus quadtree tiles (zoom 6 and 8), so village data arrives only when
  you zoom in.
- From zoom 4 the browser streams elevation tiles (Terrain Tiles on AWS), finer as you zoom in.
- From zoom 7 the browser streams OpenStreetMap vector tiles from OpenFreeMap (`src/map/osm.ts`,
  decoded in a worker, `src/map/osmWorker.ts`): motorways first, then every road class down to
  paths, railways, trams, rivers and canals, land use (woods, fields, parks, industry, airports,
  beaches), every building footprint from zoom 13 (taken from the four zoom-14 tiles), and the names of places, peaks and streets. The
  centre of the view loads first; tiles that leave the view are dropped from the queue. Past
  zoom 14 (OpenFreeMap's deepest) the same tiles are drawn ever larger; their coordinates are kept
  local to the tile, so they stay exact to a fraction of a pixel at zoom 22. The tiles merge every
  building of one height into one feature; the worker splits them back into one per building.
- At zoom 10 – 14 each OSM tile the view draws from also fetches the World Settlement Footprint for
  the same square from DLR's map server (one PNG, its opacity the share of each pixel built over:
  128 px, or 256 px at zoom 14, the footprint's own 10 m, which deeper zooms share); without it the
  map simply goes by OSM's land use and lays out no buildings of its own.
- From zoom 7 OSM's water decides land and lakes (its lakes are far finer than Natural Earth's).
  Names come in their Latin form where the tile has one; a name in a script the map's font has
  no letters for (Chinese, Arabic, Thai) is left out rather than shown as a row of "?".
- The world wraps east and west (`src/map/mercator.ts`): the centre's x is kept in [0, 1), tiles past
  the edges draw the data of their wrapped twin, and everything placed on the map (names, trains,
  ships, the train being followed, flights to a search result) takes the copy nearest the centre.
  Outlines cut at 180° draw no line there, and the tiles either side see each other's land.

Each tile is drawn once by day and once by night. Night lights come from a population raster built
from the place data (`scripts/lights.mjs`: people per km² on a log scale, so the countryside of the
Low Countries sits in the middle and only the densest city cores reach the top). A city is drawn as
scattered warm points on a dark amber ground, never more than about half its pixels lit, so names,
trains and planes stay readable over it; zoomed out, each pixel takes the average light of the
ground it covers. The land itself lies calm by moonlight: its brightness squeezed into a narrow
band so the daytime patchwork of biomes, crowns and terraces does not show through as mottling.
At night the trains, ships and planes carry a dark outline. In Live mode the sun's
position (`src/map/sun.ts`) picks day or night per pixel, with a dithered twilight band.

The moving things (`src/map/life.ts`) live on their own canvas over the tiles, redrawn 30 times a
second. Their tracks are the map's own data in view: OpenStreetMap railways, streets and rivers close
up, Natural Earth railways and ferry routes further out, the airports for planes, and the drawn
tiles' water for ships.

The timetabled services build on that:
- `src/map/railways.ts` joins Natural Earth's main lines into one graph and lays each route on it
  with Dijkstra, station to station.
  - `scripts/extra-rails.mjs` draws in by hand the lines Natural Earth is missing (the Ghan north of
    Alice Springs, the Konkan Railway, Haramain, Etihad Rail, Laos–China and about 55 more), as
    stations along their real routes. The data build trims the stretch where an end runs along an
    existing line, joins each end onto the nearest line within 40 km (splitting it there, so the
    junction survives at every level of detail) and keeps every point, so stations along the way
    find the line.
  - A leg with no line between its stations, or only by a long way round, runs out of sight: a
    tunnel, a train ferry or a gap in the data.
  - Trains leave every so often from each end, accelerate, brake and wait at each stop.
- `src/map/ferries.ts` routes each ferry line across the water with A* on a grid of land cells
  around each leg: fine on short legs (fjords, harbours), coarse on long crossings. A leg with no way
  through runs straight.
- `src/map/trains.ts` holds each European country's fleet and liveries; `src/map/world/` the
  fleets, timetabled services and ferry lines of the rest of the world, a file per region (East
  Asia, Siberia and Central Asia; South and Southeast Asia and the Middle East; the Americas; Africa
  and Oceania).
- `src/test/railways.test.ts` checks that the routes stay on the rails and the ferries off the land;
  `src/test/world.test.ts` does the same region by region (`-t americas` and so on).

## Data

`scripts/build-data.mjs` downloads the sources into `.cache/` (git-ignored) and writes
`public/data/`:

- [Natural Earth](https://www.naturalearthdata.com/) 1:10m countries, lakes, rivers (with the
  Europe, North America and Australia supplements: the lakes of the Canadian Shield and
  Minnesota, Australia's lakes and rivers), region lines, urban areas, glaciers, roads, railways, ports, airports, bathymetry
  and geographic names, and the 1:50m hypsometric relief raster. Public domain.
- [GeoNames](https://www.geonames.org/) `cities500`: places of 500+ people in every country of
  the world (names in other scripts fall back to GeoNames' Latin spelling, which the map's font
  draws). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credited on the page.
- [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) on AWS (SRTM, EU-DEM, GMTED2010,
  ETOPO1 and others): `scripts/build-elevation.mjs` mosaics zoom-5 tiles into a 4096 × 4096 grid of
  the world (about 6 MB); from zoom 4 the browser streams finer tiles straight from AWS.
- [NASA Blue Marble Next Generation](https://visibleearth.nasa.gov/collection/1484/blue-marble) via
  NASA GIBS: `scripts/build-colour.mjs` takes zoom-7 tiles as they are, a 32 768-pixel square of
  the world, in 1024-pixel WebP chunks, only where there is land (685 chunks, about 41 MB), with a
  4096-pixel overview. Public domain.
- [OpenStreetMap](https://www.openstreetmap.org/copyright) via
  [OpenFreeMap](https://openfreemap.org/) (OpenMapTiles schema), streamed at run time. ODbL;
  credited on the page.
- [World Settlement Footprint 2019](https://geoservice.dlr.de/web/maps/eoc:wsf2019) © DLR, from the
  DLR EOC map server (WMS), streamed at run time for zoom 10 – 14.
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credited on the page.

The art (palette, terrain, houses, fields, trains, ships, planes, markers and font) is original to
this site.
