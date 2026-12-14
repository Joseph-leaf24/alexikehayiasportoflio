import { useEffect, useState } from "react";
import MapView from "./components/MapView";
import { DATA_BASE } from "./map/ui";
import { MapData, PlaceStore } from "./map/store";
import { Elevation } from "./map/dem";
import { ColourStore } from "./map/colour";
import { OsmStore } from "./map/osm";
import { TilePool } from "./map/tilePool";

type State =
  | { status: "loading" }
  | { status: "error"; message: string }
  | {
      status: "ready";
      data: MapData;
      places: PlaceStore;
      elevation: Elevation;
      colour: ColourStore;
      osm: OsmStore;
      pool: TilePool | null;
    };

type Ready = Extract<State, { status: "ready" }>;

/**
 * Everything the map needs, loaded once per page. React's StrictMode runs effects twice in
 * development (where this site runs), which loaded every file twice and started a second pool of
 * tile workers, each with its own copy of the data, that was never used or stopped.
 */
let loading: Promise<Ready> | null = null;

function loadAll() {
  loading ??= (async (): Promise<Ready> => {
    // The relief grid loads alongside; without it the hills are simply not shaded
    const relief = Elevation.load(DATA_BASE);
    const colours = ColourStore.load(DATA_BASE);
    const data = await MapData.load(DATA_BASE);
    const places = new PlaceStore(data.meta, (p) => fetch(DATA_BASE + p));
    await places.loadBase();
    const elevation = await relief;
    const colour = await colours;
    // (the lights are small and arrive long before the relief: the workers then get them too)
    await data.lightsLoaded;
    // Tiles are drawn by background workers where the browser has them (on the page otherwise),
    // each handed what the page has already loaded and decoded
    const pool =
      typeof Worker !== "undefined"
        ? new TilePool(DATA_BASE, undefined, {
            meta: data.meta,
            terrain: data.terrain.cells,
            lights: data.lights,
            colour: colour.info && colour.overview ? { info: colour.info, overview: colour.overview } : null,
          })
        : null;
    if (pool) colour.light = true;
    return { status: "ready", data, places, elevation, colour, osm: new OsmStore(), pool };
  })().catch((e: unknown) => {
    // A failed load can be tried again (on the next mount)
    loading = null;
    throw e;
  });
  return loading;
}

export default function App() {
  const [state, setState] = useState<State>({ status: "loading" });

  useEffect(() => {
    let live = true;
    loadAll().then(
      (ready) => live && setState(ready),
      (e: unknown) => live && setState({ status: "error", message: String(e) })
    );
    return () => {
      live = false;
    };
  }, []);

  return (
    <main className="app">
      {state.status === "ready" ? (
        <MapView
          data={state.data}
          places={state.places}
          elevation={state.elevation}
          colour={state.colour}
          osm={state.osm}
          pool={state.pool}
        />
      ) : (
        <div className="splash" role="status">
          {state.status === "loading" ? "Drawing the world…" : `Could not load the map data: ${state.message}`}
        </div>
      )}
    </main>
  );
}
