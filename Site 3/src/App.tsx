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

export default function App() {
  const [state, setState] = useState<State>({ status: "loading" });

  useEffect(() => {
    let live = true;
    (async () => {
      // The relief grid loads alongside; without it the hills are simply not shaded
      const relief = Elevation.load(DATA_BASE);
      const colours = ColourStore.load(DATA_BASE);
      const data = await MapData.load(DATA_BASE);
      const places = new PlaceStore(data.meta, (p) => fetch(DATA_BASE + p));
      await places.loadBase();
      const elevation = await relief;
      const colour = await colours;
      // Tiles are drawn by background workers where the browser has them (on the page otherwise)
      const pool = typeof Worker !== "undefined" ? new TilePool(DATA_BASE) : null;
      if (pool) colour.light = true;
      if (live) setState({ status: "ready", data, places, elevation, colour, osm: new OsmStore(), pool });
    })().catch((e: unknown) => live && setState({ status: "error", message: String(e) }));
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
