import { useEffect, useState } from "react";
import MapView from "./components/MapView";
import { DATA_BASE } from "./map/ui";
import { MapData, PlaceStore } from "./map/store";

type State =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; data: MapData; places: PlaceStore };

export default function App() {
  const [state, setState] = useState<State>({ status: "loading" });

  useEffect(() => {
    let live = true;
    (async () => {
      const data = await MapData.load(DATA_BASE);
      const places = new PlaceStore(data.meta, (p) => fetch(DATA_BASE + p));
      await places.loadBase();
      if (live) setState({ status: "ready", data, places });
    })().catch((e: unknown) => live && setState({ status: "error", message: String(e) }));
    return () => {
      live = false;
    };
  }, []);

  return (
    <main className="app">
      {state.status === "ready" ? (
        <MapView data={state.data} places={state.places} />
      ) : (
        <div className="splash" role="status">
          {state.status === "loading" ? "Drawing Europe…" : `Could not load the map data: ${state.message}`}
        </div>
      )}
    </main>
  );
}
