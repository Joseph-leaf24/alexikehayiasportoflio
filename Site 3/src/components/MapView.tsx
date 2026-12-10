import { useEffect, useMemo, useRef, useState } from "react";
import { MAX_ZOOM, MapController, type Theme, type TimeMode } from "../map/controller";
import { latToY, lonToX, xToLon, yToLat, type View } from "../map/mercator";
import { Search, placeZoom, type Result } from "../map/search";
import type { MapData, PlaceStore } from "../map/store";
import { DATA_BASE, countryBox, formatHash, parseHash, scaleBar } from "../map/ui";
import SearchBox from "./SearchBox";

const THEME_KEY = "pixel-eu-theme";

/** The saved style and time of day, or the defaults (map style by day). */
function loadTheme(): Theme {
  const fallback: Theme = { style: "map", time: "day", offset: 0 };
  try {
    const t = JSON.parse(localStorage.getItem(THEME_KEY) ?? "null") as Partial<Theme> | null;
    if (!t) return fallback;
    return {
      style: t.style === "terrain" ? "terrain" : "map",
      time: t.time === "night" || t.time === "live" ? t.time : "day",
      offset: 0,
    };
  } catch {
    return fallback;
  }
}

const clock = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Europe/Brussels",
  weekday: "short",
  hour: "2-digit",
  minute: "2-digit",
  timeZoneName: "short",
});

const TIMES: { mode: TimeMode; label: string; icon: string }[] = [
  // Pixel icons on a 7×7 grid: sun, moon, half-lit globe
  { mode: "day", label: "Day", icon: "M3 0h1v1H3zM3 6h1v1H3zM0 3h1v1H0zM6 3h1v1H6zM2 2h3v3H2z" },
  { mode: "night", label: "Night", icon: "M2 0h3v1H2zM1 1h2v1H1zM0 2h2v3H0zM1 5h2v1H1zM2 6h3v1H2zM4 5h2v1H4z" },
  { mode: "live", label: "Live", icon: "M2 0h3v1H2zM1 1h5v1H1zM0 2h7v3H0zM1 5h5v1H1zM2 6h3v1H2z" },
];

interface Props {
  data: MapData;
  places: PlaceStore;
}

export default function MapView({ data, places }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [ctrl, setCtrl] = useState<MapController | null>(null);
  const [view, setView] = useState<View | null>(null);
  const [theme, setThemeState] = useState<Theme>(loadTheme);
  const [, setTick] = useState(0);
  const search = useMemo(() => new Search(data.meta, (p) => fetch(DATA_BASE + p)), [data]);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const c = new MapController(canvas, data, places);
    c.setTheme(loadTheme());
    c.attach();
    let pending = 0;
    c.onView = () => {
      if (pending) return;
      pending = requestAnimationFrame(() => {
        pending = 0;
        setView(c.view);
        history.replaceState(null, "", formatHash(c.view));
      });
    };
    const fit = () => {
      const r = canvas.getBoundingClientRect();
      c.resize(Math.max(1, r.width), Math.max(1, r.height), window.devicePixelRatio || 1);
      setView(c.view);
    };
    fit();
    const start = parseHash(location.hash);
    if (start) {
      c.setView({ cx: lonToX(start.lon), cy: latToY(start.lat), zoom: start.zoom });
      setView(c.view);
    }
    const ro = new ResizeObserver(fit);
    ro.observe(canvas);
    setCtrl(c);
    return () => {
      ro.disconnect();
      cancelAnimationFrame(pending);
      c.destroy();
    };
  }, [data, places]);

  const setTheme = (next: Partial<Theme>) => {
    const t = { ...theme, ...next };
    setThemeState(t);
    ctrl?.setTheme(t);
    try {
      localStorage.setItem(THEME_KEY, JSON.stringify({ style: t.style, time: t.time }));
    } catch {
      // Private mode: the choice just isn't remembered
    }
  };

  // The live sky moves: redraw (and tick the clock) every half minute
  useEffect(() => {
    if (theme.time !== "live" || !ctrl) return;
    const id = window.setInterval(() => {
      ctrl.requestFrame();
      setTick((n) => n + 1);
    }, 30000);
    return () => window.clearInterval(id);
  }, [theme.time, ctrl]);

  const onPick = (r: Result) => {
    if (!ctrl) return;
    if (r.type === "place") {
      ctrl.highlight = r.place;
      ctrl.flyTo(r.place.x, r.place.y, placeZoom(r.place));
    } else {
      ctrl.highlight = null;
      const layer = data.layer("countries", 0);
      const box = layer ? countryBox(layer, r.id) : null;
      if (box) ctrl.flyToBox(...box);
      else if (r.country.label) ctrl.flyTo(r.country.label[0], r.country.label[1], 6);
    }
  };

  const bar = view && scaleBar(view, data.meta.tilePx);

  return (
    <div className="map">
      <canvas
        ref={canvasRef}
        className="map-canvas"
        tabIndex={0}
        aria-label="Pixel map of the European Union. Drag to pan, scroll or pinch to zoom, arrow keys and plus or minus also work."
        role="application"
      />

      <header className="panel title">
        <h1>Pixel EU</h1>
        <p>All 27 member states, down to the village.</p>
        <SearchBox search={search} onPick={onPick} />
      </header>

      <nav className="panel zoom" aria-label="Zoom">
        <button
          type="button"
          onClick={() => ctrl?.zoomBy(1)}
          aria-label="Zoom in"
          disabled={!!view && view.zoom >= MAX_ZOOM}
        >
          +
        </button>
        <button
          type="button"
          onClick={() => ctrl?.zoomBy(-1)}
          aria-label="Zoom out"
          disabled={!!view && ctrl != null && view.zoom <= ctrl.minZoom + 0.01}
        >
          −
        </button>
        <button type="button" onClick={() => ctrl?.home()} aria-label="Show the whole EU" className="home">
          EU
        </button>
      </nav>

      <div className="panel theme" role="group" aria-label="Map style and time of day">
        <div className="seg" role="radiogroup" aria-label="Style">
          {(["map", "terrain"] as const).map((st) => (
            <button
              key={st}
              type="button"
              role="radio"
              aria-checked={theme.style === st}
              onClick={() => setTheme({ style: st })}
            >
              {st === "map" ? "Map" : "Terrain"}
            </button>
          ))}
        </div>
        <div className="seg" role="radiogroup" aria-label="Time of day">
          {TIMES.map((t) => (
            <button
              key={t.mode}
              type="button"
              role="radio"
              aria-checked={theme.time === t.mode}
              onClick={() => setTheme({ time: t.mode })}
              title={t.label}
            >
              <svg viewBox="0 0 7 7" width="14" height="14" aria-hidden="true" shapeRendering="crispEdges">
                <path d={t.icon} fill="currentColor" />
              </svg>
              {t.label}
            </button>
          ))}
        </div>
        {theme.time === "live" && (
          <label className="time">
            <span>{clock.format(new Date(Date.now() + theme.offset * 60000))}</span>
            <input
              type="range"
              min={-720}
              max={720}
              step={15}
              value={theme.offset}
              onChange={(e) => setTheme({ offset: Number(e.target.value) })}
              aria-label="Shift the time of day"
            />
          </label>
        )}
      </div>

      {view && bar && (
        <div className="panel status" aria-live="off">
          <div className="scale" style={{ width: `${Math.round(bar.px)}px` }}>
            <span>{bar.label}</span>
          </div>
          <div className="coords">
            Zoom {view.zoom.toFixed(1)} · {Math.abs(yToLat(view.cy)).toFixed(3)}°{yToLat(view.cy) >= 0 ? "N" : "S"}{" "}
            {Math.abs(xToLon(view.cx)).toFixed(3)}°{xToLon(view.cx) >= 0 ? "E" : "W"}
          </div>
        </div>
      )}

      <footer className="panel credits">
        Map data:{" "}
        <a href="https://www.naturalearthdata.com/" target="_blank" rel="noreferrer">
          Natural Earth
        </a>{" "}
        (public domain) · Places:{" "}
        <a href="https://www.geonames.org/" target="_blank" rel="noreferrer">
          GeoNames
        </a>{" "}
        (
        <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">
          CC BY 4.0
        </a>
        ) · Pixel art drawn in your browser
      </footer>
    </div>
  );
}
