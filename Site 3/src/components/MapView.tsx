import { useEffect, useMemo, useRef, useState } from "react";
import { MAX_ZOOM, MapController, type Theme, type TimeMode } from "../map/controller";
import type { Elevation } from "../map/dem";
import type { ColourStore } from "../map/colour";
import { Life } from "../map/life";
import type { OsmStore } from "../map/osm";
import { latToY, lonToX, xToLon, yToLat, type View } from "../map/mercator";
import { Search, placeZoom, type Result } from "../map/search";
import type { MapData, PlaceStore } from "../map/store";
import { DATA_BASE, countryBox, formatHash, parseHash, scaleBar } from "../map/ui";
import SearchBox from "./SearchBox";

const THEME_KEY = "pixel-eu-theme";
const LIFE_KEY = "pixel-eu-life";
const SKY_KEY = "pixel-eu-sky";

/** Whether the clouds, birds and northern lights show (on unless turned off). */
function loadSky() {
  try {
    return localStorage.getItem(SKY_KEY) !== "0";
  } catch {
    return true;
  }
}

/** Whether trains, ships and planes move: on unless turned off, or unless motion is unwelcome. */
function loadLife() {
  try {
    const saved = localStorage.getItem(LIFE_KEY);
    if (saved !== null) return saved === "1";
  } catch {
    // Private mode: fall through to the system setting
  }
  return !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}
/** The saved style and time of day, or the defaults (map style by day). */
function loadTheme(): Theme {
  const fallback: Theme = { style: "terrain", time: "day", offset: 0 };
  try {
    const t = JSON.parse(localStorage.getItem(THEME_KEY) ?? "null") as Partial<Theme> | null;
    if (!t) return fallback;
    return {
      style: t.style === "map" ? "map" : "terrain",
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
  elevation: Elevation;
  colour: ColourStore;
  osm: OsmStore;
}

export default function MapView({ data, places, elevation, colour, osm }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const lifeRef = useRef<HTMLCanvasElement>(null);
  const life = useRef<Life | null>(null);
  const [alive, setAlive] = useState(loadLife);
  const [sky, setSky] = useState(loadSky);
  const [ctrl, setCtrl] = useState<MapController | null>(null);
  const [view, setView] = useState<View | null>(null);
  const [theme, setThemeState] = useState<Theme>(loadTheme);
  const [, setTick] = useState(0);
  const search = useMemo(() => new Search(data.meta, (p) => fetch(DATA_BASE + p)), [data]);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const c = new MapController(canvas, data, places);
    const ctl = c;
    ctl.osm = osm;
    ctl.colour = colour;
    ctl.elevation = elevation;
    elevation.onChange = () => ctl.requestFrame();
    osm.onChange = () => ctl.requestFrame();
    colour.onChange = () => ctl.requestFrame();
    c.setTheme(loadTheme());
    c.attach();
    let pending = 0;
    const publish = () => {
      if (pending) return;
      pending = requestAnimationFrame(() => {
        pending = 0;
        setView(c.view);
        history.replaceState(null, "", formatHash(c.view));
      });
    };
    c.onView = publish;
    const fit = () => {
      const r = canvas.getBoundingClientRect();
      c.resize(Math.max(1, r.width), Math.max(1, r.height), window.devicePixelRatio || 1);
      setView(c.view);
    };
    fit();
    const start = parseHash(location.hash);
    if (start) c.setView({ cx: lonToX(start.lon), cy: latToY(start.lat), zoom: start.zoom });
    setView(c.view);
    const l = new Life(lifeRef.current!, c);
    life.current = l;
    l.skyOn = loadSky();
    l.setEnabled(loadLife());
    const ro = new ResizeObserver(fit);
    ro.observe(canvas);
    setCtrl(c);
    // Handy when debugging in the console
    if (import.meta.env.DEV) Object.assign(window, { map: c, life: l });
    return () => {
      ro.disconnect();
      cancelAnimationFrame(pending);
      l.stop();
      life.current = null;
      c.destroy();
    };
  }, [data, places, elevation, colour, osm]);

  const toggleLife = () => {
    const on = !alive;
    setAlive(on);
    life.current?.setEnabled(on);
    try {
      localStorage.setItem(LIFE_KEY, on ? "1" : "0");
    } catch {
      // Private mode: not remembered
    }
  };

  const toggleSky = () => {
    const on = !sky;
    setSky(on);
    if (life.current) life.current.skyOn = on;
    try {
      localStorage.setItem(SKY_KEY, on ? "1" : "0");
    } catch {
      // Private mode: not remembered
    }
  };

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
        aria-label="Pixel map of Europe. Drag to pan, scroll or pinch to zoom, arrow keys and plus or minus also work."
        role="application"
      />
      <canvas ref={lifeRef} className="map-life" aria-hidden="true" />

      <header className="panel title">
        {/* The heading stays for screen readers; on screen the search box stands alone */}
        <h1 className="sr-only">Pixel Europe</h1>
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
        <button
          type="button"
          onClick={() => ctrl?.home()}
          aria-label="Show all of Europe"
          title="All of Europe (Home)"
          className="home"
        >
          <svg viewBox="0 0 7 7" width="14" height="14" aria-hidden="true" shapeRendering="crispEdges">
            <path d="M3 0h1v1H3zM2 1h3v1H2zM1 2h5v1H1zM0 3h7v1H0zM1 4h5v3H4V5H3v2H1z" fill="currentColor" />
          </svg>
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
        <div className="seg" role="group" aria-label="Moving traffic">
          <button type="button" aria-pressed={alive} onClick={toggleLife} title="Trains, ships, planes and traffic">
            <svg viewBox="0 0 7 7" width="14" height="14" aria-hidden="true" shapeRendering="crispEdges">
              <path d="M3 0h1v2h3v1H4v2h1v1H2V5h1V3H0V2h3z" fill="currentColor" />
            </svg>
            {alive ? "Life on" : "Life off"}
          </button>
          <button
            type="button"
            aria-pressed={sky && alive}
            disabled={!alive}
            onClick={toggleSky}
            title="Clouds, birds, glinting water, smoke and the northern lights"
          >
            <svg viewBox="0 0 7 7" width="14" height="14" aria-hidden="true" shapeRendering="crispEdges">
              <path d="M2 1h2v1h1v1h1v2H0V3h1V2h1z" fill="currentColor" />
            </svg>
            {sky ? "Sky on" : "Sky off"}
          </button>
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
        ) · Relief:{" "}
        <a href="https://registry.opendata.aws/terrain-tiles/" target="_blank" rel="noreferrer">
          Terrain Tiles
        </a>{" "}
        (SRTM, EU-DEM, GMTED, ETOPO1) · Colour: NASA Blue Marble · Streets &amp; buildings:{" "}
        <a href="https://openfreemap.org/" target="_blank" rel="noreferrer">
          OpenFreeMap
        </a>{" "}
        ©{" "}
        <a href="https://www.openmaptiles.org/" target="_blank" rel="noreferrer">
          OpenMapTiles
        </a>{" "}
        ©{" "}
        <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">
          OpenStreetMap
        </a>{" "}
        contributors · Pixel art drawn in your browser
      </footer>
    </div>
  );
}
