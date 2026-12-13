import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MAX_ZOOM, MapController, type Theme, type TimeMode } from "../map/controller";
import type { Elevation } from "../map/dem";
import type { ColourStore } from "../map/colour";
import { markerSprite, type MarkerKind } from "../map/labels";
import { Life, type TrainInfo } from "../map/life";
import type { OsmStore } from "../map/osm";
import type { TilePool } from "../map/tilePool";
import { latToY, lonToX, xToLon, yToLat, type View } from "../map/mercator";
import { Search, placeZoom, type Result } from "../map/search";
import type { MapData, PlaceStore } from "../map/store";
import { DRIFT_PX, HOLD_MS, SCENES, nextScene } from "../map/tour";
import { PlaceKind } from "../map/types";
import { DATA_BASE, countryBox, formatHash, parseHash, scaleBar } from "../map/ui";
import MiniMap from "./MiniMap";
import SearchBox from "./SearchBox";

const THEME_KEY = "pixel-eu-theme";
const LIFE_KEY = "pixel-eu-life";
const SKY_KEY = "pixel-eu-sky";
const PREFS_KEY = "pixel-eu-prefs";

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

/** The saved style and time of day, or the defaults (terrain style by day). */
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

interface Prefs {
  names: boolean;
  minimap: boolean;
  clock: boolean;
  tour: boolean;
}

function loadPrefs(): Prefs {
  const fallback: Prefs = { names: true, minimap: true, clock: true, tour: true };
  try {
    return { ...fallback, ...(JSON.parse(localStorage.getItem(PREFS_KEY) ?? "{}") as Partial<Prefs>) };
  } catch {
    return fallback;
  }
}

const save = (key: string, value: string) => {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Private mode: not remembered
  }
};

const liveClock = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Europe/Brussels",
  weekday: "short",
  hour: "2-digit",
  minute: "2-digit",
  timeZoneName: "short",
});
const wallTime = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" });
const wallDate = new Intl.DateTimeFormat("en-GB", { weekday: "long", day: "numeric", month: "long" });

const TIMES: { mode: TimeMode; label: string; icon: string }[] = [
  // Pixel icons on a 7×7 grid: sun, moon, half-lit globe
  { mode: "day", label: "Day", icon: "M3 0h1v1H3zM3 6h1v1H3zM0 3h1v1H0zM6 3h1v1H6zM2 2h3v3H2z" },
  { mode: "night", label: "Night", icon: "M2 0h3v1H2zM1 1h2v1H1zM0 2h2v3H0zM1 5h2v1H1zM2 6h3v1H2zM4 5h2v1H4z" },
  { mode: "live", label: "Live", icon: "M2 0h3v1H2zM1 1h5v1H1zM0 2h7v3H0zM1 5h5v1H1zM2 6h3v1H2z" },
];

/** A 7×7 pixel icon. */
const Icon = ({ d }: { d: string }) => (
  <svg viewBox="0 0 7 7" width="14" height="14" aria-hidden="true" shapeRendering="crispEdges">
    <path d={d} fill="currentColor" />
  </svg>
);

const ICONS = {
  life: "M3 0h1v2h3v1H4v2h1v1H2V5h1V3H0V2h3z",
  sky: "M2 1h2v1h1v1h1v2H0V3h1V2h1z",
  names: "M0 1h7v1H4v5H3V2H0z",
  wallpaper: "M0 0h7v5H0zM1 1v3h5V1zM2 6h3v1H2z",
  fullscreen: "M0 0h3v1H1v2H0zM4 0h3v3H6V1H4zM0 4h1v2h2v1H0zM6 4h1v3H4V6h2z",
  help: "M2 0h3v1h1v2H5v1H4v1H3V3h1V2h1V1H2v1H1V1h1zM3 6h1v1H3z",
  minimap: "M0 0h7v7H0zM1 1v5h5V1zM2 2h2v2H2z",
  home: "M3 0h1v1H3zM2 1h3v1H2zM1 2h5v1H1zM0 3h7v1H0zM1 4h5v3H4V5H3v2H1z",
};

/** The markers the map uses, for the legend. */
const LEGEND: { kind: MarkerKind; label: string }[] = [
  { kind: PlaceKind.Capital, label: "Capital" },
  { kind: PlaceKind.City, label: "City" },
  { kind: PlaceKind.Town, label: "Town" },
  { kind: PlaceKind.Village, label: "Village" },
  { kind: "airport", label: "Airport" },
  { kind: "port", label: "Port" },
  { kind: "peak", label: "Mountain peak" },
  { kind: "food", label: "Café, restaurant" },
  { kind: "shop", label: "Shop" },
  { kind: "culture", label: "Museum, sight" },
  { kind: "worship", label: "Church" },
  { kind: "health", label: "Hospital, pharmacy" },
  { kind: "school", label: "School" },
  { kind: "transit", label: "Station" },
  { kind: "bus", label: "Bus stop" },
  { kind: "hotel", label: "Hotel" },
];

const SHORTCUTS: [string, string][] = [
  ["Drag · arrows", "Pan"],
  ["Scroll · + −", "Zoom"],
  ["0 · Home", "All of Europe"],
  ["W", "Wallpaper mode"],
  ["F", "Full screen"],
  ["N", "Names on or off"],
  ["L / K", "Life / sky on or off"],
  ["M", "Overview map"],
  ["Mouse on a train", "Its route and next stop"],
  ["?", "This help"],
  ["Esc", "Leave wallpaper or help"],
];

interface Props {
  data: MapData;
  places: PlaceStore;
  elevation: Elevation;
  colour: ColourStore;
  osm: OsmStore;
  pool?: TilePool | null;
}

/** How each kind of train service is named on a train's card. */
const SERVICE: Record<string, string> = {
  "high-speed": "High-speed",
  intercity: "Intercity",
  regional: "Regional",
  night: "Night train",
  freight: "Freight",
  tourist: "Heritage",
  ferry: "Ferry",
};

/** Whether the page was opened as a wallpaper (…?wallpaper), e.g. by a wallpaper app. */
const startsAsWallpaper = () => new URLSearchParams(location.search).has("wallpaper");

export default function MapView({ data, places, elevation, colour, osm, pool = null }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const lifeRef = useRef<HTMLCanvasElement>(null);
  const life = useRef<Life | null>(null);
  const [alive, setAlive] = useState(loadLife);
  const [sky, setSky] = useState(loadSky);
  const [prefs, setPrefsState] = useState<Prefs>(loadPrefs);
  const [ctrl, setCtrl] = useState<MapController | null>(null);
  const [view, setView] = useState<View | null>(null);
  const [theme, setThemeState] = useState<Theme>(loadTheme);
  const [wallpaper, setWallpaper] = useState(startsAsWallpaper);
  const [help, setHelp] = useState(false);
  const [credits, setCredits] = useState(false);
  const [scene, setScene] = useState<string | null>(null);
  const [now, setNow] = useState(() => new Date());
  /** The train under the mouse pointer, and where to show its card. */
  const [tip, setTip] = useState<{ info: TrainInfo; x: number; y: number } | null>(null);
  const tipFrame = useRef(0);
  const search = useMemo(() => new Search(data.meta, (p) => fetch(DATA_BASE + p)), [data]);
  /** When the user last touched the map: the tour waits a while after that. */
  const touched = useRef(-Infinity);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const c = new MapController(canvas, data, places);
    c.osm = osm;
    c.colour = colour;
    c.elevation = elevation;
    c.pool = pool;
    c.showLabels = loadPrefs().names;
    if (pool) pool.onReady = () => c.requestFrame();
    elevation.onChange = () => c.requestFrame();
    osm.onChange = () => c.requestFrame();
    colour.onChange = () => c.requestFrame();
    c.setTheme(loadTheme());
    c.attach();
    let pending = 0;
    const publish = () => {
      if (pending) return;
      pending = requestAnimationFrame(() => {
        pending = 0;
        setView(c.view);
        history.replaceState(null, "", location.search + formatHash(c.view));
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
    // Any touch of the map pauses the wallpaper tour for a while
    const touch = () => (touched.current = performance.now());
    for (const ev of ["pointerdown", "wheel", "keydown"] as const) canvas.addEventListener(ev, touch);
    setCtrl(c);
    // Handy when debugging in the console
    if (import.meta.env.DEV) Object.assign(window, { map: c, life: l });
    return () => {
      for (const ev of ["pointerdown", "wheel", "keydown"] as const) canvas.removeEventListener(ev, touch);
      ro.disconnect();
      cancelAnimationFrame(pending);
      l.stop();
      life.current = null;
      c.destroy();
    };
  }, [data, places, elevation, colour, osm, pool]);

  const setPrefs = useCallback((next: Partial<Prefs>) => {
    setPrefsState((p) => {
      const merged = { ...p, ...next };
      save(PREFS_KEY, JSON.stringify(merged));
      return merged;
    });
  }, []);

  // Names on or off
  useEffect(() => {
    if (!ctrl) return;
    ctrl.showLabels = prefs.names;
    ctrl.requestFrame();
  }, [ctrl, prefs.names]);

  const toggleLife = useCallback(() => {
    setAlive((was) => {
      const on = !was;
      life.current?.setEnabled(on);
      save(LIFE_KEY, on ? "1" : "0");
      return on;
    });
  }, []);

  const toggleSky = useCallback(() => {
    setSky((was) => {
      const on = !was;
      if (life.current) life.current.skyOn = on;
      save(SKY_KEY, on ? "1" : "0");
      return on;
    });
  }, []);

  const setTheme = (next: Partial<Theme>) => {
    const t = { ...theme, ...next };
    setThemeState(t);
    ctrl?.setTheme(t);
    save(THEME_KEY, JSON.stringify({ style: t.style, time: t.time }));
  };

  const fullscreen = useCallback(() => {
    if (document.fullscreenElement) void document.exitFullscreen?.();
    else void document.documentElement.requestFullscreen?.().catch(() => {});
  }, []);

  // Keyboard shortcuts (not while typing in the search box)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "w") setWallpaper((w) => !w);
      else if (k === "f") fullscreen();
      else if (k === "n") setPrefs({ names: !prefs.names });
      else if (k === "l") toggleLife();
      else if (k === "k") toggleSky();
      else if (k === "m") setPrefs({ minimap: !prefs.minimap });
      else if (k === "?") setHelp((h) => !h);
      else if (k === "escape") {
        setWallpaper(false);
        setHelp(false);
      } else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fullscreen, prefs.names, prefs.minimap, setPrefs, toggleLife, toggleSky]);

  // The clock (wallpaper and live mode) and the live sky: tick every few seconds
  useEffect(() => {
    const id = window.setInterval(() => {
      setNow(new Date());
      if (theme.time === "live") ctrl?.requestFrame();
    }, 5000);
    return () => window.clearInterval(id);
  }, [theme.time, ctrl]);

  // The wallpaper tour: fly to a scene, drift slowly while holding it, then on to the next.
  // A touch of the map pauses it for a minute.
  useEffect(() => {
    if (!wallpaper || !prefs.tour || !ctrl) return;
    let index = -1;
    let nextAt = 0;
    let raf = 0;
    let last = performance.now();
    let heading = Math.random() * Math.PI * 2;
    const step = (t: number) => {
      raf = requestAnimationFrame(step);
      const dt = Math.min(100, t - last);
      last = t;
      if (t - touched.current < 60000) return;
      if (t >= nextAt) {
        index = nextScene(index);
        const s = SCENES[index];
        ctrl.flyTo(lonToX(s.lon), latToY(s.lat), s.zoom);
        setScene(s.name);
        heading = Math.random() * Math.PI * 2;
        nextAt = t + HOLD_MS;
        return;
      }
      // Drift, gently, once the flight has landed
      if (t > nextAt - HOLD_MS + 4000) {
        heading += (Math.random() - 0.5) * 0.002 * dt;
        const d = (DRIFT_PX * dt) / 1000;
        ctrl.panBy(Math.cos(heading) * d, Math.sin(heading) * d);
      }
    };
    raf = requestAnimationFrame(step);
    return () => {
      cancelAnimationFrame(raf);
      setScene(null);
    };
  }, [wallpaper, prefs.tour, ctrl]);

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
  const legendIcons = useMemo(
    () =>
      LEGEND.map((l) => {
        const sprite = markerSprite(l.kind);
        return { ...l, src: sprite ? sprite.canvas.toDataURL() : "", w: sprite?.w ?? 0, h: sprite?.h ?? 0 };
      }),
    []
  );

  return (
    <div className={`map${wallpaper ? " is-wallpaper" : ""}`}>
      <canvas
        ref={canvasRef}
        className="map-canvas"
        tabIndex={0}
        aria-label="Pixel map of Europe. Drag to pan, scroll or pinch to zoom, arrow keys and plus or minus also work. Press question mark for help."
        role="application"
        onPointerMove={(e) => {
          // Only a mouse resting or gliding over the map, not a drag or a touch
          if (e.pointerType !== "mouse" || e.buttons) {
            if (tip) setTip(null);
            return;
          }
          const r = e.currentTarget.getBoundingClientRect();
          const x = e.clientX - r.left;
          const y = e.clientY - r.top;
          cancelAnimationFrame(tipFrame.current);
          tipFrame.current = requestAnimationFrame(() => {
            const info = life.current?.enabled ? life.current.trainAt(x, y) : null;
            setTip(info ? { info, x, y } : null);
          });
        }}
        onPointerLeave={() => setTip(null)}
        onPointerDown={() => setTip(null)}
      />
      {tip && !wallpaper && (
        <div className="panel train-tip" style={{ left: tip.x + 16, top: tip.y + 16 }} role="status">
          <span className="train-livery" aria-hidden="true">
            {tip.info.colours.map((c, i) => (
              <i key={i} style={{ background: c }} />
            ))}
          </span>
          <strong>{tip.info.route ?? tip.info.name}</strong>
          <span className="train-meta">
            {[...new Set([tip.info.route ? tip.info.name : null, tip.info.operator, SERVICE[tip.info.service]])]
              .filter(Boolean)
              .join(" · ")}
          </span>
          {tip.info.to && (
            <span className="train-meta">
              {tip.info.standing ? `At ${tip.info.next}` : `Next: ${tip.info.next}`} · to {tip.info.to}
            </span>
          )}
        </div>
      )}
      <canvas ref={lifeRef} className="map-life" aria-hidden="true" />

      {!wallpaper && (
        <>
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
              <Icon d={ICONS.home} />
            </button>
          </nav>

          <div className="panel theme" role="group" aria-label="Map settings">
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
                  <Icon d={t.icon} />
                  {t.label}
                </button>
              ))}
            </div>
            {theme.time === "live" && (
              <label className="time">
                <span>{liveClock.format(new Date(now.getTime() + theme.offset * 60000))}</span>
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
            <div className="seg" role="group" aria-label="What shows">
              <button
                type="button"
                aria-pressed={alive}
                onClick={toggleLife}
                title="Trains, ships, planes and traffic (L)"
              >
                <Icon d={ICONS.life} />
                Life
              </button>
              <button
                type="button"
                aria-pressed={sky && alive}
                disabled={!alive}
                onClick={toggleSky}
                title="Clouds, birds, glinting water, smoke and the northern lights (K)"
              >
                <Icon d={ICONS.sky} />
                Sky
              </button>
              <button
                type="button"
                aria-pressed={prefs.names}
                onClick={() => setPrefs({ names: !prefs.names })}
                title="Names (N)"
              >
                <Icon d={ICONS.names} />
                Names
              </button>
            </div>
            <div className="seg" role="group" aria-label="View">
              <button
                type="button"
                onClick={() => setWallpaper(true)}
                title="Wallpaper mode: a clean screen with a slow tour (W)"
              >
                <Icon d={ICONS.wallpaper} />
                Wallpaper
              </button>
              <button type="button" onClick={fullscreen} aria-label="Full screen" title="Full screen (F)">
                <Icon d={ICONS.fullscreen} />
              </button>
              <button
                type="button"
                aria-pressed={prefs.minimap}
                onClick={() => setPrefs({ minimap: !prefs.minimap })}
                aria-label="Overview map"
                title="Overview map (M)"
              >
                <Icon d={ICONS.minimap} />
              </button>
              <button
                type="button"
                aria-pressed={help}
                onClick={() => setHelp(!help)}
                aria-label="Help and legend"
                title="Help and legend (?)"
              >
                <Icon d={ICONS.help} />
              </button>
            </div>
          </div>

          {view && bar && (
            <div className="panel status" aria-live="off">
              {prefs.minimap && ctrl && (
                <MiniMap
                  data={data}
                  view={view}
                  tilePx={data.meta.tilePx}
                  onPick={(x, y) => ctrl.flyTo(x, y, Math.max(view.zoom, 6))}
                />
              )}
              <div className="scale" style={{ width: `${Math.round(bar.px)}px` }}>
                <span>{bar.label}</span>
              </div>
              <div className="coords">
                Zoom {view.zoom.toFixed(1)} · {Math.abs(yToLat(view.cy)).toFixed(3)}°{yToLat(view.cy) >= 0 ? "N" : "S"}{" "}
                {Math.abs(xToLon(view.cx)).toFixed(3)}°{xToLon(view.cx) >= 0 ? "E" : "W"}
              </div>
            </div>
          )}

          {help && (
            <section className="panel help" aria-label="Help and legend">
              <div className="help-head">
                <h2>Help</h2>
                <button type="button" onClick={() => setHelp(false)} aria-label="Close help">
                  ×
                </button>
              </div>
              <div className="help-cols">
                <dl className="shortcuts">
                  {SHORTCUTS.map(([k, v]) => (
                    <div key={k}>
                      <dt>{k}</dt>
                      <dd>{v}</dd>
                    </div>
                  ))}
                </dl>
                <ul className="legend">
                  {legendIcons.map((l) => (
                    <li key={String(l.kind)}>
                      <img src={l.src} width={l.w * 2} height={l.h * 2} alt="" />
                      {l.label}
                    </li>
                  ))}
                </ul>
              </div>
              <p className="help-note">
                Wallpaper mode hides everything but the map and tours Europe slowly; open the page with
                <code>?wallpaper</code> to start in it. Live time shows the real sun, season and snow.
              </p>
            </section>
          )}
        </>
      )}

      {wallpaper && (
        <>
          {prefs.clock && (
            <div className="wall-clock" aria-live="off">
              <div className="wall-time">{wallTime.format(now)}</div>
              <div className="wall-date">
                {wallDate.format(now)}
                {scene && ` · ${scene}`}
              </div>
            </div>
          )}
          <div className="wall-bar">
            <button type="button" onClick={() => setPrefs({ tour: !prefs.tour })} aria-pressed={prefs.tour}>
              Tour
            </button>
            <button type="button" onClick={() => setPrefs({ clock: !prefs.clock })} aria-pressed={prefs.clock}>
              Clock
            </button>
            <button type="button" onClick={() => setPrefs({ names: !prefs.names })} aria-pressed={prefs.names}>
              Names
            </button>
            <button type="button" onClick={() => setWallpaper(false)}>
              Leave (Esc)
            </button>
          </div>
        </>
      )}

      <footer className={`credits${credits ? " is-open" : ""}${wallpaper ? " is-quiet" : ""}`}>
        {credits ? (
          <span className="panel credits-full">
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
          </span>
        ) : (
          <span className="credits-short">
            ©{" "}
            <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">
              OpenStreetMap
            </a>{" "}
            · OpenMapTiles · NASA · Natural Earth · GeoNames
          </span>
        )}
        <button
          type="button"
          className="credits-toggle"
          onClick={() => setCredits(!credits)}
          aria-expanded={credits}
          aria-label={credits ? "Hide the full credits" : "Show the full credits"}
        >
          {credits ? "×" : "i"}
        </button>
      </footer>
    </div>
  );
}
