/**
 * Wallpaper tours: a slow drift between views of Europe at its best, each held a while and gently
 * panned, so the map can run as a live desktop wallpaper.
 */
export interface Scene {
  name: string;
  lat: number;
  lon: number;
  zoom: number;
}

/** Places worth looking at, each at the zoom that shows it best. */
export const SCENES: Scene[] = [
  { name: "Europe", lat: 52, lon: 14, zoom: 4.4 },
  { name: "Amsterdam canals", lat: 52.3705, lon: 4.889, zoom: 16 },
  { name: "The Alps", lat: 46.6, lon: 9.8, zoom: 8.6 },
  { name: "Monaco", lat: 43.7365, lon: 7.4235, zoom: 16.2 },
  { name: "Paris", lat: 48.8584, lon: 2.3375, zoom: 14.3 },
  { name: "Venice", lat: 45.4372, lon: 12.3346, zoom: 15 },
  { name: "Sognefjord", lat: 61.15, lon: 6.8, zoom: 9.4 },
  { name: "Istanbul", lat: 41.016, lon: 28.982, zoom: 13.6 },
  { name: "Prague", lat: 50.0875, lon: 14.4213, zoom: 15.2 },
  { name: "Santorini", lat: 36.42, lon: 25.43, zoom: 12.4 },
  { name: "Edinburgh", lat: 55.9496, lon: -3.1955, zoom: 14.8 },
  { name: "Lisbon", lat: 38.7107, lon: -9.1395, zoom: 14.6 },
  { name: "Dubrovnik", lat: 42.6413, lon: 18.1086, zoom: 15.4 },
  { name: "Rome", lat: 41.8986, lon: 12.4769, zoom: 14.6 },
  { name: "Copenhagen", lat: 55.6785, lon: 12.5875, zoom: 15.4 },
  { name: "Rotterdam port", lat: 51.89, lon: 4.3, zoom: 13.4 },
  { name: "Mont Blanc", lat: 45.8326, lon: 6.8652, zoom: 11 },
  { name: "Barcelona", lat: 41.3894, lon: 2.1683, zoom: 14.2 },
  { name: "The Mosel", lat: 49.92, lon: 7.07, zoom: 13.2 },
  { name: "Stockholm", lat: 59.3251, lon: 18.0711, zoom: 14.4 },
];

/** How long each view is held before the next (ms), and how fast the view drifts meanwhile (CSS px/s). */
export const HOLD_MS = 45000;
export const DRIFT_PX = 7;

/** The next scene after `index`, skipping straight repeats of the same place. */
export function nextScene(index: number, random = Math.random) {
  if (SCENES.length < 2) return 0;
  let next = Math.floor(random() * SCENES.length);
  if (next === index) next = (next + 1) % SCENES.length;
  return next;
}
