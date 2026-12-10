/**
 * Where the sun is, for the live day/night view: the subsolar point for a moment in time, and how
 * dark it is at a place (0 full day – 1 full night) from the sun's altitude there.
 */

const RAD = Math.PI / 180;

/** Latitude and longitude (degrees) of the point with the sun straight overhead. */
export function subsolarPoint(date: Date) {
  // Days since J2000.0 (2000-01-01 12:00 UTC)
  const d = date.getTime() / 86400000 - 10957.5;
  const g = (357.529 + 0.98560028 * d) * RAD; // mean anomaly
  const q = 280.459 + 0.98564736 * d; // mean longitude
  const L = (q + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * RAD; // ecliptic longitude
  const e = (23.439 - 0.00000036 * d) * RAD; // obliquity
  const ra = Math.atan2(Math.cos(e) * Math.sin(L), Math.cos(L)) / RAD;
  const decl = Math.asin(Math.sin(e) * Math.sin(L)) / RAD;
  const gmst = (18.697374558 + 24.06570982441908 * d) * 15;
  const lon = ((((ra - gmst) % 360) + 540) % 360) - 180;
  return { lat: decl, lon };
}

/** The sun's altitude in degrees at (lat, lon) when it is overhead at `sun`. */
export function sunAltitude(sun: { lat: number; lon: number }, lat: number, lon: number) {
  const s =
    Math.sin(lat * RAD) * Math.sin(sun.lat * RAD) +
    Math.cos(lat * RAD) * Math.cos(sun.lat * RAD) * Math.cos((lon - sun.lon) * RAD);
  return Math.asin(Math.max(-1, Math.min(1, s))) / RAD;
}

/** How dark it is for a sun altitude: day above +2°, night below −8° (past civil twilight). */
export const darkness = (altitude: number) => Math.max(0, Math.min(1, (2 - altitude) / 10));
