/**
 * Which of the streamed sources this PC has an offline copy of (scripts/local-data.mjs downloads
 * them into local-data/, scripts/local-data-server.mjs serves them). Set by the dev or preview
 * server at start-up; without it (tests, another server) everything streams from the internet.
 */
declare const __LOCAL_DATA__:
  | { osm: boolean; wsf: boolean; terrain: number; overture?: boolean; heights?: boolean }
  | undefined;

export const LOCAL_DATA =
  typeof __LOCAL_DATA__ !== "undefined"
    ? __LOCAL_DATA__
    : { osm: false, wsf: false, terrain: 0, overture: false, heights: false };
