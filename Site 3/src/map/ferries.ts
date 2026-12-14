/**
 * Ferry lines on a timetable: the real routes across the Channel, the North Sea and the Baltic,
 * the Mediterranean (Europe to Africa among them), out to the Faroes, Iceland and the Canaries,
 * and across the Caspian. Each sails from port to port through waypoints (names starting with
 * "~") that keep it to open water, on the same sped-up clock as the trains.
 */
import { featureHits, fillFeature, type Grid, type Layer } from "./geometry";
import { kmPerUnit, latToY, lonToX, yToLat } from "./mercator";
import { DWELL, isWaypoint, type LaidRoute, type Timetabled } from "./railways";
import { REGIONS } from "./world";

export interface FerryLine extends Timetabled {
  operator: string;
  /** Hull, superstructure and funnel colours. */
  colours: [string, string, string];
}

type Stop = [string, number, number];
const F = (
  name: string,
  operator: string,
  colours: [string, string, string],
  speed: number,
  every: number,
  stops: Stop[]
): FerryLine => ({
  name,
  operator,
  colours,
  speed,
  every,
  stops,
});
/** A waypoint at sea. */
const w = (lat: number, lon: number): Stop => ["~", lat, lon];

const WHITE = "#f2f1ec";
const PO: [string, string, string] = ["#1f2f5a", WHITE, "#2d6cb5"];
const DFDS: [string, string, string] = ["#1a2a5e", WHITE, "#1a2a5e"];
const STENA: [string, string, string] = [WHITE, WHITE, "#c8102e"];
const IRISH: [string, string, string] = [WHITE, WHITE, "#00843d"];
const BRITTANY: [string, string, string] = [WHITE, WHITE, "#00508f"];
const NORTHLINK: [string, string, string] = ["#1b2a4a", WHITE, "#e2001a"];
const COLOR: [string, string, string] = ["#1f2a44", WHITE, "#e30613"];
const FJORD: [string, string, string] = [WHITE, WHITE, "#00a3e0"];
const SMYRIL: [string, string, string] = [WHITE, WHITE, "#c8102e"];
const SCANDLINES: [string, string, string] = [WHITE, WHITE, "#00965e"];
const TTLINE: [string, string, string] = [WHITE, WHITE, "#d71920"];
const UNITY: [string, string, string] = [WHITE, WHITE, "#1c3f94"];
const TALLINK: [string, string, string] = [WHITE, "#e8eef6", "#0b3a7a"];
const VIKING: [string, string, string] = ["#c8102e", WHITE, "#c8102e"];
const FINNLINES: [string, string, string] = ["#0a4a8f", WHITE, "#0a4a8f"];
const FRS: [string, string, string] = [WHITE, WHITE, "#d6001c"];
const BALEARIA: [string, string, string] = [WHITE, WHITE, "#0067b1"];
const ARMAS: [string, string, string] = [WHITE, WHITE, "#e30613"];
const ALGERIE: [string, string, string] = [WHITE, WHITE, "#00843d"];
const CORSICA_LINEA: [string, string, string] = [WHITE, WHITE, "#00508f"];
const CORSICA_FERRIES: [string, string, string] = ["#f2c500", "#f2c500", "#f2c500"];
const MOBY: [string, string, string] = ["#1c4f9c", WHITE, "#1c4f9c"];
const GNV: [string, string, string] = [WHITE, WHITE, "#0a3d7a"];
const TIRRENIA: [string, string, string] = [WHITE, WHITE, "#1c3f94"];
const CARONTE: [string, string, string] = [WHITE, WHITE, "#2b2b2b"];
const JADROLINIJA: [string, string, string] = [WHITE, WHITE, "#1c3f94"];
const ANEK: [string, string, string] = [WHITE, WHITE, "#1c3f94"];
const MINOAN: [string, string, string] = [WHITE, WHITE, "#f2a900"];
const GRIMALDI: [string, string, string] = [WHITE, WHITE, "#f2c500"];
const AKGUNLER: [string, string, string] = [WHITE, WHITE, "#1d4f91"];
const SEHIR: [string, string, string] = [WHITE, WHITE, "#f2c500"];
const ASCO: [string, string, string] = ["#2a3a5c", WHITE, "#00b5e2"];

// Ways out to sea used by several lines
const OSLOFJORD = [w(59.66, 10.6), w(59.35, 10.52), w(59.0, 10.55)];
const GREAT_BELT_N = [w(55.65, 10.95), w(55.3, 11.0), w(54.85, 11.0), w(54.6, 10.6)];
const SOLENT_EAST = w(50.72, -0.98);
const TUNIS_GULF = [w(37.4, 10.3), w(37.0, 10.33)];

export const FERRIES: FerryLine[] = [
  // ---- The Channel, the Irish Sea, the North Sea ----
  F("P&O Dover–Calais", "P&O Ferries", PO, 40, 60, [
    ["Dover", 51.122, 1.33],
    ["Calais", 50.966, 1.866],
  ]),
  F("DFDS Dover–Dunkirk", "DFDS", DFDS, 40, 120, [["Dover", 51.122, 1.33], w(51.1, 1.6), ["Dunkirk", 51.03, 2.2]]),
  F("Stena Harwich–Hook of Holland", "Stena Line", STENA, 40, 720, [
    ["Harwich", 51.948, 1.28],
    w(51.94, 1.5),
    ["Hook of Holland", 51.98, 4.12],
  ]),
  F("P&O Hull–Rotterdam", "P&O Ferries", PO, 35, 1440, [
    ["Hull", 53.74, -0.27],
    w(53.62, 0.05),
    w(53.55, 0.3),
    w(52.2, 3.8),
    ["Rotterdam Europoort", 51.95, 4.12],
  ]),
  F("DFDS Newcastle–Amsterdam", "DFDS", DFDS, 35, 1440, [
    ["North Shields", 55.005, -1.44],
    w(55.0, -1.3),
    w(52.5, 4.45),
    ["IJmuiden", 52.465, 4.6],
  ]),
  F("Irish Ferries Holyhead–Dublin", "Irish Ferries", IRISH, 40, 240, [
    ["Holyhead", 53.31, -4.63],
    w(53.35, -4.75),
    w(53.35, -6.05),
    ["Dublin", 53.348, -6.2],
  ]),
  F("Stena Fishguard–Rosslare", "Stena Line", STENA, 40, 720, [
    ["Fishguard", 52.012, -4.985],
    w(52.05, -5.05),
    w(52.25, -6.25),
    ["Rosslare", 52.25, -6.33],
  ]),
  F("Stena Cairnryan–Belfast", "Stena Line", STENA, 40, 120, [
    ["Cairnryan", 54.97, -5.02],
    w(55.06, -5.08),
    w(55.03, -5.3),
    w(54.75, -5.55),
    w(54.68, -5.7),
    ["Belfast", 54.62, -5.88],
  ]),
  F("Brittany Ferries Portsmouth–Caen", "Brittany Ferries", BRITTANY, 40, 480, [
    ["Portsmouth", 50.81, -1.1],
    w(50.78, -1.1),
    SOLENT_EAST,
    ["Ouistreham", 49.3, -0.25],
  ]),
  F("Brittany Ferries Portsmouth–Bilbao", "Brittany Ferries", BRITTANY, 40, 1440, [
    ["Portsmouth", 50.81, -1.1],
    w(50.78, -1.1),
    SOLENT_EAST,
    w(50.2, -2.5),
    w(49.0, -5.5),
    w(48.3, -6.0),
    w(45.0, -4.0),
    ["Bilbao", 43.36, -3.05],
  ]),
  F("Stena Rosslare–Cherbourg", "Stena Line", STENA, 38, 1440, [
    ["Rosslare", 52.25, -6.33],
    w(52.1, -6.3),
    w(51.5, -6.2),
    w(50.0, -6.0),
    w(49.8, -5.0),
    w(49.85, -2.3),
    w(49.75, -1.75),
    ["Cherbourg", 49.65, -1.62],
  ]),
  F("NorthLink Aberdeen–Lerwick", "NorthLink Ferries", NORTHLINK, 35, 1440, [
    ["Aberdeen", 57.143, -2.07],
    w(57.15, -1.95),
    w(57.75, -1.75),
    w(59.7, -1.15),
    ["Lerwick", 60.155, -1.14],
  ]),

  // ---- Scandinavia and the Baltic ----
  F("Color Line Kiel–Oslo", "Color Line", COLOR, 38, 1440, [
    ["Kiel", 54.32, 10.145],
    w(54.45, 10.25),
    ...GREAT_BELT_N.slice().reverse(),
    w(56.2, 11.4),
    w(57.0, 11.2),
    w(57.7, 11.0),
    w(58.4, 10.6),
    ...OSLOFJORD.slice().reverse(),
    ["Oslo", 59.9, 10.73],
  ]),
  F("Stena Gothenburg–Kiel", "Stena Line", STENA, 38, 1440, [
    ["Gothenburg", 57.69, 11.86],
    w(57.62, 11.62),
    w(56.5, 11.6),
    w(55.9, 11.15),
    ...GREAT_BELT_N,
    w(54.45, 10.25),
    ["Kiel", 54.32, 10.145],
  ]),
  F("Stena Frederikshavn–Gothenburg", "Stena Line", STENA, 40, 240, [
    ["Frederikshavn", 57.44, 10.55],
    w(57.5, 10.7),
    w(57.62, 11.62),
    ["Gothenburg", 57.69, 11.86],
  ]),
  F("Fjord Line Hirtshals–Kristiansand", "Fjord Line", FJORD, 50, 240, [
    ["Hirtshals", 57.595, 9.965],
    w(57.7, 9.9),
    w(58.05, 8.05),
    ["Kristiansand", 58.14, 8.0],
  ]),
  F("DFDS Oslo–Copenhagen", "DFDS", DFDS, 35, 1440, [
    ["Oslo", 59.9, 10.73],
    ...OSLOFJORD,
    w(57.7, 11.0),
    w(57.0, 11.6),
    w(56.4, 12.2),
    w(56.12, 12.6),
    w(55.9, 12.72),
    ["Copenhagen", 55.7, 12.61],
  ]),
  F("Smyril Line Hirtshals–Tórshavn–Seyðisfjörður", "Smyril Line", SMYRIL, 38, 1440, [
    ["Hirtshals", 57.595, 9.965],
    w(57.7, 9.9),
    w(57.75, 7.5),
    w(59.4, -0.5),
    w(60.0, -3.0),
    w(61.95, -6.6),
    ["Tórshavn", 62.005, -6.77],
    w(62.1, -6.62),
    w(65.27, -13.55),
    ["Seyðisfjörður", 65.26, -14.0],
  ]),
  F("Scandlines Puttgarden–Rødby", "Scandlines", SCANDLINES, 35, 30, [
    ["Puttgarden", 54.5, 11.225],
    ["Rødby", 54.655, 11.35],
  ]),
  F("Scandlines Helsingør–Helsingborg", "Scandlines", SCANDLINES, 25, 20, [
    ["Helsingør", 56.035, 12.615],
    ["Helsingborg", 56.04, 12.695],
  ]),
  F("TT-Line Rostock–Trelleborg", "TT-Line", TTLINE, 38, 480, [
    ["Rostock", 54.18, 12.09],
    w(54.25, 12.12),
    w(55.3, 13.12),
    ["Trelleborg", 55.365, 13.15],
  ]),
  F("Unity Line Świnoujście–Ystad", "Unity Line", UNITY, 35, 480, [
    ["Świnoujście", 53.91, 14.26],
    w(53.98, 14.27),
    w(55.38, 13.84),
    ["Ystad", 55.425, 13.82],
  ]),
  F("Stena Gdynia–Karlskrona", "Stena Line", STENA, 38, 720, [
    ["Gdynia", 54.53, 18.56],
    w(54.58, 18.85),
    w(54.95, 18.5),
    w(56.05, 15.65),
    ["Karlskrona", 56.16, 15.59],
  ]),
  F("Tallink Helsinki–Tallinn", "Tallink", TALLINK, 50, 60, [
    ["Helsinki", 60.155, 24.955],
    w(60.1, 24.95),
    w(59.5, 24.8),
    ["Tallinn", 59.445, 24.77],
  ]),
  F("Viking Line Helsinki–Stockholm", "Viking Line", VIKING, 38, 1440, [
    ["Helsinki", 60.155, 24.955],
    w(60.1, 24.95),
    w(59.9, 24.5),
    w(59.75, 22.0),
    w(59.95, 20.1),
    ["Mariehamn", 60.09, 19.93],
    w(59.95, 19.75),
    w(59.66, 18.95),
    w(59.45, 18.55),
    w(59.37, 18.25),
    ["Stockholm", 59.32, 18.1],
  ]),
  F("Stena Ventspils–Nynäshamn", "Stena Line", STENA, 38, 1440, [
    ["Ventspils", 57.4, 21.53],
    w(57.42, 21.4),
    w(58.85, 18.05),
    ["Nynäshamn", 58.9, 17.95],
  ]),
  F("DFDS Klaipėda–Kiel", "DFDS", DFDS, 38, 1440, [
    ["Klaipėda", 55.71, 21.11],
    w(55.68, 20.95),
    w(55.5, 18.0),
    w(54.85, 14.8),
    w(54.75, 12.5),
    w(54.6, 11.3),
    w(54.48, 10.5),
    ["Kiel", 54.32, 10.145],
  ]),
  F("Finnlines Travemünde–Helsinki", "Finnlines", FINNLINES, 38, 1440, [
    ["Travemünde", 53.96, 10.87],
    w(54.1, 10.95),
    w(54.25, 11.2),
    w(54.5, 12.2),
    w(55.0, 14.0),
    w(55.5, 16.5),
    w(57.5, 19.8),
    w(59.3, 22.5),
    w(59.85, 24.0),
    ["Helsinki", 60.155, 24.955],
  ]),

  // ---- The Mediterranean: across to Africa ----
  F("FRS Algeciras–Tanger Med", "FRS", FRS, 40, 60, [
    ["Algeciras", 36.13, -5.43],
    w(36.06, -5.39),
    w(35.92, -5.45),
    ["Tanger Med", 35.89, -5.5],
  ]),
  F("FRS Tarifa–Tangier", "FRS", FRS, 50, 120, [["Tarifa", 36.008, -5.6], w(35.98, -5.62), ["Tangier", 35.79, -5.81]]),
  F("Naviera Armas Almería–Nador", "Naviera Armas", ARMAS, 38, 720, [
    ["Almería", 36.83, -2.47],
    w(36.75, -2.47),
    ["Nador", 35.28, -2.93],
  ]),
  F("Algérie Ferries Marseille–Algiers", "Algérie Ferries", ALGERIE, 40, 1440, [
    ["Marseille", 43.33, 5.35],
    w(43.25, 5.3),
    w(43.1, 5.3),
    w(40.0, 4.6),
    ["Algiers", 36.78, 3.07],
  ]),
  F("Corsica Linea Marseille–Tunis", "Corsica Linea", CORSICA_LINEA, 40, 1440, [
    ["Marseille", 43.33, 5.35],
    w(43.25, 5.3),
    w(43.1, 5.3),
    w(41.0, 7.8),
    w(38.5, 8.0),
    ...TUNIS_GULF,
    ["Tunis", 36.81, 10.31],
  ]),
  F("GNV Genoa–Tunis", "GNV", GNV, 40, 1440, [
    ["Genoa", 44.405, 8.92],
    w(44.3, 8.92),
    w(43.5, 8.5),
    w(41.5, 8.2),
    w(39.0, 8.0),
    ...TUNIS_GULF,
    ["Tunis", 36.81, 10.31],
  ]),
  F("Algérie Ferries Oran–Alicante", "Algérie Ferries", ALGERIE, 38, 1440, [
    ["Oran", 35.71, -0.64],
    w(35.8, -0.62),
    w(38.28, -0.48),
    ["Alicante", 38.335, -0.48],
  ]),
  F("Naviera Armas Huelva–Las Palmas", "Naviera Armas", ARMAS, 38, 1440, [
    ["Huelva", 37.2, -6.93],
    w(37.05, -6.95),
    w(28.25, -15.3),
    ["Las Palmas", 28.14, -15.415],
  ]),

  // ---- The Mediterranean: the islands, the Adriatic, the Aegean ----
  F("Baleària Barcelona–Palma", "Baleària", BALEARIA, 40, 480, [
    ["Barcelona", 41.35, 2.17],
    w(41.3, 2.2),
    w(39.75, 2.15),
    w(39.45, 2.45),
    ["Palma", 39.56, 2.63],
  ]),
  F("Baleària Valencia–Ibiza", "Baleària", BALEARIA, 40, 480, [
    ["Valencia", 39.45, -0.31],
    w(39.4, -0.25),
    w(38.82, 1.2),
    w(38.85, 1.4),
    ["Ibiza", 38.91, 1.44],
  ]),
  F("Corsica Ferries Nice–Bastia", "Corsica Ferries", CORSICA_FERRIES, 45, 480, [
    ["Nice", 43.695, 7.29],
    w(43.6, 7.35),
    w(43.05, 9.55),
    ["Bastia", 42.7, 9.455],
  ]),
  F("Moby Livorno–Bastia", "Moby", MOBY, 40, 360, [
    ["Livorno", 43.55, 10.3],
    w(43.5, 10.25),
    w(42.95, 9.95),
    ["Bastia", 42.7, 9.455],
  ]),
  F("Tirrenia Civitavecchia–Olbia", "Tirrenia", TIRRENIA, 40, 480, [
    ["Civitavecchia", 42.095, 11.78],
    w(42.05, 11.7),
    w(40.96, 9.72),
    ["Olbia", 40.92, 9.52],
  ]),
  F("GNV Genoa–Palermo", "GNV", GNV, 40, 1440, [
    ["Genoa", 44.405, 8.92],
    w(44.3, 8.92),
    w(43.9, 9.2),
    w(43.2, 9.65),
    w(42.6, 9.75),
    w(41.0, 10.5),
    w(38.5, 13.0),
    ["Palermo", 38.13, 13.37],
  ]),
  F("Tirrenia Naples–Palermo", "Tirrenia", TIRRENIA, 40, 1440, [
    ["Naples", 40.84, 14.26],
    w(40.75, 14.22),
    ["Palermo", 38.13, 13.37],
  ]),
  F("Caronte & Tourist Villa San Giovanni–Messina", "Caronte & Tourist", CARONTE, 25, 20, [
    ["Villa San Giovanni", 38.215, 15.633],
    ["Messina", 38.195, 15.565],
  ]),
  F("Moby Piombino–Portoferraio", "Moby", MOBY, 35, 60, [
    ["Piombino", 42.925, 10.5],
    ["Portoferraio", 42.815, 10.33],
  ]),
  F("Jadrolinija Ancona–Split", "Jadrolinija", JADROLINIJA, 35, 1440, [
    ["Ancona", 43.62, 13.51],
    w(43.65, 13.6),
    w(43.42, 16.05),
    w(43.45, 16.3),
    ["Split", 43.5, 16.44],
  ]),
  F("Jadrolinija Split–Supetar", "Jadrolinija", JADROLINIJA, 25, 60, [
    ["Split", 43.5, 16.44],
    w(43.47, 16.45),
    ["Supetar", 43.385, 16.55],
  ]),
  F("GNV Bari–Durrës", "GNV", GNV, 38, 720, [
    ["Bari", 41.14, 16.87],
    w(41.18, 16.95),
    w(41.3, 19.35),
    ["Durrës", 41.31, 19.45],
  ]),
  F("Grimaldi Brindisi–Igoumenitsa–Patras", "Grimaldi Lines", GRIMALDI, 40, 1440, [
    ["Brindisi", 40.64, 17.95],
    w(40.6, 18.05),
    w(39.95, 19.4),
    ["Igoumenitsa", 39.5, 20.26],
    w(39.3, 20.25),
    w(38.75, 20.45),
    w(38.1, 20.2),
    w(37.98, 20.75),
    w(38.25, 21.4),
    ["Patras", 38.25, 21.73],
  ]),
  F("Minoan Piraeus–Heraklion", "Minoan Lines", MINOAN, 40, 720, [
    ["Piraeus", 37.94, 23.63],
    w(37.75, 23.65),
    w(37.45, 24.05),
    w(36.85, 24.62),
    ["Heraklion", 35.345, 25.14],
  ]),
  F("Anek Piraeus–Chania", "Anek Lines", ANEK, 38, 720, [
    ["Piraeus", 37.94, 23.63],
    w(37.75, 23.65),
    w(37.4, 23.8),
    w(36.3, 23.95),
    w(35.6, 24.1),
    ["Chania (Souda)", 35.49, 24.08],
  ]),
  F("Ertürk Çeşme–Chios", "Ertürk Lines", AKGUNLER, 35, 240, [
    ["Çeşme", 38.325, 26.3],
    ["Chios", 38.37, 26.14],
  ]),
  F("Akgünler Taşucu–Kyrenia", "Akgünler", AKGUNLER, 40, 720, [
    ["Taşucu", 36.32, 33.88],
    w(36.25, 33.85),
    ["Kyrenia", 35.34, 33.32],
  ]),
  F("Şehir Hatları Eminönü–Kadıköy", "Şehir Hatları", SEHIR, 25, 15, [
    ["Eminönü", 41.018, 28.975],
    w(41.01, 28.99),
    ["Kadıköy", 40.993, 29.02],
  ]),

  // ---- The Caspian ----
  F("ASCO Baku–Aktau", "ASCO", ASCO, 28, 1440, [
    ["Baku", 40.36, 49.87],
    w(40.25, 50.3),
    w(40.45, 50.65),
    ["Aktau", 43.6, 51.18],
  ]),

  // ---- The rest of the world, region by region (see world/) ----
  ...REGIONS.flatMap((r) =>
    r.ferries.map(([name, operator, colours, speed, every, stops]) => F(name, operator, colours, speed, every, stops))
  ),
];

/**
 * A way across the water between two points, avoiding land (`land`: a polygon layer of countries):
 * A* over a grid of cells around the pair, fine enough for fjords on short legs, coarser on long
 * crossings, then straightened wherever there is a clear line of sight. Mercator x, y pairs, from
 * one end to the other; just the two ends when there is no way round (or no land in the way).
 */
export function seaPath(land: Layer, ax: number, ay: number, bx: number, by: number): number[] {
  const km = kmPerUnit(yToLat((ay + by) / 2));
  const d = Math.hypot(bx - ax, by - ay);
  // A square around both ends, with room to go round headlands and islands
  const span = Math.max(Math.abs(bx - ax), Math.abs(by - ay)) + Math.max(d * 0.8, 30 / km);
  const size = Math.max(64, Math.min(512, Math.ceil((span * km) / 0.35)));
  const scale = size / span;
  const cx = (ax + bx) / 2;
  const cy = (ay + by) / 2;
  const g: Grid = { size, scale, ox: (cx - span / 2) * scale, oy: (cy - span / 2) * scale };
  const mask = new Uint8Array(size * size);
  for (let f = 0; f < land.attrs.length; f++) if (featureHits(land, f, g)) fillFeature(land, f, g, mask, 1);
  const cell = (x: number, y: number) => {
    const i = Math.max(0, Math.min(size - 1, Math.floor(x * scale - g.ox)));
    const j = Math.max(0, Math.min(size - 1, Math.floor(y * scale - g.oy)));
    return j * size + i;
  };
  /** The nearest water cell (ports sit on the coast, so often in a land cell). */
  const water = (c0: number) => {
    if (!mask[c0]) return c0;
    const i0 = c0 % size;
    const j0 = (c0 / size) | 0;
    for (let r = 1; r < 40; r++)
      for (let dj = -r; dj <= r; dj++)
        for (let di = -r; di <= r; di++) {
          if (Math.max(Math.abs(di), Math.abs(dj)) !== r) continue;
          const i = i0 + di;
          const j = j0 + dj;
          if (i >= 0 && j >= 0 && i < size && j < size && !mask[j * size + i]) return j * size + i;
        }
    return -1;
  };
  const clear = (c0: number, c1: number) => {
    // Every cell along the line between two cells is water
    const i0 = c0 % size;
    const j0 = (c0 / size) | 0;
    const i1 = c1 % size;
    const j1 = (c1 / size) | 0;
    const n = Math.max(Math.abs(i1 - i0), Math.abs(j1 - j0)) * 2;
    for (let k = 0; k <= n; k++) {
      const i = Math.round(i0 + ((i1 - i0) * k) / (n || 1));
      const j = Math.round(j0 + ((j1 - j0) * k) / (n || 1));
      if (mask[j * size + i]) return false;
    }
    return true;
  };
  const start = water(cell(ax, ay));
  const goal = water(cell(bx, by));
  if (start < 0 || goal < 0 || clear(start, goal)) return [ax, ay, bx, by];
  // A* with 8 neighbours
  const gi = goal % size;
  const gj = (goal / size) | 0;
  const h = (c: number) => {
    const di = Math.abs((c % size) - gi);
    const dj = Math.abs(((c / size) | 0) - gj);
    return Math.max(di, dj) + 0.4142 * Math.min(di, dj);
  };
  // Float64, like the sums: a Float32 cost rounded up would keep looking improvable, forever
  const cost = new Float64Array(size * size).fill(Infinity);
  const from = new Int32Array(size * size).fill(-1);
  const closed = new Uint8Array(size * size);
  const hk: number[] = [];
  const hv: number[] = [];
  const push = (k: number, v: number) => {
    hk.push(k);
    hv.push(v);
    for (let i = hk.length - 1; i > 0; ) {
      const p = (i - 1) >> 1;
      if (hk[p] <= hk[i]) break;
      [hk[p], hk[i]] = [hk[i], hk[p]];
      [hv[p], hv[i]] = [hv[i], hv[p]];
      i = p;
    }
  };
  const pop = () => {
    const v = hv[0];
    const lk = hk.pop()!;
    const lv = hv.pop()!;
    if (hk.length) {
      hk[0] = lk;
      hv[0] = lv;
      for (let i = 0; ; ) {
        const l = i * 2 + 1;
        const r = l + 1;
        let m = i;
        if (l < hk.length && hk[l] < hk[m]) m = l;
        if (r < hk.length && hk[r] < hk[m]) m = r;
        if (m === i) break;
        [hk[m], hk[i]] = [hk[i], hk[m]];
        [hv[m], hv[i]] = [hv[i], hv[m]];
        i = m;
      }
    }
    return v;
  };
  cost[start] = 0;
  push(h(start), start);
  let found = false;
  while (hk.length) {
    const c = pop();
    if (closed[c]) continue;
    closed[c] = 1;
    if (c === goal) {
      found = true;
      break;
    }
    const i = c % size;
    const j = (c / size) | 0;
    for (let dj = -1; dj <= 1; dj++)
      for (let di = -1; di <= 1; di++) {
        if (!di && !dj) continue;
        const ni = i + di;
        const nj = j + dj;
        if (ni < 0 || nj < 0 || ni >= size || nj >= size) continue;
        const n = nj * size + ni;
        if (mask[n] || closed[n]) continue;
        // No squeezing diagonally between two land cells
        if (di && dj && (mask[j * size + ni] || mask[nj * size + i])) continue;
        const nc = cost[c] + (di && dj ? 1.4142 : 1);
        if (nc < cost[n]) {
          cost[n] = nc;
          from[n] = c;
          push(nc + h(n), n);
        }
      }
  }
  if (!found) return [ax, ay, bx, by];
  const cells: number[] = [];
  for (let c = goal; c >= 0; c = from[c]) cells.push(c);
  cells.reverse();
  // Straighten: from each kept cell, on to the farthest one in clear sight
  const kept = [cells[0]];
  for (let k = 0; k < cells.length - 1; ) {
    let far = k + 1;
    for (let m = cells.length - 1; m > k + 1; m--)
      if (clear(cells[k], cells[m])) {
        far = m;
        break;
      }
    kept.push(cells[far]);
    k = far;
  }
  const out = [ax, ay];
  for (const c of kept.slice(1, -1))
    out.push(((c % size) + 0.5 + g.ox) / scale, (((c / size) | 0) + 0.5 + g.oy) / scale);
  out.push(bx, by);
  return out;
}

/** Lay a ferry line across the water, leg by leg through its waypoints. */
export function layFerry(line: FerryLine, land: Layer, seed = 0): LaidRoute<FerryLine> {
  const xs: number[] = [];
  const ys: number[] = [];
  const cums: number[] = [];
  const stops: string[] = [];
  const stopAt: number[] = [];
  let cum = 0;
  const add = (x: number, y: number) => {
    if (xs.length) {
      const d = Math.hypot(x - xs[xs.length - 1], y - ys[ys.length - 1]);
      if (d === 0) return;
      cum += d;
    }
    xs.push(x);
    ys.push(y);
    cums.push(cum);
  };
  line.stops.forEach((stop, i) => {
    const x = lonToX(stop[2]);
    const y = latToY(stop[1]);
    if (i === 0) add(x, y);
    else {
      const p = line.stops[i - 1];
      const path = seaPath(land, lonToX(p[2]), latToY(p[1]), x, y);
      for (let k = 2; k < path.length; k += 2) add(path[k], path[k + 1]);
    }
    if (!isWaypoint(stop)) {
      stops.push(stop[0]);
      stopAt.push(cum);
    }
  });
  let y0 = Infinity;
  let y1 = -Infinity;
  for (const y of ys) {
    y0 = Math.min(y0, y);
    y1 = Math.max(y1, y);
  }
  const kmPer = kmPerUnit(yToLat((y0 + y1) / 2));
  const minutes = ((cum * kmPer) / line.speed) * 60 + DWELL * Math.max(0, stops.length - 2);
  const pts = new Float64Array(xs.length * 2);
  xs.forEach((x, i) => {
    pts[i * 2] = x;
    pts[i * 2 + 1] = ys[i];
  });
  return { route: line, pts, cum: Float64Array.from(cums), stops, stopAt, hidden: [], kmPer, minutes, seed };
}

/** Every ferry line, laid a few at a time (call `step` each frame until `ready`). */
export class SeaNet {
  readonly laid: LaidRoute<FerryLine>[] = [];
  private queue: FerryLine[];

  constructor(
    private land: Layer,
    lines = FERRIES
  ) {
    this.queue = lines.slice();
  }

  get ready() {
    return this.queue.length === 0;
  }

  step(budgetMs = 4) {
    const t0 = performance.now();
    while (this.queue.length && performance.now() - t0 < budgetMs)
      this.laid.push(layFerry(this.queue.shift()!, this.land, this.laid.length + 1));
  }

  layAll() {
    while (this.queue.length) this.step(1e9);
    return this.laid;
  }
}
