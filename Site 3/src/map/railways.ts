/**
 * Trains across the continent: real national and international services, each running on the
 * actual railway network (Natural Earth's main lines, joined into one graph and routed through),
 * stopping at its stations, to a timetable on a sped-up clock. Where no line joins two stations
 * (the Channel Tunnel, the Marmaray under the Bosphorus, the train ferry to Sicily, gaps in the
 * data) the train is out of sight until it surfaces at the far end.
 */
import type { Layer } from "./geometry";
import { kmPerUnit, latToY, lonToX, yToLat } from "./mercator";
import { TRAIN, type TrainType } from "./trains";
import { REGIONS } from "./world";

/** How much faster than real time the trains run: an hour of timetable a minute. */
export const TIME_SCALE = 60;

/** A service that runs to a timetable: a train route or a ferry line. */
export interface Timetabled {
  name: string;
  /** Average speed between stops (km/h) and minutes between departures each way. */
  speed: number;
  every: number;
  /** Stops as [name, lat, lon]; names starting with "~" are only passed through. */
  stops: [string, number, number][];
}

export interface Route extends Timetabled {
  train: TrainType;
}

type Stop = [string, number, number];
const R = (name: string, train: string, speed: number, every: number, stops: Stop[]): Route => {
  const t = TRAIN[train];
  if (!t) throw new Error(`Unknown train ${train}`);
  return { name, train: t, speed, every, stops };
};

// Stations used by several services
const S: Record<string, Stop> = {
  stPancras: ["London St Pancras", 51.532, -0.126],
  euston: ["London Euston", 51.528, -0.134],
  lille: ["Lille Europe", 50.639, 3.076],
  parisNord: ["Paris Nord", 48.881, 2.355],
  parisLyon: ["Paris Gare de Lyon", 48.844, 2.374],
  parisEst: ["Paris Est", 48.877, 2.359],
  parisMont: ["Paris Montparnasse", 48.841, 2.321],
  brussels: ["Brussels Midi", 50.836, 4.335],
  antwerp: ["Antwerp Centraal", 51.217, 4.421],
  rotterdam: ["Rotterdam Centraal", 51.925, 4.469],
  amsterdam: ["Amsterdam Centraal", 52.379, 4.9],
  utrecht: ["Utrecht Centraal", 52.089, 5.11],
  arnhem: ["Arnhem", 51.985, 5.899],
  cologne: ["Cologne", 50.943, 6.959],
  dusseldorf: ["Düsseldorf", 51.22, 6.794],
  dortmund: ["Dortmund", 51.518, 7.459],
  essen: ["Essen", 51.451, 7.014],
  frankfurt: ["Frankfurt", 50.107, 8.664],
  mannheim: ["Mannheim", 49.479, 8.469],
  karlsruhe: ["Karlsruhe", 48.994, 8.4],
  stuttgart: ["Stuttgart", 48.784, 9.182],
  hamburg: ["Hamburg", 53.553, 10.007],
  hanover: ["Hanover", 52.377, 9.741],
  berlin: ["Berlin", 52.525, 13.369],
  leipzig: ["Leipzig", 51.346, 12.382],
  dresden: ["Dresden", 51.04, 13.732],
  nuremberg: ["Nuremberg", 49.446, 11.083],
  wurzburg: ["Würzburg", 49.802, 9.935],
  munich: ["Munich", 48.14, 11.56],
  salzburg: ["Salzburg", 47.813, 13.046],
  linz: ["Linz", 48.29, 14.291],
  vienna: ["Vienna", 48.185, 16.378],
  graz: ["Graz", 47.072, 15.418],
  innsbruck: ["Innsbruck", 47.263, 11.401],
  budapest: ["Budapest Keleti", 47.5, 19.084],
  prague: ["Prague", 50.083, 14.435],
  brno: ["Brno", 49.191, 16.613],
  breclav: ["Břeclav", 48.758, 16.889],
  bratislava: ["Bratislava", 48.158, 17.106],
  zurich: ["Zurich", 47.378, 8.54],
  basel: ["Basel SBB", 47.547, 7.59],
  geneva: ["Geneva", 46.21, 6.142],
  lausanne: ["Lausanne", 46.517, 6.629],
  bern: ["Bern", 46.949, 7.439],
  milan: ["Milan Centrale", 45.486, 9.205],
  turin: ["Turin Porta Nuova", 45.062, 7.679],
  verona: ["Verona", 45.429, 10.982],
  venice: ["Venice", 45.441, 12.321],
  bologna: ["Bologna", 44.506, 11.343],
  florence: ["Florence", 43.777, 11.248],
  rome: ["Rome Termini", 41.901, 12.502],
  naples: ["Naples", 40.853, 14.272],
  salerno: ["Salerno", 40.676, 14.772],
  lyon: ["Lyon Part-Dieu", 45.761, 4.86],
  marseille: ["Marseille", 43.303, 5.38],
  montpellier: ["Montpellier", 43.605, 3.881],
  bordeaux: ["Bordeaux", 44.826, -0.556],
  toulouse: ["Toulouse", 43.611, 1.454],
  strasbourg: ["Strasbourg", 48.585, 7.734],
  dijon: ["Dijon", 47.323, 5.027],
  barcelona: ["Barcelona Sants", 41.379, 2.14],
  zaragoza: ["Zaragoza", 41.659, -0.911],
  madrid: ["Madrid Atocha", 40.407, -3.69],
  cordoba: ["Córdoba", 37.889, -4.789],
  valencia: ["Valencia", 39.459, -0.384],
  lisbon: ["Lisbon Oriente", 38.768, -9.099],
  porto: ["Porto Campanhã", 41.149, -8.585],
  copenhagen: ["Copenhagen", 55.673, 12.565],
  odense: ["Odense", 55.402, 10.387],
  fredericia: ["Fredericia", 55.573, 9.747],
  malmo: ["Malmö", 55.609, 13.001],
  stockholm: ["Stockholm", 59.331, 18.058],
  norrkoping: ["Norrköping", 58.596, 16.183],
  oslo: ["Oslo", 59.911, 10.753],
  helsinki: ["Helsinki", 60.172, 24.941],
  tampere: ["Tampere", 61.498, 23.774],
  oulu: ["Oulu", 65.011, 25.484],
  warsaw: ["Warsaw Centralna", 52.229, 21.003],
  krakow: ["Kraków", 50.068, 19.947],
  przemysl: ["Przemyśl", 49.784, 22.776],
  vilnius: ["Vilnius", 54.671, 25.285],
  kaunas: ["Kaunas", 54.886, 23.927],
  riga: ["Riga", 56.947, 24.12],
  minsk: ["Minsk", 53.891, 27.551],
  smolensk: ["Smolensk", 54.789, 32.047],
  moscowBel: ["Moscow Belorussky", 55.777, 37.581],
  moscowLen: ["Moscow Leningradsky", 55.777, 37.655],
  moscowKaz: ["Moscow Kazansky", 55.774, 37.656],
  moscowYar: ["Moscow Yaroslavsky", 55.777, 37.657],
  spb: ["St Petersburg", 59.93, 30.362],
  kyiv: ["Kyiv", 50.441, 30.489],
  lviv: ["Lviv", 49.839, 23.994],
  odesa: ["Odesa", 46.469, 30.741],
  bucharest: ["Bucharest Nord", 44.446, 26.074],
  brasov: ["Brașov", 45.661, 25.611],
  chisinau: ["Chișinău", 47.003, 28.857],
  sofia: ["Sofia", 42.712, 23.322],
  plovdiv: ["Plovdiv", 42.134, 24.741],
  belgrade: ["Belgrade Centar", 44.795, 20.457],
  zagreb: ["Zagreb", 45.805, 15.979],
  ljubljana: ["Ljubljana", 46.058, 14.511],
  skopje: ["Skopje", 41.99, 21.446],
  thessaloniki: ["Thessaloniki", 40.645, 22.93],
  athens: ["Athens", 38.0, 23.721],
  istanbulEu: ["Istanbul Halkalı", 41.016, 28.778],
  istanbulAs: ["Istanbul Söğütlüçeşme", 40.993, 29.037],
  eskisehir: ["Eskişehir", 39.783, 30.505],
  ankara: ["Ankara", 39.936, 32.844],
  sivas: ["Sivas", 39.75, 37.016],
  tbilisi: ["Tbilisi", 41.72, 44.799],
  casablanca: ["Casablanca Voyageurs", 33.59, -7.591],
  algiers: ["Algiers", 36.773, 3.06],
  cairo: ["Cairo Ramses", 30.062, 31.247],
};

/** Places a line passes without stopping (names start with "~"): tunnel portals, bridge ends. */
const W: Record<string, Stop> = {
  folkestone: ["~Channel Tunnel (Folkestone)", 51.094, 1.139],
  coquelles: ["~Channel Tunnel (Coquelles)", 50.925, 1.81],
  korsor: ["~Great Belt (Korsør)", 55.332, 11.14],
  nyborg: ["~Great Belt (Nyborg)", 55.312, 10.79],
};
/** Whether a stop is only passed through. */
export const isWaypoint = (stop: Stop) => stop[0].startsWith("~");

/** The services. */
export const ROUTES: Route[] = [
  // ---- Across borders and continents ----
  R("Eurostar London–Paris", "eurostar", 230, 60, [S.stPancras, W.folkestone, W.coquelles, S.lille, S.parisNord]),
  R("Eurostar London–Brussels", "eurostar", 220, 120, [S.stPancras, W.folkestone, W.coquelles, S.lille, S.brussels]),
  R("Eurostar Paris–Amsterdam", "eurostar", 200, 60, [S.parisNord, S.brussels, S.antwerp, S.rotterdam, S.amsterdam]),
  R("ICE Amsterdam–Frankfurt", "ice", 180, 120, [
    S.amsterdam,
    S.utrecht,
    S.arnhem,
    S.dusseldorf,
    S.cologne,
    S.frankfurt,
  ]),
  R("ICE Brussels–Frankfurt", "ice", 180, 120, [
    S.brussels,
    ["Liège", 50.625, 5.567],
    ["Aachen", 50.768, 6.091],
    S.cologne,
    S.frankfurt,
  ]),
  R("ICE Paris–Frankfurt", "ice", 200, 240, [S.parisEst, ["Saarbrücken", 49.241, 6.991], S.mannheim, S.frankfurt]),
  R("TGV Paris–Barcelona", "tgv-inoui", 200, 240, [
    S.parisLyon,
    S.lyon,
    ["Nîmes", 43.833, 4.366],
    S.montpellier,
    ["Perpignan", 42.696, 2.88],
    S.barcelona,
  ]),
  R("TGV Lyria Paris–Geneva", "lyria", 190, 120, [
    S.parisLyon,
    ["Mâcon-Loché", 46.282, 4.778],
    ["Bellegarde", 46.109, 5.826],
    S.geneva,
  ]),
  R("TGV Lyria Paris–Zurich", "lyria", 190, 120, [
    S.parisLyon,
    S.dijon,
    ["Mulhouse", 47.742, 7.343],
    S.basel,
    S.zurich,
  ]),
  R("Frecciarossa Paris–Milan", "frecciarossa", 150, 360, [
    S.parisLyon,
    S.lyon,
    ["Chambéry", 45.571, 5.919],
    ["Modane", 45.196, 6.669],
    S.turin,
    S.milan,
  ]),
  R("EuroCity Zurich–Milan", "sbb-giruno", 140, 60, [
    S.zurich,
    ["Arth-Goldau", 47.049, 8.548],
    ["Bellinzona", 46.195, 9.029],
    ["Lugano", 46.006, 8.947],
    S.milan,
  ]),
  R("Railjet Munich–Budapest", "railjet", 150, 120, [
    S.munich,
    S.salzburg,
    S.linz,
    ["St Pölten", 48.208, 15.624],
    S.vienna,
    ["Győr", 47.681, 17.637],
    S.budapest,
  ]),
  R("Railjet Vienna–Zurich", "railjet", 120, 120, [
    S.vienna,
    S.linz,
    S.salzburg,
    S.innsbruck,
    ["Feldkirch", 47.241, 9.6],
    ["Sargans", 47.044, 9.446],
    S.zurich,
  ]),
  R("Railjet Vienna–Venice", "railjet", 110, 240, [
    S.vienna,
    S.graz,
    ["Villach", 46.619, 13.846],
    ["Udine", 46.056, 13.242],
    S.venice,
  ]),
  R("Railjet Prague–Graz", "cd-railjet", 120, 120, [
    S.prague,
    ["Pardubice", 50.032, 15.756],
    S.brno,
    S.breclav,
    S.vienna,
    S.graz,
  ]),
  R("EuroCity Metropolitan Budapest–Prague", "mav-ic", 110, 120, [
    S.budapest,
    ["Štúrovo", 47.799, 18.716],
    S.bratislava,
    S.breclav,
    S.brno,
    S.prague,
  ]),
  R("EuroCity Prague–Berlin", "cd-railjet", 110, 120, [
    S.prague,
    ["Ústí nad Labem", 50.659, 14.044],
    S.dresden,
    S.berlin,
  ]),
  R("EuroCity Berlin–Warsaw", "pkp-ic", 120, 180, [
    S.berlin,
    ["Frankfurt (Oder)", 52.337, 14.547],
    ["Poznań", 52.402, 16.912],
    S.warsaw,
  ]),
  R("Vilnius–Warsaw", "ltg-link", 100, 360, [S.vilnius, S.kaunas, ["Białystok", 53.134, 23.17], S.warsaw]),
  R("Vilnius–Riga", "ltg-link", 100, 480, [
    S.vilnius,
    ["Šiauliai", 55.926, 23.32],
    ["Jelgava", 56.651, 23.721],
    S.riga,
  ]),
  R("Intercity+ Kyiv–Przemyśl", "uz-intercity", 120, 240, [
    S.kyiv,
    ["Vinnytsia", 49.235, 28.465],
    ["Khmelnytskyi", 49.422, 26.996],
    S.lviv,
    S.przemysl,
  ]),
  R("Night train Kyiv–Warsaw", "uz-sleeper", 75, 360, [
    S.kyiv,
    ["Kovel", 51.214, 24.711],
    ["Chełm", 51.14, 23.474],
    ["Lublin", 51.231, 22.57],
    S.warsaw,
  ]),
  R("Bucharest–Chișinău", "cfm", 65, 720, [
    S.bucharest,
    ["Buzău", 45.148, 26.817],
    ["Iași", 47.167, 27.567],
    ["Ungheni", 47.211, 27.805],
    S.chisinau,
  ]),
  R("Dacia Budapest–Bucharest", "cfr-ic", 85, 480, [
    S.budapest,
    ["Szolnok", 47.172, 20.188],
    ["Arad", 46.176, 21.322],
    ["Deva", 45.88, 22.905],
    S.brasov,
    S.bucharest,
  ]),
  R("Sofia–Istanbul Express", "bdz-ic", 70, 720, [
    S.sofia,
    S.plovdiv,
    ["Svilengrad", 41.766, 26.207],
    ["Çerkezköy", 41.287, 28.0],
    S.istanbulEu,
  ]),
  R("Belgrade–Bar", "zcg", 50, 720, [
    S.belgrade,
    ["Valjevo", 44.272, 19.885],
    ["Užice", 43.855, 19.843],
    ["Prijepolje", 43.391, 19.645],
    ["Bijelo Polje", 43.04, 19.745],
    ["Podgorica", 42.433, 19.268],
    ["Bar", 42.094, 19.098],
  ]),
  R("Ljubljana–Zagreb", "sz", 80, 240, [
    S.ljubljana,
    ["Zidani Most", 46.084, 15.168],
    ["Dobova", 45.898, 15.659],
    S.zagreb,
  ]),
  R("EuroCity Emona Vienna–Ljubljana", "railjet", 100, 480, [
    S.vienna,
    S.graz,
    ["Maribor", 46.562, 15.656],
    ["Celje", 46.229, 15.267],
    S.ljubljana,
  ]),
  R("Pristina–Skopje", "trainkos", 60, 720, [["Fushë Kosovë", 42.637, 21.093], ["Ferizaj", 42.371, 21.157], S.skopje]),
  R("Skopje–Thessaloniki", "mz", 70, 720, [
    S.skopje,
    ["Veles", 41.716, 21.776],
    ["Gevgelija", 41.141, 22.501],
    S.thessaloniki,
  ]),
  R("EuroCity Copenhagen–Hamburg", "dsb-ic3", 120, 240, [
    S.copenhagen,
    W.korsor,
    W.nyborg,
    S.odense,
    S.fredericia,
    ["Flensburg", 54.774, 9.437],
    S.hamburg,
  ]),
  R("SJ Stockholm–Copenhagen", "sj-x2000", 160, 120, [
    S.stockholm,
    S.norrkoping,
    ["Hässleholm", 56.159, 13.766],
    S.malmo,
    S.copenhagen,
  ]),
  R("SJ Stockholm–Oslo", "sj-x2000", 130, 240, [S.stockholm, ["Karlstad", 59.378, 13.499], S.oslo]),
  R("Snälltåget Stockholm–Berlin", "snalltaget", 90, 1440, [
    S.stockholm,
    S.norrkoping,
    S.malmo,
    S.copenhagen,
    W.korsor,
    W.nyborg,
    S.odense,
    S.fredericia,
    S.hamburg,
    S.berlin,
  ]),
  R("Øresundståg Copenhagen–Gothenburg", "oresund", 100, 60, [
    S.copenhagen,
    S.malmo,
    ["Helsingborg", 56.043, 12.695],
    ["Halmstad", 56.67, 12.864],
    ["Gothenburg", 57.709, 11.973],
  ]),
  R("Iron ore Kiruna–Narvik", "iron-ore", 55, 120, [
    ["Kiruna", 67.858, 20.226],
    ["Abisko", 68.349, 18.832],
    ["Narvik", 68.438, 17.426],
  ]),
  R("Iron ore Kiruna–Luleå", "iron-ore", 55, 180, [
    ["Kiruna", 67.858, 20.226],
    ["Gällivare", 67.133, 20.66],
    ["Boden", 65.824, 21.689],
    ["Luleå", 65.585, 22.161],
  ]),
  R("Nightjet Vienna–Amsterdam", "nightjet", 90, 1440, [
    S.vienna,
    S.linz,
    ["Passau", 48.574, 13.45],
    S.nuremberg,
    S.wurzburg,
    S.frankfurt,
    S.cologne,
    S.dusseldorf,
    S.arnhem,
    S.utrecht,
    S.amsterdam,
  ]),
  R("Nightjet Munich–Rome", "nightjet", 90, 1440, [
    S.munich,
    S.innsbruck,
    ["Bolzano", 46.497, 11.358],
    S.verona,
    S.bologna,
    S.florence,
    S.rome,
  ]),
  R("Nightjet Zurich–Hamburg", "nightjet", 95, 1440, [
    S.zurich,
    S.basel,
    S.karlsruhe,
    S.frankfurt,
    ["Kassel", 51.313, 9.447],
    S.hanover,
    S.hamburg,
  ]),
  R("Nightjet Paris–Vienna", "nightjet", 95, 1440, [
    S.parisEst,
    S.strasbourg,
    S.karlsruhe,
    S.stuttgart,
    S.munich,
    S.salzburg,
    S.linz,
    S.vienna,
  ]),
  R("Nightjet Vienna–Berlin", "nightjet", 85, 1440, [
    S.vienna,
    S.breclav,
    ["Ostrava", 49.853, 18.268],
    ["Wrocław", 51.098, 17.036],
    S.berlin,
  ]),
  R("Orient Express Paris–Istanbul", "orient", 70, 1440, [
    S.parisEst,
    S.strasbourg,
    S.munich,
    S.vienna,
    S.budapest,
    S.belgrade,
    S.sofia,
    S.istanbulEu,
  ]),
  R("Minsk–Moscow", "bch-long", 100, 240, [
    ["Brest", 52.095, 23.684],
    S.minsk,
    ["Orsha", 54.51, 30.42],
    S.smolensk,
    S.moscowBel,
  ]),
  R("Kaliningrad–Moscow", "rossiya", 75, 720, [
    ["Kaliningrad", 54.7, 20.495],
    S.kaunas,
    S.vilnius,
    S.minsk,
    S.smolensk,
    S.moscowBel,
  ]),
  R("Moscow–Yekaterinburg via Kazan", "rossiya", 70, 480, [
    S.moscowKaz,
    ["Vladimir", 56.128, 40.409],
    ["Nizhny Novgorod", 56.322, 43.946],
    ["Kazan", 55.788, 49.1],
    ["Yekaterinburg", 56.858, 60.606],
  ]),
  R("Moscow–Chelyabinsk", "rossiya", 70, 720, [
    S.moscowKaz,
    ["Ryazan", 54.63, 39.741],
    ["Syzran", 53.157, 48.474],
    ["Samara", 53.186, 50.124],
    ["Ufa", 54.736, 55.964],
    ["Chelyabinsk", 55.147, 61.411],
  ]),
  R("Moscow–Almaty", "ktz", 65, 1440, [
    ["Moscow Paveletsky", 55.729, 37.64],
    ["Saratov", 51.536, 46.012],
    ["Oral", 51.205, 51.371],
    ["Aktobe", 50.283, 57.186],
  ]),
  R("YHT Istanbul–Ankara", "yht", 160, 60, [
    S.istanbulEu,
    S.istanbulAs,
    ["Gebze", 40.802, 29.432],
    S.eskisehir,
    S.ankara,
  ]),
  R("Marmaray Halkalı–Gebze", "marmaray", 60, 15, [
    S.istanbulEu,
    ["Sirkeci", 41.015, 28.977],
    ["Üsküdar", 41.025, 29.012],
    S.istanbulAs,
    ["Gebze", 40.802, 29.432],
  ]),
  R("Tbilisi–Yerevan", "georgian", 50, 1440, [
    S.tbilisi,
    ["Sadakhlo", 41.249, 44.81],
    ["Gyumri", 40.794, 43.845],
    ["Yerevan", 40.157, 44.501],
  ]),

  // ---- United Kingdom and Ireland ----
  R("LNER London–Edinburgh", "lner-azuma", 170, 30, [
    ["London King's Cross", 51.532, -0.123],
    ["Peterborough", 52.575, -0.25],
    ["York", 53.958, -1.093],
    ["Newcastle", 54.968, -1.617],
    ["Edinburgh", 55.952, -3.189],
  ]),
  R("Avanti London–Glasgow", "avanti", 160, 60, [
    S.euston,
    ["Crewe", 53.089, -2.433],
    ["Preston", 53.756, -2.708],
    ["Carlisle", 54.891, -2.933],
    ["Glasgow Central", 55.859, -4.258],
  ]),
  R("GWR London–Swansea", "gwr-iet", 150, 30, [
    ["London Paddington", 51.516, -0.177],
    ["Reading", 51.459, -0.972],
    ["Bristol Parkway", 51.514, -2.542],
    ["Cardiff Central", 51.476, -3.179],
    ["Swansea", 51.625, -3.941],
  ]),
  R("Caledonian Sleeper London–Inverness", "caledonian", 90, 1440, [
    S.euston,
    ["Preston", 53.756, -2.708],
    ["Perth", 56.392, -3.439],
    ["Inverness", 57.48, -4.223],
  ]),
  R("ScotRail Glasgow–Edinburgh", "scotrail", 100, 15, [
    ["Glasgow Queen Street", 55.862, -4.251],
    ["Falkirk High", 55.992, -3.792],
    ["Edinburgh", 55.952, -3.189],
  ]),
  R("Northern Leeds–York", "northern", 80, 30, [
    ["Leeds", 53.795, -1.548],
    ["Church Fenton", 53.826, -1.228],
    ["York", 53.958, -1.093],
  ]),
  R("Freightliner Ipswich–Birmingham", "freightliner", 60, 120, [
    ["Ipswich", 52.05, 1.144],
    ["Peterborough", 52.575, -0.25],
    ["Birmingham Lawley St", 52.478, -1.88],
  ]),
  R("Dublin–Cork", "irish-icr", 120, 60, [
    ["Dublin Heuston", 53.346, -6.294],
    ["Portlaoise", 53.037, -7.3],
    ["Limerick Junction", 52.501, -8.2],
    ["Cork Kent", 51.902, -8.458],
  ]),
  R("Enterprise Dublin–Belfast", "enterprise", 100, 60, [
    ["Dublin Connolly", 53.353, -6.247],
    ["Drogheda", 53.712, -6.336],
    ["Dundalk", 54.0, -6.413],
    ["Newry", 54.183, -6.358],
    ["Belfast Lanyon Place", 54.595, -5.917],
  ]),

  // ---- France, Benelux ----
  R("TGV Paris–Marseille", "tgv-inoui", 240, 60, [S.parisLyon, S.lyon, ["Avignon TGV", 43.922, 4.786], S.marseille]),
  R("Ouigo Paris–Nice", "ouigo", 200, 180, [
    ["Marne-la-Vallée", 48.87, 2.783],
    ["Lyon Saint-Exupéry", 45.721, 5.076],
    S.marseille,
    ["Toulon", 43.128, 5.93],
    ["Nice", 43.705, 7.262],
  ]),
  R("TGV Paris–Bordeaux", "tgv-inoui", 240, 60, [
    S.parisMont,
    ["Tours", 47.39, 0.694],
    ["Poitiers", 46.582, 0.334],
    S.bordeaux,
  ]),
  R("TGV Paris–Rennes", "tgv-inoui", 220, 60, [S.parisMont, ["Le Mans", 47.995, 0.192], ["Rennes", 48.103, -1.672]]),
  R("Ouigo Paris–Nantes", "ouigo", 210, 120, [
    S.parisMont,
    ["Le Mans", 47.995, 0.192],
    ["Angers", 47.465, -0.556],
    ["Nantes", 47.217, -1.542],
  ]),
  R("TGV Paris–Strasbourg", "tgv-inoui", 240, 60, [S.parisEst, ["Reims", 49.259, 4.024], S.strasbourg]),
  R("TGV Paris–Lille", "tgv-inoui", 220, 60, [S.parisNord, S.lille]),
  R("Intercités Paris–Toulouse", "intercites", 110, 120, [
    ["Paris Austerlitz", 48.842, 2.365],
    ["Orléans", 47.908, 1.905],
    ["Limoges", 45.836, 1.268],
    S.toulouse,
  ]),
  R("Intercités Bordeaux–Marseille", "intercites", 110, 120, [
    S.bordeaux,
    ["Agen", 44.208, 0.621],
    S.toulouse,
    ["Narbonne", 43.191, 3.006],
    S.montpellier,
    S.marseille,
  ]),
  R("TER Strasbourg–Basel", "ter", 110, 30, [
    S.strasbourg,
    ["Colmar", 48.073, 7.347],
    ["Mulhouse", 47.742, 7.343],
    S.basel,
  ]),
  R("TER Marseille–Nice", "ter", 80, 30, [
    S.marseille,
    ["Toulon", 43.128, 5.93],
    ["Cannes", 43.553, 7.02],
    ["Nice", 43.705, 7.262],
  ]),
  R("Fret SNCF Dunkirk–Lyon", "fret-sncf", 70, 180, [
    ["Dunkirk", 51.03, 2.37],
    S.lille,
    ["Paris (Valenton)", 48.75, 2.47],
    S.dijon,
    S.lyon,
  ]),
  R("IC Brussels–Ostend", "sncb-ic", 110, 60, [
    S.brussels,
    ["Ghent", 51.036, 3.71],
    ["Bruges", 51.197, 3.217],
    ["Ostend", 51.228, 2.926],
  ]),
  R("IC Brussels–Luxembourg", "sncb-ic", 90, 60, [
    S.brussels,
    ["Namur", 50.468, 4.862],
    ["Arlon", 49.678, 5.81],
    ["Luxembourg", 49.6, 6.134],
  ]),
  R("IC Amsterdam–Brussels", "ns-icng", 130, 60, [
    S.amsterdam,
    S.rotterdam,
    ["Breda", 51.595, 4.78],
    S.antwerp,
    S.brussels,
  ]),
  R("IC Amsterdam–Maastricht", "ns-icng", 110, 30, [
    S.amsterdam,
    S.utrecht,
    ["'s-Hertogenbosch", 51.69, 5.294],
    ["Eindhoven", 51.443, 5.481],
    ["Maastricht", 50.85, 5.705],
  ]),
  R("IC Utrecht–Groningen", "ns-icng", 110, 30, [
    S.utrecht,
    ["Amersfoort", 52.153, 5.374],
    ["Zwolle", 52.505, 6.091],
    ["Groningen", 53.211, 6.564],
  ]),
  R("Sprinter The Hague–Utrecht", "ns-sprinter", 70, 15, [
    ["The Hague", 52.081, 4.324],
    ["Gouda", 52.017, 4.704],
    S.utrecht,
  ]),
  R("CFL Luxembourg–Metz", "cfl", 90, 30, [
    ["Luxembourg", 49.6, 6.134],
    ["Thionville", 49.354, 6.169],
    ["Metz", 49.11, 6.177],
  ]),
  R("Lineas Antwerp–Cologne", "lineas", 65, 180, [
    S.antwerp,
    ["Montzen", 50.71, 5.95],
    ["Aachen West", 50.78, 6.07],
    S.cologne,
  ]),

  // ---- Germany ----
  R("ICE Hamburg–Munich", "ice", 190, 60, [
    S.hamburg,
    S.hanover,
    ["Kassel", 51.313, 9.447],
    S.frankfurt,
    S.wurzburg,
    S.nuremberg,
    S.munich,
  ]),
  R("ICE Berlin–Munich", "ice", 200, 60, [S.berlin, S.leipzig, ["Erfurt", 50.973, 11.038], S.nuremberg, S.munich]),
  R("ICE Berlin–Hamburg", "ice", 190, 60, [S.berlin, S.hamburg]),
  R("ICE Berlin–Cologne", "ice", 180, 60, [
    S.berlin,
    ["Wolfsburg", 52.429, 10.788],
    S.hanover,
    ["Bielefeld", 52.029, 8.533],
    ["Hamm", 51.678, 7.808],
    S.dortmund,
    S.essen,
    S.dusseldorf,
    S.cologne,
  ]),
  R("ICE Munich–Cologne", "ice", 170, 60, [
    S.munich,
    ["Augsburg", 48.365, 10.886],
    ["Ulm", 48.399, 9.983],
    S.stuttgart,
    S.mannheim,
    ["Frankfurt Airport", 50.053, 8.57],
    S.cologne,
  ]),
  R("ICE Frankfurt–Basel", "ice", 170, 60, [
    S.frankfurt,
    S.mannheim,
    S.karlsruhe,
    ["Freiburg", 47.998, 7.841],
    S.basel,
  ]),
  R("IC Dresden–Rostock", "db-ic2", 120, 120, [S.dresden, S.berlin, ["Rostock", 54.078, 12.131]]),
  R("FlixTrain Hamburg–Cologne", "flixtrain", 110, 240, [
    S.hamburg,
    ["Bremen", 53.083, 8.813],
    ["Osnabrück", 52.273, 8.062],
    ["Münster", 51.957, 7.635],
    S.dortmund,
    S.essen,
    S.dusseldorf,
    S.cologne,
  ]),
  R("RE Nuremberg–Würzburg", "db-regio", 90, 60, [S.nuremberg, ["Ansbach", 49.297, 10.581], S.wurzburg]),
  R("DB Cargo Hamburg–Munich", "db-cargo", 70, 60, [
    ["Hamburg Maschen", 53.4, 10.05],
    S.hanover,
    S.wurzburg,
    S.nuremberg,
    S.munich,
  ]),
  R("DB Cargo Rotterdam–Genoa", "db-cargo", 65, 120, [
    S.rotterdam,
    ["Emmerich", 51.833, 6.25],
    S.cologne,
    S.mannheim,
    S.basel,
    ["Bellinzona", 46.195, 9.029],
    S.milan,
    ["Genoa", 44.418, 8.921],
  ]),

  // ---- Scandinavia, Finland, the Baltics ----
  R("DSB Copenhagen–Aalborg", "dsb-ic3", 120, 60, [
    S.copenhagen,
    W.korsor,
    W.nyborg,
    S.odense,
    S.fredericia,
    ["Aarhus", 56.15, 10.204],
    ["Aalborg", 57.043, 9.917],
  ]),
  R("Bergen Line Oslo–Bergen", "vy-long", 80, 240, [
    S.oslo,
    ["Hønefoss", 60.167, 10.252],
    ["Gol", 60.7, 8.966],
    ["Geilo", 60.534, 8.207],
    ["Finse", 60.602, 7.504],
    ["Myrdal", 60.735, 7.122],
    ["Voss", 60.629, 6.418],
    ["Bergen", 60.39, 5.333],
  ]),
  R("Dovre Line Oslo–Trondheim", "vy-long", 90, 240, [
    S.oslo,
    ["Lillehammer", 61.115, 10.466],
    ["Dombås", 62.074, 9.123],
    ["Trondheim", 63.436, 10.399],
  ]),
  R("Vy Oslo–Drammen", "vy", 90, 15, [S.oslo, ["Asker", 59.833, 10.435], ["Drammen", 59.74, 10.205]]),
  R("CargoNet Oslo–Trondheim", "cargonet", 70, 240, [
    S.oslo,
    ["Hamar", 60.794, 11.07],
    ["Røros", 62.575, 11.384],
    ["Trondheim", 63.436, 10.399],
  ]),
  R("SJ Stockholm–Gothenburg", "sj-x2000", 170, 60, [
    S.stockholm,
    ["Södertälje Syd", 59.163, 17.645],
    ["Katrineholm", 58.996, 16.207],
    ["Hallsberg", 59.067, 15.11],
    ["Skövde", 58.391, 13.845],
    ["Gothenburg", 57.709, 11.973],
  ]),
  R("SJ Stockholm–Umeå", "sj-x2000", 140, 180, [
    S.stockholm,
    ["Uppsala", 59.858, 17.646],
    ["Gävle", 60.675, 17.144],
    ["Sundsvall", 62.388, 17.307],
    ["Umeå", 63.825, 20.264],
  ]),
  R("SJ night train Stockholm–Narvik", "sj-night", 80, 1440, [
    S.stockholm,
    ["Uppsala", 59.858, 17.646],
    ["Gävle", 60.675, 17.144],
    ["Boden", 65.824, 21.689],
    ["Gällivare", 67.133, 20.66],
    ["Kiruna", 67.858, 20.226],
    ["Narvik", 68.438, 17.426],
  ]),
  R("Pågatåg Malmö–Helsingborg", "pagatag", 90, 30, [
    S.malmo,
    ["Lund", 55.706, 13.187],
    ["Landskrona", 55.879, 12.849],
    ["Helsingborg", 56.043, 12.695],
  ]),
  R("Green Cargo Malmö–Stockholm", "green-cargo", 70, 180, [
    S.malmo,
    ["Hässleholm", 56.159, 13.766],
    ["Nässjö", 57.653, 14.696],
    ["Hallsberg", 59.067, 15.11],
    S.stockholm,
  ]),
  R("VR Pendolino Helsinki–Oulu", "vr-pendolino", 140, 120, [
    S.helsinki,
    S.tampere,
    ["Seinäjoki", 62.787, 22.837],
    S.oulu,
  ]),
  R("VR InterCity Helsinki–Turku", "vr-ic", 110, 60, [S.helsinki, ["Salo", 60.385, 23.127], ["Turku", 60.453, 22.253]]),
  R("VR InterCity Helsinki–Kuopio", "vr-ic", 110, 120, [
    S.helsinki,
    ["Lahti", 60.977, 25.657],
    ["Kouvola", 60.867, 26.705],
    ["Kuopio", 62.896, 27.677],
  ]),
  R("Santa Claus Express Helsinki–Rovaniemi", "vr-night", 85, 1440, [
    S.helsinki,
    S.tampere,
    S.oulu,
    ["Rovaniemi", 66.498, 25.709],
  ]),
  R("Elron Tallinn–Tartu", "elron", 100, 60, [
    ["Tallinn", 59.44, 24.737],
    ["Tapa", 59.261, 25.959],
    ["Tartu", 58.374, 26.709],
  ]),
  R("Elron Tallinn–Narva", "elron", 90, 240, [
    ["Tallinn", 59.44, 24.737],
    ["Rakvere", 59.355, 26.36],
    ["Narva", 59.37, 28.18],
  ]),
  R("Riga–Daugavpils", "pv", 80, 180, [S.riga, ["Jēkabpils", 56.497, 25.871], ["Daugavpils", 55.874, 26.536]]),
  R("LTG Link Vilnius–Klaipėda", "ltg-link", 100, 180, [
    S.vilnius,
    S.kaunas,
    ["Šiauliai", 55.926, 23.32],
    ["Klaipėda", 55.711, 21.13],
  ]),
  R("LDz Cargo Daugavpils–Ventspils", "ldz-cargo", 50, 120, [
    ["Daugavpils", 55.874, 26.536],
    ["Jēkabpils", 56.497, 25.871],
    S.riga,
    ["Ventspils", 57.39, 21.56],
  ]),

  // ---- Central Europe ----
  R("Pendolino Gdynia–Kraków", "pkp-pendolino", 150, 120, [
    ["Gdynia", 54.52, 18.53],
    ["Gdańsk", 54.356, 18.645],
    ["Iława", 53.596, 19.566],
    S.warsaw,
    S.krakow,
  ]),
  R("PKP Intercity Warsaw–Wrocław", "pkp-ic", 110, 120, [
    S.warsaw,
    ["Łódź Fabryczna", 51.769, 19.468],
    ["Wrocław", 51.098, 17.036],
  ]),
  R("PKP Intercity Kraków–Przemyśl", "pkp-ic", 100, 120, [
    S.krakow,
    ["Tarnów", 50.009, 20.986],
    ["Rzeszów", 50.043, 22.008],
    S.przemysl,
  ]),
  R("PKP Intercity Warsaw–Szczecin", "pkp-ic", 110, 180, [
    S.warsaw,
    ["Poznań", 52.402, 16.912],
    ["Szczecin", 53.42, 14.55],
  ]),
  R("Koleje Mazowieckie Warsaw–Radom", "koleje-mazowieckie", 80, 60, [
    S.warsaw,
    ["Warka", 51.78, 21.19],
    ["Radom", 51.4, 21.15],
  ]),
  R("PKP Cargo Silesia–Gdańsk", "pkp-cargo", 55, 120, [
    ["Katowice", 50.257, 19.017],
    ["Częstochowa", 50.81, 19.12],
    ["Bydgoszcz", 53.13, 18.0],
    ["Gdańsk Port", 54.38, 18.68],
  ]),
  R("RegioJet Prague–Košice", "regiojet", 100, 240, [
    S.prague,
    ["Olomouc", 49.593, 17.278],
    ["Ostrava", 49.853, 18.268],
    ["Žilina", 49.226, 18.743],
    ["Poprad", 49.054, 20.297],
    ["Košice", 48.721, 21.267],
  ]),
  R("Pendolino Prague–Ostrava", "cd-pendolino", 120, 120, [
    S.prague,
    ["Pardubice", 50.032, 15.756],
    ["Olomouc", 49.593, 17.278],
    ["Ostrava", 49.853, 18.268],
  ]),
  R("ZSSK Bratislava–Košice", "zssk-ic", 100, 120, [
    S.bratislava,
    ["Trnava", 48.371, 17.583],
    ["Žilina", 49.226, 18.743],
    ["Poprad", 49.054, 20.297],
    ["Košice", 48.721, 21.267],
  ]),
  R("Westbahn Vienna–Salzburg", "westbahn", 140, 60, [S.vienna, ["St Pölten", 48.208, 15.624], S.linz, S.salzburg]),
  R("Cityjet Vienna–Wiener Neustadt", "cityjet", 80, 15, [
    S.vienna,
    ["Baden", 48.005, 16.238],
    ["Wiener Neustadt", 47.812, 16.234],
  ]),
  R("SBB IC Geneva–St Gallen", "sbb-ic", 110, 30, [
    S.geneva,
    S.lausanne,
    S.bern,
    S.zurich,
    ["Winterthur", 47.5, 8.724],
    ["St Gallen", 47.423, 9.37],
  ]),
  R("SBB IC Basel–Lugano", "sbb-giruno", 110, 60, [
    S.basel,
    ["Lucerne", 47.05, 8.31],
    ["Arth-Goldau", 47.049, 8.548],
    ["Bellinzona", 46.195, 9.029],
    ["Lugano", 46.006, 8.947],
  ]),
  R("BLS Bern–Brig", "bls", 90, 60, [
    S.bern,
    ["Spiez", 46.686, 7.68],
    ["Visp", 46.294, 7.881],
    ["Brig", 46.319, 7.988],
  ]),
  R("MÁV InterCity Budapest–Debrecen", "mav-ic", 100, 60, [
    ["Budapest Nyugati", 47.51, 19.056],
    ["Szolnok", 47.172, 20.188],
    ["Debrecen", 47.521, 21.627],
  ]),
  R("MÁV InterCity Budapest–Pécs", "mav-ic", 90, 120, [S.budapest, ["Dombóvár", 46.38, 18.13], ["Pécs", 46.07, 18.23]]),
  R("GYSEV Sopron–Szombathely", "gysev", 80, 60, [
    ["Sopron", 47.68, 16.58],
    ["Szombathely", 47.23, 16.62],
  ]),

  // ---- Italy ----
  R("Frecciarossa Turin–Salerno", "frecciarossa", 220, 60, [
    S.turin,
    S.milan,
    S.bologna,
    S.florence,
    S.rome,
    S.naples,
    S.salerno,
  ]),
  R("Frecciarossa Venice–Milan", "frecciarossa", 170, 60, [
    S.venice,
    ["Padua", 45.418, 11.881],
    S.verona,
    ["Brescia", 45.533, 10.213],
    S.milan,
  ]),
  R("Italo Venice–Naples", "italo", 200, 60, [
    S.venice,
    ["Padua", 45.418, 11.881],
    S.bologna,
    S.florence,
    S.rome,
    S.naples,
  ]),
  R("Frecciargento Rome–Lecce", "frecciargento", 140, 180, [
    S.rome,
    ["Caserta", 41.068, 14.33],
    ["Benevento", 41.128, 14.781],
    ["Foggia", 41.465, 15.557],
    ["Bari", 41.118, 16.869],
    ["Lecce", 40.346, 18.167],
  ]),
  R("Intercity Rome–Palermo", "trenitalia-ic", 90, 720, [
    S.rome,
    S.naples,
    S.salerno,
    ["Paola", 39.364, 16.039],
    ["Villa San Giovanni", 38.217, 15.637],
    ["Messina", 38.183, 15.556],
    ["Palermo", 38.11, 13.367],
  ]),
  R("Regionale Florence–Pisa", "regionale", 80, 30, [S.florence, ["Empoli", 43.72, 10.94], ["Pisa", 43.708, 10.398]]),
  R("Regionale Palermo–Catania", "regionale", 70, 120, [
    ["Palermo", 38.11, 13.367],
    ["Enna", 37.56, 14.28],
    ["Catania", 37.507, 15.099],
  ]),
  R("Regionale Cagliari–Sassari", "regionale", 75, 180, [
    ["Cagliari", 39.216, 9.108],
    ["Oristano", 39.904, 8.592],
    ["Sassari", 40.728, 8.556],
  ]),
  R("Trenord Milan–Bergamo", "trenord", 70, 30, [S.milan, ["Treviglio", 45.52, 9.59], ["Bergamo", 45.691, 9.675]]),
  R("Mercitalia Verona–Bari", "mercitalia", 70, 180, [
    S.verona,
    S.bologna,
    ["Ancona", 43.607, 13.498],
    ["Pescara", 42.46, 14.21],
    ["Bari", 41.118, 16.869],
  ]),

  // ---- Iberia ----
  R("AVE Barcelona–Seville", "ave", 230, 60, [
    S.barcelona,
    S.zaragoza,
    S.madrid,
    S.cordoba,
    ["Seville", 37.392, -5.975],
  ]),
  R("iryo Madrid–Barcelona", "iryo", 240, 60, [
    S.madrid,
    S.zaragoza,
    ["Camp de Tarragona", 41.111, 1.198],
    S.barcelona,
  ]),
  R("AVLO Madrid–Barcelona", "avlo", 230, 180, [S.madrid, S.zaragoza, S.barcelona]),
  R("Ouigo Madrid–Valencia", "ouigo", 220, 120, [S.madrid, ["Cuenca", 40.039, -2.141], S.valencia]),
  R("AVE Madrid–Málaga", "ave", 220, 60, [
    S.madrid,
    S.cordoba,
    ["Antequera", 37.02, -4.56],
    ["Málaga", 36.712, -4.432],
  ]),
  R("Alvia Madrid–A Coruña", "alvia", 160, 180, [
    ["Madrid Chamartín", 40.472, -3.682],
    ["Zamora", 41.51, -5.75],
    ["Ourense", 42.348, -7.866],
    ["Santiago de Compostela", 42.871, -8.545],
    ["A Coruña", 43.354, -8.408],
  ]),
  R("Euromed Barcelona–Valencia", "alvia", 130, 120, [
    S.barcelona,
    ["Tarragona", 41.111, 1.253],
    ["Castellón", 39.988, -0.052],
    S.valencia,
  ]),
  R("Cercanías Madrid–Guadalajara", "cercanias", 70, 15, [
    S.madrid,
    ["Alcalá de Henares", 40.483, -3.366],
    ["Guadalajara", 40.644, -3.182],
  ]),
  R("Media Distancia Seville–Cádiz", "renfe-md", 90, 60, [
    ["Seville", 37.392, -5.975],
    ["Jerez", 36.69, -6.13],
    ["Cádiz", 36.53, -6.29],
  ]),
  R("Celta Vigo–Porto", "renfe-md", 70, 480, [
    ["Vigo", 42.237, -8.712],
    ["Valença", 42.029, -8.646],
    ["Nine", 41.47, -8.55],
    S.porto,
  ]),
  R("Renfe Mercancías Valencia–Madrid", "renfe-mercancias", 70, 180, [
    ["Valencia Port", 39.45, -0.33],
    S.valencia,
    ["Albacete", 38.99, -1.86],
    S.madrid,
  ]),
  R("Alfa Pendular Braga–Faro", "alfa-pendular", 140, 120, [
    ["Braga", 41.548, -8.434],
    S.porto,
    ["Coimbra-B", 40.223, -8.441],
    S.lisbon,
    ["Faro", 37.019, -7.941],
  ]),
  R("Intercidades Lisbon–Évora", "cp-ic", 110, 180, [
    S.lisbon,
    ["Pinhal Novo", 38.631, -8.914],
    ["Évora", 38.564, -7.906],
  ]),
  R("Douro Line Porto–Régua", "cp-regional", 60, 120, [
    S.porto,
    ["Marco de Canaveses", 41.18, -8.15],
    ["Régua", 41.162, -7.789],
  ]),
  R("Medway Sines–Madrid", "medway", 60, 360, [
    ["Sines", 37.95, -8.86],
    ["Évora", 38.564, -7.906],
    ["Elvas", 38.88, -7.16],
    ["Badajoz", 38.885, -6.97],
    S.madrid,
  ]),

  // ---- The Balkans, Greece, Romania, Bulgaria ----
  R("HŽ Zagreb–Split", "hz-ic", 75, 480, [
    S.zagreb,
    ["Karlovac", 45.488, 15.553],
    ["Ogulin", 45.266, 15.228],
    ["Gospić", 44.546, 15.374],
    ["Knin", 44.038, 16.199],
    ["Split", 43.505, 16.44],
  ]),
  R("HŽ Zagreb–Rijeka", "hz-regional", 70, 240, [
    S.zagreb,
    ["Karlovac", 45.488, 15.553],
    ["Delnice", 45.4, 14.8],
    ["Rijeka", 45.329, 14.434],
  ]),
  R("HŽ Zagreb–Osijek", "hz-ic", 85, 240, [S.zagreb, ["Koprivnica", 46.16, 16.83], ["Osijek", 45.552, 18.695]]),
  R("Soko Belgrade–Subotica", "soko", 160, 60, [S.belgrade, ["Novi Sad", 45.265, 19.831], ["Subotica", 46.1, 19.666]]),
  R("Srbija Voz Belgrade–Niš", "srbija-voz", 70, 240, [S.belgrade, ["Lapovo", 44.18, 21.1], ["Niš", 43.33, 21.89]]),
  R("ŽFBH Sarajevo–Čapljina", "zfbh", 70, 240, [
    ["Sarajevo", 43.859, 18.398],
    ["Konjic", 43.652, 17.961],
    ["Mostar", 43.348, 17.811],
    ["Čapljina", 43.123, 17.684],
  ]),
  R("Trainkos Fushë Kosovë–Peja", "trainkos", 50, 480, [
    ["Fushë Kosovë", 42.637, 21.093],
    ["Klina", 42.62, 20.58],
    ["Peja", 42.659, 20.288],
  ]),
  R("HSH Durrës–Elbasan", "hsh", 40, 720, [
    ["Durrës", 41.322, 19.452],
    ["Rrogozhinë", 41.07, 19.67],
    ["Elbasan", 41.113, 20.082],
  ]),
  R("Hellenic Train Athens–Thessaloniki", "hellenic", 140, 120, [
    S.athens,
    ["Lianokladi", 38.89, 22.38],
    ["Larissa", 39.642, 22.419],
    S.thessaloniki,
  ]),
  R("Proastiakos Athens–Kiato", "proastiakos", 90, 60, [
    S.athens,
    ["Megara", 38.0, 23.34],
    ["Corinth", 37.93, 22.93],
    ["Kiato", 38.01, 22.74],
  ]),
  R("BDŽ Sofia–Burgas", "bdz-ic", 80, 240, [
    S.sofia,
    S.plovdiv,
    ["Stara Zagora", 42.42, 25.629],
    ["Burgas", 42.491, 27.471],
  ]),
  R("BDŽ Sofia–Varna", "bdz-ic", 75, 240, [
    S.sofia,
    ["Mezdra", 43.14, 23.71],
    ["Gorna Oryahovitsa", 43.128, 25.692],
    ["Shumen", 43.27, 26.92],
    ["Varna", 43.198, 27.91],
  ]),
  R("Desiro Sofia–Pernik", "bdz-desiro", 60, 60, [S.sofia, ["Pernik", 42.6, 23.03]]),
  R("CFR Bucharest–Cluj", "cfr-ic", 80, 240, [
    S.bucharest,
    ["Ploiești", 44.932, 26.024],
    S.brasov,
    ["Sighișoara", 46.218, 24.789],
    ["Cluj-Napoca", 46.784, 23.586],
  ]),
  R("CFR Bucharest–Constanța", "cfr-ic", 110, 120, [
    S.bucharest,
    ["Fetești", 44.38, 27.83],
    ["Constanța", 44.172, 28.616],
  ]),
  R("CFR Bucharest–Timișoara", "cfr-ic", 75, 360, [
    S.bucharest,
    ["Craiova", 44.311, 23.796],
    ["Drobeta-Turnu Severin", 44.63, 22.66],
    ["Timișoara", 45.75, 21.208],
  ]),
  R("CFR Marfă Constanța–Brașov", "cfr-marfa", 50, 240, [
    ["Constanța Port", 44.16, 28.65],
    ["Fetești", 44.38, 27.83],
    S.bucharest,
    ["Ploiești", 44.932, 26.024],
    S.brasov,
  ]),

  // ---- Ukraine, Belarus, Russia, Caucasus ----
  R("Intercity+ Kyiv–Kharkiv", "uz-intercity", 120, 120, [
    S.kyiv,
    ["Poltava", 49.574, 34.552],
    ["Kharkiv", 49.99, 36.205],
  ]),
  R("Intercity+ Kyiv–Zaporizhzhia", "uz-intercity", 110, 240, [
    S.kyiv,
    ["Dnipro", 48.478, 35.016],
    ["Zaporizhzhia", 47.83, 35.181],
  ]),
  R("Night train Kyiv–Odesa", "uz-sleeper", 70, 480, [S.kyiv, ["Zhmerynka", 49.036, 28.111], S.odesa]),
  R("Ukrzaliznytsia freight Kryvyi Rih–Odesa", "uz-cargo", 50, 180, [
    ["Kryvyi Rih", 47.91, 33.39],
    ["Mykolaiv", 46.97, 32.0],
    S.odesa,
  ]),
  R("Minsk–Gomel", "bch-long", 90, 240, [S.minsk, ["Zhlobin", 52.89, 30.02], ["Gomel", 52.43, 30.989]]),
  R("FLIRT Minsk–Vitebsk", "bch-flirt", 90, 180, [S.minsk, ["Orsha", 54.51, 30.42], ["Vitebsk", 55.19, 30.205]]),
  R("Sapsan St Petersburg–Moscow", "sapsan", 200, 60, [S.spb, ["Tver", 56.835, 35.886], S.moscowLen]),
  R("Red Arrow St Petersburg–Moscow", "rossiya", 90, 1440, [S.spb, ["Tver", 56.835, 35.886], S.moscowLen]),
  R("Lastochka Moscow–Nizhny Novgorod", "lastochka", 120, 120, [
    S.moscowKaz,
    ["Vladimir", 56.128, 40.409],
    ["Nizhny Novgorod", 56.322, 43.946],
  ]),
  R("Moscow–Sochi", "rossiya", 75, 360, [
    S.moscowKaz,
    ["Voronezh", 51.672, 39.212],
    ["Rostov-on-Don", 47.218, 39.692],
    ["Krasnodar", 45.037, 39.0],
    ["Sochi", 43.588, 39.721],
  ]),
  R("Arktika St Petersburg–Murmansk", "rossiya", 65, 720, [
    S.spb,
    ["Petrozavodsk", 61.784, 34.346],
    ["Kem", 64.95, 34.58],
    ["Murmansk", 68.97, 33.077],
  ]),
  R("Pomorye Moscow–Arkhangelsk", "rossiya", 70, 720, [
    S.moscowYar,
    ["Yaroslavl", 57.613, 39.854],
    ["Vologda", 59.208, 39.893],
    ["Arkhangelsk", 64.548, 40.554],
  ]),
  R("RZD freight Moscow–Novorossiysk", "rzd-freight", 50, 120, [
    ["Moscow (Bekasovo)", 55.42, 36.83],
    ["Voronezh", 51.672, 39.212],
    ["Rostov-on-Don", 47.218, 39.692],
    ["Novorossiysk", 44.72, 37.77],
  ]),
  R("RZD freight Yekaterinburg–Moscow", "rzd-freight", 50, 90, [
    ["Yekaterinburg", 56.858, 60.606],
    ["Perm", 58.005, 56.187],
    ["Kirov", 58.584, 49.677],
    ["Yaroslavl", 57.613, 39.854],
    S.moscowYar,
  ]),
  R("Georgian Railway Tbilisi–Batumi", "georgian", 70, 240, [
    S.tbilisi,
    ["Gori", 41.983, 44.113],
    ["Kutaisi", 42.25, 42.7],
    ["Batumi", 41.614, 41.64],
  ]),
  R("ADY Baku–Ganja", "ady", 80, 480, [
    ["Baku", 40.375, 49.851],
    ["Yevlakh", 40.62, 47.15],
    ["Ganja", 40.682, 46.36],
  ]),
  R("Yerevan–Gyumri", "scr", 60, 240, [
    ["Yerevan", 40.157, 44.501],
    ["Gyumri", 40.794, 43.845],
  ]),

  // ---- Turkey ----
  R("YHT Ankara–Sivas", "yht", 160, 240, [S.ankara, ["Kırıkkale", 39.85, 33.51], S.sivas]),
  R("YHT Istanbul–Konya", "yht", 150, 240, [
    S.istanbulAs,
    ["Gebze", 40.802, 29.432],
    S.eskisehir,
    ["Konya", 37.872, 32.484],
  ]),
  R("Eastern Express Ankara–Kars", "tcdd-mainline", 55, 1440, [
    S.ankara,
    ["Kayseri", 38.72, 35.49],
    S.sivas,
    ["Erzincan", 39.744, 39.491],
    ["Erzurum", 39.904, 41.263],
    ["Kars", 40.605, 43.09],
  ]),
  R("TCDD freight Mersin–Ankara", "tcdd-cargo", 50, 240, [
    ["Mersin", 36.8, 34.64],
    ["Adana", 37.0, 35.32],
    ["Niğde", 37.97, 34.68],
    ["Kayseri", 38.72, 35.49],
    S.ankara,
  ]),

  // ---- Long runs across the continent (good ones to follow) ----
  R("Rail Cargo Hamburg–Budapest", "rail-cargo-hungaria", 70, 180, [
    S.hamburg,
    S.berlin,
    S.dresden,
    S.prague,
    S.brno,
    S.breclav,
    S.bratislava,
    S.budapest,
  ]),
  R("Fret SNCF Antwerp–Barcelona", "fret-sncf", 70, 240, [
    S.antwerp,
    S.brussels,
    ["Namur", 50.468, 4.862],
    ["Luxembourg", 49.6, 6.134],
    ["Metz", 49.109, 6.177],
    S.dijon,
    S.lyon,
    ["Nîmes", 43.832, 4.366],
    S.montpellier,
    ["Perpignan", 42.696, 2.879],
    S.barcelona,
  ]),
  R("PKP Cargo Gdańsk–Trieste", "pkp-cargo", 60, 240, [
    ["Gdańsk", 54.356, 18.645],
    S.warsaw,
    ["Katowice", 50.257, 19.017],
    ["Ostrava", 49.835, 18.27],
    S.breclav,
    S.vienna,
    S.graz,
    S.ljubljana,
    ["Trieste", 45.656, 13.772],
  ]),
  R("Green Cargo Malmö–Hamburg", "green-cargo", 70, 240, [
    S.malmo,
    S.copenhagen,
    W.korsor,
    W.nyborg,
    S.odense,
    S.fredericia,
    ["Flensburg", 54.774, 9.437],
    S.hamburg,
  ]),
  R("Rail Cargo Austria Vienna–Koper", "rail-cargo-austria", 60, 240, [
    S.vienna,
    S.graz,
    ["Maribor", 46.561, 15.656],
    S.ljubljana,
    ["Koper", 45.548, 13.73],
  ]),
  R("Mercitalia Lyon–Turin", "mercitalia", 60, 240, [
    S.lyon,
    ["Chambéry", 45.571, 5.92],
    ["Modane", 45.196, 6.658],
    S.turin,
  ]),
  R("Renfe Mercancías Madrid–Valencia", "renfe-mercancias", 70, 240, [S.madrid, S.valencia]),
  R("European Sleeper Brussels–Prague", "european-sleeper", 90, 1440, [
    S.brussels,
    S.antwerp,
    S.rotterdam,
    S.amsterdam,
    ["Amersfoort", 52.153, 5.374],
    ["Deventer", 52.257, 6.161],
    ["Hengelo", 52.262, 6.794],
    ["Osnabrück", 52.273, 8.062],
    S.hanover,
    S.berlin,
    S.dresden,
    S.prague,
  ]),
  R("TGV Lille–Marseille", "tgv-inoui", 240, 120, [
    S.lille,
    ["Aéroport CDG 2 TGV", 49.004, 2.571],
    S.lyon,
    ["Avignon TGV", 43.922, 4.786],
    S.marseille,
  ]),
  R("Intercités Paris–Clermont-Ferrand", "intercites", 120, 120, [
    S.parisLyon,
    ["Nevers", 46.987, 3.157],
    ["Moulins", 46.563, 3.33],
    ["Clermont-Ferrand", 45.779, 3.1],
  ]),
  R("IC Amsterdam–Berlin", "db-ic2", 130, 120, [
    S.amsterdam,
    ["Amersfoort", 52.153, 5.374],
    ["Deventer", 52.257, 6.161],
    ["Hengelo", 52.262, 6.794],
    ["Osnabrück", 52.273, 8.062],
    S.hanover,
    S.berlin,
  ]),
  R("Italo Turin–Naples", "italo", 230, 60, [S.turin, S.milan, S.bologna, S.florence, S.rome, S.naples]),
  R("AVE Madrid–Seville", "ave", 240, 60, [S.madrid, S.cordoba, ["Sevilla Santa Justa", 37.392, -5.975]]),
  R("InterCity Adriatica Milan–Lecce", "trenitalia-ic", 120, 180, [
    S.milan,
    S.bologna,
    ["Rimini", 44.063, 12.574],
    ["Ancona", 43.607, 13.497],
    ["Pescara", 42.455, 14.204],
    ["Foggia", 41.465, 15.558],
    ["Bari", 41.118, 16.87],
    ["Lecce", 40.346, 18.167],
  ]),

  // ---- North Africa ----
  R("Al Boraq Tangier–Casablanca", "al-boraq", 220, 60, [
    ["Tangier", 35.773, -5.784],
    ["Kenitra", 34.262, -6.578],
    ["Rabat Agdal", 33.995, -6.849],
    S.casablanca,
  ]),
  R("Al Atlas Casablanca–Marrakech", "oncf", 100, 120, [
    S.casablanca,
    ["Settat", 33.0, -7.62],
    ["Marrakech", 31.63, -8.016],
  ]),
  R("Al Atlas Casablanca–Oujda", "oncf", 90, 360, [
    S.casablanca,
    ["Rabat Agdal", 33.995, -6.849],
    ["Meknès", 33.89, -5.55],
    ["Fès", 34.047, -4.999],
    ["Taza", 34.22, -4.01],
    ["Oujda", 34.69, -1.91],
  ]),
  R("Phosphate train Benguerir–Safi", "oncf-phosphate", 50, 240, [
    ["Benguerir", 32.236, -7.954],
    ["Youssoufia", 32.25, -8.53],
    ["Safi", 32.299, -9.237],
  ]),
  R("SNTF Algiers–Oran", "sntf", 100, 180, [S.algiers, ["Blida", 36.47, 2.83], ["Oran", 35.698, -0.643]]),
  R("SNTF Algiers–Annaba", "sntf", 80, 360, [
    S.algiers,
    ["Bordj Bou Arréridj", 36.07, 4.76],
    ["Sétif", 36.191, 5.414],
    ["Constantine", 36.365, 6.615],
    ["Annaba", 36.902, 7.756],
  ]),
  R("SNCFT Tunis–Gabès", "sncft", 80, 240, [
    ["Tunis", 36.796, 10.181],
    ["Sousse", 35.829, 10.64],
    ["Sfax", 34.737, 10.759],
    ["Gabès", 33.886, 10.103],
  ]),
  R("ENR Cairo–Alexandria", "enr", 110, 60, [
    S.cairo,
    ["Benha", 30.47, 31.18],
    ["Tanta", 30.789, 31.0],
    ["Damanhur", 31.04, 30.47],
    ["Alexandria", 31.193, 29.906],
  ]),
  R("ENR Cairo–Sohag", "enr", 90, 120, [
    S.cairo,
    ["Beni Suef", 29.071, 31.097],
    ["Minya", 28.11, 30.75],
    ["Asyut", 27.181, 31.183],
    ["Sohag", 26.56, 31.693],
  ]),
  R("ENR Cairo–Port Said", "enr-local", 70, 120, [
    S.cairo,
    ["Zagazig", 30.59, 31.5],
    ["Ismailia", 30.594, 32.272],
    ["Port Said", 31.265, 32.3],
  ]),

  // ---- The rest of the world, region by region (see world/) ----
  ...REGIONS.flatMap((r) => r.routes.map(([name, train, speed, every, stops]) => R(name, train, speed, every, stops))),
];

/** A route laid on the rails: its line (Mercator x, y pairs), where each stop is along it, and tunnels. */
export interface LaidRoute<R extends Timetabled = Route> {
  route: R;
  pts: Float64Array;
  /** Distance along the line (Mercator units) at each point. */
  cum: Float64Array;
  /** Each stop (not the places only passed through): its name, and distance along the line. */
  stops: string[];
  stopAt: number[];
  /** Stretches [from, to) not on any line (a tunnel, a train ferry, a gap in the data): not drawn. */
  hidden: [number, number][];
  /** Kilometres per Mercator unit along this route (its middle latitude). */
  kmPer: number;
  /** Minutes from end to end, stops included. */
  minutes: number;
  /** A number of its own, to vary its timetable and drawing. */
  seed: number;
}

/** Minutes a train waits at each intermediate stop. */
export const DWELL = 3;
/** Mercator units: line ends this close are joined (~2 km), stations this close are on the line (~8 km). */
const JOIN = 0.00008;
const REACH = 0.0003;
/** A leg routed more than this many times longer than the straight line is taken as not joined. */
const DETOUR = 2.2;

/**
 * The railway network as a graph: every vertex of every line a node, consecutive vertices joined,
 * and line ends within a couple of kilometres of another line joined to it too (the data isn't
 * fully noded where lines meet).
 */
export class RailGraph {
  readonly x: number[] = [];
  readonly y: number[] = [];
  readonly edges: number[][] = [];
  private index = new Map<string, number>();
  /** Nodes by cell of REACH, for finding the nearest. */
  private grid = new Map<string, number[]>();

  constructor(layer: Layer) {
    const node = (px: number, py: number) => {
      const key = `${Math.round(px * 2e6)}:${Math.round(py * 2e6)}`;
      let n = this.index.get(key);
      if (n === undefined) {
        n = this.x.length;
        this.x.push(px);
        this.y.push(py);
        this.edges.push([]);
        this.index.set(key, n);
        const g = `${Math.floor(px / REACH)}:${Math.floor(py / REACH)}`;
        const list = this.grid.get(g);
        if (list) list.push(n);
        else this.grid.set(g, [n]);
      }
      return n;
    };
    const ends: number[] = [];
    for (let f = 0; f < layer.attrs.length; f++)
      for (let r = layer.featRing[f]; r < layer.featRing[f] + layer.featRings[f]; r++) {
        const n = layer.ringPoints[r];
        const o = layer.ringOffset[r];
        let prev = -1;
        for (let i = 0; i < n; i++) {
          const id = node(
            layer.ox + layer.coords[o + i * 2] * layer.k,
            layer.oy + layer.coords[o + i * 2 + 1] * layer.k
          );
          if (prev >= 0 && prev !== id) {
            this.edges[prev].push(id);
            this.edges[id].push(prev);
          }
          if (i === 0 || i === n - 1) ends.push(id);
          prev = id;
        }
      }
    // Join each loose end to the nearest node of another line within JOIN
    for (const e of ends) {
      if (this.edges[e].length > 1) continue;
      let best = -1;
      let bestD = JOIN * JOIN;
      this.around(this.x[e], this.y[e], (o) => {
        if (o === e || this.edges[e].includes(o)) return;
        const d = (this.x[o] - this.x[e]) ** 2 + (this.y[o] - this.y[e]) ** 2;
        if (d < bestD) {
          bestD = d;
          best = o;
        }
      });
      if (best >= 0) {
        this.edges[e].push(best);
        this.edges[best].push(e);
      }
    }
  }

  get size() {
    return this.x.length;
  }

  private around(px: number, py: number, fn: (n: number) => void) {
    const cx = Math.floor(px / REACH);
    const cy = Math.floor(py / REACH);
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++) for (const n of this.grid.get(`${cx + dx}:${cy + dy}`) ?? []) fn(n);
  }

  /** The node nearest a point, within REACH (else -1). */
  nearest(px: number, py: number) {
    let node = -1;
    let bestD = REACH * REACH;
    this.around(px, py, (n) => {
      const d = (this.x[n] - px) ** 2 + (this.y[n] - py) ** 2;
      if (d < bestD) {
        bestD = d;
        node = n;
      }
    });
    return node;
  }

  /**
   * Shortest path between two nodes (Dijkstra on a binary heap), as node ids, or null when they
   * aren't joined within `limit` (Mercator units of track).
   */
  route(from: number, to: number, limit = Infinity): number[] | null {
    const n = this.x.length;
    const dist = new Float64Array(n).fill(Infinity);
    const prev = new Int32Array(n).fill(-1);
    const hd: number[] = [];
    const hv: number[] = [];
    const swap = (i: number, j: number) => {
      const d = hd[i];
      hd[i] = hd[j];
      hd[j] = d;
      const v = hv[i];
      hv[i] = hv[j];
      hv[j] = v;
    };
    const push = (d: number, v: number) => {
      hd.push(d);
      hv.push(v);
      for (let i = hd.length - 1; i > 0; ) {
        const p = (i - 1) >> 1;
        if (hd[p] <= hd[i]) break;
        swap(p, i);
        i = p;
      }
    };
    const pop = () => {
      const v = hv[0];
      swap(0, hd.length - 1);
      hd.pop();
      hv.pop();
      for (let i = 0; ; ) {
        const l = i * 2 + 1;
        const r = l + 1;
        let s = i;
        if (l < hd.length && hd[l] < hd[s]) s = l;
        if (r < hd.length && hd[r] < hd[s]) s = r;
        if (s === i) break;
        swap(s, i);
        i = s;
      }
      return v;
    };
    dist[from] = 0;
    push(0, from);
    while (hd.length) {
      const d = hd[0];
      if (d > limit) break;
      const v = pop();
      if (v === to) break;
      if (d > dist[v]) continue;
      for (const w of this.edges[v]) {
        const nd = d + Math.hypot(this.x[w] - this.x[v], this.y[w] - this.y[v]);
        if (nd < dist[w]) {
          dist[w] = nd;
          prev[w] = v;
          push(nd, w);
        }
      }
    }
    // Unreachable too (Infinity is not more than an Infinity limit)
    if (!(dist[to] <= limit)) return null;
    const path: number[] = [];
    for (let v = to; v >= 0; v = prev[v]) path.push(v);
    return path.reverse();
  }

  /**
   * Lay a route on the rails, leg by leg. A leg whose stations no line joins, or only by a long
   * way round, runs straight and out of sight (under the sea, on a ferry, through a gap in the data).
   */
  lay(route: Route, seed = 0): LaidRoute {
    const xs: number[] = [];
    const ys: number[] = [];
    const cums: number[] = [];
    const stopAt: number[] = [];
    const names: string[] = [];
    const hidden: [number, number][] = [];
    let cum = 0;
    const add = (px: number, py: number) => {
      if (xs.length) {
        const d = Math.hypot(px - xs[xs.length - 1], py - ys[ys.length - 1]);
        if (d === 0) return;
        cum += d;
      }
      xs.push(px);
      ys.push(py);
      cums.push(cum);
    };
    const stops = route.stops.map(([, lat, lon]) => ({ x: lonToX(lon), y: latToY(lat) }));
    stops.forEach((s, i) => {
      if (i > 0) {
        const p = stops[i - 1];
        const straight = Math.hypot(s.x - p.x, s.y - p.y);
        const a = this.nearest(p.x, p.y);
        const b = this.nearest(s.x, s.y);
        // Between two waypoints (the ends of a tunnel or a crossing) the train is always out of sight
        const nodes =
          a >= 0 && b >= 0 && !(isWaypoint(route.stops[i - 1]) && isWaypoint(route.stops[i]))
            ? this.route(a, b, straight * DETOUR + REACH * 2)
            : null;
        if (nodes) for (const v of nodes) add(this.x[v], this.y[v]);
        else {
          const from = cum;
          add(s.x, s.y);
          hidden.push([from, cum]);
        }
      }
      add(s.x, s.y);
      if (!isWaypoint(route.stops[i])) {
        names.push(route.stops[i][0]);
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
    const minutes = ((cum * kmPer) / route.speed) * 60 + DWELL * Math.max(0, names.length - 2);
    const pts = new Float64Array(xs.length * 2);
    xs.forEach((x, i) => {
      pts[i * 2] = x;
      pts[i * 2 + 1] = ys[i];
    });
    return { route, pts, cum: Float64Array.from(cums), stops: names, stopAt, hidden, kmPer, minutes, seed };
  }
}

/**
 * How far along a laid route a train is, `minutes` after it left its first station: running at
 * the route's speed between stops (easing in and out of each), waiting at each. `stopAt` is the
 * distances of the stops in the order it calls at them (from the far end for the way back).
 */
export function positionAt(laid: LaidRoute<Timetabled>, minutes: number, stopAt = laid.stopAt) {
  const perMin = laid.route.speed / 60 / laid.kmPer; // Mercator units a minute
  let t = Math.max(0, minutes);
  for (let i = 1; i < stopAt.length; i++) {
    const leg = stopAt[i] - stopAt[i - 1];
    const run = leg / perMin;
    if (t <= run) {
      // Smooth start and stop: a cosine ease over the leg
      const f = run > 0 ? t / run : 1;
      return stopAt[i - 1] + leg * (0.5 - Math.cos(f * Math.PI) / 2);
    }
    t -= run;
    if (i < stopAt.length - 1) {
      if (t <= DWELL) return stopAt[i];
      t -= DWELL;
    }
  }
  return stopAt[stopAt.length - 1];
}

/** The stops of a laid route as distances from its far end, in the order the way back calls at them. */
const backStops = new WeakMap<object, number[]>();
function stopsBack(l: LaidRoute<Timetabled>) {
  let b = backStops.get(l);
  if (!b) {
    const total = l.cum[l.cum.length - 1];
    b = l.stopAt.map((a) => total - a).reverse();
    backStops.set(l, b);
  }
  return b;
}

/** Whether a distance along a route is out of sight (a tunnel, a train ferry, a gap in the data). */
export const isHidden = (laid: LaidRoute<Timetabled>, s: number) => laid.hidden.some(([a, b]) => s > a && s < b);

/** The point and heading at a distance along a laid route (heading towards increasing s). */
export function poseAt(laid: LaidRoute<Timetabled>, s: number, out = { x: 0, y: 0, dx: 1, dy: 0 }) {
  const c = laid.cum;
  const p = laid.pts;
  let lo = 0;
  let hi = c.length - 1;
  if (hi <= 0) {
    out.x = p[0];
    out.y = p[1];
    return out;
  }
  s = Math.max(0, Math.min(c[hi], s));
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (c[mid] <= s) lo = mid;
    else hi = mid;
  }
  const seg = c[hi] - c[lo] || 1;
  const f = (s - c[lo]) / seg;
  const dx = p[hi * 2] - p[lo * 2];
  const dy = p[hi * 2 + 1] - p[lo * 2 + 1];
  const d = Math.hypot(dx, dy) || 1;
  out.x = p[lo * 2] + dx * f;
  out.y = p[lo * 2 + 1] + dy * f;
  out.dx = dx / d;
  out.dy = dy / d;
  return out;
}

export interface Running<R extends Timetabled = Route> {
  laid: LaidRoute<R>;
  /** When it left its first stop (timetable minutes): with laid and dir, which train this is. */
  dep: number;
  /** Distance along the route, and which way it is heading (1: from the first stop). */
  s: number;
  dir: 1 | -1;
  /** Index of the stop it is heading for, and whether it is standing at a station. */
  next: number;
  standing: boolean;
}

/** Timetable minutes at a clock time. */
export const timetableNow = (clockMs: number) => (clockMs / 60000) * TIME_SCALE;

/**
 * The train of route `l` that left its first stop (going `dir`) at `dep`, at timetable minute
 * `nowMin`: where it is and where it is heading, or null before it leaves or once it has arrived.
 */
export function runningAt<R extends Timetabled>(
  l: LaidRoute<R>,
  dir: 1 | -1,
  dep: number,
  nowMin: number
): Running<R> | null {
  const t = nowMin - dep;
  if (t < 0 || t >= l.minutes) return null;
  const total = l.cum[l.cum.length - 1];
  const last = l.stopAt.length - 1;
  // The way back waits at the same stations, counted from the far end
  const s = dir === 1 ? positionAt(l, t) : total - positionAt(l, t, stopsBack(l));
  const at = l.stopAt.findIndex((a) => Math.abs(a - s) < 1e-12);
  const standing = at >= 0;
  let next = dir === 1 ? last : 0;
  // Standing at a station, that station ("At …"), otherwise the one it is heading for
  if (standing) next = at;
  else if (dir === 1) {
    const i = l.stopAt.findIndex((a) => a > s + 1e-12);
    if (i >= 0) next = i;
  } else
    for (let i = last; i >= 0; i--)
      if (l.stopAt[i] < s - 1e-12) {
        next = i;
        break;
      }
  return { laid: l, dep, s, dir, next, standing };
}

/** Minutes between departures with `density` times the timetable's trains (daily ones stay daily). */
export const headway = (every: number, density: number) =>
  every >= 720 || density === 1 ? every : Math.max(Math.min(15, every), Math.round(every / density));

/**
 * The trains running on every route at a moment: departures every `every` minutes each way from
 * each end (`density` times as many, see headway), the timetable running TIME_SCALE times faster
 * than the clock.
 */
export function trainsAt<R extends Timetabled>(laid: LaidRoute<R>[], clockMs: number, density = 1) {
  const out: Running<R>[] = [];
  const nowMin = timetableNow(clockMs);
  for (const l of laid) {
    const every = headway(l.route.every, density);
    const offset = (l.seed * 37) % every;
    for (const dir of [1, -1] as const) {
      const shift = dir === 1 ? offset : (offset + every / 2) % every;
      const latest = Math.floor((nowMin - shift) / every) * every + shift;
      for (let dep = latest; nowMin - dep < l.minutes; dep -= every) {
        const r = runningAt(l, dir, dep, nowMin);
        if (r) out.push(r);
      }
    }
  }
  return out;
}

/**
 * The whole network, laid a route at a time (so building it never holds up a frame): call `step`
 * each frame until `ready`.
 */
export class RailNet {
  readonly graph: RailGraph;
  readonly laid: LaidRoute[] = [];
  private queue: Route[];

  constructor(layer: Layer, routes = ROUTES) {
    this.graph = new RailGraph(layer);
    this.queue = routes.slice();
  }

  get ready() {
    return this.queue.length === 0;
  }

  /** Lay routes for up to `budgetMs` milliseconds. */
  step(budgetMs = 4) {
    const t0 = performance.now();
    while (this.queue.length && performance.now() - t0 < budgetMs) {
      const r = this.queue.shift()!;
      this.laid.push(this.graph.lay(r, this.laid.length + 1));
    }
  }

  /** Every route laid at once (for tests and tools). */
  layAll() {
    while (this.queue.length) this.step(1e9);
    return this.laid;
  }
}
