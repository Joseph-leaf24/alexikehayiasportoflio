/**
 * Each country's trains: its operators' high-speed, intercity, regional, night and freight trains,
 * in their liveries (front, body, stripe; pixel-art approximations of the real colours), and the
 * neighbouring countries each also runs into. Local trains pick from the country they are in, so
 * a line in the Netherlands carries yellow NS trains, one in Austria red Railjets, with now and then
 * an ICE, a TGV or a Nightjet from across the border.
 */
import type { Layer } from "./geometry";
import { REGIONS } from "./world";

export type Service = "high-speed" | "intercity" | "regional" | "night" | "freight" | "tourist";

export interface TrainType {
  id: string;
  name: string;
  operator: string;
  /** ISO 3166 alpha-3 code of its home country. */
  country: string;
  service: Service;
  /** Front (cab or locomotive), body and stripe colours. */
  colours: [string, string, string];
  /** Carriages (or wagons) in a usual train. */
  cars: number;
  /** Other countries it runs in. */
  abroad?: string[];
}

const T = (
  id: string,
  name: string,
  operator: string,
  country: string,
  service: Service,
  colours: [string, string, string],
  cars: number,
  abroad?: string[]
): TrainType => ({ id, name, operator, country, service, colours, cars, abroad });

export const TRAINS: TrainType[] = [
  // United Kingdom and Ireland
  // The Eurostar runs only its own services (the timetabled ones), never as a local train
  T("eurostar", "Eurostar e320", "Eurostar", "", "high-speed", ["#14213d", "#d7dae0", "#f5c400"], 16),
  T("lner-azuma", "Azuma", "LNER", "GBR", "high-speed", ["#cf142b", "#eef0f2", "#cf142b"], 9),
  T("avanti", "Pendolino", "Avanti West Coast", "GBR", "intercity", ["#004354", "#004354", "#f36f21"], 11),
  T("gwr-iet", "Intercity Express Train", "GWR", "GBR", "intercity", ["#0b4136", "#0b4136", "#c9b37e"], 9),
  T("northern", "Class 195", "Northern", "GBR", "regional", ["#262262", "#e3e4ea", "#4fb3e8"], 3),
  T("scotrail", "Class 385", "ScotRail", "GBR", "regional", ["#1c2f5e", "#e8eaee", "#1c2f5e"], 4),
  T("caledonian", "Caledonian Sleeper", "Caledonian Sleeper", "GBR", "night", ["#1d3b45", "#1d3b45", "#b48e5c"], 16),
  T("freightliner", "Class 66", "Freightliner", "GBR", "freight", ["#2e8b3d", "#3a3d44", "#f0c419"], 20),
  T("irish-icr", "22000 InterCity", "Iarnród Éireann", "IRL", "intercity", ["#f2c500", "#bfc4c8", "#00843d"], 5),
  T(
    "enterprise",
    "Enterprise",
    "NI Railways / Iarnród Éireann",
    "IRL",
    "intercity",
    ["#1f2a44", "#c8cdd3", "#e30613"],
    8,
    ["GBR"]
  ),
  T("dart", "DART", "Iarnród Éireann", "IRL", "regional", ["#00843d", "#d9dcd6", "#00843d"], 4),
  // France, Belgium, Netherlands, Luxembourg
  T("tgv-inoui", "TGV inOui", "SNCF", "FRA", "high-speed", ["#3d2b56", "#e5e4ea", "#a1006b"], 10, [
    "DEU",
    "CHE",
    "BEL",
    "LUX",
    "ITA",
    "ESP",
  ]),
  T("ouigo", "Ouigo", "SNCF", "FRA", "high-speed", ["#0096d6", "#0096d6", "#e6007e"], 10, ["ESP"]),
  T("lyria", "TGV Lyria", "SNCF / SBB", "FRA", "high-speed", ["#9b1b30", "#e8e8ea", "#9b1b30"], 10, ["CHE"]),
  T("intercites", "Intercités", "SNCF", "FRA", "intercity", ["#2a3a5c", "#e6e8ea", "#16a8b8"], 8),
  T("ter", "TER Regio 2N", "SNCF", "FRA", "regional", ["#22427a", "#d8dce2", "#e73c3e"], 4),
  T("fret-sncf", "Fret SNCF", "SNCF", "FRA", "freight", ["#5fae2e", "#3a3d44", "#5fae2e"], 22),
  T("sncb-ic", "AM08 Desiro", "SNCB", "BEL", "intercity", ["#ffd200", "#e6e8ec", "#0a3d7a"], 6),
  T("sncb-local", "AM96", "SNCB", "BEL", "regional", ["#0a3d7a", "#d6dbe2", "#ffd200"], 3),
  T("lineas", "Lineas", "Lineas", "BEL", "freight", ["#b5007a", "#3a3d44", "#b5007a"], 20, ["FRA", "NLD", "DEU"]),
  T("ns-icng", "Intercity Nieuwe Generatie", "NS", "NLD", "intercity", ["#ffc917", "#ffc917", "#003082"], 8, ["BEL"]),
  T("ns-sprinter", "Sprinter", "NS", "NLD", "regional", ["#003082", "#ffc917", "#ffffff"], 4),
  T("cfl", "KISS", "CFL", "LUX", "regional", ["#e30613", "#e9ecef", "#1c3f94"], 4, ["BEL", "FRA", "DEU"]),
  // Germany, Denmark, Scandinavia, Finland, the Baltics
  T("ice", "ICE", "Deutsche Bahn", "DEU", "high-speed", ["#ec0016", "#f2f2f2", "#ec0016"], 12, [
    "NLD",
    "BEL",
    "FRA",
    "AUT",
    "CHE",
    "DNK",
  ]),
  T("db-ic2", "Intercity 2", "Deutsche Bahn", "DEU", "intercity", ["#f2f2f2", "#f2f2f2", "#ec0016"], 5),
  T("db-regio", "Regional-Express", "DB Regio", "DEU", "regional", ["#ec0016", "#ec0016", "#f2f2f2"], 4),
  T("flixtrain", "FlixTrain", "Flix", "DEU", "intercity", ["#73d700", "#73d700", "#ffad00"], 7, ["SWE"]),
  T("db-cargo", "DB Cargo", "Deutsche Bahn", "DEU", "freight", ["#c8102e", "#5a4a3a", "#c8102e"], 24, [
    "NLD",
    "BEL",
    "FRA",
    "POL",
    "ITA",
    "AUT",
    "CHE",
    "GBR",
    "ESP",
    "DNK",
    "SWE",
  ]),
  T("dsb-ic3", "IC3", "DSB", "DNK", "intercity", ["#c8102e", "#d9dbde", "#2a2c33"], 6, ["DEU", "SWE"]),
  T("oresund", "Øresundståg", "DSB / Skånetrafiken", "DNK", "regional", ["#5c5f6a", "#d0d2d6", "#7d3c98"], 4, ["SWE"]),
  T("vy", "Class 74", "Vy", "NOR", "regional", ["#00453e", "#e6ece9", "#00a36c"], 5),
  T("vy-long", "Bergen Line train", "Vy", "NOR", "intercity", ["#00453e", "#c7ccd0", "#00a36c"], 6),
  T("cargonet", "CargoNet", "CargoNet", "NOR", "freight", ["#0063a8", "#3a3d44", "#f3c300"], 20, ["SWE"]),
  T("sj-x2000", "X 2000", "SJ", "SWE", "high-speed", ["#3a3d44", "#c7c9cc", "#3a3d44"], 6, ["DNK", "NOR"]),
  T("sj-regional", "Regina", "SJ", "SWE", "regional", ["#4a4f5a", "#c7c9cc", "#4a4f5a"], 3),
  T("pagatag", "Pågatåg", "Skånetrafiken", "SWE", "regional", ["#7d1f7a", "#d5d2d9", "#7d1f7a"], 4),
  T("sj-night", "Night train", "SJ", "SWE", "night", ["#3a3d44", "#2c3442", "#c7c9cc"], 12, ["NOR"]),
  T("snalltaget", "Snälltåget", "Snälltåget", "SWE", "night", ["#141414", "#141414", "#d6b25e"], 10, ["DNK", "DEU"]),
  T("iron-ore", "Iron ore train", "LKAB", "SWE", "freight", ["#1b3a5c", "#4a3a2e", "#1b3a5c"], 34, ["NOR"]),
  T("green-cargo", "Green Cargo", "Green Cargo", "SWE", "freight", ["#2f8a3e", "#3a3d44", "#2f8a3e"], 22),
  T("vr-pendolino", "Pendolino", "VR", "FIN", "high-speed", ["#00a14b", "#f0f0f0", "#00a14b"], 6),
  T("vr-ic", "InterCity double-decker", "VR", "FIN", "intercity", ["#00a14b", "#f0f0f0", "#2a2c33"], 7),
  T("vr-local", "Sm5", "VR / HSL", "FIN", "regional", ["#00a14b", "#e6e6e6", "#8c4799"], 3),
  T("vr-night", "Santa Claus Express", "VR", "FIN", "night", ["#00a14b", "#2a4a3a", "#f0f0f0"], 12),
  T("vr-cargo", "VR Transpoint", "VR", "FIN", "freight", ["#0b8a3e", "#3a3d44", "#0b8a3e"], 24),
  T("elron", "Stadler FLIRT", "Elron", "EST", "regional", ["#ff6a13", "#d9dbde", "#ff6a13"], 3),
  T("pv", "Škoda 16Ev", "Pasažieru vilciens", "LVA", "regional", ["#e30613", "#ececec", "#e30613"], 4),
  T("ldz-cargo", "LDz Cargo", "Latvian Railways", "LVA", "freight", ["#00577d", "#4a3a2e", "#00577d"], 30, [
    "LTU",
    "EST",
  ]),
  T("ltg-link", "LTG Link", "Lithuanian Railways", "LTU", "intercity", ["#004b8d", "#e9ecef", "#ffcd00"], 4, [
    "LVA",
    "POL",
  ]),
  // Central Europe
  T("pkp-pendolino", "ED250 Pendolino", "PKP Intercity", "POL", "high-speed", ["#13294b", "#eef0f2", "#e2001a"], 7),
  T("pkp-ic", "PKP Intercity", "PKP Intercity", "POL", "intercity", ["#13294b", "#d6dae0", "#13294b"], 9, [
    "DEU",
    "CZE",
  ]),
  T("polregio", "PolRegio", "PolRegio", "POL", "regional", ["#d71920", "#f0f0f0", "#ffd200"], 3),
  T(
    "koleje-mazowieckie",
    "Koleje Mazowieckie",
    "Koleje Mazowieckie",
    "POL",
    "regional",
    ["#008c45", "#f2f2f2", "#ffd200"],
    5
  ),
  T("pkp-cargo", "PKP Cargo", "PKP Cargo", "POL", "freight", ["#1d4d8c", "#5a4a3a", "#d6d6d6"], 26),
  T("cd-pendolino", "Pendolino", "České dráhy", "CZE", "high-speed", ["#00539b", "#eef0f2", "#00539b"], 7, ["SVK"]),
  T("cd-railjet", "Railjet", "České dráhy", "CZE", "intercity", ["#0b4f8a", "#0b4f8a", "#d9d9d9"], 7, ["AUT", "DEU"]),
  T("regiojet", "RegioJet", "RegioJet", "CZE", "intercity", ["#fdd205", "#fdd205", "#1b1b1b"], 9, [
    "SVK",
    "AUT",
    "HUN",
    "HRV",
    "POL",
  ]),
  T("cd-regional", "RegioPanter", "České dráhy", "CZE", "regional", ["#00539b", "#e6eaee", "#7fbadc"], 3),
  T("zssk-ic", "InterCity", "ZSSK", "SVK", "intercity", ["#0b3b8c", "#e8eaee", "#d71920"], 6),
  T("zssk-regional", "RegioPanter", "ZSSK", "SVK", "regional", ["#0b3b8c", "#e8eaee", "#f2c500"], 3),
  T("railjet", "Railjet", "ÖBB", "AUT", "intercity", ["#c8102e", "#3a3a3a", "#c8102e"], 7, [
    "DEU",
    "HUN",
    "CZE",
    "ITA",
    "CHE",
    "SVN",
    "LIE",
  ]),
  T("cityjet", "Cityjet", "ÖBB", "AUT", "regional", ["#c8102e", "#ececec", "#5a5a5a"], 4, ["LIE"]),
  T("westbahn", "Westbahn", "Westbahn", "AUT", "intercity", ["#00a651", "#f2f2f2", "#00a651"], 6),
  T("european-sleeper", "European Sleeper", "European Sleeper", "NLD", "night", ["#14234a", "#14234a", "#e2b33c"], 12, [
    "BEL",
    "DEU",
    "CZE",
  ]),
  T("nightjet", "Nightjet", "ÖBB", "AUT", "night", ["#14213d", "#14213d", "#c9a227"], 11, [
    "DEU",
    "ITA",
    "CHE",
    "NLD",
    "BEL",
    "HRV",
    "SVN",
    "CZE",
    "POL",
    "HUN",
    "SVK",
    "FRA",
  ]),
  T("rail-cargo-austria", "Rail Cargo", "ÖBB", "AUT", "freight", ["#c8102e", "#4a3a2e", "#e6e6e6"], 24, [
    "HUN",
    "SVN",
    "ITA",
    "DEU",
  ]),
  T("sbb-ic", "IC 2000", "SBB", "CHE", "intercity", ["#eb0000", "#f2f2f2", "#2a2c33"], 8),
  T("sbb-giruno", "Giruno", "SBB", "CHE", "high-speed", ["#2a2c33", "#f2f2f2", "#eb0000"], 11, ["ITA"]),
  T("sbb-regio", "FLIRT", "SBB", "CHE", "regional", ["#eb0000", "#f2f2f2", "#8a8f96"], 4),
  T("bls", "MIKA", "BLS", "CHE", "regional", ["#6ab023", "#e4e6e8", "#6ab023"], 4),
  T("sbb-cargo", "SBB Cargo", "SBB", "CHE", "freight", ["#eb0000", "#5a4a3a", "#eb0000"], 22),
  T("mav-ic", "InterCity", "MÁV-START", "HUN", "intercity", ["#004b87", "#d6d9de", "#004b87"], 8),
  T("mav-flirt", "FLIRT", "MÁV-START", "HUN", "regional", ["#004b87", "#ececec", "#f2c500"], 4),
  T("gysev", "GYSEV", "GYSEV", "HUN", "regional", ["#00843d", "#ececec", "#f2c500"], 4, ["AUT"]),
  T("rail-cargo-hungaria", "Rail Cargo Hungaria", "ÖBB", "HUN", "freight", ["#c8102e", "#4a3a2e", "#e6e6e6"], 24),
  // Italy and the Iberian peninsula
  T("frecciarossa", "Frecciarossa 1000", "Trenitalia", "ITA", "high-speed", ["#c00000", "#c00000", "#b8b8b8"], 8, [
    "FRA",
    "ESP",
  ]),
  T("italo", "Italo", "NTV", "ITA", "high-speed", ["#8c0b2b", "#8c0b2b", "#c9c9c9"], 7),
  T("frecciargento", "Frecciargento", "Trenitalia", "ITA", "high-speed", ["#8a8f96", "#c4c8ce", "#c00000"], 7),
  T("trenitalia-ic", "Intercity", "Trenitalia", "ITA", "intercity", ["#1e4fa0", "#d6d9de", "#00a3e0"], 9),
  T("regionale", "Rock", "Trenitalia", "ITA", "regional", ["#008c45", "#f2f2f2", "#1e4fa0"], 4),
  T("trenord", "Trenord", "Trenord", "ITA", "regional", ["#008c45", "#e6e6e6", "#3a3d44"], 4, ["CHE"]),
  T("mercitalia", "Mercitalia", "FS", "ITA", "freight", ["#2e3192", "#5a4a3a", "#e6e6e6"], 22),
  T("ave", "AVE S-103", "Renfe", "ESP", "high-speed", ["#6b2c91", "#e9e6ee", "#6b2c91"], 8, ["FRA"]),
  T("avlo", "AVLO", "Renfe", "ESP", "high-speed", ["#7b2c8f", "#7b2c8f", "#ff6f91"], 12),
  T("iryo", "iryo", "iryo", "ESP", "high-speed", ["#cc0033", "#ececec", "#cc0033"], 8),
  T("alvia", "Alvia", "Renfe", "ESP", "intercity", ["#6b2c91", "#d8d6dc", "#f2a900"], 7),
  T("cercanias", "Cercanías", "Renfe", "ESP", "regional", ["#e30613", "#ececec", "#e30613"], 4),
  T("renfe-md", "Media Distancia", "Renfe", "ESP", "regional", ["#6b2c91", "#e6e6e6", "#e30613"], 3),
  T("renfe-mercancias", "Renfe Mercancías", "Renfe", "ESP", "freight", ["#6b2c91", "#5a4a3a", "#f2a900"], 22),
  T("alfa-pendular", "Alfa Pendular", "CP", "PRT", "high-speed", ["#c8102e", "#d6d9de", "#c8102e"], 6),
  T("cp-ic", "Intercidades", "CP", "PRT", "intercity", ["#c8102e", "#cfd3d8", "#2a2c33"], 6),
  T("cp-regional", "Regional", "CP", "PRT", "regional", ["#00843d", "#ececec", "#ff7900"], 3),
  T("medway", "Medway", "Medway", "PRT", "freight", ["#f2c500", "#3a3d44", "#1d3f8c"], 22, ["ESP"]),
  // The Balkans and Greece
  T("sz", "FLIRT", "Slovenske železnice", "SVN", "regional", ["#1e4fa0", "#e6e8ec", "#8a8f96"], 4, ["HRV", "AUT"]),
  T("hz-ic", "Tilting train", "HŽ Putnički prijevoz", "HRV", "intercity", ["#004b8d", "#d6d9de", "#004b8d"], 4),
  T("hz-regional", "Končar EMU", "HŽ Putnički prijevoz", "HRV", "regional", ["#004b8d", "#ececec", "#e30613"], 4),
  T("soko", "Soko", "Srbija Voz", "SRB", "high-speed", ["#1d3f8c", "#ececec", "#c8102e"], 4, ["HUN"]),
  T("srbija-voz", "Stadler FLIRT", "Srbija Voz", "SRB", "regional", ["#c8102e", "#ececec", "#1d3f8c"], 4),
  T("zfbh", "Talgo", "ŽFBH", "BIH", "intercity", ["#2a5aa0", "#d6d9de", "#2a5aa0"], 6),
  T("zcg", "ŽPCG", "Željeznički prevoz Crne Gore", "MNE", "intercity", ["#c8102e", "#c9ccd0", "#2a2c33"], 5, ["SRB"]),
  T("mz", "MŽ Transport", "MŽ", "MKD", "regional", ["#c8102e", "#d0d0d0", "#f2c500"], 4),
  T("trainkos", "Trainkos", "Trainkos", "KOS", "regional", ["#1d3f8c", "#ececec", "#f2c500"], 3),
  T("hsh", "HSH", "Hekurudha Shqiptare", "ALB", "regional", ["#7a4a2a", "#8a3a2a", "#d0c4a8"], 4),
  T("hellenic", "Silver Arrow", "Hellenic Train", "GRC", "high-speed", ["#2a4d8f", "#e8e8e8", "#2a4d8f"], 7),
  T("proastiakos", "Proastiakos", "Hellenic Train", "GRC", "regional", ["#00843d", "#ececec", "#00843d"], 4),
  T("bdz-ic", "InterCity", "BDŽ", "BGR", "intercity", ["#1d4f91", "#c8ccd2", "#1d4f91"], 6),
  T("bdz-desiro", "Desiro", "BDŽ", "BGR", "regional", ["#2f8a3e", "#ececec", "#2f8a3e"], 3),
  T("cfr-ic", "InterCity", "CFR Călători", "ROU", "intercity", ["#1d3f8c", "#c9ccd2", "#c8102e"], 7, ["HUN", "MDA"]),
  T("cfr-regio", "Desiro", "CFR Călători", "ROU", "regional", ["#1d3f8c", "#ececec", "#ffd200"], 2),
  T("cfr-marfa", "CFR Marfă", "CFR Marfă", "ROU", "freight", ["#1d3f8c", "#4a3a2e", "#ffd200"], 24),
  T("cfm", "CFM", "Calea Ferată din Moldova", "MDA", "intercity", ["#2f6b3e", "#b8bcc4", "#c8102e"], 8, ["ROU", "UKR"]),
  // Eastern Europe, Russia, the Caucasus, Turkey
  T("uz-intercity", "Intercity+", "Ukrzaliznytsia", "UKR", "high-speed", ["#1d4f91", "#ececec", "#ffd200"], 9, ["POL"]),
  T("uz-sleeper", "Night train", "Ukrzaliznytsia", "UKR", "night", ["#1d3f8c", "#3a4a6a", "#ffd200"], 14, [
    "POL",
    "MDA",
    "HUN",
  ]),
  T("uz-cargo", "Freight", "Ukrzaliznytsia", "UKR", "freight", ["#1d3f8c", "#4a3a2e", "#ffd200"], 36),
  T("bch-flirt", "FLIRT", "Belarusian Railways", "BLR", "regional", ["#2f8a3e", "#ececec", "#c8102e"], 5),
  T("bch-long", "Long-distance", "Belarusian Railways", "BLR", "intercity", ["#2f6b3e", "#2f6b3e", "#c8102e"], 14, [
    "RUS",
    "POL",
  ]),
  T("sapsan", "Sapsan", "RZD", "RUS", "high-speed", ["#d22630", "#e8e8e8", "#d22630"], 10),
  T("lastochka", "Lastochka", "RZD", "RUS", "regional", ["#e21a1a", "#d6d9de", "#3a3d44"], 5, ["FIN"]),
  T("rossiya", "Long-distance express", "RZD", "RUS", "night", ["#c8102e", "#c8102e", "#d6d6d6"], 16, ["BLR", "KAZ"]),
  T("rzd-freight", "Freight", "RZD", "RUS", "freight", ["#c8102e", "#4a3a2e", "#d6d6d6"], 40, ["BLR", "KAZ", "FIN"]),
  T("ktz", "Talgo", "Kazakhstan Temir Zholy", "KAZ", "intercity", ["#00afca", "#e6e6e6", "#ffc61e"], 10, ["RUS"]),
  T("georgian", "KISS", "Georgian Railway", "GEO", "intercity", ["#c8102e", "#ececec", "#c8102e"], 4, ["AZE", "ARM"]),
  T("ady", "Stadler KISS", "Azerbaijan Railways", "AZE", "intercity", ["#00b5e2", "#ececec", "#ef3340"], 6, ["GEO"]),
  T("scr", "Electric train", "South Caucasus Railway", "ARM", "regional", ["#2f6b3e", "#b8bcc4", "#d6a520"], 4),
  T("yht", "YHT Velaro", "TCDD Taşımacılık", "TUR", "high-speed", ["#c8102e", "#ececec", "#c8102e"], 8),
  T("marmaray", "Marmaray", "TCDD Taşımacılık", "TUR", "regional", ["#1d4f91", "#ececec", "#e30613"], 5),
  T("tcdd-mainline", "Mainline express", "TCDD Taşımacılık", "TUR", "night", ["#1d4f91", "#d6d9de", "#e30613"], 12),
  T("tcdd-cargo", "Freight", "TCDD", "TUR", "freight", ["#c8102e", "#5a4a3a", "#ececec"], 24, ["BGR", "GEO"]),
  T("orient", "Orient Express (heritage)", "Belmond", "", "tourist", ["#1b2a4a", "#1b2a4a", "#d4af37"], 17),
  // North Africa
  T("al-boraq", "Al Boraq", "ONCF", "MAR", "high-speed", ["#d62027", "#ececec", "#4a4f5a"], 10),
  T("oncf", "Al Atlas", "ONCF", "MAR", "intercity", ["#e85b0e", "#d6d9de", "#2a2c33"], 7),
  T("oncf-phosphate", "Phosphate train", "ONCF", "MAR", "freight", ["#e85b0e", "#7a5a3a", "#e85b0e"], 30),
  T("sntf", "Coradia", "SNTF", "DZA", "intercity", ["#00843d", "#ececec", "#c8102e"], 5),
  T("sncft", "SNCFT", "SNCFT", "TUN", "intercity", ["#c8102e", "#d6d9de", "#1d3f8c"], 5),
  T("enr", "Talgo", "Egyptian National Railways", "EGY", "intercity", ["#1d3f8c", "#c9ccd2", "#c8102e"], 10),
  T("enr-local", "Local train", "Egyptian National Railways", "EGY", "regional", ["#6a7480", "#9aa3ad", "#2a2c33"], 8),
  // The rest of the world, region by region (see world/)
  ...REGIONS.flatMap((r) => r.trains),
];

/** Each type by its id. */
export const TRAIN: Record<string, TrainType> = Object.fromEntries(TRAINS.map((t) => [t.id, t]));

/** Somewhere with no fleet of its own (or nowhere): plain trains. */
const GENERIC: TrainType[] = [
  T("generic-ic", "Intercity", "", "", "intercity", ["#1f4fa0", "#d9dde4", "#1f4fa0"], 7),
  T("generic-regio", "Regional", "", "", "regional", ["#c8281e", "#e6e1d6", "#c8281e"], 3),
  T("generic-freight", "Freight", "", "", "freight", ["#3a3d44", "#5a4a3a", "#f0c419"], 22),
];

const fleets = new Map<string, { home: TrainType[]; visiting: TrainType[] }>();
/** The trains of a country: its own, and those that run in from abroad. */
export function fleetOf(a3: string) {
  let f = fleets.get(a3);
  if (!f) {
    // Nowhere in particular (off the coast of the outline, say): plain trains
    const home = a3 ? TRAINS.filter((t) => t.country === a3 && t.service !== "tourist") : [];
    f = {
      home: home.length ? home : GENERIC,
      // A tourist train never runs as a line's own (its weight is nothing anyway)
      visiting: TRAINS.filter((t) => t.abroad?.includes(a3) && t.service !== "tourist"),
    };
    fleets.set(a3, f);
  }
  return f;
}

/** How often each service runs: far out the main lines (long-distance and freight), close up the locals. */
const WEIGHT: Record<"far" | "near", Record<Service, number>> = {
  far: { "high-speed": 3, intercity: 3, regional: 1.5, night: 0.6, freight: 3, tourist: 0 },
  near: { "high-speed": 1.2, intercity: 2, regional: 5, night: 0.3, freight: 2, tourist: 0 },
};

/**
 * A train for a line in country `a3`: weighted by how often its service runs, at night more night
 * trains and freight, and one in seven from a neighbouring country.
 */
export function pickTrain(a3: string, near: boolean, night: boolean, random = Math.random): TrainType {
  const { home, visiting } = fleetOf(a3);
  const list = visiting.length > 0 && random() < 1 / 7 ? visiting : home;
  const w = WEIGHT[near ? "near" : "far"];
  const weight = (t: TrainType) => w[t.service] * (night && (t.service === "night" || t.service === "freight") ? 3 : 1);
  const total = list.reduce((s, t) => s + weight(t), 0);
  let x = random() * total;
  for (const t of list) {
    x -= weight(t);
    if (x < 0) return t;
  }
  return list[list.length - 1];
}

/** Colours of each wagon of a freight train: containers, tanks, ore and timber. */
export const WAGONS = ["#c8502e", "#2f7d9a", "#d9a82a", "#5c8a3e", "#8a8f96", "#4a3a2e", "#a33a5a", "#6a5040"];

/** Whether a point lies inside feature `f` of a polygon layer (even–odd rule over its rings). */
export function insideFeature(layer: Layer, f: number, x: number, y: number) {
  const b = layer.featBox;
  if (x < b[f * 4] || y < b[f * 4 + 1] || x > b[f * 4 + 2] || y > b[f * 4 + 3]) return false;
  const lx = (x - layer.ox) / layer.k;
  const ly = (y - layer.oy) / layer.k;
  let inside = false;
  for (let r = layer.featRing[f]; r < layer.featRing[f] + layer.featRings[f]; r++) {
    const o = layer.ringOffset[r];
    const n = layer.ringPoints[r];
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const xi = layer.coords[o + i * 2];
      const yi = layer.coords[o + i * 2 + 1];
      const xj = layer.coords[o + j * 2];
      const yj = layer.coords[o + j * 2 + 1];
      if (yi > ly !== yj > ly && lx < ((xj - xi) * (ly - yi)) / (yj - yi) + xi) inside = !inside;
    }
  }
  return inside;
}

/** The index (1-based, as the countries layer stores it) of the country at a point, or 0 for none. */
export function countryAt(layer: Layer, x: number, y: number) {
  for (let f = 0; f < layer.attrs.length; f++) if (insideFeature(layer, f, x, y)) return layer.attrs[f];
  return 0;
}
