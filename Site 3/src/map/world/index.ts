/** Every region of the world beyond Europe (Europe's own trains and ferries live in trains.ts, railways.ts and ferries.ts). */
import { africaOceania } from "./africa-oceania";
import { americas } from "./americas";
import type { Region } from "./defs";
import { eastAsia } from "./east-asia";
import { southAsia } from "./south-asia";

export const REGIONS: Region[] = [eastAsia, southAsia, americas, africaOceania];
