/**
 * Factions: each level is fought against the faction that suits its land: the Brood in the wet and the hot
 * deep places, the Iron Legion in the industrial and military ones, the Regime everywhere else; a quarter of levels
 * after the first swap to another at random. The faction swaps the spawner's roster, the vehicle schedule's entries
 * and the boss. A biome border inside a level can change it too.
 */
import { resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";

export type Faction = "regime" | "legion" | "brood";
export const FACTIONS: readonly Faction[] = ["regime", "legion", "brood"];

const BROOD_LANDS = new Set(["hive", "swamp", "mangrove", "deepjungle", "depths", "inferno"]);
const LEGION_LANDS = new Set(["refinery", "industry", "silos", "megacity", "airbase", "hq", "fortress"]);
const SWAP = 0.25;

/** The banner's line for a faction that isn't the Regime. */
export const FACTION_LINES: Record<Faction, string> = {
  regime: "",
  legion: "Iron Legion territory",
  brood: "Brood infestation",
};

/** A foot unit a faction fields: its def id, weight, and how many come together. */
export interface FactionTroop {
  id: string;
  weight: number;
  pack: readonly [number, number];
  /** Dropped by parachute. */
  chute?: boolean;
}

/** The Legion's and the Brood's rosters (the Regime's comes from the theme). */
export const ROSTERS: Record<Exclude<Faction, "regime">, readonly FactionTroop[]> = {
  legion: [
    { id: "legion.scuttler", weight: 4, pack: [3, 5] },
    { id: "legion.arc", weight: 3, pack: [1, 2] },
    { id: "legion.sentry", weight: 2, pack: [1, 1], chute: true },
  ],
  brood: [
    { id: "brood.crawler", weight: 5, pack: [4, 8] },
    { id: "brood.spitter", weight: 3, pack: [1, 2] },
    { id: "brood.burrower", weight: 2, pack: [1, 1] },
    { id: "brood.brute", weight: 1, pack: [1, 1] },
  ],
};

export class Factions {
  /** The faction now, and the one this level was dealt (a border may differ from it). */
  now: Faction = "regime";
  /** The level's swap, if it rolled one: every biome then goes to this faction. */
  swap: Faction | null = null;
  /** The biome key the faction was last set from. */
  biome = "";
}

export const FACTION = resource<Factions>("enemies.faction");

/** The faction fighting now ("regime" without the resource). */
export function factionOf(game: BattleGame): Faction {
  return game.world.tryRes(FACTION)?.now ?? "regime";
}

/** The faction a biome's land maps to. */
export function landFaction(key: string): Faction {
  return BROOD_LANDS.has(key) ? "brood" : LEGION_LANDS.has(key) ? "legion" : "regime";
}

/** A level's faction: its land's, or on a quarter of levels after the first, another one at random. */
export function dealFaction(game: BattleGame, key: string): Faction {
  const f = game.world.res(FACTION);
  const land = landFaction(key);
  f.swap = null;
  const r = game.world.rng.get("faction");
  if (game.level.no > 1 && r.next() < SWAP) {
    const others = FACTIONS.filter((x) => x !== land);
    f.swap = others[Math.floor(r.next() * others.length)];
  }
  f.now = f.swap ?? land;
  return f.now;
}

/** Pick one of a roster's troops by weight. */
export function pickFactionTroop(game: BattleGame, roster: readonly FactionTroop[]): FactionTroop {
  let total = 0;
  for (const t of roster) total += t.weight;
  let r = game.rng.spawn.next() * total;
  for (const t of roster) if ((r -= t.weight) < 0) return t;
  return roster[roster.length - 1];
}
