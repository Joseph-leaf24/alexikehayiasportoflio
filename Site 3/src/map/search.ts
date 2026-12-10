/** Place search over the shards in public/data/search (keyed by the first two letters of a name). */
import type { Fetcher } from "./store";
import { toPlace, type Country, type Meta, type Place, type PlaceRec } from "./types";

/** Accent-free lower case, matching scripts/build-data.mjs. */
export function fold(s: string) {
  return s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/ß/g, "ss")
    .replace(/[øœ]/g, "o")
    .replace(/æ/g, "ae")
    .replace(/[łđ]/g, (ch) => (ch === "ł" ? "l" : "d"));
}

/** Only the letters of the folded name: "'s-Hertogenbosch" → "shertogenbosch". */
export const letters = (s: string) => fold(s).replace(/[^a-z]/g, "");

export function shardKey(name: string) {
  return (letters(name) + "__").slice(0, 2);
}

export type Result = { type: "country"; country: Country; id: number } | { type: "place"; place: Place };

export class Search {
  private shards = new Map<string, Promise<Place[]>>();
  private known: Set<string>;

  constructor(
    private meta: Meta,
    private fetcher: Fetcher
  ) {
    this.known = new Set(meta.searchShards);
  }

  private shard(key: string) {
    let p = this.shards.get(key);
    if (!p) {
      p = this.known.has(key)
        ? this.fetcher(`search/${key}.json`)
            .then((r) => r.json() as Promise<PlaceRec[]>)
            .then((recs) => recs.map(toPlace))
        : Promise.resolve([]);
      p.catch(() => this.shards.delete(key));
      this.shards.set(key, p);
    }
    return p;
  }

  /** Countries, then places, whose name starts with the query; biggest first. */
  async query(q: string, limit = 8): Promise<Result[]> {
    const f = letters(q);
    if (!f) return [];
    const countries: Result[] = this.meta.countries
      .map((country, i) => ({ type: "country" as const, country, id: i + 1 }))
      .filter((r) => r.country.label && letters(r.country.name).startsWith(f))
      .sort((a, b) => Number(b.country.eu) - Number(a.country.eu));
    if (f.length < 2) return countries.slice(0, limit);
    const places = (await this.shard(f.slice(0, 2)))
      .filter((p) => letters(p.name).startsWith(f))
      .sort((a, b) => b.kind - a.kind || b.pop - a.pop)
      .slice(0, limit);
    return [...countries.slice(0, 2), ...places.map((place) => ({ type: "place" as const, place }))].slice(0, limit);
  }
}

/** The zoom a place is shown at after a search: deep enough that it has room for its label. */
export const placeZoom = (p: Place) => Math.min(13.5, Math.max(8, p.minZoom + 1.5));
