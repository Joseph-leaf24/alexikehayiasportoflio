/**
 * The vehicle schedule: vehicles and aircraft arrive on their own timers,
 * each up to its own number at once, within the enemy budget, only while a level is in play. They come in just past
 * the view's right edge, on the ground or, fliers, 40 px below the view's top.
 *
 * System: enemies.schedule (spawn, every 15 ticks).
 */
import { resource } from "@/engine";
import { FLOW } from "../flow";
import { LEVEL } from "../level";
import { tierOf } from "../flow/difficulty";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_DEAD } from "../game/components";
import { factionOf, type Faction } from "./factions";

/**
 * Where an air arrival comes in at x: at `y` (near the view's top), or, where that's in the ground (the camera has
 * followed the squad down into a cavern, or a peak stands that high), in the open sky over it.
 */
export function airY(game: BattleGame, x: number, y: number): number {
  return Math.max(8, Math.min(y, game.terrain.surfaceY(x, 0) - 40));
}

export interface ScheduleEntry {
  /** The unit's def id. */
  id: string;
  /** Seconds between arrivals, a random point in this range each time. */
  every: [number, number];
  /** Most alive at once, of `id` and any other defs in `counts` (the other types of one kind). */
  max: number;
  counts?: readonly string[];
  air: boolean;
  /** How many come together (14 px apart), a random number in this range; default 1. */
  group?: [number, number];
  /** First level it comes in (default 1). */
  from?: number;
  /** The faction it fights for; none: the Regime. */
  faction?: Faction;
  /** Spawns it itself instead (a drone swarm, a jet run); returns how many it brought. */
  spawn?: (game: BattleGame, x: number, y: number) => number;
}

/** The schedule now (a faction swaps in its own), and the seconds until each entry's next arrival. */
export class Schedule {
  entries: readonly ScheduleEntry[] = [];
  readonly timers: number[] = [];
}

export const SCHEDULE = resource<Schedule>("enemies.schedule");

const between = (game: BattleGame, r: readonly [number, number]) => r[0] + game.rng.spawn.next() * (r[1] - r[0]);

/** A fresh level: every entry's first arrival at a random point in its range. */
export function resetSchedule(game: BattleGame): void {
  const sc = game.world.res(SCHEDULE);
  sc.timers.length = 0;
  for (const e of sc.entries) sc.timers.push(between(game, e.every));
}

/** The schedule with each vehicle's and aircraft's entry (from `enemies/index.ts`). */
export function installSchedule(game: BattleGame, entries: readonly ScheduleEntry[]): void {
  const sc = new Schedule();
  sc.entries = entries;
  game.world.setRes(SCHEDULE, sc);
  const { kind } = game.core;
  const { unit } = game.c;
  const q = game.world.query(unit, kind);
  const counts = new Map<number, number>();
  game.world.events.on("levelStart", () => resetSchedule(game));
  game.onBoot(() => resetSchedule(game));
  game.world.addSystem({
    name: "enemies.schedule",
    phase: "spawn",
    every: 15,
    run(w, dt) {
      const { entries, timers } = w.res(SCHEDULE);
      if ((w.tryRes(FLOW)?.phase ?? "play") !== "play") return;
      // Live units by def, as the cull and the budget see them
      counts.clear();
      const n = q.collect(true),
        idx = q.idx;
      for (let k = 0; k < n; k++) {
        const i = idx[k];
        if (!(unit.flags[i] & UNIT_DEAD)) counts.set(kind.def[i], (counts.get(kind.def[i]) ?? 0) + 1);
      }
      const cam = game.camera;
      const faction = factionOf(game);
      const tier = tierOf(game.level.no).vehicles;
      for (let s = 0; s < entries.length; s++) {
        const e = entries[s];
        // Only the faction fighting now brings its vehicles
        if ((e.faction ?? "regime") !== faction) continue;
        // Harder levels bring them sooner; chaos mode three times as often, twice as many at once
        if ((timers[s] -= dt * tier * game.more(3)) > 0) continue;
        if ((e.from ?? 1) > game.level.no) continue;
        // Nothing comes by air under a roof of rock
        if (e.air && game.world.tryRes(LEVEL)?.biome.ceiling) continue;
        let alive = counts.get(game.content.units.index(e.id)) ?? 0;
        for (const other of e.counts ?? []) alive += counts.get(game.content.units.index(other)) ?? 0;
        if (alive >= e.max * game.more(2) || game.stats.enemies >= game.enemyCap) continue;
        timers[s] = between(game, e.every);
        const x = cam.right + 60;
        const y = e.air ? airY(game, x, cam.top + 40) : game.terrain.surfaceY(x, 0);
        if (e.spawn) {
          e.spawn(game, x, y);
          continue;
        }
        const group = e.group ? Math.round(between(game, e.group)) : 1;
        for (let g = 0; g < group; g++) {
          const gx = x + g * 14;
          game.spawn(e.id, gx, e.air ? y : game.terrain.surfaceY(gx, 0), { facing: -1 });
        }
      }
    },
  });
}
