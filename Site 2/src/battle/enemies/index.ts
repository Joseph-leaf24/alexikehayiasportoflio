/**
 * The enemies feature (placeholder until B3 ports the Regime army, its vehicles and bosses): troopers spawned
 * ahead of the squad in groups, some by parachute, within the enemy budget, and cleared away once far behind.
 *
 * Systems: enemies.spawn (spawn, every 15 ticks), enemies.cull (late, every 30 ticks).
 */
import { TILE, indexOf } from "@/engine";
import { FLOW } from "../flow";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_COUNTED } from "../game/components";
import { TAG_INFANTRY } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { LEVEL } from "../level";
import { troopArt, type TroopKind } from "../art/";
import { REGIME_BULLET, REGIME_GRENADE, REGIME_RIFLE, TROOPER } from "./infantry";
import type { Troop } from "../level/themes/types";

export { INFANTRY_AI, REGIME_BULLET, REGIME_GRENADE, REGIME_RIFLE, TROOPER } from "./infantry";

/** Troop kind → unit id; each new infantry unit adds its kind. */
export const ROSTER: Partial<Record<Troop, string>> = { mook: "regime.trooper" };

export function pickTroop(game: BattleGame): Troop {
  const biome = game.world.res(LEVEL).biome;
  const troops = biome.troops;
  let total = 0;
  for (const k in troops) total += troops[k as Troop] ?? 0;
  if (total === 0) return "mook";
  const r = game.rng.spawn.next() * total;
  let acc = 0;
  for (const [kind, w] of Object.entries(troops)) {
    acc += w as number;
    if (r < acc) return kind as Troop;
  }
  return "mook"; // fallback: should not reach here
}

export interface EnemyOptions {
  /** Spawn troopers ahead of the squad (default true; tests turn it off to stage their own fights). */
  spawn?: boolean;
  /** Troopers wanted per 100 px of view width (default 2.5). */
  density?: number;
}

declare module "../game/options" {
  interface FeatureOptions {
    enemies?: EnemyOptions;
  }
}

const SPAWN_EVERY = 15;

export function install(game: BattleGame): void {
  const c = game.content;
  c.weapons.register("regime.rifle", REGIME_RIFLE);
  c.projectiles.register("regime.bullet", REGIME_BULLET);
  c.projectiles.register("regime.grenade", REGIME_GRENADE);
  c.units.register("regime.trooper", TROOPER);
  const opts = game.options.feature.enemies ?? {};
  const { pos, team } = game.core;
  const { unit } = game.c;
  const q = game.world.query(unit, pos, team);

  if (opts.spawn !== false)
    game.world.addSystem({
      name: "enemies.spawn",
      phase: "spawn",
      every: SPAWN_EVERY,
      run() {
        const cam = game.camera;
        const r = game.rng.spawn;
        // How many are already in the fight ahead of the squad's back
        const n = q.collect(true),
          idx = q.idx;
        let ahead = 0;
        for (let k = 0; k < n; k++) {
          const i = idx[k];
          if (unit.flags[i] & UNIT_COUNTED && pos.x[i] > cam.left - 60) ahead++;
        }
        // The level's intensity wave scales it (none during a finale)
        const flow = game.world.tryRes(FLOW);
        const k = flow?.k ?? 1;
        const want = Math.min(
          game.budgets.maxEnemies,
          Math.round(((cam.viewW / cam.zoom) * (opts.density ?? 2.5) * k) / 100)
        );
        if (ahead >= want || game.now < 1.5) return;
        const group = Math.min(want - ahead, 2 + r.int(3));
        const chute = r.chance(0.25);
        const x0 = cam.right + 40 + r.next() * 160;
        // Theme uniform palette (constant across this spawn cycle)
        const biome = game.world.res(LEVEL).biome;
        for (let g = 0; g < group; g++) {
          const kind = pickTroop(game);
          const unitId = ROSTER[kind] ?? "regime.trooper";
          const x = Math.floor((x0 + g * (10 + r.next() * 14)) / TILE) * TILE + TILE / 2;
          const y = chute ? cam.top - 30 - g * 12 : game.terrain.surfaceY(x, 0);
          const id = game.spawn(unitId, x, y, { facing: -1, chute });
          if (id) {
            const i = indexOf(id);
            const knd = game.core.kind[i];
            if ((game.content.units.get(knd).tags ?? 0) & TAG_INFANTRY) {
              let artIdx = game.art.index(troopArt(biome.look, kind as TroopKind));
              if (artIdx === 0) artIdx = game.art.index(troopArt(biome.look, "mook"));
              unit.art[i] = artIdx;
            }
          }
        }
      },
    });

  game.world.addSystem({
    // Far behind the squad nobody will ever see them again: gone, without counting as kills
    name: "enemies.cull",
    phase: "late",
    every: 30,
    run(w) {
      const left = game.camera.left - 320;
      const n = q.collect(true),
        idx = q.idx;
      for (let k = 0; k < n; k++) {
        const i = idx[k];
        if (team.id[i] !== TEAM_SQUAD && pos.x[i] < left) w.destroy(w.idOf(i));
      }
    },
  });
}
