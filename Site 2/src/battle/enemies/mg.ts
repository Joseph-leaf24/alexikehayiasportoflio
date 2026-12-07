/**
 * The machine-gun nest (`enemyFire`'s default burst for "mg", game.ts:4111-4122): it digs in where it lands behind
 * a low sandbag wall and rakes the squad with long bursts.
 */
import { BODY_GROUNDED, LEVEL_H, materials, TILE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { infantryAi, REGIME_RIFLE } from "./infantry";
import { scratch } from "./state";

export const MG_GUN: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Machine gun",
  range: 230,
  cadence: 0.07,
  burst: 8,
  burstPause: 1.5,
  pauseJitter: 0,
  // Over its own sandbags (a cell high)
  muzzleY: -10,
};

const think = machine(infantryAi({ range: 230, fixed: true, grenades: false }));

/**
 * Sandbags 2 columns wide and 1 high, one column in front, on the surface, only into empty cells: low enough that its
 * eye (12 px up) and gun (10 px) clear them.
 */
function sandbags(game: BattleGame, i: number): void {
  const t = game.terrain;
  const f = game.c.unit.facing[i] || -1;
  const x = game.core.pos.x[i];
  const col0 = Math.floor(x / TILE) + f * 2;
  for (let c = 0; c < 2; c++) {
    const col = col0 + c * f;
    const sy = t.surfaceY(col * TILE + TILE / 2, game.core.pos.y[i] - 24);
    if (sy >= LEVEL_H) continue;
    const ground = Math.round(sy / TILE);
    if (t.get(col, ground - 1) === materials.AIR) t.set(col, ground - 1, materials.SANDBAG);
  }
}

export const MG_NEST: UnitDef = {
  name: "MG nest",
  hw: 7,
  h: 12,
  hp: 12 * 1.6,
  team: TEAM_REGIME,
  score: 300,
  art: troopArt("jungle", "mg"),
  weapon: "regime.mg",
  ai: {
    think(game, id, i, dt) {
      // n: 1 once its sandbags are up, the first time it stands on the ground
      const s = scratch(game, id);
      if (s.n === 0 && game.core.body.flags[i] & BODY_GROUNDED) {
        s.n = 1;
        sandbags(game, i);
      }
      think(game, id, i, dt);
    },
    every: 3,
  },
  move: { speed: 12, jump: 0 },
  tags: TAG_INFANTRY,
  deathFx: "death.trooper",
  corpse: 1.6,
};

export function installMg(game: BattleGame): void {
  game.content.weapons.register("regime.mg", MG_GUN);
  game.content.units.register("regime.mg", MG_NEST);
}
