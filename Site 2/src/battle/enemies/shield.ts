/**
 * The riot shield trooper (generic infantry, shield: range 150, speed 22, a 50 px gap; the shield block,
 * game.ts:6128-6140): it advances behind a shield that sparks bullets off from the front, bashes anyone who gets
 * too close; the troopers just behind it shelter there (`shieldShelter` in `infantry.ts`).
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type UnitDef, type WeaponDef } from "../game/defs";
import { UNIT_DEAD } from "../game/components";
import { hostileTo, TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { knock } from "../physics/locomotion";
import { infantryAi, REGIME_RIFLE } from "./infantry";
import { scratch } from "./state";

const BASH_CD = 2;
const BASH_RANGE = 12;

export const SHIELD_PISTOL: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Shield pistol",
  // 1.1 s × (0.8–1.3)
  cadence: 0.88,
  pauseJitter: 0.625,
};

/** Bullets from in front glance off; blasts (3 or more), flames (they float up) and beams (no projectile) still hurt. */
function blocks(game: BattleGame, id: number, dmg: number, source: number): boolean {
  if (dmg > 2 || source === 0 || !game.world.has(source, game.core.pos)) return false;
  const i = indexOf(id),
    j = indexOf(source);
  const front = (game.core.pos.x[j] - game.core.pos.x[i]) * game.c.unit.facing[i] > 0;
  if (!front || !game.world.has(source, game.c.weapon)) return false;
  const pk = game.links.weaponProjectile[game.c.weapon.def[j]];
  const pd = pk ? game.content.projectiles.get(pk) : undefined;
  return pd !== undefined && (pd.gravity ?? 0) >= 0;
}

const near: number[] = [];
const think = machine(infantryAi({ range: 150, push: 22, want: 50 }));

export const SHIELD: UnitDef = {
  name: "Shield trooper",
  hw: 4,
  h: 15,
  hp: 4 * 1.6,
  team: TEAM_REGIME,
  score: 250,
  art: troopArt("jungle", "shield"),
  weapon: "regime.shield.pistol",
  ai: {
    think(game, id, i, dt) {
      think(game, id, i, dt);
      // a: the bash's cooldown
      const s = scratch(game, id);
      if ((s.a -= dt) > 0) return;
      const { pos } = game.core;
      const f = game.c.unit.facing[i];
      const n = game.world.spatial.inRadius(pos.x[i] + f * 6, pos.y[i] - 8, BASH_RANGE, hostileTo(TEAM_REGIME), near);
      for (let k = 0; k < n; k++) {
        const j = indexOf(near[k]);
        if (game.c.unit.$.sparse[j] < 0 || game.c.unit.flags[j] & UNIT_DEAD) continue;
        if ((pos.x[j] - pos.x[i]) * f < 0) continue;
        game.hurt(near[k], 1, id);
        // Through the motor's knock state: a grounded unit's own walk would undo a bare velocity at once
        knock(game, near[k], f * 120, -60);
        game.effect("impact.dust", pos.x[i] + f * 5, pos.y[i] - 8);
        s.a = BASH_CD;
        break;
      }
    },
    every: 3,
  },
  move: { speed: 22, jump: 200 },
  tags: TAG_INFANTRY,
  deathFx: "death.trooper",
  corpse: 1.4,
  onHurt(game, id, dmg, source) {
    if (!blocks(game, id, dmg, source)) return dmg;
    const i = indexOf(id);
    game.effect("enemies.spark", game.core.pos.x[i] + game.c.unit.facing[i] * 4, game.core.pos.y[i] - 9, {
      count: 0.75,
    });
    return 0;
  },
};

export function installShield(game: BattleGame): void {
  game.content.weapons.register("regime.shield.pistol", SHIELD_PISTOL);
  game.content.units.register("regime.shield", SHIELD);
}
