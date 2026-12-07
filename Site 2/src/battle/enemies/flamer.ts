/**
 * The flamer (`enemyFire`'s flamer branch, game.ts:4071-4095): it rushes in to 40 px and hoses fire in long bursts,
 * its nozzle flickering orange while it fires; its fuel tank bursts into flame when it dies.
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type ProjectileDef, type UnitDef, type WeaponDef } from "../game/defs";
import { UNIT_DEAD } from "../game/components";
import { TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { infantryAi } from "./infantry";

const CADENCE = 0.05;

/** The squad's flame (`squad.flame`) at the old enemy damage: an unseen blob that shows by the fire it sheds. */
export const REGIME_FLAME: ProjectileDef = {
  speed: 130,
  life: 0.45,
  damage: 1,
  pierce: 2,
  gravity: -70,
  trail: "enemies.fire",
  trailRate: 60,
};

export const FLAMETHROWER: WeaponDef = {
  name: "Flamethrower",
  range: 75,
  cadence: CADENCE,
  burst: 24,
  burstPause: 1.6,
  pauseJitter: 0.6,
  pellets: 2,
  spread: 0.3,
  speedJitter: 40,
  projectile: "regime.flame",
};

export const FLAMER: UnitDef = {
  name: "Flamer",
  hw: 3,
  h: 15,
  hp: 4 * 1.6,
  team: TEAM_REGIME,
  score: 200,
  art: troopArt("jungle", "flamer"),
  weapon: "regime.flamethrower",
  ai: { think: machine(infantryAi({ range: 75, push: 46, want: 40, grenades: false })), every: 3 },
  move: { speed: 46, jump: 220 },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "death.trooper",
  corpse: 1.4,
  draw(game, i, x, y, sink) {
    // Mid-burst the cooldown is the cadence: the nozzle burns
    const { weapon, intent, unit } = game.c;
    if (unit.flags[i] & UNIT_DEAD || !intent.fire[i] || weapon.cd[i] > CADENCE) return;
    const flicker = 0.7 + game.rng.fx.next() * 0.5;
    sink.light(x + unit.facing[i] * 8, y - 9, 18, 0xff8a2a, flicker);
  },
  onDeath(game, id) {
    const i = indexOf(id);
    game.explode(game.core.pos.x[i], game.core.pos.y[i] - 8, { r: 22, ignite: 0.5 }, id, TEAM_REGIME);
  },
};

export function installFlamer(game: BattleGame): void {
  game.content.projectiles.register("regime.flame", REGIME_FLAME);
  game.content.weapons.register("regime.flamethrower", FLAMETHROWER);
  game.content.units.register("regime.flamer", FLAMER);
}
