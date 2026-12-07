/**
 * The grenadier (`enemyFire`'s grenadier branch, game.ts:4096-4110): it lobs a grenade every 2.6 s or so from up to
 * 210 px, over cover, landing within 12 px of its target.
 */
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { infantryAi } from "./infantry";

export const GRENADE_LAUNCHER: WeaponDef = {
  name: "Grenade launcher",
  range: 210,
  cadence: 2.6,
  pauseJitter: 0.38,
  projectile: "regime.grenade",
  lob: 150,
  // ± 12 px where it lands (a lob scatters by spread × 20 px either way)
  spread: 0.6,
  muzzleY: -12,
};

export const GRENADIER: UnitDef = {
  name: "Grenadier",
  hw: 3,
  h: 15,
  hp: 3 * 1.6,
  team: TEAM_REGIME,
  score: 150,
  art: troopArt("jungle", "grenadier"),
  weapon: "regime.grenade.launcher",
  ai: { think: machine(infantryAi({ range: 210, push: 26, sight: false, grenades: false })), every: 3 },
  move: { speed: 26, jump: 220 },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "death.trooper",
  corpse: 1.4,
};

export function installGrenadier(game: BattleGame): void {
  game.content.weapons.register("regime.grenade.launcher", GRENADE_LAUNCHER);
  game.content.units.register("regime.grenadier", GRENADIER);
}
