/**
 * The squad's arms: the 17 weapons (`WEAPONS`), the projectile guns in `guns.ts` and
 * the beams in `rays.ts`, plus the hand grenade thrown as each player's special. Player n starts with weapon n;
 * supply crates hand out the rest for a while.
 */
import { indexOf, resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { ProjectileDef } from "../game/defs";
import { playerArt } from "../art";
import { registerGuns } from "./guns";
import { installRays, registerRays } from "./rays";

/** Weapon ids by weapon number. */
export const ARSENAL = [
  "squad.rifle",
  "squad.shotgun",
  "squad.plasma",
  "squad.rockets",
  "squad.sniper",
  "squad.flamethrower",
  "squad.grenades",
  "squad.minigun",
  "squad.laser",
  "squad.tesla",
  "squad.pistols",
  "squad.crossbow",
  "squad.saws",
  "squad.mortar",
  "squad.pulse",
  "squad.deathray",
  "squad.prism",
] as const;

/** The hand grenade: bounces, then goes off after its fuse (BLAST_R 22). */
const GRENADE: ProjectileDef = {
  speed: 170,
  life: 1.1,
  damage: 0,
  gravity: 620,
  bounce: 0.45,
  fuse: true,
  radius: 1,
  explode: { r: 22, ignite: 0.4 },
  look: { colors: [0x3a5a2aff], size: 2, blink: 0xff3b3bff },
};

/** What the squad wears: combat kit, or black suits and shades (the VIP escort, `flow/escort.ts`). */
export const DRESS = resource<{ suits: boolean }>("squad.dress");

/** Put weapon `w` (its number, 0–16) in a unit's hands, starting a fresh burst; a player is drawn holding it. */
export function equip(game: BattleGame, id: number, w: number): void {
  const i = indexOf(id);
  const { weapon, player, unit } = game.c;
  weapon.def[i] = game.content.weapons.index(ARSENAL[w]);
  weapon.shots[i] = 0;
  const suits = game.world.tryRes(DRESS)?.suits ?? false;
  if (player.$.sparse[i] >= 0) unit.art[i] = game.art.index(playerArt(player.id[i], w, suits));
}

/** Dress the squad in suits or back in combat kit, each changing in a puff of smoke; true if anything changed. */
export function dress(game: BattleGame, players: readonly number[], suits: boolean): boolean {
  const d = game.world.tryRes(DRESS) ?? game.world.setRes(DRESS, { suits: false });
  if (d.suits === suits) return false;
  d.suits = suits;
  const { weapon, player, unit } = game.c;
  for (const id of players) {
    if (!game.world.alive(id)) continue;
    const i = indexOf(id);
    const def = weapon.def[i];
    const w = def ? Math.max(0, (ARSENAL as readonly string[]).indexOf(game.content.weapons.id(def))) : player.id[i];
    unit.art[i] = game.art.index(playerArt(player.id[i], w, suits));
    game.effect("impact.dust", game.core.pos.x[i], game.core.pos.y[i] - 6, { count: 0.6, rng: game.rng.sparkle });
  }
  return true;
}

export function installArms(game: BattleGame): void {
  registerGuns(game.content);
  registerRays(game.content);
  game.content.projectiles.register("squad.grenade", GRENADE);
  installRays(game);
}
