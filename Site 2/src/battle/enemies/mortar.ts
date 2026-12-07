/**
 * The mortar team (`enemyFire`'s mortar branch, game.ts:4064-4070): dug in, it shells the squad from up to 330 px, a
 * puff of smoke at each launch; 0.6 s before a shell lands a pale streak falls above the spot, the incoming whistle.
 */
import { PARTICLE_EMISSIVE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type EffectDef, type ProjectileDef, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { GRAVITY } from "../physics/locomotion";
import { lobAt } from "../physics/weapons";
import { infantryAi } from "./infantry";

const LOB = 150;
const SCATTER = 20;
const WARN = 0.6;

export const MORTAR_SHELL: ProjectileDef = {
  speed: LOB,
  life: 4,
  damage: 0,
  gravity: GRAVITY,
  radius: 1,
  explode: { r: 24 },
  look: { colors: [0x2a2a2aff], size: 2 },
};

/** The incoming whistle: a short fall of pale streaks. */
const WHISTLE: EffectDef = {
  count: [5, 7],
  speed: [110, 150],
  angle: Math.PI / 2,
  spread: 0.08,
  life: [0.25, 0.4],
  size: [1, 1],
  colors: [0xf4f0e0c0, 0xd8d4c8a0],
  fade: true,
  flags: PARTICLE_EMISSIVE,
};

const v = { vx: 0, vy: 0 };

export const MORTAR_TUBE: WeaponDef = {
  name: "Mortar",
  range: 330,
  cadence: 3.4,
  pauseJitter: 0.3,
  projectile: "regime.mortar.shell",
  lob: LOB,
  muzzleY: -8,
  muzzleFx: "muzzle.smoke",
  fire(game, shooter, gx, gy, ax, ay) {
    const tx = ax + (game.rng.combat.next() - 0.5) * 2 * SCATTER;
    lobAt(gx, gy, tx, ay, GRAVITY, LOB, v);
    if (!game.shoot("regime.mortar.shell", gx, gy, v.vx, v.vy, { owner: shooter })) return;
    // The same flight time `lobAt` used: the shell lands about then, there
    const t = Math.max(0.4, Math.min(1.6, Math.abs(tx - gx) / LOB));
    const ty = game.terrain.surfaceY(tx, ay - 30);
    game.at(Math.max(0, t - WARN), (g) => g.effect("enemies.whistle", tx, ty - 70));
  },
};

export const MORTAR: UnitDef = {
  name: "Mortar team",
  hw: 5,
  h: 10,
  hp: 3 * 1.6,
  team: TEAM_REGIME,
  score: 200,
  art: troopArt("jungle", "mortar"),
  weapon: "regime.mortar",
  ai: { think: machine(infantryAi({ range: 330, fixed: true, sight: false, grenades: false })), every: 3 },
  move: { speed: 14, jump: 0 },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "death.trooper",
  corpse: 1.4,
};

export function installMortar(game: BattleGame): void {
  const c = game.content;
  c.effects.register("enemies.whistle", WHISTLE);
  c.projectiles.register("regime.mortar.shell", MORTAR_SHELL);
  c.weapons.register("regime.mortar", MORTAR_TUBE);
  c.units.register("regime.mortar", MORTAR);
}
