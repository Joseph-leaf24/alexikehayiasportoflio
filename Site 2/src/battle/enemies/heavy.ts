/**
 * The heavy: a big trooper who lumbers forward firing long bursts (the old `heavy`: range 170, `ADV` 18, patrol 9,
 * `enemyFire`'s default burst). It shrugs off the first hit of each burst of damage it takes.
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { REGIME_RIFLE, infantryAi } from "./infantry";
import { scratch } from "./state";

/** Seconds of calm after which the next hit is shrugged off. */
const SHRUG_AFTER = 1.5;

export const HEAVY_RIFLE: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Heavy rifle",
  range: 170,
  cadence: 0.09,
  burst: 6,
  // 1.5 s × (0.8–1.3)
  burstPause: 1.2,
  pauseJitter: 0.625,
};

export const HEAVY: UnitDef = {
  name: "Heavy",
  hw: 5,
  h: 17,
  hp: 9 * 1.6,
  team: TEAM_REGIME,
  score: 300,
  art: troopArt("jungle", "heavy"),
  weapon: "regime.heavy.rifle",
  ai: { think: machine(infantryAi({ range: 170, push: 18, patrol: 9 })), every: 3 },
  move: { speed: 18, jump: 200 },
  tags: TAG_INFANTRY,
  deathFx: "death.trooper",
  corpse: 1.6,
  onHurt(game, id, dmg) {
    // a: when it was last hit; a fresh burst of damage glances off its armour once
    const s = scratch(game, id);
    const fresh = game.now - s.a > SHRUG_AFTER;
    s.a = game.now;
    if (!fresh || dmg >= 3) return dmg;
    const i = indexOf(id);
    game.effect("hit.spark", game.core.pos.x[i], game.core.pos.y[i] - 10);
    return 0;
  },
};

export function installHeavy(game: BattleGame): void {
  game.content.weapons.register("regime.heavy.rifle", HEAVY_RIFLE);
  game.content.units.register("regime.heavy", HEAVY);
  // Its bursts shake the view a little while it's on screen
  game.world.events.on("weaponFired", (e) => {
    if (e.weapon !== game.content.weapons.index("regime.heavy.rifle")) return;
    if (game.camera.inViewX(e.x, 0)) game.shake(0.5);
  });
}
