/**
 * The boss director: a minute into most levels whose theme lists a boss, one arrives with a warning, and the squad
 * holds its ground until it's destroyed: a boss is never bypassed. If the fight drags on past 45 s, allied air
 * strikes wear it down, so it always falls. The finale waits while it lives. Destroyed, it goes up in a chain of
 * blasts with a banner. Each boss adds itself to `BOSSES`; a faction swaps the map. In chaos mode every level with a
 * boss brings it, half a minute in.
 *
 * System: bosses.director (director). Pass: bosses.bar (690).
 */
import { indexOf, resource, TILE } from "@/engine";
import { TEAM_SQUAD } from "../../game/teams";
import { FLOW } from "../../flow";
import type { BattleGame } from "../../game/BattleGame";
import type { BossKind } from "../../level/themes/types";
import { LEVEL } from "../../level";
import { letterbox } from "../../render/letterbox";
import { SQUAD } from "../../squad/squad";
import { bossBarPass } from "./bar";
import { factionOf, type Faction } from "../factions";
import { airY } from "../schedule";

export interface BossEntry {
  /** The unit's def id. */
  id: string;
  name: string;
  air: boolean;
}

/** The bosses a level can bring, by the themes' kind; each boss adds itself. */
type BossMap = Partial<Record<BossKind, BossEntry>>;

const ARRIVE_AT = 60;
const CHANCE = 0.8;
/** After this long in the fight, an air strike every `WEAR_EVERY` s takes `WEAR` of its full health. */
const WEAR_AFTER = 45;
const WEAR_EVERY = 2;
const WEAR = 0.05;

class Boss {
  /** The boss now (0 for none), when it came (`game.level.t`), and its name. */
  id = 0;
  since = 0;
  name = "";
  /** This level's boss came already (or won't). */
  done = false;
  /** When the next air strike wears it down (`game.now`). */
  wear = 0;
  /** Which bosses there are: the Regime's, by the themes' kinds. */
  map: BossMap = {};
  /** The other factions' bosses: one each. */
  factions: Partial<Record<Faction, BossEntry>> = {};
}

export const BOSS = resource<Boss>("enemies.boss");

/** The live boss, or 0. */
export function liveBoss(game: BattleGame): number {
  const b = game.world.tryRes(BOSS);
  return b && b.id !== 0 && game.fighting(b.id) ? b.id : 0;
}

/** Rock or street this far over the feet counts as being underground (a storey's roof doesn't). */
const COVER = 8 * TILE;

/** A good part of the squad in the fight is underground (or on the way down): something solid well over their heads. */
function underground(game: BattleGame): boolean {
  const sq = game.world.tryRes(SQUAD);
  if (!sq) return false;
  const { pos } = game.core;
  let n = 0,
    under = 0;
  for (const id of sq.players) {
    if (!game.fighting(id)) continue;
    const i = indexOf(id);
    n++;
    if (game.terrain.surfaceY(pos.x[i], 0) < pos.y[i] - COVER) under++;
  }
  return under > 0 && under * 4 >= n;
}

function release(game: BattleGame): void {
  const sq = game.world.tryRes(SQUAD);
  // A finale started meanwhile holds the squad itself: leave its hold be
  if (sq && (game.world.tryRes(FLOW)?.phase ?? "play") === "play") sq.holdAt = Infinity;
}

/** Bring this level's boss in now, if its theme has one registered. */
function spawnBoss(game: BattleGame, kind: BossKind): number {
  const e = game.world.res(BOSS).map[kind];
  return e ? spawnBossEntry(game, e) : 0;
}

/** Bring a boss in now, from its entry. */
function spawnBossEntry(game: BattleGame, e: BossEntry): number {
  const b = game.world.res(BOSS);
  const cam = game.camera;
  const x = cam.right + 40;
  const y = e.air ? airY(game, x, cam.top + 48) : game.terrain.surfaceY(x, 0);
  const id = game.spawn(e.id, x, y, { facing: -1, force: true });
  if (!id) return 0;
  b.id = id;
  b.since = game.level.t;
  b.name = e.name;
  // Its arrival: the letterbox with "WARNING" over its name, in place of a plain banner
  letterbox(game, e.name);
  game.shake(3);
  const sq = game.world.tryRes(SQUAD);
  if (sq) sq.holdAt = sq.advance + 40;
  return id;
}

/** A boss's end, from its def's `onDeath`: after `delay`, six blasts over a second across its body, a flash, the banner. */
export function bossDown(game: BattleGame, id: number, delay = 0): void {
  const b = game.world.res(BOSS);
  const i = indexOf(id);
  const def = game.unitDef(id);
  const x = game.core.pos.x[i],
    y = game.core.pos.y[i];
  for (let k = 0; k < 6; k++)
    game.at(delay + k / 6, (g) => {
      const r = g.rng.fx;
      g.explode(x + (r.next() - 0.5) * def.hw * 2, y - r.next() * def.h, { r: 16 + r.next() * 12 }, 0, 0);
    });
  const name = b.name || def.name;
  game.at(delay, (g) => {
    g.shake(5);
    g.flash(x, y - def.h / 2, 120, 0xffe8c0, 2, 0.4);
    g.banner(`${name} destroyed`, "", 0xffcc33ff, { hold: 2.2, priority: 20 });
  });
  if (b.id === id) {
    b.id = 0;
    release(game);
  }
}

/** An allied air strike on the boss: a blast that leaves the ground be, and a share of its full health gone. */
function wearDown(game: BattleGame, id: number): void {
  const i = indexOf(id);
  const { pos, health } = game.core;
  const def = game.unitDef(id);
  const x = pos.x[i],
    y = pos.y[i] - def.h / 2;
  game.explode(x, y, { r: 16, dig: 0, damage: 0, knock: 0 }, 0, TEAM_SQUAD);
  game.flash(x, y, 40, 0xffe8c0, 1.4, 0.15);
  // Straight off its health, past armour and weak points, so even the toughest falls in time
  health.hp[i] -= health.max[i] * WEAR;
  if (health.hp[i] <= 0) game.kill(id);
}

export function installBosses(
  game: BattleGame,
  map: BossMap,
  factions: Partial<Record<Faction, BossEntry>> = {}
): void {
  const b = new Boss();
  b.map = map;
  b.factions = factions;
  game.world.setRes(BOSS, b);
  game.world.events.on("levelStart", () => {
    const boss = game.world.res(BOSS);
    boss.id = 0;
    boss.done = false;
    release(game);
  });
  // The finale waits while a boss lives (the missions use the same hook); the flow installs after the enemies
  game.onBoot((g) => g.world.tryRes(FLOW)?.holds.push((g2) => liveBoss(g2) !== 0));
  game.frames.add(bossBarPass());
  game.world.addSystem({
    name: "bosses.director",
    phase: "director",
    run(w) {
      const boss = w.res(BOSS);
      const sq = w.tryRes(SQUAD);
      // The camera leans toward a live boss
      const live = liveBoss(game);
      if (sq) sq.focus = live !== 0 ? game.core.pos.x[indexOf(live)] : NaN;
      if (boss.id !== 0) {
        // Gone without its death chain (a level cleared out under it): the squad moves on
        if (!game.fighting(boss.id)) {
          boss.id = 0;
          release(game);
          return;
        }
        // The squad holds until it dies; a fight that drags on brings air strikes to wear it down
        if (game.level.t - boss.since > WEAR_AFTER / game.more(2) && game.now >= boss.wear) {
          boss.wear = game.now + WEAR_EVERY;
          wearDown(game, boss.id);
        }
        return;
      }
      const arrive = ARRIVE_AT / game.more(2);
      if (boss.done || game.level.t < arrive || (w.tryRes(FLOW)?.phase ?? "play") !== "play") return;
      // Not while the squad is down a metro or a tunnel: the boss comes in at the surface, and would wait up on the
      // street with the squad held below it; it comes once they're back out under the sky
      if (underground(game)) return;
      boss.done = true;
      // A faction's level brings its own boss
      const faction = factionOf(game);
      if (faction !== "regime") {
        const e = boss.factions[faction];
        if (e && game.rng.spawn.chance(game.chaos ? 1 : CHANCE)) spawnBossEntry(game, e);
        return;
      }
      const kinds = (w.tryRes(LEVEL)?.biome.bosses ?? []).filter((k) => boss.map[k] !== undefined);
      if (kinds.length === 0 || !game.rng.spawn.chance(game.chaos ? 1 : CHANCE)) return;
      spawnBoss(game, kinds[game.rng.spawn.int(kinds.length)]);
    },
  });
}
