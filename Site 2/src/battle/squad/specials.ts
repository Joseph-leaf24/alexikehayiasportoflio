/**
 * The squad's specials: each player fires a signature move now and then (PLAN.md's table: P1's Pipeline to P8's
 * Agents), on its own cooldown, with its name over their head. They come on top of the AI's grenades (`ai.ts`), not
 * instead of them. Effects that last (a turret, marks, a gravity well) are kept in the `SPECIALS` resource.
 *
 * System: squad.specials (weapons).
 */
import { indexOf, LEVEL_H, materials, resource, TILE, type System } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { TAG_PROP } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { FLOW } from "../flow";
import { SQUAD, SQUAD_SIZE } from "./squad";

/** Seconds between a player's specials (± `JITTER`), and the first one's window into a level. */
const COOLDOWN = 20;
const JITTER = 4;
const FIRST: readonly [number, number] = [6, 12];
/** The tag's height over the player's feet, px. */
const TAG_Y = 24;
/** Insight: how many, how far, how long, and the damage taken while marked. */
const MARK_MAX = 5;
const MARK_RANGE = 220;
const MARK_TIME = 6;
const MARK_BONUS = 1.5;

/** A special that lasts: which, whose, until when (`game.now`), and where it acts. */
export interface ActiveSpecial {
  kind: string;
  player: number;
  until: number;
  x: number;
  y: number;
  /** Entities it acts on (a turret, drones' targets), by kind. */
  ids: number[];
}

export class Specials {
  /** Seconds until each player's next special. */
  readonly cooldown: number[] = new Array<number>(SQUAD_SIZE).fill(0);
  readonly active: ActiveSpecial[] = [];
  /** Enemies P2 marked: entity → when the mark runs out (`game.now`). */
  readonly marks = new Map<number, number>();
}

export const SPECIALS = resource<Specials>("squad.specials");

/** A special: player `player` (entity `id`) fires it at its target. */
export type SpecialFn = (game: BattleGame, player: number, id: number, target: number) => void;

/** Each player's special, by player number (the tag is the name). */
export const SPECIAL_NAMES = [
  "PIPELINE",
  "INSIGHT",
  "CLUSTERING",
  "DEPLOY",
  "LOCK-ON",
  "PERSUADE",
  "EXPERIMENT",
  "AGENTS",
] as const;

/** P1's Pipeline: a sandbag barricade 2 cells wide and 3 high, 16 px ahead on the surface, only into empty cells. */
const pipeline: SpecialFn = (game, _p, id) => {
  const i = indexOf(id);
  const t = game.terrain;
  const f = game.c.unit.facing[i] || 1;
  const x = game.core.pos.x[i] + f * 16;
  // From a little above the player's head, so an overhang overhead doesn't count as the ground
  const from = game.core.pos.y[i] - 40;
  const col0 = Math.floor(x / TILE);
  for (let c = 0; c < 2; c++) {
    const col = col0 + c * f;
    const sy = t.surfaceY(col * TILE + TILE / 2, from);
    // Nothing to stand it on over a chasm
    if (sy >= LEVEL_H) continue;
    const ground = sy / TILE;
    for (let r = 1; r <= 3; r++) if (t.get(col, ground - r) === materials.AIR) t.set(col, ground - r, materials.SANDBAG);
  }
  const y = t.surfaceY(x, from);
  game.effect("impact.dust", x, y - 4);
};

/** P2's Insight: mark the 5 nearest enemies within 220 px for 6 s. */
const insight: SpecialFn = (game, _p, id) => {
  const i = indexOf(id);
  const marks = game.world.res(SPECIALS).marks;
  const { pos } = game.core;
  for (const e of nearest(game, pos.x[i], pos.y[i] - 8, MARK_RANGE, MARK_MAX)) marks.set(e, game.now + MARK_TIME);
};

/** Their functions, by player number; `null` for one not built. */
export const SPECIAL_FNS: (SpecialFn | null)[] = [pipeline, insight, null, null, null, null, null, null];

function between(game: BattleGame, lo: number, hi: number): number {
  return lo + game.rng.squad.next() * (hi - lo);
}

const near: number[] = [];

/** Up to `max` enemies still fighting within `r` px of (x, y), nearest first, that pass `ok`; props never count. */
export function nearest(
  game: BattleGame,
  x: number,
  y: number,
  r: number,
  max: number,
  ok?: (id: number) => boolean
): number[] {
  const { pos } = game.core;
  const n = game.world.spatial.inRadius(x, y, r, hostileTo(TEAM_SQUAD), near);
  const found: { id: number; d: number }[] = [];
  for (let k = 0; k < n; k++) {
    const id = near[k];
    if (!game.fighting(id) || (game.unitDef(id).tags ?? 0) & TAG_PROP || (ok && !ok(id))) continue;
    const j = indexOf(id);
    found.push({ id, d: Math.hypot(pos.x[j] - x, pos.y[j] - y) });
  }
  found.sort((a, b) => a.d - b.d);
  return found.slice(0, max).map((f) => f.id);
}

/** Damage taken × this: 1.5 while P2 has the unit marked (`physics/damage.ts`'s `hurt`), else 1. */
export function markBonus(game: BattleGame, id: number): number {
  const until = game.world.tryRes(SPECIALS)?.marks.get(id);
  return until !== undefined && until > game.now ? MARK_BONUS : 1;
}

/** A fresh level: every player's first special comes 6–12 s in, and nothing lasts over from the last one. */
function reset(game: BattleGame): void {
  const sp = game.world.res(SPECIALS);
  for (let p = 0; p < SQUAD_SIZE; p++) sp.cooldown[p] = between(game, FIRST[0], FIRST[1]);
  sp.active.length = 0;
  sp.marks.clear();
}

function specialsSystem(game: BattleGame): System {
  return {
    name: "squad.specials",
    phase: "weapons",
    run(w, dt) {
      const sp = w.res(SPECIALS);
      const sq = w.res(SQUAD);
      // Never during a finale: the scene is being blown up
      const playing = (w.tryRes(FLOW)?.phase ?? "play") === "play";
      const { intent } = game.c;
      const { pos } = game.core;
      for (const [e, until] of sp.marks) if (until <= game.now || !game.fighting(e)) sp.marks.delete(e);
      for (let p = 0; p < SQUAD_SIZE; p++) {
        if ((sp.cooldown[p] -= dt) > 0) continue;
        const fn = SPECIAL_FNS[p];
        const id = sq.players[p];
        if (!fn || !playing || id === undefined || !game.fighting(id)) continue;
        const i = indexOf(id);
        const target = intent.target[i];
        if (target === 0 || !game.fighting(target)) continue;
        game.popup(SPECIAL_NAMES[p], pos.x[i], pos.y[i] - TAG_Y, sq.colors[p]);
        fn(game, p, id, target);
        sp.cooldown[p] = between(game, COOLDOWN - JITTER, COOLDOWN + JITTER);
      }
    },
  };
}

export function installSpecials(game: BattleGame): void {
  game.world.setRes(SPECIALS, new Specials());
  game.world.addSystem(specialsSystem(game));
  game.world.events.on("levelStart", () => reset(game));
  game.world.events.on("originShift", (e) => {
    for (const a of game.world.res(SPECIALS).active) a.x += e.dx;
  });
}
