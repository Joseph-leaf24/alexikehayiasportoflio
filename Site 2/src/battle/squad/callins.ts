/**
 * The squad's call-ins: now and then one of them gets on the radio and calls in support from the rear on the enemy
 * ahead. Usually it's an artillery rocket barrage: three waves of rockets arcing in over the squad's heads and
 * walking across the target. Rarely, with the enemy massed well clear of the squad, it's a nuclear strike: a B-52
 * drops the bomb (`bomber.ts`). Squad blasts spare the squad. In chaos mode they come more often.
 *
 * System: squad.callins (weapons, every 8 ticks).
 */
import { indexOf, resource, type System } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { TAG_PROP } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { FLOW } from "../flow";
import { LEVEL } from "../level";
import { lobAt } from "../physics/weapons";
import { SQUAD, SQUAD_SIZE } from "./squad";
import { b52Strike, installBomber } from "./bomber";

/** Seconds between call-ins, and the first one's window into a level. */
const EVERY: readonly [number, number] = [34, 52];
const FIRST: readonly [number, number] = [18, 30];
/** The barrage: waves, rockets a wave, the time between waves, and the rockets' arc. */
const WAVES = 3;
const PER_WAVE = 10;
const WAVE_GAP = 1.6;
const ROCKET_GRAVITY = 160;
/** The nuke: the chance a call-in is one, and how far clear of every squad member the target must be. */
const NUKE_CHANCE = 0.22;
const NUKE_CLEAR = 240;
/** Target: the enemies within this reach ahead of the caller. */
const REACH = 520;

const near: number[] = [];

class CallIns {
  next = 0;
  nukes = 0;
}

const between = (game: BattleGame, [a, b]: readonly [number, number]) => a + game.rng.fx.next() * (b - a);
const v = { vx: 0, vy: 0 };

/** The middle of the enemy ahead of entity i: the mean x of the hostiles in reach, or 0 when there are none. */
function enemyAhead(game: BattleGame, i: number): number {
  const { pos } = game.core;
  const x0 = pos.x[i];
  let sum = 0,
    n = 0;
  const found = game.world.spatial.inRadius(x0 + REACH / 2, pos.y[i], REACH / 2, hostileTo(TEAM_SQUAD), near);
  for (let k = 0; k < found; k++) {
    const e = near[k];
    if (!game.fighting(e) || (game.unitDef(e).tags ?? 0) & TAG_PROP) continue;
    sum += pos.x[indexOf(e)];
    n++;
  }
  return n >= 3 ? sum / n : 0;
}

function barrage(game: BattleGame, tx0: number): void {
  for (let w = 0; w < WAVES; w++)
    for (let k = 0; k < PER_WAVE; k++)
      game.at(1.2 + w * WAVE_GAP + k * 0.09, (g) => {
        const r = g.rng.fx;
        const cam = g.camera;
        const tx = tx0 + (w - 1) * 50 + (r.next() - 0.5) * 90;
        const ty = g.terrain.surfaceY(tx, 0);
        // From the rear, over the squad's heads
        const sx = cam.left - 80 - r.next() * 160,
          sy = cam.top - 40 - r.next() * 60;
        lobAt(sx, sy, tx, ty, ROCKET_GRAVITY, 300, v);
        g.shoot("regime.barrage.rocket", sx, sy, v.vx, v.vy, { team: TEAM_SQUAD });
      });
}

function callInsSystem(game: BattleGame): System {
  return {
    name: "squad.callins",
    phase: "weapons",
    every: 8,
    run(w) {
      const c = w.res(CALLINS);
      if ((w.tryRes(FLOW)?.phase ?? "play") !== "play") return;
      if (c.next === 0) c.next = game.now + between(game, FIRST);
      if (game.now < c.next) return;
      // Nothing gets through a roof of rock: no call-ins underground
      if (w.tryRes(LEVEL)?.biome.ceiling) {
        c.next = game.now + 6;
        return;
      }
      const sq = w.res(SQUAD);
      const { pos } = game.core;
      // Whoever is furthest forward makes the call
      let caller = 0,
        front = -Infinity;
      for (let p = 0; p < SQUAD_SIZE; p++) {
        const id = sq.players[p];
        if (id === undefined || !game.fighting(id)) continue;
        if (pos.x[indexOf(id)] > front) {
          front = pos.x[indexOf(id)];
          caller = id;
        }
      }
      if (caller === 0) return;
      const i = indexOf(caller);
      const tx = enemyAhead(game, i);
      // Nobody worth the call yet: try again shortly
      if (tx === 0) {
        c.next = game.now + 4;
        return;
      }
      let clear = Infinity;
      for (let p = 0; p < SQUAD_SIZE; p++) {
        const id = sq.players[p];
        if (id !== undefined && game.world.alive(id)) clear = Math.min(clear, Math.abs(pos.x[indexOf(id)] - tx));
      }
      const r = game.rng.fx;
      const p = sq.players.indexOf(caller);
      const color = sq.colors[p] ?? 0xffffffff;
      if (clear > NUKE_CLEAR && c.nukes < (game.chaos ? 3 : 1) && r.chance(NUKE_CHANCE * game.more(1.5))) {
        c.nukes++;
        game.popup("NUKE INBOUND!", pos.x[i], pos.y[i] - 24, 0xffd060ff);
        b52Strike(game, tx, caller);
      } else {
        game.popup("ARTILLERY!", pos.x[i], pos.y[i] - 24, color);
        barrage(game, tx);
      }
      c.next = game.now + between(game, EVERY) / game.more(1.8);
    },
  };
}

const CALLINS = resource<CallIns>("squad.callins");

export function installCallIns(game: BattleGame): void {
  installBomber(game);
  game.world.setRes(CALLINS, new CallIns());
  game.world.addSystem(callInsSystem(game));
  game.world.events.on("levelStart", () => {
    const c = game.world.res(CALLINS);
    c.next = 0;
    c.nukes = 0;
  });
}
