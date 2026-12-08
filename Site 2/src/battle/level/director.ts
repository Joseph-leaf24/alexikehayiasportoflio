/**
 * The director: when something big happens (a blast of a nuke's or a heavy barrage's size, a dam going), the shot
 * cuts in on it: letterbox bars, the moment slowed, and the camera easing toward it for a few seconds before it
 * settles back on the squad. Not while a boss holds the camera, and at most once every 40 s.
 *
 * System: none (the "blast" event). Pass: none (the letterbox draws the bars).
 */
import type { BattleGame } from "../game/BattleGame";
import { LETTERBOX, LETTERBOX_TIME, letterbox } from "../render/letterbox";
import { SQUAD } from "../squad/squad";

const BIG = 56;
const COOLDOWN = 40;
const HOLD = 3;
/** When each game last cut in. */
const last = new WeakMap<BattleGame, number>();

/** Cut in on (x): a highlight, if the director is free to call one. */
export function highlight(game: BattleGame, x: number): void {
  const sq = game.world.tryRes(SQUAD);
  const lb = game.world.tryRes(LETTERBOX);
  if (!sq || !lb || !Number.isNaN(sq.focus)) return;
  if (game.now - (last.get(game) ?? -Infinity) < COOLDOWN || (lb.start >= 0 && game.now - lb.start < LETTERBOX_TIME))
    return;
  last.set(game, game.now);
  letterbox(game, "");
  sq.cut = x;
  game.at(HOLD, (g) => {
    const s = g.world.tryRes(SQUAD);
    if (s) s.cut = NaN;
  });
}

export function installDirector(game: BattleGame): void {
  game.world.events.on("blast", (e) => {
    if (e.r >= BIG) highlight(game, e.x);
  });
}
