/**
 * Breaching: a soldier stuck at a wall shoots a way through it, whatever it's made of (only the bedrock along the
 * world's floor, and water and lava, hold): a burst into the wall ahead that cuts a passage `DEPTH` columns deep, a
 * body and a jump high, from the feet up.
 */
import { indexOf, TILE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { TEAM_SQUAD } from "../game/teams";

/** Columns cut per burst. */
const DEPTH = 4;

/** Player `id` shoots a passage through the ground toward `dir` (±1). Returns the cells cut. */
export function breach(game: BattleGame, id: number, dir: number): number {
  const i = indexOf(id);
  const { pos, body } = game.core;
  const t = game.terrain;
  const x = pos.x[i],
    y = pos.y[i],
    h = body.h[i];
  // From the row the feet stand in (never the floor under them) up to a jump's headroom over the head
  const top = Math.floor((y - h - TILE - 1) / TILE);
  const bottom = Math.floor((y - 1) / TILE);
  const c0 = Math.floor((x + dir * body.hw[i]) / TILE);
  let cut = 0;
  for (let k = 0; k < DEPTH; k++) for (let r = top; r <= bottom; r++) if (t.damage(c0 + dir * k, r, 255)) cut++;
  // The burst: tracers into the rock, and a puff of dust and sparks where it bites
  const my = y - h * 0.6;
  const wd = game.content.weapons.get(game.c.weapon.def[i]);
  if (wd.projectile)
    for (let k = -1; k <= 1; k++) game.shoot(wd.projectile, x + dir * 4, my, dir * 420, k * 12, { owner: id });
  if (cut > 0)
    game.explode(
      x + dir * (body.hw[i] + DEPTH * TILE * 0.5),
      my,
      { r: 10, dig: 0, damage: 0, knock: 0 },
      id,
      TEAM_SQUAD
    );
  return cut;
}
