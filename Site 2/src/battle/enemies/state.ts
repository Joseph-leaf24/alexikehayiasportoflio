/**
 * Per-unit scratch for the army's own machines (a dog's leap and bite cooldowns, a sniper's aim clock), kept in an
 * object component so it goes with the entity, instead of borrowing columns another system steps.
 */
import { resource, type ObjectComponent } from "@/engine";
import type { BattleGame } from "../game/BattleGame";

export interface UnitScratch {
  /** Cooldowns and clocks, seconds; each unit says which is which. */
  a: number;
  b: number;
  c: number;
  /** A counter (shots, hits, stage). */
  n: number;
  /** A remembered point. */
  x: number;
  y: number;
}

const SCRATCH = resource<ObjectComponent<UnitScratch>>("enemies.scratch");

export function installScratch(game: BattleGame): void {
  game.world.setRes(SCRATCH, game.world.defineObject<UnitScratch>("enemies.scratch"));
}

/** A unit's scratch, made on first use; while drawing, a blank one that isn't kept (drawing never changes state). */
export function scratch(game: BattleGame, id: number): UnitScratch {
  const comp = game.world.res(SCRATCH);
  let s = comp.get(id);
  if (!s) {
    s = { a: 0, b: 0, c: 0, n: 0, x: 0, y: 0 };
    if (!game.drawing) game.world.set(id, comp, s);
  }
  return s;
}
