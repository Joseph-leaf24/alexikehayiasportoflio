/** Which unit each foot-soldier kind spawns as (the themes' troop weights pick the kind). */
import type { Troop } from "../level/themes/types";

/** A foot soldier's kind: the themes' troops, plus the nests the level places. */
export type FootKind = Troop | "mg";

/** Troop kind → unit id; each infantry unit adds its kind. Kinds not here fight as troopers in their own uniform. */
export const ROSTER: Partial<Record<FootKind, string>> = {
  mook: "regime.trooper",
  dog: "regime.dog",
  heavy: "regime.heavy",
  rocket: "regime.rocket",
  sniper: "regime.sniper",
  shield: "regime.shield",
  flamer: "regime.flamer",
  grenadier: "regime.grenadier",
  mortar: "regime.mortar",
  mg: "regime.mg",
};
