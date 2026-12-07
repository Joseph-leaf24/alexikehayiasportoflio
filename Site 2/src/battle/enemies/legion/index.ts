/**
 * The Iron Legion: machines in gunmetal with red optics. Scuttlers, sentries dropped by parachute, arc troopers,
 * the hover tank on the vehicle schedule, and the Colossus as its boss. Registered with the enemies feature; the
 * faction resource (`../factions.ts`) decides which levels they fight.
 */
import type { BattleGame } from "../../game/BattleGame";
import { installArc } from "./arc";
import { installColossus } from "./colossus";
import { installHoverTank } from "./hovertank";
import { installScuttler } from "./scuttler";
import { installSentry } from "./sentry";

export { COLOSSUS_BOSS } from "./colossus";
export { HOVER_ENTRY } from "./hovertank";

export function installLegion(game: BattleGame): void {
  installScuttler(game);
  installSentry(game);
  installHoverTank(game);
  installArc(game);
  installColossus(game);
}
