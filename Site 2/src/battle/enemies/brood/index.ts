/**
 * The Brood: creatures in green and violet with glowing acid. Crawlers in packs, acid-spitting spitters,
 * burrowers that tunnel under the squad, armoured brutes that charge, and the Brood Queen as its boss; no vehicles.
 * Registered with the enemies feature; the faction resource (`../factions.ts`) decides which levels they fight.
 */
import type { BattleGame } from "../../game/BattleGame";
import { installBrute } from "./brute";
import { installBurrower } from "./burrower";
import { installCrawler } from "./crawler";
import { installBroodEffects } from "./palette";
import { installQueen } from "./queen";
import { installSpitter } from "./spitter";

export { QUEEN_BOSS } from "./queen";

export function installBrood(game: BattleGame): void {
  installBroodEffects(game);
  installCrawler(game);
  installSpitter(game);
  installBurrower(game);
  installBrute(game);
  installQueen(game);
}
