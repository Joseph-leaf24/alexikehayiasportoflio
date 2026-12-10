/**
 * Missions: each level has one, announced on a card 2.6 s after the level banner, that decides how it ends. Assault
 * (level 1 always, then 40%) ends on the clock; sabotage, rescue and defend (20% each) hold the finale back
 * until their goal is met (`completeMission`), and a defence can be lost (`failLevel`). A mission still open at twice
 * the finale's time is lost too, so the scene never stalls. In town, half the assaults become a VIP escort instead.
 * Their objectives come in `sabotage.ts`, `rescue.ts`, `defend.ts` and `escort.ts`; the objective line at the top of
 * the view is drawn here.
 *
 * Pass: flow.objective (695, over the boss bar).
 */
import { resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { RenderPass } from "../render/extract";
import { TEXT_LAYER } from "../render/layers";
import { liveBoss } from "../enemies/bosses";
import { LEVEL } from "../level";
import { failLevel, FLOW } from "./index";
import { installDefend, placeDefend } from "./defend";
import { installRescue, placeRescue } from "./rescue";
import { installEscort, placeEscort } from "./escort";
import { installSabotage, placeSabotage } from "./sabotage";

export type MissionKind = "assault" | "sabotage" | "rescue" | "defend" | "escort";

/** The card's sub-line for each. */
export const GOALS: Record<MissionKind, string> = {
  assault: "Push to the stronghold",
  sabotage: "Destroy the 3 relay masts",
  rescue: "Free the 3 hostages",
  defend: "Hold the beacon for 45 seconds",
  escort: "See the VIP to the motorcade",
};

/** Seconds after the level banner when the card shows. */
const CARD_DELAY = 2.6;

export class Mission {
  kind: MissionKind = "assault";
  goal = GOALS.assault;
  done = false;
  failed = false;
  /** Objectives still to go (masts standing, hostages not yet out). */
  left = 0;
  /** World x of objectives still to place, nearest first: each is placed as the view nears it. */
  readonly places: number[] = [];
  /** The objectives' entities, in place order. */
  readonly ids: number[] = [];
  /** The objective line at the top of the view ("" for none), and whether it flashes. */
  line = "";
  flash = false;
}

export const MISSION = resource<Mission>("flow.mission");

/** Lands with streets enough for a motorcade. */
const URBAN = new Set(["city", "megacity", "suburbs", "hq", "village"]);

/** Level 1 is always an assault (and every level in endless play); after it 40/20/20/20. */
function choose(game: BattleGame): MissionKind {
  if (game.level.no <= 1 || game.world.tryRes(FLOW)?.endless) return "assault";
  // Its own stream, so the levels' terrain and spawns don't shift with it
  const r = game.world.rng.get("mission").next();
  // In town, part of the assaults become a VIP escort
  if (URBAN.has(game.world.tryRes(LEVEL)?.biome.key ?? "") && r >= 0.2 && r < 0.4) return "escort";
  return r < 0.4 ? "assault" : r < 0.6 ? "sabotage" : r < 0.8 ? "rescue" : "defend";
}

/** A fresh level: pick its mission, set out its objectives, and show the card after the level banner. */
function begin(game: BattleGame): void {
  const m = game.world.res(MISSION);
  const kind = choose(game);
  Object.assign(m, { kind, goal: GOALS[kind], done: false, failed: false, left: 0, line: "", flash: false });
  m.places.length = 0;
  m.ids.length = 0;
  if (kind === "sabotage") placeSabotage(game, m);
  else if (kind === "rescue") placeRescue(game, m);
  else if (kind === "defend") placeDefend(game, m);
  else if (kind === "escort") placeEscort(game, m);
  const no = game.level.no;
  game.at(CARD_DELAY, (g) => {
    if (g.level.no !== no) return;
    g.banner(`MISSION · ${kind.toUpperCase()}`, m.goal, 0xffffffff, { hold: 2.4, priority: 11 });
  });
}

/** The goal is met: the finale comes as soon as nothing else holds it back. */
export function completeMission(game: BattleGame): void {
  const m = game.world.res(MISSION);
  if (m.done || m.failed) return;
  m.done = true;
  m.line = "";
  const flow = game.world.res(FLOW);
  flow.due = true;
  flow.kOverride = Number.NaN;
}

/** The mission is lost: the "Mission failed" card, then the next level. */
export function loseMission(game: BattleGame, why?: string): void {
  const m = game.world.res(MISSION);
  if (m.done || m.failed) return;
  m.failed = true;
  m.line = "";
  failLevel(game, why);
}

function objectivePass(): RenderPass {
  return {
    name: "flow.objective",
    order: 695,
    draw(g, f, v) {
      const m = g.world.tryRes(MISSION);
      if (!m || m.line === "" || g.world.res(FLOW).phase !== "play") return;
      // In its last seconds a countdown flashes: off for a quarter of each half second
      if (m.flash && Math.floor(v.time * 4) % 2 === 1) return;
      // Under the boss's name and bar while one is in the fight
      const y = liveBoss(g) !== 0 ? 26 : 6;
      f.text.push(m.line, v.w / 2, y, m.flash ? 0xff5a4aff : 0xfff0c0ff, 1, 1, TEXT_LAYER.BANNERS);
    },
  };
}

export function installMissions(game: BattleGame): void {
  game.world.setRes(MISSION, new Mission());
  installSabotage(game);
  installRescue(game);
  installEscort(game);
  installDefend(game);
  const flow = game.world.res(FLOW);
  // The timed finale waits for any mission but an assault; one open too long is lost
  flow.holds.push((g) => {
    const m = g.world.res(MISSION);
    if (m.kind === "assault" || m.done) return false;
    if (g.level.t >= flow.after * 2) loseMission(g, "Out of time");
    return true;
  });
  game.world.events.on("levelStart", () => begin(game));
  game.world.events.on("originShift", (e) => {
    const m = game.world.res(MISSION);
    for (let k = 0; k < m.places.length; k++) m.places[k] += e.dx;
  });
  game.frames.add(objectivePass());
}
