/**
 * The level loop: intensity waves set how many enemies the spawner keeps in the fight, each
 * 18-40 s and dealt at random (never the same twice running, the big pushes likelier as the level wears on); five to
 * seven minutes in comes the finale (an ICBM salvo, a nuke, a carpet of bombs or an artillery barrage, never the
 * same twice running), then the scene is blown up, the "Level complete" card shows and the next level carries straight
 * on from where the squad stands: the levels never end, each one harder (`difficulty.ts`). Each level's mission
 * (`missions.ts`) decides when: assault on the clock, the others once their goal is met (`completeMission`); a lost
 * mission ends in `failLevel`. In endless mode there are no finales, but the levels still count up on the clock.
 *
 * Systems: flow.clock (director).
 */
import { resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { ProjectileDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { LEVEL } from "../level";
import { hash } from "../level/noise";
import { SQUAD } from "../squad/squad";
import { b52Strike } from "../squad/bomber";
import { FACTION_LINES, factionOf } from "../enemies/factions";
import { installMissions } from "./missions";
import { installOrbital } from "./orbital";
import { installMayhem } from "./mayhem";
import { tierOf } from "./difficulty";

export { TIERS, tierOf } from "./difficulty";

interface FlowOptions {
  /** The first level's name, shown under its banner. */
  name?: string;
  /** Seconds into every level when its finale starts (default: 5 to 7 minutes, dealt each level). */
  finaleAfter?: number;
}

declare module "../game/options" {
  interface FeatureOptions {
    flow?: FlowOptions;
  }
}

/** The intensity waves: `k` scales how many enemies the spawner keeps in the fight. */
export const WAVES = [
  { name: "Lull", k: 0.5 },
  { name: "Skirmish", k: 1 },
  { name: "Assault", k: 1.8 },
  { name: "Onslaught", k: 3 },
] as const;
/** A level's length when the options don't set it: at least this many seconds, and up to `LEVEL_SPAN` more. */
const LEVEL_MIN = 300;
const LEVEL_SPAN = 120;

type Finale = "salvo" | "nuke" | "carpet" | "barrage";
export const FINALES: readonly Finale[] = ["salvo", "nuke", "carpet", "barrage"];
/** Banner, sub-line and the "Level complete" card's line for each ending. */
const FINALE_TEXT: Record<Finale, [string, string, string]> = {
  salvo: ["Missiles inbound", "Danger close", "Called in: ICBM salvo"],
  nuke: ["Nuke inbound", "B-52 on the bombing run", "Called in: a B-52 and one very big bomb"],
  carpet: ["Bombers overhead", "Carpet bombing", "Called in: a carpet of bombs"],
  barrage: ["Artillery barrage", "Incoming, incoming", "Called in: every gun in range"],
};
const CARD_TITLES = ["Level complete", "Mission accomplished", "Stronghold flattened"];
const RED = 0xff3b3bff;

class Flow {
  /** The wave in play, an index into `WAVES`, how long it's run and how long it lasts; waves dealt this level. */
  wave = 1;
  dealt = 0;
  waveT = 0;
  waveLen = 25;
  phase: "play" | "finale" | "clear" = "play";
  finale: Finale = "nuke";
  /** Endless (the site's switch): no finales; the levels still go up on the clock. */
  endless = false;
  /** Seconds into a level when the timed finale is due. */
  after = LEVEL_MIN + LEVEL_SPAN / 2;
  /** The options' fixed level length, or NaN to deal one each level. */
  fixed = NaN;
  /** Start the finale now, holds allowing, whatever the clock says (a mission done). */
  due = false;
  /** The spawner's strength while a mission sets it (a defence), else NaN for the waves'. */
  kOverride = NaN;
  /**
   * Holds on the timed finale, registered once at install by other features (a live boss, an unfinished mission): it
   * waits while any of them returns true.
   */
  readonly holds: ((game: BattleGame) => boolean)[] = [];
  /** How many enemies the spawner keeps, relative to normal. */
  get k(): number {
    if (this.phase !== "play") return 0;
    return Number.isNaN(this.kOverride) ? WAVES[this.wave].k : this.kOverride;
  }
  /** The wave in play ("" during a finale). */
  get waveName(): string {
    return this.phase === "play" ? WAVES[this.wave].name : "";
  }
}

export const FLOW = resource<Flow>("flow");

/** The finale warheads: a falling streak with a glow, exploding on whatever it hits. */
function warhead(r: number, art: string): ProjectileDef {
  return {
    art,
    speed: 260,
    life: 6,
    damage: 0,
    radius: 2,
    explode: { r, damage: 40, knock: 320 },
    look: { colors: [0xf2f4f8ff, 0xc8ced9ff, 0xc8ced9ff, 0xff9a2aff], spacing: 1 },
    glow: { color: 0xff9a2a, radius: 18, intensity: 1 },
  };
}

/**
 * Start level `no`: its clock, the waves from the top, the `levelStart` event and the "Level n" banner. `seamless`
 * (every level after the first): the squad fights on where it is rather than dropping in.
 */
export function startLevel(game: BattleGame, no: number, name: string, seamless = no > 1): void {
  const L = game.level;
  L.no = no;
  L.name = name;
  L.t = 0;
  const flow = game.world.tryRes(FLOW);
  if (flow) {
    Object.assign(flow, { wave: 1, dealt: 0, waveT: 0, waveLen: 25, phase: "play", due: false, kOverride: NaN });
    flow.after = Number.isFinite(flow.fixed) ? flow.fixed : LEVEL_MIN + roll(game, 0) * LEVEL_SPAN;
  }
  game.world.events.dispatch("levelStart", { no, name, time: 0, seamless });
  // The faction (dealt on levelStart) names itself under the level's name when it isn't the Regime; the title names
  // the level's difficulty tier
  const line = FACTION_LINES[factionOf(game)];
  game.banner(`Level ${no} · ${tierOf(no).name}`, line ? `${name} · ${line}` : name, 0xffffffff, {
    hold: 2.4,
    priority: 10,
  });
}

/** End the level in play: the `levelEnd` event, with how long it lasted. */
function endLevel(game: BattleGame): void {
  const L = game.level;
  game.world.events.dispatch("levelEnd", { no: L.no, name: L.name, time: L.t });
}

/**
 * The level's own dice: a hash of the seed, the level and `n`, so dealing waves, finales and the level's length takes
 * nothing from the random streams the fighting uses.
 */
const roll = (game: BattleGame, n: number) => hash(game.options.seed + 4441, game.level.no, n);

/** The next wave: any but this one, the lull likelier early and the big pushes later in the level. */
function nextWave(game: BattleGame, flow: Flow): number {
  const p = Math.min(1, game.level.t / flow.after);
  const weights = [0.6 - 0.3 * p, 1, 0.6 + 0.8 * p, 0.15 + 1.1 * p];
  weights[flow.wave] = 0;
  let x = roll(game, 10 + flow.dealt++) * weights.reduce((a, b) => a + b, 0);
  for (let k = 0; k < weights.length; k++) if ((x -= weights[k]) < 0) return k;
  return flow.wave === 1 ? 2 : 1;
}

/** The next finale: any kind but the last one. */
function nextFinale(game: BattleGame, last: Finale): Finale {
  const kinds = FINALES.filter((k) => k !== last);
  return kinds[Math.floor(roll(game, 1) * kinds.length)];
}

/** Start the level's finale now: hold the squad, warn, and send the warheads; the level ends after the last lands. */
export function startFinale(game: BattleGame, kind?: Finale): void {
  const flow = game.world.res(FLOW);
  if (flow.phase !== "play") return;
  flow.phase = "finale";
  flow.finale = kind ?? nextFinale(game, flow.finale);
  const sq = game.world.res(SQUAD);
  sq.holdAt = sq.advance + 60;
  const [title, sub] = FINALE_TEXT[flow.finale];
  game.banner(title, sub, RED, { hold: 2.2, priority: 20 });

  const r = game.rng.fx;
  const cam = game.camera;
  let landing = 0;
  /** Launch a warhead after `delay`, from high up and ahead (`lean` 0 straight down), at the ground near `tx`. */
  const send = (delay: number, tx: () => number, def: string, lean = 1) => {
    game.at(delay, (g) => {
      const x = tx();
      const y = g.terrain.surfaceY(x, 0);
      const sx = x + (160 + r.next() * 160) * lean;
      const sy = cam.top - 220;
      const d = Math.hypot(x - sx, y - sy);
      g.shoot(def, sx, sy, ((x - sx) / d) * 260, ((y - sy) / d) * 260, { team: TEAM_SQUAD });
    });
    landing = Math.max(landing, delay + (cam.viewH / cam.zoom + 400) / 260);
  };
  const ahead = () => sq.advance + 120 + r.next() * (cam.viewW / cam.zoom) * 0.6;
  const onSquad = () => sq.advance + (r.next() - 0.5) * 40;
  if (flow.finale === "salvo") {
    let t = 1.2;
    for (let k = 0; k < 7; k++, t += 0.3 + r.next() * 0.45) send(t, ahead, "flow.warhead");
    send(t + 0.2, onSquad, "flow.warhead");
    send(t + 0.5, onSquad, "flow.warhead");
  } else if (flow.finale === "carpet") {
    // A line of bombs walking back from far ahead over the squad, then a heavy one on it
    const span = cam.viewW / cam.zoom;
    for (let k = 0; k < 12; k++) {
      const at = sq.advance + span * 0.7 - k * span * 0.07;
      send(1 + k * 0.28, () => at + (r.next() - 0.5) * 16, "flow.warhead.small", 0.25);
    }
    send(4.8, onSquad, "flow.warhead", 0.25);
  } else if (flow.finale === "barrage") {
    // Shells falling all over the view, then two heavy ones
    const span = cam.viewW / cam.zoom;
    for (let k = 0; k < 22; k++)
      send(1 + k * 0.22, () => cam.left + 40 + r.next() * (span - 40), "flow.warhead.small", 0.6);
    send(6.1, onSquad, "flow.warhead", 0.6);
    send(6.4, ahead, "flow.warhead", 0.6);
  } else {
    // A B-52 comes over and drops the bomb a little way ahead; a heavy warhead follows it down on the squad's ground
    const at = b52Strike(game, sq.advance + 140 + r.next() * 80);
    send(at + 0.8, onSquad, "flow.warhead.big");
  }
  game.at(landing + 0.4, (g) => clearLevel(g));
}

/** After the last warhead: blow up the scene, show the "Level complete" card, then carry on into the next level. */
function clearLevel(game: BattleGame): void {
  const flow = game.world.res(FLOW);
  flow.phase = "clear";
  const cam = game.camera;
  const r = game.rng.fx;
  for (let k = 0; k < 14; k++)
    game.at(0.12 + k * 0.09, (g) => {
      const x = cam.left + (cam.right - cam.left) * (0.25 + r.next() * 0.75);
      g.explode(x, g.terrain.surfaceY(x, 0) - r.next() * 40, { r: 18 + r.next() * 18 }, 0, TEAM_SQUAD);
    });
  game.at(0.4, (g) => {
    const { unit } = g.c;
    const q = g.world.query(unit, g.core.team);
    const n = q.collect(true);
    for (let k = 0; k < n; k++) {
      const i = q.idx[k];
      if (g.core.team.id[i] !== TEAM_SQUAD) g.kill(g.world.idOf(i));
    }
  });
  game.shake(6);
  game.at(1.6, (g) => {
    endLevel(g);
    const title = CARD_TITLES[r.int(CARD_TITLES.length)];
    g.banner(title, FINALE_TEXT[flow.finale][2], 0xffffffff, { hold: 2.6, priority: 30 });
  });
  game.at(4.4, (g) => {
    g.world.res(SQUAD).holdAt = Infinity;
    startLevel(g, g.level.no + 1, g.world.res(LEVEL).biome.name);
  });
}

/** Endless mode's level change on the clock: no finale and no card, just the next level's banner. */
function nextLevel(game: BattleGame): void {
  endLevel(game);
  startLevel(game, game.level.no + 1, game.world.res(LEVEL).biome.name);
}

/** The mission is lost: a red "Mission failed" card, then the next level carries on (no warheads, no blasts). */
export function failLevel(game: BattleGame, why = "The objective was lost"): void {
  const flow = game.world.res(FLOW);
  if (flow.phase !== "play") return;
  flow.phase = "clear";
  game.world.res(SQUAD).holdAt = Infinity;
  game.at(0.6, (g) => {
    endLevel(g);
    g.banner("Mission failed", why, RED, { hold: 2.6, priority: 30 });
  });
  game.at(3.2, (g) => startLevel(g, g.level.no + 1, g.world.res(LEVEL).biome.name));
}

export function install(game: BattleGame): void {
  const opts = game.options.feature.flow ?? {};
  game.content.projectiles.register("flow.warhead", warhead(56, "ord.icbm"));
  game.content.projectiles.register("flow.warhead.small", warhead(36, "ord.bomb.big"));
  game.content.projectiles.register("flow.warhead.big", warhead(110, "ord.icbm.big"));
  const flow0 = new Flow();
  if (opts.finaleAfter !== undefined) flow0.fixed = flow0.after = opts.finaleAfter;
  game.world.setRes(FLOW, flow0);
  installMissions(game);
  installOrbital(game);
  installMayhem(game);
  game.world.addSystem({
    name: "flow.clock",
    phase: "director",
    order: -100,
    run(_w, dt) {
      game.level.t += dt;
      const flow = game.world.res(FLOW);
      if (flow.phase !== "play") return;
      if ((flow.waveT += dt) >= flow.waveLen) {
        flow.waveT = 0;
        flow.wave = nextWave(game, flow);
        flow.waveLen = 18 + roll(game, 5000 + flow.dealt) * 22;
        game.banner(WAVES[flow.wave].name, "", 0xc8ced9ff, { hold: 1.4, priority: 1 });
      }
      // A mission done early still leaves the level at least half its length (unless the options fix the length)
      const due = flow.due && (Number.isFinite(flow.fixed) || game.level.t >= flow.after * 0.5);
      if ((due || game.level.t >= flow.after) && !flow.holds.some((hold) => hold(game)))
        if (flow.endless) nextLevel(game);
        else startFinale(game);
    },
  });
  // The first level is named for whichever land was dealt for it
  game.onBoot(() =>
    startLevel(game, 1, game.options.feature.flow?.name ?? game.world.tryRes(LEVEL)?.biome.name ?? "Jungle landing")
  );
}
