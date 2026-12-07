/**
 * The level loop, after the old engine's: intensity waves set how many enemies the spawner keeps in the fight; a few
 * minutes in comes the finale (an ICBM salvo or a nuke, taking turns), then the scene is blown up, the screen whites
 * out, the "Level complete" card shows and the next level starts. Each level's mission (`missions.ts`) decides when:
 * assault on the clock, the others once their goal is met (`completeMission`); a lost mission ends in `failLevel`.
 *
 * Systems: flow.clock (director).
 */
import { resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { ProjectileDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { LEVEL } from "../level";
import { SQUAD } from "../squad/squad";
import { FACTION_LINES, factionOf } from "../enemies/factions";
import { installMissions } from "./missions";
import { installOrbital } from "./orbital";

export interface FlowOptions {
  /** The first level's name, shown under its banner. */
  name?: string;
  /** Seconds into a level when its finale starts (default 150). */
  finaleAfter?: number;
}

declare module "../game/options" {
  interface FeatureOptions {
    flow?: FlowOptions;
  }
}

/** The old intensity waves: `k` scales how many enemies the spawner keeps in the fight. */
export const WAVES = [
  { name: "Lull", k: 0.5 },
  { name: "Skirmish", k: 1 },
  { name: "Assault", k: 1.8 },
  { name: "Onslaught", k: 3 },
] as const;
/** The waves in order through a level: a build-up, a lull, a bigger push. */
const WAVE_ORDER = [1, 2, 0, 2, 3, 1, 3];
/** Seconds each wave lasts. */
const WAVE_SECONDS = 25;

type Finale = "salvo" | "nuke";
/** Banner, sub-line and the "Level complete" card's line for each ending (the old `FINALE_TEXT`). */
const FINALE_TEXT: Record<Finale, [string, string, string]> = {
  salvo: ["Missiles inbound", "Danger close", "Called in: ICBM salvo"],
  nuke: ["Nuke inbound", "Brace brace brace", "Called in: one very big warhead"],
};
const CARD_TITLES = ["Level complete", "Mission accomplished", "Stronghold flattened"];
const RED = 0xff3b3bff;

export class Flow {
  /** Index into `WAVE_ORDER`. */
  step = 0;
  waveT = 0;
  phase: "play" | "finale" | "clear" = "play";
  finale: Finale = "nuke";
  /** Endless (the site's switch): levels run on with no finale. */
  endless = false;
  /** Seconds into a level when the timed finale is due. */
  after = 150;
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
    return Number.isNaN(this.kOverride) ? WAVES[WAVE_ORDER[this.step]].k : this.kOverride;
  }
  /** The wave in play ("" during a finale). */
  get waveName(): string {
    return this.phase === "play" ? WAVES[WAVE_ORDER[this.step]].name : "";
  }
}

export const FLOW = resource<Flow>("flow");

/** The finale warheads: a falling streak with a glow, exploding on whatever it hits. */
function warhead(r: number): ProjectileDef {
  return {
    speed: 260,
    life: 6,
    damage: 0,
    radius: 2,
    explode: { r, damage: 40, knock: 320 },
    look: { colors: [0xf2f4f8ff, 0xc8ced9ff, 0xc8ced9ff, 0xff9a2aff], spacing: 1 },
    glow: { color: 0xff9a2a, radius: 18, intensity: 1 },
  };
}

/** Start level `no`: its clock, the waves from the top, the `levelStart` event and the "Level n" banner. */
export function startLevel(game: BattleGame, no: number, name: string): void {
  const L = game.level;
  L.no = no;
  L.name = name;
  L.t = 0;
  const flow = game.world.tryRes(FLOW);
  if (flow) Object.assign(flow, { step: 0, waveT: 0, phase: "play", due: false, kOverride: NaN });
  game.world.events.dispatch("levelStart", { no, name, time: 0 });
  // The faction (dealt on levelStart) names itself under the level's name when it isn't the Regime
  const line = FACTION_LINES[factionOf(game)];
  game.banner(`Level ${no}`, line ? `${name} · ${line}` : name, 0xffffffff, { hold: 2.4, priority: 10 });
}

/** End the level in play: the `levelEnd` event, with how long it lasted. */
export function endLevel(game: BattleGame): void {
  const L = game.level;
  game.world.events.dispatch("levelEnd", { no: L.no, name: L.name, time: L.t });
}

/** Start the level's finale now: hold the squad, warn, and send the warheads; the level ends after the last lands. */
export function startFinale(game: BattleGame, kind?: Finale): void {
  const flow = game.world.res(FLOW);
  if (flow.phase !== "play") return;
  flow.phase = "finale";
  flow.finale = kind ?? (flow.finale === "salvo" ? "nuke" : "salvo");
  const sq = game.world.res(SQUAD);
  sq.holdAt = sq.advance + 60;
  const [title, sub] = FINALE_TEXT[flow.finale];
  game.banner(title, sub, RED, { hold: 2.2, priority: 20 });

  const r = game.rng.fx;
  const cam = game.camera;
  let landing = 0;
  /** Launch a warhead after `delay`, from high up and ahead, at the ground near `tx`. */
  const send = (delay: number, tx: () => number, def: string) => {
    game.at(delay, (g) => {
      const x = tx();
      const y = g.terrain.surfaceY(x, 0);
      const sx = x + 160 + r.next() * 160;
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
  } else {
    send(1, ahead, "flow.warhead.small");
    send(1.6, ahead, "flow.warhead.small");
    send(2.8, onSquad, "flow.warhead.big");
  }
  game.at(landing + 0.4, (g) => clearLevel(g));
}

/** After the last warhead: blow up the scene, white out, show the "Level complete" card, then start the next level. */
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
  game.at(1.4, (g) => (g.screen.whiteTarget = 1));
  game.at(2.2, (g) => {
    endLevel(g);
    const title = CARD_TITLES[r.int(CARD_TITLES.length)];
    g.banner(title, FINALE_TEXT[flow.finale][2], 0xffffffff, { hold: 2.6, priority: 30 });
  });
  game.at(4.4, (g) => {
    g.screen.whiteTarget = 0;
    g.world.res(SQUAD).holdAt = Infinity;
    startLevel(g, g.level.no + 1, g.world.res(LEVEL).biome.name);
  });
}

/** The mission is lost: white out, a red "Mission failed" card, then the next level (no warheads, no blasts). */
export function failLevel(game: BattleGame, why = "The objective was lost"): void {
  const flow = game.world.res(FLOW);
  if (flow.phase !== "play") return;
  flow.phase = "clear";
  game.world.res(SQUAD).holdAt = Infinity;
  game.at(0.3, (g) => (g.screen.whiteTarget = 1));
  game.at(1.3, (g) => {
    // Under the white-out the field is cleared without a show
    const q = g.world.query(g.c.unit, g.core.team);
    const n = q.collect(true);
    for (let k = 0; k < n; k++) {
      const i = q.idx[k];
      if (g.core.team.id[i] !== TEAM_SQUAD) g.kill(g.world.idOf(i));
    }
    endLevel(g);
    g.banner("Mission failed", why, RED, { hold: 2.6, priority: 30 });
  });
  game.at(3.5, (g) => {
    g.screen.whiteTarget = 0;
    startLevel(g, g.level.no + 1, g.world.res(LEVEL).biome.name);
  });
}

export function install(game: BattleGame): void {
  const opts = game.options.feature.flow ?? {};
  const finaleAfter = opts.finaleAfter ?? 150;
  game.content.projectiles.register("flow.warhead", warhead(56));
  game.content.projectiles.register("flow.warhead.small", warhead(36));
  game.content.projectiles.register("flow.warhead.big", warhead(110));
  const flow0 = new Flow();
  flow0.after = finaleAfter;
  game.world.setRes(FLOW, flow0);
  installMissions(game);
  installOrbital(game);
  game.world.addSystem({
    name: "flow.clock",
    phase: "director",
    order: -100,
    run(_w, dt) {
      game.level.t += dt;
      const flow = game.world.res(FLOW);
      if (flow.phase !== "play") return;
      if ((flow.waveT += dt) >= WAVE_SECONDS) {
        flow.waveT = 0;
        flow.step = (flow.step + 1) % WAVE_ORDER.length;
        game.banner(WAVES[WAVE_ORDER[flow.step]].name, "", 0xc8ced9ff, { hold: 1.4, priority: 1 });
      }
      if (!flow.endless && (flow.due || game.level.t >= finaleAfter) && !flow.holds.some((hold) => hold(game)))
        startFinale(game);
    },
  });
  game.onBoot(() => startLevel(game, 1, game.options.feature.flow?.name ?? "Jungle landing"));
}
