/**
 * The events director: on top of the steady spawns and the vehicle schedule, every 30-55 s of play (more often in
 * chaos mode) something happens, called out with a banner. It's dealt by weight from the events that suit the fight
 * (the Regime's vehicles and aircraft only when the Regime is fighting, the heaviest only from level 2), never one of
 * the last four, so a long run keeps changing:
 *
 * an air raid, an armoured column, an airborne assault across the whole view, an artillery barrage, a rocket barrage
 * (waves of rockets walking a carpet of blasts across the view), a gunship sweep,
 * a drone swarm, a counter-attack from behind, a Behemoth, a squad of giants, a convoy (and a train where the land is
 * flat), a battery dug in ahead, snipers along the ridges, an airship, or a massed assault.
 *
 * System: enemies.events (spawn, every 15 ticks).
 */
import { resource } from "@/engine";
import { FLOW } from "../flow";
import type { BattleGame } from "../game/BattleGame";
import { TEAM_REGIME } from "../game/teams";
import { lobAt } from "../physics/weapons";
import { factionOf } from "./factions";
import { makeGiant, spawnAirship, spawnBehemoth } from "./giants";
import type { FootKind } from "./roster";
import { airY, type ScheduleEntry } from "./schedule";

/** What the events need from the enemies feature. */
export interface EventKit {
  /** A foot soldier of the side fighting now at x, on the ground (`chuteY` NaN) or by parachute; its id, or 0. */
  troop(game: BattleGame, x: number, chuteY: number, kind?: FootKind): number;
  jet: ScheduleEntry;
  tank: ScheduleEntry;
  jeep: ScheduleEntry;
  truck: ScheduleEntry;
  heli: ScheduleEntry;
  drone: ScheduleEntry;
  artillery: ScheduleEntry;
  train: ScheduleEntry;
}

export interface BattleEvent {
  id: string;
  title: string;
  sub: string;
  weight: number;
  /** Only while the Regime is fighting (its vehicles and aircraft). */
  regime?: boolean;
  /** First level it can come on (default 1). */
  from?: number;
  /** Make it happen; false if it couldn't. */
  run(game: BattleGame, kit: EventKit): boolean;
}

/** The director's state: when the next event is due, and the last few. */
export class Events {
  next = 25;
  readonly recent: string[] = [];
  constructor(readonly kit: EventKit) {}
}

export const EVENTS = resource<Events>("enemies.events");

const SHELL_GRAVITY = 300;
const ROCKET_GRAVITY = 160;
/** How many of the last events can't come again yet. */
const MEMORY = 4;
const v = { vx: 0, vy: 0 };

/** `n` arrivals of a schedule entry, `gap` s apart, just past the view's right edge. */
function bring(game: BattleGame, e: ScheduleEntry, n: number, gap: number): void {
  for (let k = 0; k < n; k++)
    game.at(k * gap, (g) => {
      if (g.stats.enemies >= g.enemyCap) return;
      const cam = g.camera;
      const x = cam.right + 60 + (k % 2) * 30;
      const y = e.air ? airY(g, x, cam.top + 40 + (k % 3) * 16) : g.terrain.surfaceY(x, 0);
      if (e.spawn) e.spawn(g, x, y);
      else g.spawn(e.id, x, y, { facing: -1 });
    });
}

/** How many, scaled up in chaos mode. */
const many = (game: BattleGame, n: number) => Math.round(n * game.more(1.6));

const span = (game: BattleGame) => game.camera.viewW / game.camera.zoom;

export const EVENT_LIST: readonly BattleEvent[] = [
  {
    id: "airRaid",
    title: "Air raid",
    sub: "Bombers inbound",
    weight: 1,
    regime: true,
    run(game, kit) {
      bring(game, kit.jet, many(game, 3 + game.rng.spawn.int(3)), 0.9);
      return true;
    },
  },
  {
    id: "armour",
    title: "Armoured column",
    sub: "Tanks on the road",
    weight: 1,
    regime: true,
    run(game, kit) {
      bring(game, kit.tank, many(game, 2 + game.rng.spawn.int(2)), 1.8);
      bring(game, kit.jeep, many(game, 1 + game.rng.spawn.int(2)), 2.3);
      return true;
    },
  },
  {
    id: "airborne",
    title: "Airborne assault",
    sub: "Paratroopers over the field",
    weight: 1.1,
    run(game, kit) {
      const cam = game.camera;
      const r = game.rng.spawn;
      const n = many(game, 10 + r.int(9));
      for (let k = 0; k < n; k++) {
        const x = cam.left + 80 + r.next() * (span(game) + 60);
        kit.troop(game, x, cam.top - 30 - r.next() * 70, undefined);
      }
      return true;
    },
  },
  {
    id: "barrage",
    title: "Artillery barrage",
    sub: "Shells incoming",
    weight: 0.9,
    run(game) {
      const n = many(game, 14);
      for (let k = 0; k < n; k++)
        game.at(0.4 + k * (6 / n), (g) => {
          const cam = g.camera;
          const r = g.rng.fx;
          const tx = cam.left + 60 + r.next() * (span(g) - 60);
          const ty = g.terrain.surfaceY(tx, 0);
          const sx = tx + 40 + r.next() * 60,
            sy = cam.top - 40;
          lobAt(sx, sy, tx, ty, SHELL_GRAVITY, 160, v);
          g.shoot("regime.gun.shell", sx, sy, v.vx, v.vy, { team: TEAM_REGIME });
        });
      return true;
    },
  },
  {
    id: "rockets",
    title: "Rocket barrage",
    sub: "Launchers firing from the rear",
    weight: 0.9,
    run(game) {
      const waves = game.chaos ? 4 : 3;
      const per = many(game, 16);
      // The carpet walks across the view one strip a wave, from either side
      const rightward = game.rng.fx.chance(0.5);
      for (let w = 0; w < waves; w++) {
        const mid = (w + 0.5) / waves;
        const at = rightward ? mid : 1 - mid;
        for (let k = 0; k < per; k++)
          game.at(0.5 + w * 2.4 + k * (1.4 / per), (g) => {
            const cam = g.camera;
            const r = g.rng.fx;
            const tx = cam.left + span(g) * (at + (r.next() - 0.5) * 0.34);
            const ty = g.terrain.surfaceY(tx, 0);
            const sx = cam.right + 90 + r.next() * 200,
              sy = cam.top - 50 - r.next() * 50;
            lobAt(sx, sy, tx, ty, ROCKET_GRAVITY, 300, v);
            g.shoot("regime.barrage.rocket", sx, sy, v.vx, v.vy, { team: TEAM_REGIME });
          });
      }
      return true;
    },
  },
  {
    id: "gunships",
    title: "Gunship sweep",
    sub: "Rotors over the ridge",
    weight: 0.8,
    regime: true,
    run(game, kit) {
      bring(game, kit.heli, many(game, 2 + game.rng.spawn.int(2)), 1.5);
      return true;
    },
  },
  {
    id: "drones",
    title: "Drone swarm",
    sub: "Something's buzzing",
    weight: 0.7,
    regime: true,
    run(game, kit) {
      bring(game, kit.drone, many(game, 2), 2.5);
      return true;
    },
  },
  {
    id: "flank",
    title: "Counter-attack",
    sub: "Contact behind us",
    weight: 0.9,
    run(game, kit) {
      const r = game.rng.spawn;
      let x = game.camera.left - 30;
      for (let k = many(game, 6 + r.int(5)); k > 0; k--) {
        kit.troop(game, x, NaN);
        x -= 18 + r.next() * 22;
      }
      return true;
    },
  },
  {
    id: "behemoth",
    title: "Behemoth",
    sub: "Super-heavy armour",
    weight: 0.6,
    regime: true,
    from: 2,
    run(game) {
      let ok = spawnBehemoth(game, game.camera.right + 120) !== 0;
      if (game.chaos) ok = spawnBehemoth(game, game.camera.right + 300) !== 0 || ok;
      return ok;
    },
  },
  {
    id: "giants",
    title: "Giants",
    sub: "Elite heavy troops",
    weight: 0.8,
    run(game, kit) {
      const r = game.rng.spawn;
      let x = game.camera.right + 50;
      let n = 0;
      for (let k = many(game, 3 + r.int(2)); k > 0; k--) {
        const id = kit.troop(game, x, NaN);
        if (id) {
          makeGiant(game, id);
          n++;
        }
        x += 34 + r.next() * 40;
      }
      return n > 0;
    },
  },
  {
    id: "convoy",
    title: "Convoy",
    sub: "Supply trucks moving up",
    weight: 0.7,
    regime: true,
    run(game, kit) {
      bring(game, kit.truck, many(game, 3), 2.2);
      const x = game.camera.right + 60;
      kit.train.spawn?.(game, x, game.terrain.surfaceY(x, 0));
      return true;
    },
  },
  {
    id: "battery",
    title: "Gun battery",
    sub: "Artillery dug in ahead",
    weight: 0.7,
    regime: true,
    from: 2,
    run(game, kit) {
      const cam = game.camera;
      let n = 0;
      for (const dx of [80, 260]) {
        const x = cam.right + dx;
        n += kit.artillery.spawn?.(game, x, game.terrain.surfaceY(x, 0)) ?? 0;
      }
      return n > 0;
    },
  },
  {
    id: "snipers",
    title: "Snipers",
    sub: "Watch the ridges",
    weight: 0.6,
    regime: true,
    run(game, kit) {
      const cam = game.camera;
      let n = 0;
      for (let k = 0; k < 4; k++) n += kit.troop(game, cam.left + span(game) * (0.4 + k * 0.17), NaN, "sniper") ? 1 : 0;
      return n > 0;
    },
  },
  {
    id: "airship",
    title: "Airship",
    sub: "A bomber zeppelin overhead",
    weight: 0.6,
    regime: true,
    from: 2,
    run(game) {
      return spawnAirship(game, game.camera.right + 160) !== 0;
    },
  },
  {
    id: "massed",
    title: "Massed assault",
    sub: "Here they come",
    weight: 0.8,
    run(game, kit) {
      const r = game.rng.spawn;
      let x = game.camera.right + 40;
      for (let k = many(game, 12 + r.int(5)); k > 0; k--) {
        kit.troop(game, x, NaN);
        x += 22 + r.next() * 30;
      }
      return true;
    },
  },
];

/** The events that suit the fight now, less the last few. */
export function eligible(game: BattleGame, recent: readonly string[]): BattleEvent[] {
  const regime = factionOf(game) === "regime";
  return EVENT_LIST.filter((e) => (!e.regime || regime) && (e.from ?? 1) <= game.level.no && !recent.includes(e.id));
}

/** Deal and run the next event now (or the one `id` names); its id, or "" if none could come. */
export function runEvent(game: BattleGame, id?: string): string {
  const ev = game.world.res(EVENTS);
  const kit = ev.kit;
  const pool = id ? EVENT_LIST.filter((e) => e.id === id) : eligible(game, ev.recent);
  let x = game.rng.spawn.next() * pool.reduce((s, e) => s + e.weight, 0);
  for (const e of pool) {
    if ((x -= e.weight) >= 0) continue;
    if (!e.run(game, kit)) return "";
    ev.recent.push(e.id);
    if (ev.recent.length > MEMORY) ev.recent.shift();
    game.banner(e.title, e.sub, 0xffb84aff, { hold: 1.8, priority: 4 });
    game.world.events.dispatch("battleEvent", { id: e.id });
    return e.id;
  }
  return "";
}

declare module "@/engine/core/events" {
  interface WorldEvents {
    /** An event from the director came (`enemies/events.ts`). */
    battleEvent: { id: string };
  }
}

export function installEvents(game: BattleGame, kit: EventKit): void {
  game.world.setRes(EVENTS, new Events(kit));
  // Off where a test stages its own fight
  if (game.options.feature.enemies?.spawn === false) return;
  game.world.events.on("levelStart", () => {
    game.world.res(EVENTS).next = 22 + game.rng.spawn.next() * 12;
  });
  game.world.addSystem({
    name: "enemies.events",
    phase: "spawn",
    every: 15,
    run(w) {
      const ev = w.res(EVENTS);
      if ((w.tryRes(FLOW)?.phase ?? "play") !== "play" || game.level.t < ev.next) return;
      // One that couldn't come (no room, no ground) tries again shortly
      const ran = runEvent(game);
      ev.next = game.level.t + (ran ? (30 + game.rng.spawn.next() * 25) / game.more(1.5) : 3);
    },
  });
}
