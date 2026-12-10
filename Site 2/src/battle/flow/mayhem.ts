/**
 * Mayhem: what the Chaos button lets loose on top of "more of everything". The moment it goes on, a "CHAOS UNLEASHED"
 * banner and a horde storming in; then, while the level is in play, a strike every 2–4 s, dealt by weight: carpet
 * bombing, rocket barrages, ICBMs, B-52 nukes, meteor showers, napalm runs, orbital lances, a laser from orbit,
 * hordes charging in, waves of paratroopers and the director's own battle events. Every strike is the squad's side
 * (it spares the squad) and lands ahead of it, mostly on the enemy. Nothing at all when chaos is off.
 *
 * System: flow.mayhem (weapons).
 */
import { resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { TEAM_SQUAD } from "../game/teams";
import { anyTroop } from "../enemies";
import { runEvent } from "../enemies/events";
import { LEVEL } from "../level";
import { SPECTACLE, startSpectacle } from "../level/spectacle";
import { lobAt } from "../physics/weapons";
import { beam } from "../render/beams";
import { b52Strike } from "../squad/bomber";
import { SQUAD } from "../squad/squad";
import { FLOW } from "./index";
import { ORBITAL } from "./orbital";

/** Seconds between strikes. */
const GAP: readonly [number, number] = [2, 4];
/** The fewest seconds between nukes of either kind. */
const NUKE_GAP = 14;

type Strike =
  | "carpet"
  | "rockets"
  | "icbm"
  | "b52"
  | "meteors"
  | "napalm"
  | "orbital"
  | "laser"
  | "horde"
  | "paradrop"
  | "event";

/** Weights; the air strikes need open sky. */
const STRIKES: readonly [Strike, number, boolean][] = [
  ["carpet", 3, true],
  ["rockets", 3, true],
  ["icbm", 2, true],
  ["b52", 1, true],
  ["meteors", 2, true],
  ["napalm", 2, true],
  ["orbital", 1.5, true],
  ["laser", 0.6, true],
  ["horde", 3, false],
  ["paradrop", 2, true],
  ["event", 1.5, false],
];

class Mayhem {
  /** Chaos as last seen, to catch it going on. */
  was = false;
  next = 0;
  lastNuke = -Infinity;
  strikes = 0;
  /** How far the world has slid (`originShift`) since the start: a strike's delayed blasts add what it slid since. */
  slid = 0;
}

export const MAYHEM = resource<Mayhem>("flow.mayhem");

const v = { vx: 0, vy: 0 };

/** The stretch ahead of the squad strikes fall on: from just past its front to the right edge of the view. */
function ahead(game: BattleGame): [number, number] {
  const cam = game.camera;
  const advance = game.world.tryRes(SQUAD)?.advance ?? cam.left;
  const from = Math.max(cam.left + 40, advance + 90);
  return [from, Math.max(from + 80, cam.right + 60)];
}

/** A warhead falling at the ground near x (`lean` how far ahead of it it comes from). */
function drop(game: BattleGame, def: string, x: number, lean = 0.5): void {
  const y = game.terrain.surfaceY(x, 0);
  const sx = x + (160 + game.rng.fx.next() * 160) * lean;
  const sy = game.camera.top - 220;
  const d = Math.hypot(x - sx, y - sy);
  game.shoot(def, sx, sy, ((x - sx) / d) * 260, ((y - sy) / d) * 260, { team: TEAM_SQUAD });
}

/** Still in play: hordes and paratroopers due after a level ends stay home. */
const playing = (game: BattleGame) => (game.world.tryRes(FLOW)?.phase ?? "play") === "play";

function run(game: BattleGame, m: Mayhem, kind: Strike): void {
  const r = game.world.rng.get("mayhem");
  const cam = game.camera;
  const [from, to] = ahead(game);
  const span = to - from;
  const slid0 = m.slid;
  /** x `f` of the way across the target stretch, where it is now (the world may have slid since the strike began). */
  const at = (f: number) => from + f * span + (m.slid - slid0);
  /** A world x taken now, where it is when a delayed blast goes off. */
  const still = (x: number) => x + (m.slid - slid0);
  const say = (text: string, x: number, color: number) => game.popup(text, x, cam.top + 40, color);
  switch (kind) {
    case "carpet": {
      // A line of bombs walking across the enemy, one way or the other
      const back = r.chance(0.5);
      for (let k = 0; k < 14; k++) {
        const f = (back ? 13 - k : k) / 13;
        game.at(0.4 + k * 0.16, (g) => drop(g, "flow.warhead.small", at(f) + (r.next() - 0.5) * 14, 0.2));
      }
      say("CARPET BOMBING", at(0.5), 0xffb84aff);
      break;
    }
    case "rockets": {
      // A wave of rockets arcing in from behind the squad
      for (let k = 0; k < 16; k++)
        game.at(0.2 + k * 0.07, (g) => {
          const tx = at(r.next());
          const ty = g.terrain.surfaceY(tx, 0);
          const sx = g.camera.left - 80 - r.next() * 160,
            sy = g.camera.top - 40 - r.next() * 60;
          lobAt(sx, sy, tx, ty, 160, 300, v);
          g.shoot("regime.barrage.rocket", sx, sy, v.vx, v.vy, { team: TEAM_SQUAD });
        });
      say("ROCKET BARRAGE", at(0.3), 0xffd060ff);
      break;
    }
    case "icbm": {
      m.lastNuke = game.now;
      const f = 0.35 + r.next() * 0.5;
      game.banner("ICBM INBOUND", "Brace for impact", 0xff5040ff, { hold: 1.4, priority: 6 });
      game.at(0.6, (g) => drop(g, "flow.warhead.big", at(f), 0.8));
      break;
    }
    case "b52":
      m.lastNuke = game.now;
      b52Strike(game, at(0.4 + r.next() * 0.4));
      break;
    case "meteors": {
      for (let k = 0; k < 10; k++)
        game.at(k * 0.22 + r.next() * 0.15, (g) => {
          const x = at(r.next());
          const y = g.terrain.surfaceY(x, Math.max(0, g.camera.top));
          if (y > g.camera.bottom + 40) return;
          beam(g, x - 70, g.camera.top - 10, x, y, 0xffb060, 3, 0.25);
          beam(g, x - 70, g.camera.top - 10, x, y, 0xfff0d0, 1, 0.25);
          g.at(0.2, () => {
            g.explode(x, y, { r: 15, damage: 30, dig: 0.9, power: 3, ignite: 0.5 }, 0, TEAM_SQUAD);
            g.flash(x, y - 6, 70, 0xffa050, 1.6, 0.2);
          });
        });
      say("METEOR SHOWER", at(0.5), 0xffa060ff);
      break;
    }
    case "napalm": {
      // A jet's run: a string of fire bombs that set the ground ablaze
      const x0 = at(r.next() * 0.4);
      for (let k = 0; k < 9; k++)
        game.at(0.3 + k * 0.1, (g) => {
          const x = still(x0 + k * 22);
          const y = g.terrain.surfaceY(x, Math.max(0, g.camera.top));
          if (y > g.camera.bottom + 40) return;
          g.explode(x, y, { r: 14, damage: 24, dig: 0.3, power: 2, ignite: 1 }, 0, TEAM_SQUAD);
          g.flash(x, y - 8, 60, 0xff7020, 1.8, 0.5);
        });
      say("NAPALM", x0 + 90, 0xff7a30ff);
      break;
    }
    case "orbital": {
      // Three lances in a row, on top of the usual orbital strike looking for its group
      const o = game.world.tryRes(ORBITAL);
      if (o?.phase === "idle") o.next = Math.min(o.next, game.now);
      for (let k = 0; k < 3; k++) {
        const x0 = at(0.2 + k * 0.3 + (r.next() - 0.5) * 0.1);
        game.at(k * 0.35, (g) => {
          const x = still(x0);
          const top = g.camera.top - 10;
          const y = g.terrain.surfaceY(x, Math.max(0, top));
          beam(g, x, top, x, y, 0xff6a5a, 1, 0.6);
          g.at(0.6, (h) => {
            beam(h, x, top, x, y, 0x5ff0e0, 7, 0.35);
            beam(h, x, top, x, y, 0xe8ffff, 2, 0.35);
            h.explode(x, y - 2, { r: 30, power: 5, dig: 0.9, damage: 30, knock: 260 }, 0, TEAM_SQUAD);
            h.flash(x, y - 10, 80, 0xe8ffff, 2, 0.25);
          });
        });
      }
      say("ORBITAL LANCE", at(0.5), 0x9ff8f0ff);
      break;
    }
    case "laser": {
      const sp = game.world.tryRes(SPECTACLE);
      if (!sp || sp.kind !== "none") return run(game, m, "rockets");
      startSpectacle(game, sp, "laser");
      sp.x0 = from;
      sp.x1 = Math.min(to, from + 200 + r.next() * 200);
      sp.tick = 0;
      break;
    }
    case "horde": {
      // A charge from the right edge, in a long ragged line
      if (game.stats.enemies >= game.enemyCap) return;
      const n = 12 + r.int(10);
      for (let k = 0; k < n; k++)
        game.at(k * 0.08, (g) => {
          if (playing(g) && g.stats.enemies < g.enemyCap)
            anyTroop(g, g.camera.right + 30 + k * 14 + r.next() * 10, NaN);
        });
      game.banner("HORDE INCOMING", "", 0xff6040ff, { hold: 1, priority: 3 });
      break;
    }
    case "paradrop": {
      if (game.stats.enemies >= game.enemyCap) return;
      const n = 8 + r.int(8);
      for (let k = 0; k < n; k++)
        game.at(k * 0.1, (g) => {
          if (playing(g) && g.stats.enemies < g.enemyCap) anyTroop(g, at(r.next()), g.camera.top - 30 - r.next() * 40);
        });
      say("PARATROOPERS", at(0.5), 0xffffffff);
      break;
    }
    case "event":
      if (runEvent(game) === "") run(game, m, "horde");
      break;
  }
  m.strikes++;
}

/** Deal the next strike by weight: nukes only when the last was a while ago, air strikes only under open sky. */
function deal(game: BattleGame, m: Mayhem): Strike {
  const roofed = game.world.tryRes(LEVEL)?.biome.ceiling ?? false;
  const nukeOk = game.now - m.lastNuke >= NUKE_GAP;
  const pool = STRIKES.filter(([k, , air]) => (!air || !roofed) && (nukeOk || (k !== "icbm" && k !== "b52")));
  let x = game.world.rng.get("mayhem").next() * pool.reduce((s, [, w]) => s + w, 0);
  for (const [k, w] of pool) if ((x -= w) < 0) return k;
  return "horde";
}

export function installMayhem(game: BattleGame): void {
  const m = game.world.setRes(MAYHEM, new Mayhem());
  game.world.events.on("originShift", (e) => (m.slid += e.dx));
  game.world.addSystem({
    name: "flow.mayhem",
    phase: "weapons",
    run(w) {
      if (!game.chaos) {
        m.was = false;
        return;
      }
      const inPlay = playing(game);
      if (!m.was) {
        m.was = true;
        game.banner("CHAOS UNLEASHED", "Everything, everywhere, all at once", 0xff4030ff, { hold: 2, priority: 12 });
        game.shake(6);
        m.next = game.now + 1.5;
        if (inPlay && game.now > 1.5) run(game, m, "horde");
      }
      if (!inPlay || game.now < m.next) return;
      const r = w.rng.get("mayhem");
      m.next = game.now + GAP[0] + r.next() * (GAP[1] - GAP[0]);
      run(game, m, deal(game, m));
    },
  });
}
