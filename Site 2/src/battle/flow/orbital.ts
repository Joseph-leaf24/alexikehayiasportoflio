/**
 * The orbital strike: every 45–75 s of play (never in a finale), at the densest group of enemies in view (4 or more
 * within 60 px), a thin flickering targeting line runs from the top of the view to the ground for 1.2 s; then a
 * white-cyan beam stands there for 0.5 s with a deep blast (`r` 44), a shake, a flash and an "ORBITAL STRIKE" popup.
 * The ground glows where it hit for a second, and ash drifts down after.
 *
 * System: flow.orbital (weapons).
 */
import { indexOf, LEVEL_H, resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { EffectDef } from "../game/defs";
import { TAG_PROP } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { beam } from "../render/beams";
import { FLOW } from "./index";

const EVERY: readonly [number, number] = [45, 75];
/** A group: this many enemies within `GROUP` px of one of them. */
const MIN_GROUP = 4;
const GROUP = 60;
const AIM = 1.2;
const FIRE = 0.5;
/** How often the lines are renewed, s. */
const RENEW = 0.1;
const RETRY = 5;
const BLAST = 44;

export class Orbital {
  /** When the next strike looks for a group (`game.now`). */
  next = 0;
  phase: "idle" | "aim" | "fire" = "idle";
  /** Seconds into the phase, and until the lines are renewed. */
  t = 0;
  renew = 0;
  x = 0;
  /** The ground under the strike. */
  y = 0;
}

export const ORBITAL = resource<Orbital>("flow.orbital");

const ASH: EffectDef = {
  count: [8, 12],
  speed: [2, 10],
  angle: -Math.PI / 2,
  spread: 2.4,
  lift: 6,
  life: [1.6, 2.8],
  gravity: 6,
  drag: 0.6,
  size: [1, 1],
  colors: [0x8a8490c0, 0x5b5866c0, 0xc8c4ccb0],
  fade: true,
  jitter: 24,
};

const near: number[] = [];

/** The enemy in view with the most others within 60 px, if that makes a group of 4 or more; else 0. */
function densest(game: BattleGame): number {
  const cam = game.camera;
  const { pos } = game.core;
  const n = game.world.spatial.rect(cam.left, cam.top, cam.right, cam.bottom, hostileTo(TEAM_SQUAD), near);
  const pool: number[] = [];
  for (let k = 0; k < n; k++) {
    const id = near[k];
    if (game.fighting(id) && !((game.unitDef(id).tags ?? 0) & TAG_PROP)) pool.push(id);
  }
  let best = 0,
    most = MIN_GROUP - 1;
  for (const a of pool) {
    const ja = indexOf(a);
    let c = 1;
    for (const b of pool) {
      const jb = indexOf(b);
      if (b !== a && Math.hypot(pos.x[ja] - pos.x[jb], pos.y[ja] - pos.y[jb]) < GROUP) c++;
    }
    if (c > most) {
      most = c;
      best = a;
    }
  }
  return best;
}

function wait(game: BattleGame, o: Orbital): void {
  o.phase = "idle";
  // Chaos mode: three times as often
  o.next = game.now + (EVERY[0] + game.world.rng.get("orbital").next() * (EVERY[1] - EVERY[0])) / game.more(3);
}

function strike(game: BattleGame, o: Orbital): void {
  game.explode(o.x, o.y - 2, { r: BLAST, power: 6, dig: 0.9, damage: 30, knock: 300 }, 0, TEAM_SQUAD);
  game.shake(5);
  game.flash(o.x, o.y - 10, 90, 0xe8ffff, 2.2, 0.25);
  // The ground glows where it hit for a second
  game.flash(o.x, o.y - 2, 36, 0x5ff0e0, 1.2, 1);
  game.popup("ORBITAL STRIKE", o.x, o.y - 50, 0x9ff8f0ff);
}

export function installOrbital(game: BattleGame): void {
  game.content.effects.register("flow.ash", ASH);
  game.world.setRes(ORBITAL, new Orbital());
  game.world.events.on("levelStart", () => wait(game, game.world.res(ORBITAL)));
  game.world.events.on("originShift", (e) => (game.world.res(ORBITAL).x += e.dx));
  game.world.addSystem({
    name: "flow.orbital",
    phase: "weapons",
    run(w, dt) {
      const o = w.res(ORBITAL);
      const flow = w.res(FLOW);
      if (flow.phase !== "play") {
        if (o.phase !== "idle") wait(game, o);
        return;
      }
      const top = game.camera.top - 10;
      if (o.phase === "idle") {
        if (game.now < o.next) return;
        const id = densest(game);
        if (id === 0) {
          o.next = game.now + RETRY;
          return;
        }
        const i = indexOf(id);
        o.x = game.core.pos.x[i];
        const gy = game.terrain.surfaceY(o.x, top);
        o.y = gy >= LEVEL_H ? game.core.pos.y[i] : gy;
        Object.assign(o, { phase: "aim", t: 0, renew: 0 });
      }
      o.t += dt;
      if ((o.renew -= dt) <= 0) {
        o.renew = RENEW;
        if (o.phase === "aim") {
          // Thin and faint, flickering from one renewal to the next
          const a = 0x50 + Math.floor(game.rng.fx.next() * 0x60);
          beam(game, o.x, top, o.x, o.y, (0xff6a5a00 | a) >>> 0, 1, RENEW);
        } else {
          beam(game, o.x, top, o.x, o.y, 0x5ff0e0d0, 6, RENEW + 0.02);
          beam(game, o.x, top, o.x, o.y, 0xe8ffffff, 2, RENEW + 0.02);
        }
      }
      if (o.phase === "aim" && o.t >= AIM) {
        Object.assign(o, { phase: "fire", t: 0, renew: 0 });
        strike(game, o);
      } else if (o.phase === "fire" && o.t >= FIRE) {
        game.effect("flow.ash", o.x, o.y - 40);
        wait(game, o);
      }
    },
  });
}
