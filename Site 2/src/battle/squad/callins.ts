/**
 * The squad's call-ins: now and then one of them gets on the radio and calls in support from the rear on the enemy
 * ahead. Usually it's an artillery rocket barrage: three waves of rockets arcing in over the squad's heads and
 * walking across the target. Rarely, with the enemy massed well clear of the squad, it's a nuclear strike: a warhead
 * streaks straight down, the whole view goes white, the blast rolls outward in rings, the ground is torn open in a
 * huge crater and a mushroom cloud climbs over it. Squad blasts spare the squad. In chaos mode they come more often.
 *
 * System: squad.callins (weapons, every 8 ticks).
 */
import { indexOf, PARTICLE_ADDITIVE, PARTICLE_EMISSIVE, resource, type System } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { TAG_PROP, type EffectDef, type ProjectileDef } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { FLOW } from "../flow";
import { lobAt } from "../physics/weapons";
import { SQUAD, SQUAD_SIZE } from "./squad";

/** Seconds between call-ins, and the first one's window into a level. */
const EVERY: readonly [number, number] = [34, 52];
const FIRST: readonly [number, number] = [18, 30];
/** The barrage: waves, rockets a wave, the time between waves, and the rockets' arc. */
const WAVES = 3;
const PER_WAVE = 10;
const WAVE_GAP = 1.6;
const ROCKET_GRAVITY = 160;
/** The nuke: the chance a call-in is one, how far clear of every squad member the target must be, the warhead's fall. */
const NUKE_CHANCE = 0.22;
const NUKE_CLEAR = 240;
const NUKE_FALL = 1.4;
/** Target: the enemies within this reach ahead of the caller. */
const REACH = 520;

const UP = -Math.PI / 2;

const EFFECTS: Readonly<Record<string, EffectDef>> = {
  /** The mushroom's cap: fire boiling up, then dark smoke. */
  "squad.nuke.cloud": {
    count: [6, 9],
    speed: [30, 70],
    angle: UP,
    spread: 1.2,
    life: [2.4, 4],
    gravity: -14,
    size: [5, 9],
    colors: [0xfff0b0ff, 0xff9a30ff, 0xc04a1aff, 0x4a3a36c0, 0x2a2628a0],
    ramp: true,
    fade: true,
  },
  /** The stem of dust and fire under it. */
  "squad.nuke.stem": {
    count: [3, 5],
    speed: [60, 110],
    angle: UP,
    spread: 0.2,
    life: [1, 1.6],
    gravity: -10,
    size: [3, 6],
    colors: [0xffd070ff, 0xa05030e0, 0x5a4a44a0],
    ramp: true,
    fade: true,
  },
  /** The base surge: dust rolling out along the ground. */
  "squad.nuke.surge": {
    count: [8, 12],
    speed: [80, 160],
    angle: 0,
    spread: Math.PI,
    life: [1.2, 2],
    gravity: 30,
    size: [3, 6],
    colors: [0xc8b090c0, 0x8a7a6aa0, 0x5a504860],
    ramp: true,
    fade: true,
  },
  /** Sparks off the warhead's tail on its way down. */
  "squad.nuke.trail": {
    count: 2,
    speed: [10, 30],
    angle: UP,
    spread: 0.6,
    life: [0.3, 0.6],
    size: [1, 2],
    colors: [0xffffffff, 0xffd060ff, 0xff7a20ff],
    ramp: true,
    flags: PARTICLE_EMISSIVE | PARTICLE_ADDITIVE,
  },
};

const NUKE_WARHEAD: ProjectileDef = {
  speed: 0,
  life: NUKE_FALL,
  damage: 0,
  radius: 2,
  trail: "enemies.smoke",
  trailRate: 50,
  look: { colors: [0xffffffff, 0xd8dce4ff, 0xff9a2aff], size: 3 },
  glow: { color: 0xffe0a0, radius: 22, intensity: 1 },
};

const near: number[] = [];

class CallIns {
  next = 0;
  nukes = 0;
}

const between = (game: BattleGame, [a, b]: readonly [number, number]) => a + game.rng.fx.next() * (b - a);
const v = { vx: 0, vy: 0 };

/** The middle of the enemy ahead of entity i: the mean x of the hostiles in reach, or 0 when there are none. */
function enemyAhead(game: BattleGame, i: number): number {
  const { pos } = game.core;
  const x0 = pos.x[i];
  let sum = 0,
    n = 0;
  const found = game.world.spatial.inRadius(x0 + REACH / 2, pos.y[i], REACH / 2, hostileTo(TEAM_SQUAD), near);
  for (let k = 0; k < found; k++) {
    const e = near[k];
    if (!game.fighting(e) || (game.unitDef(e).tags ?? 0) & TAG_PROP) continue;
    sum += pos.x[indexOf(e)];
    n++;
  }
  return n >= 3 ? sum / n : 0;
}

function barrage(game: BattleGame, tx0: number): void {
  for (let w = 0; w < WAVES; w++)
    for (let k = 0; k < PER_WAVE; k++)
      game.at(1.2 + w * WAVE_GAP + k * 0.09, (g) => {
        const r = g.rng.fx;
        const cam = g.camera;
        const tx = tx0 + (w - 1) * 50 + (r.next() - 0.5) * 90;
        const ty = g.terrain.surfaceY(tx, 0);
        // From the rear, over the squad's heads
        const sx = cam.left - 80 - r.next() * 160,
          sy = cam.top - 40 - r.next() * 60;
        lobAt(sx, sy, tx, ty, ROCKET_GRAVITY, 300, v);
        g.shoot("regime.barrage.rocket", sx, sy, v.vx, v.vy, { team: TEAM_SQUAD });
      });
}

function nuke(game: BattleGame, x: number, caller: number): void {
  game.banner("NUCLEAR STRIKE", "Get your heads down", 0xffd060ff);
  game.at(1.5, (g) => {
    const top = g.camera.top - 30;
    const gy = g.terrain.surfaceY(x, 0);
    const vy = (gy - top) / NUKE_FALL;
    g.shoot("squad.nuke", x, top, 0, vy, { team: TEAM_SQUAD });
    for (let k = 0; k < 10; k++)
      g.at(k * (NUKE_FALL / 10), (h) => h.effect("squad.nuke.trail", x, top + vy * k * (NUKE_FALL / 10)));
    g.at(NUKE_FALL, (h) => detonate(h, x, gy, caller));
  });
}

function detonate(game: BattleGame, x: number, gy: number, caller: number): void {
  const source = game.world.alive(caller) ? caller : 0;
  // The flash: everything white, then a long orange glow
  game.flash(x, gy - 40, 900, 0xfff8e0, 6, 0.5);
  game.flash(x, gy - 60, 500, 0xff9a40, 3, 2.5);
  game.shake(16);
  game.explode(x, gy - 8, { r: 64, damage: 160, dig: 1, power: 40, knock: 520, ignite: 0.7 }, source, TEAM_SQUAD);
  // The blast rolling outward in rings, tearing up the ground as it goes
  for (let k = 1; k <= 4; k++)
    game.at(k * 0.12, (g) => {
      for (const side of [-1, 1]) {
        const bx = x + side * k * 34;
        g.explode(
          bx,
          g.terrain.surfaceY(bx, 0) - 6,
          { r: 30, damage: 70, dig: 0.7, knock: 380, ignite: 0.4 },
          source,
          TEAM_SQUAD
        );
        g.effect("squad.nuke.surge", bx, g.terrain.surfaceY(bx, 0) - 4);
      }
    });
  // The mushroom: a stem climbing, the cap boiling up and spreading over it
  for (let k = 0; k < 28; k++)
    game.at(0.1 + k * 0.12, (g) => {
      const rise = Math.min(1, k / 18);
      g.effect("squad.nuke.stem", x + (g.rng.fx.next() - 0.5) * 10, gy - 10 - rise * 70);
      g.effect("squad.nuke.cloud", x + (g.rng.fx.next() - 0.5) * (20 + rise * 60), gy - 40 - rise * 110);
    });
}

function callInsSystem(game: BattleGame): System {
  return {
    name: "squad.callins",
    phase: "weapons",
    every: 8,
    run(w) {
      const c = w.res(CALLINS);
      if ((w.tryRes(FLOW)?.phase ?? "play") !== "play") return;
      if (c.next === 0) c.next = game.now + between(game, FIRST);
      if (game.now < c.next) return;
      const sq = w.res(SQUAD);
      const { pos } = game.core;
      // Whoever is furthest forward makes the call
      let caller = 0,
        front = -Infinity;
      for (let p = 0; p < SQUAD_SIZE; p++) {
        const id = sq.players[p];
        if (id === undefined || !game.fighting(id)) continue;
        if (pos.x[indexOf(id)] > front) {
          front = pos.x[indexOf(id)];
          caller = id;
        }
      }
      if (caller === 0) return;
      const i = indexOf(caller);
      const tx = enemyAhead(game, i);
      // Nobody worth the call yet: try again shortly
      if (tx === 0) {
        c.next = game.now + 4;
        return;
      }
      let clear = Infinity;
      for (let p = 0; p < SQUAD_SIZE; p++) {
        const id = sq.players[p];
        if (id !== undefined && game.world.alive(id)) clear = Math.min(clear, Math.abs(pos.x[indexOf(id)] - tx));
      }
      const r = game.rng.fx;
      const p = sq.players.indexOf(caller);
      const color = sq.colors[p] ?? 0xffffffff;
      if (clear > NUKE_CLEAR && c.nukes < (game.chaos ? 3 : 1) && r.chance(NUKE_CHANCE * game.more(1.5))) {
        c.nukes++;
        game.popup("NUKE INBOUND!", pos.x[i], pos.y[i] - 24, 0xffd060ff);
        nuke(game, tx, caller);
      } else {
        game.popup("ARTILLERY!", pos.x[i], pos.y[i] - 24, color);
        barrage(game, tx);
      }
      c.next = game.now + between(game, EVERY) / game.more(1.8);
    },
  };
}

const CALLINS = resource<CallIns>("squad.callins");

export function installCallIns(game: BattleGame): void {
  const content = game.content;
  for (const [id, def] of Object.entries(EFFECTS)) content.effects.register(id, def);
  content.projectiles.register("squad.nuke", NUKE_WARHEAD);
  game.world.setRes(CALLINS, new CallIns());
  game.world.addSystem(callInsSystem(game));
  game.world.events.on("levelStart", () => {
    const c = game.world.res(CALLINS);
    c.next = 0;
    c.nukes = 0;
  });
}
