/**
 * The big ones.
 *
 * - Giants: now and then a foot soldier comes twice the size, with five times the health, a little slower and a
 *   little higher on its jumps (`makeGiant`); the events bring whole squads of them.
 * - The Behemoth: a super-heavy tank, a land battleship on eleven road wheels. It grinds forward at a walk until the
 *   squad is in range, lobs shells from its twin main guns and its rear turret, and rakes the ground with its roof MG.
 *   Destroyed, it goes up in a chain of blasts and a fireball.
 * - The airship: a bomber zeppelin drifting slowly over the battle from the right. It bombs whatever is under it,
 *   drops paratroopers and fires its gondola's gun. Shot down, it burns, sags and comes down in a fireball where it
 *   lands. Like the warships it isn't moved by locomotion; its machine sets where it is.
 */
import { BODY_GROUNDED, indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { UNIT_HIDDEN } from "../game/components";
import { TAG_ARMOURED, TAG_PROP, type AiMachine, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_NEUTRAL, TEAM_REGIME } from "../game/teams";
import {
  AIRSHIP_WRECK,
  BEHEMOTH_AIMS,
  BEHEMOTH_GUN,
  BEHEMOTH_REAR,
  BEHEMOTH_WRECK,
  registerGiantArt,
} from "../art/giants";
import { lobAt } from "../physics/weapons";
import { LAYER } from "../render/layers";
import { airY } from "./schedule";
import { scratch } from "./state";
import { TANK_MG } from "./tank";
import { leaveWreck, scanFor } from "./vehicle";

/** How much bigger a giant is drawn and stands. */
export const GIANT = 2;
const SHELL_GRAVITY = 300;
const SHELL_SPEED = 250;
/** px/s the airship drifts, and how far past the view's left edge it's gone for good. */
const DRIFT = 14;
const GONE = 320;

/** Make a foot soldier a giant: twice the size, five times the health, a little slower. Once only. */
export function makeGiant(game: BattleGame, id: number, s = GIANT): void {
  const i = indexOf(id);
  const { body, health } = game.core;
  const { unit, motor } = game.c;
  if (unit.scale[i] !== 1) return;
  unit.scale[i] = s;
  body.hw[i] *= s;
  body.h[i] *= s;
  health.max[i] *= 5;
  health.hp[i] = health.max[i];
  if (game.world.has(id, motor)) {
    motor.speed[i] *= 0.85;
    motor.jump[i] *= 1.25;
  }
}

const v = { vx: 0, vy: 0 };

export const BEHEMOTH_MG: WeaponDef = { ...TANK_MG, name: "Behemoth MG", range: 260, muzzleX: 6, muzzleY: -62 };

/** A shell lobbed from (gx, gy) at the target, with a muzzle flash and smoke. */
function shell(game: BattleGame, id: number, gx: number, gy: number, tgt: number, spread: number): void {
  const j = indexOf(tgt);
  const { pos } = game.core;
  lobAt(gx, gy, pos.x[j] + (game.rng.combat.next() - 0.5) * spread, pos.y[j], SHELL_GRAVITY, SHELL_SPEED, v);
  game.shoot("regime.gun.shell", gx, gy, v.vx, v.vy, { owner: id });
  game.flash(gx, gy, 30, 0xffb020, 1.6, 0.1);
  game.effect("enemies.puff", gx, gy);
}

const behemothAi: AiMachine = {
  initial: "roll",
  states: {
    roll: {
      run(game, id, i, dt) {
        const { intent, ai, unit } = game.c;
        const { pos, health } = game.core;
        const r = game.rng.combat;
        // a: the main guns' clock; b: the rear gun's; c: the main guns' aim
        const s = scratch(game, id);
        if ((ai.scanT[i] -= dt) <= 0) {
          ai.scanT[i] = 0.5;
          intent.target[i] = game.camera.inViewX(pos.x[i], 60) ? scanFor(game, i, 520, 320, false, 44) : 0;
        }
        let tgt = intent.target[i];
        if (tgt !== 0 && !game.fighting(tgt)) tgt = intent.target[i] = 0;
        const dx = tgt !== 0 ? pos.x[indexOf(tgt)] - pos.x[i] : 0;
        if (tgt !== 0) unit.facing[i] = dx >= 0 ? 1 : -1;
        const f = unit.facing[i];
        // Grind on toward the squad until it's in range
        intent.move[i] = tgt === 0 || Math.abs(dx) > 220 ? f : 0;
        intent.fire[i] = tgt !== 0 && Math.abs(dx) < 260 ? 1 : 0;
        if (game.rng.fx.chance(0.35)) game.effect("enemies.puff", pos.x[i] - f * 62, pos.y[i] - 56, { count: 0.5 });
        if (health.hp[i] < health.max[i] / 2 && game.rng.fx.chance(0.4))
          game.effect("enemies.smoke", pos.x[i] + (game.rng.fx.next() - 0.5) * 100, pos.y[i] - 30);
        if (tgt === 0) return;
        const j = indexOf(tgt);
        const gx = pos.x[i] + f * BEHEMOTH_GUN.x,
          gy = pos.y[i] + BEHEMOTH_GUN.y;
        lobAt(0, 0, Math.abs(pos.x[j] - gx), pos.y[j] - gy, SHELL_GRAVITY, SHELL_SPEED, v);
        s.c = Math.atan2(v.vy, v.vx);
        if ((s.a -= dt * game.more(2)) <= 0) {
          s.a = 2.6 + r.next() * 1.2;
          for (const dy of [0, 5]) {
            const tip = BEHEMOTH_GUN.len - dy;
            shell(game, id, gx + f * Math.cos(s.c) * tip, gy + dy + Math.sin(s.c) * tip, tgt, 40);
          }
          game.shake(3);
        }
        if ((s.b -= dt * game.more(2)) <= 0) {
          s.b = 3.4 + r.next() * 1.6;
          const { x, y, len, aim } = BEHEMOTH_REAR;
          shell(game, id, pos.x[i] + f * (x + Math.cos(aim) * len), pos.y[i] + y + Math.sin(aim) * len, tgt, 60);
        }
      },
    },
  },
};

/** The main guns' aim nearest where they're laid, × the track's frame. */
function behemothPose(game: BattleGame, i: number): number {
  const aim = scratch(game, game.world.idOf(i)).c;
  let best = 0;
  for (let k = 1; k < BEHEMOTH_AIMS.length; k++)
    if (Math.abs(BEHEMOTH_AIMS[k] - aim) < Math.abs(BEHEMOTH_AIMS[best] - aim)) best = k;
  return best * 2 + (Math.floor(game.c.unit.anim[i] * 0.5) & 1);
}

export const BEHEMOTH: UnitDef = {
  name: "Behemoth",
  hw: 70,
  h: 52,
  hp: 160 * 1.6,
  team: TEAM_REGIME,
  score: 6000,
  art: "vehicle.behemoth",
  pose: behemothPose,
  layer: LAYER.VEHICLES,
  weapon: "regime.behemoth.mg",
  ai: { think: machine(behemothAi), every: 2 },
  move: { speed: 12, jump: 0, climb: 0, stepUp: 2, swim: false, autoJump: false, ladders: false },
  tags: TAG_ARMOURED,
  armour: 0.6,
  corpse: 0.05,
  onDeath(game, id) {
    const i = indexOf(id);
    const x = game.core.pos.x[i],
      y = game.core.pos.y[i];
    for (let k = 0; k < 6; k++)
      game.at(k * 0.18, (g) => {
        const r = g.rng.fx;
        g.explode(x + (r.next() - 0.5) * 130, y - 10 - r.next() * 34, { r: 16 + r.next() * 10 }, 0, TEAM_NEUTRAL);
      });
    game.at(1.15, (g) => {
      g.explode(x, y - 26, { r: 52, damage: 40, ignite: 0.5 }, 0, TEAM_NEUTRAL);
      g.flash(x, y - 30, 180, 0xffa040, 2.4, 0.5);
      g.shake(9);
    });
    leaveWreck(game, id, BEHEMOTH_WRECK, 0, 14);
  },
};

export const AIRSHIP_MG: WeaponDef = { ...TANK_MG, name: "Airship gun", range: 300, muzzleX: 22, muzzleY: -2 };

/** Drops a paratrooper at (x, y); the enemies feature supplies it. */
type Drop = (game: BattleGame, x: number, y: number) => void;

function airshipAi(drop: Drop): AiMachine {
  return {
    initial: "fly",
    states: {
      fly: {
        enter(game, id, i) {
          // y: its altitude; x: its bob's phase; a: the bomb bay's clock; b: the next paratroopers
          const s = scratch(game, id);
          if (s.y === 0) s.y = game.core.pos.y[i];
          s.x = game.rng.ai.next() * 6;
          s.b = 3 + game.rng.ai.next() * 3;
          if (game.world.has(id, game.c.motor)) game.world.remove(id, game.c.motor);
        },
        run(game, id, i, dt) {
          const { intent, unit, ai } = game.c;
          const { pos, health, body } = game.core;
          const s = scratch(game, id);
          const cam = game.camera;
          const f = unit.facing[i];
          pos.x[i] += f * DRIFT * dt;
          pos.y[i] = s.y + Math.sin(game.now * 0.8 + s.x) * 2;
          unit.anim[i] += dt * 10;
          if (pos.x[i] < cam.left - GONE) {
            game.world.destroy(id);
            return;
          }
          if (health.hp[i] < health.max[i] / 2 && game.rng.fx.chance(0.4))
            game.effect("enemies.smoke", pos.x[i] + (game.rng.fx.next() - 0.5) * 140, pos.y[i] - 40);
          if ((ai.scanT[i] -= dt) <= 0) {
            ai.scanT[i] = 0.4;
            intent.target[i] = cam.inViewX(pos.x[i], 40) ? scanFor(game, i, 320, 520, false, 0) : 0;
          }
          let tgt = intent.target[i];
          if (tgt !== 0 && !game.fighting(tgt)) tgt = intent.target[i] = 0;
          intent.fire[i] = tgt !== 0 ? 1 : 0;
          intent.move[i] = 0;
          // Bombs on whatever is under it
          if (tgt !== 0) {
            const j = indexOf(tgt);
            const under = Math.abs(pos.x[j] - pos.x[i]) < 50 && (body.flags[j] & BODY_GROUNDED) !== 0;
            if (under && (s.a -= dt * game.more(2)) <= 0) {
              s.a = 0.6;
              game.shoot("regime.bomb", pos.x[i] + (game.rng.combat.next() - 0.5) * 16, pos.y[i] - 6, f * DRIFT, 40, {
                owner: id,
              });
            }
          }
          // Paratroopers out of the gondola now and then, while it's in view
          if ((s.b -= dt * game.more(1.5)) <= 0) {
            s.b = 7 + game.rng.ai.next() * 4;
            if (cam.inViewX(pos.x[i], -40) && game.stats.enemies < game.enemyCap)
              for (const dx of [-12, 12]) drop(game, pos.x[i] + dx, pos.y[i] + 4);
          }
        },
      },
    },
  };
}

/** The airship coming down: it sinks faster and faster, burning, and blows up where it lands. */
const fallAi: AiMachine = {
  initial: "fall",
  states: {
    fall: {
      enter(game, id) {
        if (game.world.has(id, game.c.motor)) game.world.remove(id, game.c.motor);
      },
      run(game, id, i, dt) {
        const { pos } = game.core;
        const s = scratch(game, id);
        s.a = Math.min(90, s.a + 40 * dt);
        pos.y[i] += s.a * dt;
        pos.x[i] += game.c.unit.facing[i] * DRIFT * 0.6 * dt;
        const r = game.rng.fx;
        if (r.chance(0.6))
          game.effect("enemies.fire", pos.x[i] + (r.next() - 0.5) * 150, pos.y[i] - 30 - r.next() * 20);
        if (r.chance(0.4)) game.effect("enemies.smoke", pos.x[i] + (r.next() - 0.5) * 120, pos.y[i] - 40);
        const ground = game.terrain.surfaceY(pos.x[i], pos.y[i] - 60);
        if (pos.y[i] < ground - 4 && pos.y[i] < game.camera.bottom + 200) return;
        for (const dx of [-60, 0, 60])
          game.explode(pos.x[i] + dx, pos.y[i] - 10, { r: dx === 0 ? 48 : 28, ignite: 0.5 }, 0, TEAM_NEUTRAL);
        game.flash(pos.x[i], pos.y[i] - 20, 200, 0xffa040, 2.6, 0.6);
        game.shake(8);
        game.world.destroy(id);
      },
    },
  },
};

export const AIRSHIP_FALL: UnitDef = {
  name: "Falling airship",
  hw: 60,
  h: 30,
  hp: 999,
  team: TEAM_NEUTRAL,
  art: "vehicle.airship",
  pose: () => AIRSHIP_WRECK,
  layer: LAYER.VEHICLES,
  ai: { think: machine(fallAi), every: 1 },
  move: { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false },
  tags: TAG_PROP,
};

function airshipDef(drop: Drop): UnitDef {
  return {
    name: "Airship",
    hw: 84,
    h: 58,
    hp: 120 * 1.6,
    team: TEAM_REGIME,
    score: 5000,
    art: "vehicle.airship",
    pose: (game, i) => Math.floor(game.c.unit.anim[i]) & 1,
    layer: LAYER.VEHICLES,
    weapon: "regime.airship.mg",
    ai: { think: machine(airshipAi(drop)), every: 2 },
    move: { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false },
    armour: 0.3,
    corpse: 0.05,
    onDeath(game, id) {
      const i = indexOf(id);
      const { pos } = game.core;
      const x = pos.x[i],
        y = pos.y[i];
      for (let k = 0; k < 7; k++)
        game.at(k * 0.14, (g) => {
          const r = g.rng.fx;
          g.explode(x + (r.next() - 0.5) * 170, y - 30 - r.next() * 24, { r: 12 + r.next() * 10 }, 0, TEAM_NEUTRAL);
        });
      // The burning hulk takes its place and comes down
      game.c.unit.flags[i] |= UNIT_HIDDEN;
      game.spawn("regime.airship.fall", x, y, { facing: game.c.unit.facing[i], force: true });
    },
  };
}

/** A Behemoth on the ground at x, or 0. */
export function spawnBehemoth(game: BattleGame, x: number): number {
  return game.spawn("regime.behemoth", x, game.terrain.surfaceY(x, 0), { facing: -1, force: true });
}

/** An airship at x, high over the view, or 0. */
export function spawnAirship(game: BattleGame, x: number): number {
  const id = game.spawn("regime.airship", x, airY(game, x, game.camera.top + 74), { facing: -1, force: true });
  if (id) {
    game.world.remove(id, game.c.motor);
    scratch(game, id).y = game.core.pos.y[indexOf(id)];
  }
  return id;
}

export function installGiants(game: BattleGame, drop: Drop): void {
  const c = game.content;
  registerGiantArt(c);
  c.weapons.register("regime.behemoth.mg", BEHEMOTH_MG);
  c.weapons.register("regime.airship.mg", AIRSHIP_MG);
  c.units.register("regime.behemoth", BEHEMOTH);
  c.units.register("regime.airship", airshipDef(drop));
  c.units.register("regime.airship.fall", AIRSHIP_FALL);
}
