/**
 * Warships (the old `updateBattleship`, game.ts:5504-5560, and its death chain, game.ts:5877-5885): they float at
 * the waterline of the level's seas and harbours, rocking a little, and sail slowly back and forth from bank to bank,
 * keeping to the part of the sea in view. The battleship shells the squad with salvos from its turrets, rakes the
 * shore with its deck MG and throws up flak at anything flying. The aircraft carrier launches jets and helicopters
 * off its deck every few seconds (more often in chaos mode), with flak and an MG of its own. Destroyed, a ship goes
 * up stem to stern in a chain of blasts, then its magazine, and the burning hulk settles and sinks.
 *
 * Ships aren't moved by locomotion (their motor is taken off): their own machine sets where they are.
 */
import { BODY_GROUNDED, indexOf, materials as M, TILE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { UNIT_HIDDEN } from "../game/components";
import { TAG_ARMOURED, TAG_PROP, TAG_SHIP, type AiMachine, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_NEUTRAL, TEAM_REGIME } from "../game/teams";
import { BATTLESHIP_WRECK, CARRIER_WRECK, SHIP_AIMS, SHIP_FRAMES } from "../art/ships";
import { JETS } from "../art/vehicles";
import { lobAt } from "../physics/weapons";
import { LAYER } from "../render/layers";
import { TANK_MG } from "./tank";
import { scratch } from "./state";
import { scanFor } from "./vehicle";

const SHELL_GRAVITY = 300;
const FLAK_SPEED = 360;
/** px/s a hulk settles. */
const SINK = 6;
const HULK_LIFE = 8;

/** The top of the water at x, searching down from `y0`; NaN when there's none within a few rows. */
export function waterline(game: BattleGame, x: number, y0: number): number {
  const t = game.terrain;
  const r0 = Math.floor(y0 / TILE) - 3;
  for (let r = Math.max(0, r0); r < r0 + 9; r++) if (t.liquidAt(x, r * TILE + 1) === M.WATER) return r * TILE;
  return NaN;
}

export const SHIP_MG: WeaponDef = {
  ...TANK_MG,
  name: "Ship MG",
  range: 320,
  muzzleX: 30,
  muzzleY: -16,
};

interface ShipSpec {
  speed: number;
  /** Half its length, for the banks. */
  half: number;
  /** Where its flak mounts are, from the pivot facing right. */
  flak: readonly number[];
  flakY: number;
  /** Its main guns (battleship), or its deck's launches (carrier). */
  fire: (game: BattleGame, id: number, i: number, tgt: number, dt: number) => void;
}

const v = { vx: 0, vy: 0 };

/** Flak up at a flier from each mount. */
function flak(game: BattleGame, id: number, i: number, spec: ShipSpec, air: number): void {
  const { pos, body } = game.core;
  const f = game.c.unit.facing[i];
  const j = indexOf(air);
  for (const dx of spec.flak) {
    const gx = pos.x[i] + dx * f,
      gy = pos.y[i] + spec.flakY;
    const tx = pos.x[j] + (game.rng.combat.next() - 0.5) * 24,
      ty = pos.y[j] - body.h[j] / 2 + (game.rng.combat.next() - 0.5) * 24;
    const d = Math.hypot(tx - gx, ty - gy);
    const p = game.shoot("regime.gun.flak", gx, gy, ((tx - gx) / d) * FLAK_SPEED, ((ty - gy) / d) * FLAK_SPEED, {
      owner: id,
    });
    if (p) game.c.projectile.life[indexOf(p)] = d / FLAK_SPEED;
    game.flash(gx, gy, 12, 0xffe27a, 1, 0.06);
  }
}

function shipAi(spec: ShipSpec): AiMachine {
  return {
    initial: "sail",
    states: {
      sail: {
        enter(game, id, i) {
          // y: its waterline; a: its main guns' (or deck's) clock; b: the flak's; c: the turrets' aim; x: rocking phase
          const s = scratch(game, id);
          if (s.y === 0) s.y = game.core.pos.y[i];
          s.x = game.rng.ai.next() * 6;
          s.a = 1 + game.rng.ai.next() * 2;
          if (game.world.has(id, game.c.motor)) game.world.remove(id, game.c.motor);
        },
        run(game, id, i, dt) {
          const { intent, unit, ai } = game.c;
          const { pos, health } = game.core;
          const s = scratch(game, id);
          const cam = game.camera;
          // Sail on, turning at a bank, a pier, or the edge of the view
          let f = unit.facing[i];
          const bow = pos.x[i] + f * (spec.half + 8);
          const t = game.terrain;
          const blocked = t.liquidAt(bow, s.y + 6) !== M.WATER || t.overlapsSolid(bow, s.y - 2, 2, 8);
          if (blocked || (f > 0 && bow > cam.right - 20) || (f < 0 && bow < cam.left + 20)) {
            if (game.now >= s.n) {
              f = -f;
              unit.facing[i] = f;
              s.n = game.now + 3;
            }
          } else pos.x[i] += f * spec.speed * dt;
          pos.y[i] = s.y + 3 + Math.sin(game.now * 1.2 + s.x) * 0.8;
          unit.anim[i] += dt * 2;
          if (health.hp[i] < health.max[i] / 2 && game.rng.fx.chance(0.4))
            game.effect("enemies.smoke", pos.x[i] + (game.rng.fx.next() - 0.5) * spec.half, pos.y[i] - 16);
          // The funnel's smoke
          if (game.rng.fx.chance(0.3)) game.effect("enemies.puff", pos.x[i] + f * 14, pos.y[i] - 38, { count: 0.5 });
          if ((ai.scanT[i] -= dt) <= 0) {
            ai.scanT[i] = 0.4;
            intent.target[i] = cam.inViewX(pos.x[i], 60) ? scanFor(game, i, 560, 320, false, 14) : 0;
          }
          let tgt = intent.target[i];
          if (tgt !== 0 && !game.fighting(tgt)) tgt = intent.target[i] = 0;
          intent.fire[i] = tgt !== 0 ? 1 : 0;
          intent.move[i] = 0;
          if (tgt !== 0 && (game.core.body.flags[indexOf(tgt)] & BODY_GROUNDED) === 0 && (s.b -= dt) <= 0) {
            s.b = 0.5;
            flak(game, id, i, spec, tgt);
          }
          spec.fire(game, id, i, tgt, dt);
        },
      },
    },
  };
}

/** The battleship's salvo: a lobbed shell from each of two turrets. */
function salvo(game: BattleGame, id: number, i: number, tgt: number, dt: number): void {
  const s = scratch(game, id);
  if (tgt === 0) return;
  const { pos } = game.core;
  const j = indexOf(tgt);
  const f = game.c.unit.facing[i];
  const dx = Math.abs(pos.x[j] - pos.x[i]);
  lobAt(0, 0, dx, pos.y[j] - pos.y[i] + 14, SHELL_GRAVITY, 230, v);
  s.c = (pos.x[j] - pos.x[i]) * f >= 0 ? Math.atan2(v.vy, v.vx) : -1;
  if ((s.a -= dt * game.more(2)) > 0) return;
  s.a = 2.4 + game.rng.combat.next() * 1.4;
  for (const tx of [24, 36, -38]) {
    const gx = pos.x[i] + tx * f,
      gy = pos.y[i] - 16;
    lobAt(gx, gy, pos.x[j] + (game.rng.combat.next() - 0.5) * 50, pos.y[j], SHELL_GRAVITY, 230, v);
    game.shoot("regime.gun.shell", gx, gy, v.vx, v.vy, { owner: id });
    game.flash(gx, gy, 34, 0xffb020, 1.8, 0.1);
    game.effect("enemies.puff", gx, gy);
  }
  game.shake(2.5);
}

/** The carrier's deck: a jet or a helicopter off it, while the enemy budget allows. */
function launch(game: BattleGame, id: number, i: number, _tgt: number, dt: number): void {
  const s = scratch(game, id);
  if ((s.a -= dt * game.more(2)) > 0) return;
  s.a = 6 + game.rng.spawn.next() * 3;
  if (!game.camera.inViewX(game.core.pos.x[i], 0) || game.stats.enemies >= game.enemyCap) return;
  const { pos } = game.core;
  const f = game.c.unit.facing[i];
  const r = game.rng.spawn;
  const y = pos.y[i] - 24;
  if (r.chance(0.6)) {
    const jets = JETS.filter((k) => k === "fighter" || k === "attacker" || k === "rocketjet" || k === "bomber");
    const type = jets[r.int(jets.length)];
    game.spawn(`regime.jet.${type}`, pos.x[i] - f * 40, y, { facing: -1 });
    game.effect("enemies.puff", pos.x[i] - f * 40, y + 2, { vx: 40 });
  } else game.spawn("regime.heli", pos.x[i] + f * 62, y, { facing: -1 });
}

/** The battleship's frame: the radar's sweep × the turrets' aim nearest theirs. */
function battleshipPose(game: BattleGame, i: number): number {
  const s = scratch(game, game.world.idOf(i));
  let k = 0,
    best = Infinity;
  for (let a = 0; a < SHIP_AIMS.length; a++) {
    const d = Math.abs(SHIP_AIMS[a] - s.c);
    if (d < best) {
      best = d;
      k = a;
    }
  }
  return k * SHIP_FRAMES + (Math.floor(game.c.unit.anim[i]) % SHIP_FRAMES);
}

/** A ship's end: blasts from stem to stern, its magazine, then the hulk settles. */
function sinks(hulk: string, half: number, magazine: number) {
  return (game: BattleGame, id: number): void => {
    const i = indexOf(id);
    const x = game.core.pos.x[i],
      y = game.core.pos.y[i];
    const f = game.c.unit.facing[i];
    for (let k = 0; k < 9; k++)
      game.at(k * 0.16, (g) => {
        const r = g.rng.fx;
        g.explode(x + (r.next() - 0.5) * half * 1.6, y - 6 - r.next() * 24, { r: 14 + r.next() * 12 }, 0, 0);
      });
    game.at(1.6, (g) => {
      g.explode(x, y - 12, { r: magazine }, 0, 0);
      g.shake(6);
      g.flash(x, y - 20, 160, 0xffe8c0, 2.2, 0.4);
    });
    game.c.unit.flags[i] |= UNIT_HIDDEN;
    game.spawn(hulk, x, y, { facing: f, force: true });
  };
}

/** A sinking hulk: burning, settling under the water, then gone. */
function hulkDef(name: string, art: string, pose: number, hw: number): UnitDef {
  return {
    name,
    hw,
    h: 12,
    hp: 9999,
    team: TEAM_NEUTRAL,
    art,
    layer: LAYER.VEHICLES,
    pose: () => pose,
    tags: TAG_PROP,
    move: { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false },
    ai: {
      think(game, id, i, dt) {
        if (game.world.has(id, game.c.motor)) game.world.remove(id, game.c.motor);
        const { pos } = game.core;
        const r = game.rng.fx;
        const t = (game.c.ai.t[i] += dt);
        if (t > 1.6) pos.y[i] += SINK * dt;
        game.effect("enemies.fire", pos.x[i] + (r.next() - 0.5) * hw * 1.6, pos.y[i] - 10 - r.next() * 12);
        if (r.chance(0.5)) game.effect("enemies.puff", pos.x[i] + (r.next() - 0.5) * hw, pos.y[i] - 20);
        if (r.chance(0.2)) game.effect("splash", pos.x[i] + (r.next() - 0.5) * hw * 2, pos.y[i] - 3);
        if (t >= HULK_LIFE) game.world.destroy(id);
      },
      every: 3,
    },
  };
}

function shipDef(
  name: string,
  art: string,
  hp: number,
  score: number,
  hw: number,
  h: number,
  spec: ShipSpec,
  onDeath: (game: BattleGame, id: number) => void,
  pose: (game: BattleGame, i: number) => number
): UnitDef {
  return {
    name,
    hw,
    h,
    hp: hp * 1.6,
    team: TEAM_REGIME,
    score,
    art,
    pose,
    layer: LAYER.VEHICLES,
    weapon: "regime.ship.mg",
    ai: { think: machine(shipAi(spec)), every: 2 },
    move: { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false },
    tags: TAG_ARMOURED | TAG_SHIP,
    armour: 0.55,
    corpse: 0.05,
    onDeath,
  };
}

export const BATTLESHIP = shipDef(
  "Battleship",
  "vehicle.battleship",
  90,
  4000,
  52,
  24,
  { speed: 10, half: 56, flak: [-14, 14, 28], flakY: -16, fire: salvo },
  sinks("regime.battleship.hulk", 52, 46),
  battleshipPose
);

export const CARRIER = shipDef(
  "Aircraft carrier",
  "vehicle.carrier",
  130,
  5000,
  84,
  20,
  { speed: 7, half: 88, flak: [-84, 4, 84], flakY: -22, fire: launch },
  sinks("regime.carrier.hulk", 84, 56),
  (game, i) => Math.floor(game.c.unit.anim[i]) % SHIP_FRAMES
);

/** A level's ship spawn: at its sea's waterline, or nothing where it finds none. */
export function placeShip(game: BattleGame, def: string, x: number, y: number): number {
  const wl = waterline(game, x, y);
  if (Number.isNaN(wl)) return 0;
  const id = game.spawn(def, x, wl, { facing: -1, force: true });
  if (id) {
    game.world.remove(id, game.c.motor);
    scratch(game, id).y = wl;
  }
  return id;
}

export function installShips(game: BattleGame): void {
  const c = game.content;
  c.weapons.register("regime.ship.mg", SHIP_MG);
  c.units.register("regime.battleship", BATTLESHIP);
  c.units.register("regime.carrier", CARRIER);
  c.units.register("regime.battleship.hulk", hulkDef("Sinking battleship", "vehicle.battleship", BATTLESHIP_WRECK, 52));
  c.units.register("regime.carrier.hulk", hulkDef("Sinking carrier", "vehicle.carrier", CARRIER_WRECK, 84));
}
