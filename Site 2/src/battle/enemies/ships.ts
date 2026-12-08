/**
 * Warships: they float at
 * the waterline of the level's seas and harbours, rocking a little, and sail slowly back and forth from bank to bank,
 * keeping to the part of the sea in view. The missile submarine cruises submerged, then surfaces to ripple off homing
 * missiles and dives again. The battleship shells the squad with salvos from its turrets, rakes the
 * shore with its deck MG and throws up flak at anything flying. The aircraft carrier launches jets and helicopters
 * off its deck every few seconds (more often in chaos mode), with flak and an MG of its own. Destroyed, a ship goes
 * up stem to stern in a chain of blasts, then its magazine, and the burning hulk settles and sinks.
 *
 * Ships aren't moved by locomotion (their motor is taken off): their own machine sets where they are.
 */
import { BODY_GROUNDED, hash2, indexOf, materials as M, resource, TILE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { UNIT_HIDDEN } from "../game/components";
import { TAG_ARMOURED, TAG_PROP, TAG_SHIP, type AiMachine, type UnitDef, type WeaponDef } from "../game/defs";
import { TEAM_NEUTRAL, TEAM_REGIME } from "../game/teams";
import { BATTLESHIP_WRECK, CARRIER_WRECK, SHIP_AIMS, SHIP_FRAMES, SUB_OPEN, SUB_WRECK } from "../art/ships";
import { JETS } from "../art/vehicles";
import { lobAt } from "../physics/weapons";
import type { RenderPass } from "../render/extract";
import { LAYER } from "../render/layers";
import { homeMissile } from "./rocket";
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
  /** Its main guns (battleship), its deck's launches (carrier), or its missile tubes (submarine). */
  fire: (game: BattleGame, id: number, i: number, tgt: number, dt: number) => void;
  /** How far under the waterline it rides now, px (a submarine's dive); none for a surface ship. */
  depth?: (game: BattleGame, id: number) => number;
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
          pos.y[i] = s.y + 3 + Math.sin(game.now * 1.2 + s.x) * 0.8 + (spec.depth?.(game, id) ?? 0);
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

/**
 * A carrier's deck: the jet on the catapult now (its type, and when it started its roll), and its own clock for the
 * jets coming back aboard.
 */
interface Deck {
  jet: string;
  rolled: number;
  phase: number;
}
const DECKS = resource<Map<number, Deck>>("enemies.decks");
/** The flight deck, px over the carrier's waterline point, and the catapult's run, s. */
const DECK_Y = -19;
const ROLL = 1.3;
/** A recovery: in on the glide, the roll-out to the wires, parked, struck below on the lift; then a gap. */
const RECOVERY = 17;

function deckOf(game: BattleGame, id: number): Deck {
  const m = game.world.res(DECKS);
  let d = m.get(id);
  if (!d) {
    for (const k of m.keys()) if (!game.world.alive(k)) m.delete(k);
    // Its phase from its id, not a random draw: the draw pass may be first to ask for the deck
    d = { jet: "", rolled: -99, phase: hash2(id, 0x5d) * RECOVERY };
    m.set(id, d);
  }
  return d;
}

/**
 * The carrier's deck: a jet shot off the catapult (steam along the deck, its roll to the bow, then away on its
 * attack run) or a helicopter lifting off, while the enemy budget allows.
 */
function launch(game: BattleGame, id: number, i: number, _tgt: number, dt: number): void {
  const s = scratch(game, id);
  if ((s.a -= dt * game.more(2)) > 0) return;
  s.a = 6 + game.rng.spawn.next() * 3;
  if (!game.camera.inViewX(game.core.pos.x[i], 0) || game.stats.enemies >= game.enemyCap) return;
  const { pos } = game.core;
  const f = game.c.unit.facing[i];
  const r = game.rng.spawn;
  const y = pos.y[i] - 24;
  if (r.chance(0.65)) {
    const jets = JETS.filter((k) => k === "fighter" || k === "attacker" || k === "rocketjet" || k === "bomber");
    const type = jets[r.int(jets.length)];
    const deck = deckOf(game, id);
    deck.jet = type;
    deck.rolled = game.now;
    // Catapult steam boiling up along the deck as it goes
    for (let k = 0; k < 5; k++)
      game.at(k * 0.2, (g) => {
        if (!g.fighting(id)) return;
        const j = indexOf(id);
        g.effect("enemies.puff", g.core.pos.x[j] + g.c.unit.facing[j] * (-10 + k * 18), g.core.pos.y[j] + DECK_Y, {
          vx: -f * 20,
        });
      });
    // Off the bow: the real thing, on its run at the squad
    game.at(ROLL, (g) => {
      if (!g.fighting(id)) return;
      const j = indexOf(id);
      const bx = g.core.pos.x[j] + g.c.unit.facing[j] * 92;
      g.spawn(`regime.jet.${type}`, bx, g.core.pos.y[j] - 26, { facing: -1 });
      g.effect("enemies.puff", bx, g.core.pos.y[j] - 22, { vx: 40 });
    });
  } else game.spawn("regime.heli", pos.x[i] + f * 62, y, { facing: -1 });
}

/** Where a carrier's returning jet is, at u s into its recovery, relative to the carrier facing f; null when none. */
function recovery(u: number): [number, number, number] | null {
  // x along the deck from the middle (toward the bow is +), height over the deck, and pitch
  if (u < 4.5) {
    const q = u / 4.5;
    return [-330 + q * 262, (1 - q) * 110, 0.08];
  }
  if (u < 6.3) {
    const q = (u - 4.5) / 1.8;
    return [-68 + (1 - (1 - q) * (1 - q)) * 38, 0, 0.04 * (1 - q)];
  }
  if (u < 9) return [-30, 0, 0];
  if (u < 10.5) return [-30, -((u - 9) / 1.5) * 7, 0];
  return null;
}

/** The deck traffic over each carrier: the jet on its catapult roll, and jets landing back aboard. */
function deckPass(): RenderPass {
  let fighter = 0;
  return {
    name: "decks",
    order: 205,
    draw(g, f, v) {
      fighter ||= g.art.index("vehicle.jet.fighter");
      const decks = g.world.res(DECKS);
      for (const [id, deck] of decks) {
        if (!g.world.alive(id) || !g.fighting(id)) continue;
        const i = indexOf(id);
        const { pos } = g.core;
        if (g.c.unit.flags[i] & UNIT_HIDDEN || !g.camera.inViewX(pos.x[i], 200)) continue;
        const face = g.c.unit.facing[i];
        const dy = pos.y[i] + DECK_Y;
        const burner = Math.floor(v.time * 30) & 1;
        // On the catapult: accelerating to the bow, lifting off its end
        const into = g.now - deck.rolled;
        if (into >= 0 && into < ROLL && deck.jet) {
          const k = g.art.index(`vehicle.jet.${deck.jet}`);
          const q = into / ROLL;
          const fr = k ? g.art.frame(k, burner, face) : -1;
          if (fr >= 0)
            f.sprites.push(
              fr,
              pos.x[i] + face * (-10 + q * q * 102),
              dy - (q > 0.8 ? (q - 0.8) * 30 : 0),
              LAYER.VEHICLES,
              0,
              0xffffffff,
              1,
              -face * q * 0.12
            );
        }
        // Coming back aboard
        const r = recovery((((g.now + deck.phase) % RECOVERY) + RECOVERY) % RECOVERY);
        if (r && fighter) {
          const fr = g.art.frame(fighter, r[1] > 0 ? burner : 0, face);
          if (fr >= 0) {
            const tint = r[1] < 0 ? 0xc0c4ccff : 0xffffffff;
            f.sprites.push(
              fr,
              pos.x[i] + face * r[0],
              dy - Math.max(0, r[1]) - Math.min(0, r[1]),
              LAYER.VEHICLES,
              0,
              tint,
              1,
              -face * r[2]
            );
            if (g.sky.night > 0.3 && r[1] > 0 && f.lights.count < g.budgets.maxLights >> 1)
              f.lights.push(pos.x[i] + face * (r[0] + 10), dy - r[1], 20, 0xfff0c8, 0.7);
          }
        }
      }
    },
  };
}

/** A submarine's dive cycle: submerged, coming up, its hatches open and firing, going back down. */
interface Dive {
  phase: "deep" | "rise" | "fire" | "dive";
  /** Seconds left in this phase. */
  t: number;
  /** Missiles left in this ripple. */
  shots: number;
  /** px under the waterline now. */
  depth: number;
}
const DIVES = resource<Map<number, Dive>>("enemies.dives");
/** How deep it cruises: deep enough to hide the sail. */
const SUB_DEPTH = 30;
const SUB_RISE = 2.2;

function diveOf(game: BattleGame, id: number): Dive {
  const m = game.world.res(DIVES);
  let d = m.get(id);
  if (!d) {
    for (const k of m.keys()) if (!game.world.alive(k)) m.delete(k);
    d = { phase: "deep", t: 3 + game.rng.ai.next() * 5, shots: 0, depth: SUB_DEPTH };
    m.set(id, d);
  }
  return d;
}

/**
 * The submarine's tubes: it cruises unseen under the waves, then with a target in view comes up, opens its hatches
 * and ripples off a salvo of homing missiles that burst out of the water and arc onto the squad, then dives again.
 */
function subLaunch(game: BattleGame, id: number, i: number, tgt: number, dt: number): void {
  const d = diveOf(game, id);
  const { pos } = game.core;
  const r = game.rng.combat;
  d.t -= dt * (d.phase === "deep" ? game.more(1.6) : 1);
  if (d.phase === "deep") {
    d.depth = SUB_DEPTH;
    // Bubbles over it now and then, the only sign it's there
    if (game.rng.fx.chance(0.08))
      game.effect("splash", pos.x[i] + (game.rng.fx.next() - 0.5) * 60, pos.y[i] - d.depth - 2);
    if (d.t <= 0 && tgt !== 0) {
      d.phase = "rise";
      d.t = SUB_RISE;
    }
  } else if (d.phase === "rise") {
    d.depth = SUB_DEPTH * Math.max(0, d.t / SUB_RISE);
    if (game.rng.fx.chance(0.5)) game.effect("splash", pos.x[i] + (r.next() - 0.5) * 70, pos.y[i] - d.depth - 2);
    if (d.t <= 0) {
      d.phase = "fire";
      d.shots = Math.round(4 * game.more(1.5));
      d.t = 0.6;
    }
  } else if (d.phase === "fire") {
    d.depth = 0;
    if (d.t <= 0) {
      if (d.shots > 0 && tgt !== 0) {
        d.shots--;
        d.t = 0.35;
        const j = indexOf(tgt);
        const f = game.c.unit.facing[i];
        const gx = pos.x[i] + f * (-22 + (d.shots % 4) * 6),
          gy = pos.y[i] - 8;
        const p = game.shoot("regime.missile", gx, gy, f * 20, -190, { owner: id });
        if (p) homeMissile(game, p, pos.x[j] + (r.next() - 0.5) * 40, pos.y[j]);
        game.flash(gx, gy, 30, 0xffb020, 1.6, 0.12);
        game.effect("enemies.smoke", gx, gy);
        game.effect("splash", gx, pos.y[i] - 3);
        game.shake(1.2);
      } else {
        d.phase = "dive";
        d.t = SUB_RISE;
      }
    }
  } else {
    d.depth = SUB_DEPTH * (1 - Math.max(0, d.t / SUB_RISE));
    if (game.rng.fx.chance(0.4)) game.effect("splash", pos.x[i] + (r.next() - 0.5) * 70, pos.y[i] - d.depth - 2);
    if (d.t <= 0) {
      d.phase = "deep";
      d.t = 7 + r.next() * 6;
    }
  }
}

/** The submarine's frame: its propeller's turn, with its hatches open while it fires. */
function subPose(game: BattleGame, i: number): number {
  const d = game.world.res(DIVES).get(game.world.idOf(i));
  return (d?.phase === "fire" ? SUB_OPEN : 0) + (Math.floor(game.c.unit.anim[i] * 2) % SHIP_FRAMES);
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
  (game, i) => {
    // Every carrier keeps a deck, for the jets coming and going on it
    deckOf(game, game.world.idOf(i));
    return Math.floor(game.c.unit.anim[i]) % SHIP_FRAMES;
  }
);

export const SUBMARINE = shipDef(
  "Missile submarine",
  "vehicle.submarine",
  60,
  3500,
  44,
  14,
  {
    speed: 14,
    half: 48,
    flak: [],
    flakY: -12,
    fire: subLaunch,
    depth: (game, id) => diveOf(game, id).depth,
  },
  sinks("regime.submarine.hulk", 40, 34),
  subPose
);

/** A level's ship spawn: at its sea's waterline, on open water clear of piers over the whole hull, or nothing. */
export function placeShip(game: BattleGame, def: string, x: number, y: number): number {
  const wl = waterline(game, x, y);
  if (Number.isNaN(wl)) return 0;
  const hw = game.content.units.get(game.content.units.index(def))?.hw ?? 40;
  if (game.terrain.overlapsSolid(x, wl - 1, hw, 16)) return 0;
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
  c.units.register("regime.submarine", SUBMARINE);
  c.units.register("regime.submarine.hulk", hulkDef("Sinking submarine", "vehicle.submarine", SUB_WRECK, 40));
  game.world.setRes(DIVES, new Map());
  game.world.setRes(DECKS, new Map());
  game.frames.add(deckPass());
  c.units.register("regime.battleship.hulk", hulkDef("Sinking battleship", "vehicle.battleship", BATTLESHIP_WRECK, 52));
  c.units.register("regime.carrier.hulk", hulkDef("Sinking carrier", "vehicle.carrier", CARRIER_WRECK, 84));
}
