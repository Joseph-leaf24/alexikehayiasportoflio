/**
 * Regime infantry: the old mook, as a small state machine, and `infantryAi`, the factory every foot soldier's AI
 * comes from with its own numbers. It patrols a stretch around where it was placed; once a squad member is on screen,
 * in range and in sight it engages. Like the squad it keeps moving: every few seconds it picks a new distance to
 * fight from (its own, so a group fans out, now and then rushing in close), steps away from a comrade at its elbow,
 * hops as it goes and when hit, and takes walls by jumping and
 * climbing them; only deep drops, deep water and lava turn it back. Hurt or under fire it ducks back into cover (a
 * spot nearby the target can't see) and pops out again; a target lost from sight it runs after for a few seconds.
 * Now and then it lobs a grenade, by preference into a cluster.
 */
import { BODY_GROUNDED, indexOf, materials as M, PARTICLE_EMISSIVE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import type { AiMachine, ProjectileDef, UnitDef, WeaponDef } from "../game/defs";
import { TAG_INFANTRY } from "../game/defs";
import { UNIT_DEAD } from "../game/components";
import { hostileTo, only, TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { lobAt } from "../physics/weapons";
import { GRAVITY } from "../physics/locomotion";

/** The old mook's numbers (15 px tall, 2 hp × 1.6, 150 px range), quicker on its feet: 44 px/s, 22 on patrol. */
const RANGE = 150;
const PUSH = 44;
/** How far either side of its post a patrol goes, px. */
const BEAT = 48;
/** The deepest drop a foot soldier steps off, px. */
const DROP = 48;
/** Seconds it runs after a target it lost. */
const CHASE = 3;

export const REGIME_RIFLE: WeaponDef = {
  name: "Regime rifle",
  range: RANGE,
  cadence: 0.55,
  pauseJitter: 0.6,
  spread: 0.18,
  lead: true,
  projectile: "regime.bullet",
  flash: { color: 0xff9a2a, radius: 22 },
  muzzleFx: "casing",
};

export const REGIME_BULLET: ProjectileDef = {
  speed: 170,
  life: 1.6,
  damage: 1,
  chip: 1,
  impact: "hit.spark",
  look: { colors: [0xff5a3aff, 0xff5a3aff, 0xb8321aff], spacing: 2, flags: PARTICLE_EMISSIVE },
};

export const REGIME_GRENADE: ProjectileDef = {
  speed: 150,
  life: 1.4,
  damage: 0,
  gravity: GRAVITY,
  bounce: 0.45,
  fuse: true,
  radius: 1,
  explode: { r: 20 },
  look: { colors: [0x4a5a30ff], size: 2, blink: 0xff3b3bff },
};

/** How a foot soldier fights: the old per-kind `ranges`, `ADV` speeds, `fixed` kinds and grenade throwers. */
export interface InfantryOptions {
  /** Weapon and sight range, px (default 150). */
  range?: number;
  /** Speed pushing in, px/s: the unit's `move.speed` (default 34). */
  push?: number;
  /** Speed on patrol, px/s (default 15). */
  patrol?: number;
  /** Preferred gap to the target, px (default `range` × 0.55). */
  want?: number;
  /** How far up or down it sees, px (default 120). */
  reach?: number;
  /** Needs a line of sight to engage (default true; mortars and grenadiers lob over cover). */
  sight?: boolean;
  /** Holds its spot while engaged: no moving, no cover (default false). */
  fixed?: boolean;
  /** Lobs the odd grenade (default true). */
  grenades?: boolean;
  /** A spot to take cover at before the usual search (behind a shield trooper), or NaN. */
  shelter?: (game: BattleGame, i: number) => number;
}

type Opts = Required<Omit<InfantryOptions, "shelter">> & Pick<InfantryOptions, "shelter">;

export function infantryOptions(o: InfantryOptions): Opts {
  const range = o.range ?? RANGE;
  return {
    range,
    push: o.push ?? PUSH,
    patrol: o.patrol ?? 22,
    want: o.want ?? range * 0.55,
    reach: o.reach ?? 120,
    sight: o.sight ?? true,
    fixed: o.fixed ?? false,
    grenades: o.grenades ?? true,
    shelter: o.shelter,
  };
}

const near: number[] = [];
const lob = { vx: 0, vy: 0 };

/** The nearest squad member on screen, in range and (with `sight`) in sight (the old `nearestFoe`), or 0. */
function scan(game: BattleGame, i: number, o: Opts): number {
  const { pos, body } = game.core;
  const x = pos.x[i],
    ey = pos.y[i] - 12;
  if (!game.camera.inViewX(x, 12)) return 0;
  const n = game.world.spatial.inRadius(x, pos.y[i] - 8, o.range, hostileTo(game.core.team.id[i]), near);
  let best = 0,
    bestD = o.range;
  for (let k = 0; k < n; k++) {
    const id = near[k];
    const j = indexOf(id);
    if (game.c.unit.$.sparse[j] < 0 || game.c.unit.flags[j] & UNIT_DEAD) continue;
    const d = Math.abs(pos.x[j] - x);
    if (d >= bestD || Math.abs(pos.y[j] - pos.y[i]) > o.reach) continue;
    if (o.sight && !game.terrain.lineOfSight(x, ey, pos.x[j], pos.y[j] - body.h[j] * 0.6)) continue;
    best = id;
    bestD = d;
  }
  return best;
}

/** Re-scan at about 7 Hz; returns the live target or 0. The other foot units' own machines use it too. */
export function infantryTarget(game: BattleGame, i: number, dt: number, o: Opts): number {
  const { ai, intent } = game.c;
  if ((ai.scanT[i] -= dt) <= 0) {
    ai.scanT[i] = 0.15;
    const t = scan(game, i, o);
    if (t && !ai.alert[i]) {
      ai.alert[i] = 1;
      game.popup("!", game.core.pos.x[i], game.core.pos.y[i] - 22, 0xff3b3bff);
    }
    intent.target[i] = t;
  }
  const t = intent.target[i];
  if (t !== 0 && !game.fighting(t)) intent.target[i] = 0;
  return intent.target[i];
}

/** Lob a grenade at the target now and then, by preference at two or more squad members together. */
function grenade(game: BattleGame, id: number, i: number, tgt: number): void {
  const { weapon } = game.c;
  const { pos } = game.core;
  if (weapon.alt[i] > 0) return;
  const j = indexOf(tgt);
  const r = game.rng.ai;
  weapon.alt[i] = 5 + r.next() * 4;
  if (Math.abs(pos.x[j] - pos.x[i]) > 170) return;
  const cluster = game.world.spatial.inRadius(pos.x[j], pos.y[j] - 8, 40, hostileTo(TEAM_REGIME), near);
  if (cluster < 2 && !r.chance(0.35)) return;
  const v = lob;
  lobAt(pos.x[i], pos.y[i] - 12, pos.x[j] + (r.next() - 0.5) * 12, pos.y[j] - 2, GRAVITY, 150, v);
  game.shoot("regime.grenade", pos.x[i], pos.y[i] - 12, v.vx, v.vy, { owner: id });
}

/**
 * Whether a foot soldier may go on this way, as the squad would: walls are fine (it jumps or climbs them), but not a
 * drop deeper than `DROP`, deep water, or lava.
 */
export function passable(game: BattleGame, x: number, y: number, dir: number): boolean {
  const t = game.terrain;
  const ahead = x + dir * 6;
  if (t.liquidAt(ahead, y + 2) === M.LAVA || t.liquidAt(ahead, y - 2) === M.LAVA) return false;
  return t.surfaceY(ahead, y - 6) - y <= DROP;
}

/** Up and down a stretch either side of home at `patrol` px/s, turning at its ends, at drops, and when stuck. */
export function patrolStep(game: BattleGame, i: number, o: Opts): void {
  const { intent, unit, ai, motor } = game.c;
  const { pos } = game.core;
  const f = unit.facing[i];
  const out = (pos.x[i] - ai.home[i]) * f > BEAT;
  if (out || motor.stuckT[i] > 0.6 || !passable(game, pos.x[i], pos.y[i], f)) {
    unit.facing[i] = -f;
    motor.stuckT[i] = 0;
  }
  intent.move[i] = (unit.facing[i] * o.patrol) / o.push;
}

/**
 * On the move while it fights: toward its own distance from the target (picked afresh every 1.5-3.5 s, a quarter of
 * the time rushing in close), backing off when too close, hopping as it goes, when hit, and when stuck. Returns its
 * move.
 */
/** Comrades within this many px count as crowding. */
const ELBOW = 20;
const elbows: number[] = [];

/**
 * Which way a soldier is crowded from: the sum, over comrades within `ELBOW`, of a push away from each, stronger the
 * nearer (a separation force, as in a flock), signed toward the open side.
 */
export function crowding(game: BattleGame, i: number): number {
  const { pos, team } = game.core;
  const n = game.world.spatial.inRadius(pos.x[i], pos.y[i] - 6, ELBOW, only(team.id[i]), elbows);
  let push = 0;
  for (let k = 0; k < n; k++) {
    const j = indexOf(elbows[k]);
    if (j === i) continue;
    const dx = pos.x[i] - pos.x[j];
    push += (dx > 0 || (dx === 0 && j < i) ? 1 : -1) * (1 - Math.abs(dx) / ELBOW);
  }
  return push;
}

function skirmish(game: BattleGame, i: number, o: Opts, tx: number, face: number, dt: number): number {
  const { intent, ai, motor, unit } = game.c;
  const { pos, body } = game.core;
  const r = game.rng.ai;
  const grounded = (body.flags[i] & BODY_GROUNDED) !== 0;
  if ((ai.jinkT[i] -= dt) <= 0) {
    ai.jinkT[i] = 1.5 + r.next() * 2;
    // Each keeps a distance of its own, so a group fans out instead of standing in a knot
    const own = ((game.world.idOf(i) * 7) % 5) - 2;
    ai.gap[i] = Math.max(12, o.want * (r.chance(0.25) ? 0.35 : 0.75 + r.next() * 0.6) + own * 14);
    if (grounded && r.chance(0.35)) intent.jump[i] = 1;
  }
  if (grounded && unit.hitT[i] > 0 && r.chance(0.08)) intent.jump[i] = 1;
  const gap = Math.abs(tx - pos.x[i]);
  const close = Math.min(24, o.want * 0.4);
  const d = tx - face * Math.max(close, ai.gap[i] || o.want) - pos.x[i];
  let move = Math.abs(d) > 6 ? Math.sign(d) : 0;
  if (gap < close) move = -face * 0.6;
  // Step away from a comrade at its elbow
  const crowd = crowding(game, i);
  if (Math.abs(crowd) > 0.3 && Math.sign(move) !== Math.sign(crowd)) move = Math.sign(crowd) * 0.8;
  // A wall it can't get over at once: a jump, and after a while another spot
  if (motor.stuckT[i] > 0.5 && grounded) intent.jump[i] = 1;
  if (motor.stuckT[i] > 2) {
    ai.jinkT[i] = 0;
    motor.stuckT[i] = 0;
  }
  return move !== 0 && passable(game, pos.x[i], pos.y[i], Math.sign(move)) ? move : 0;
}

/** A spot within reach, away from the target, where the target can't see this trooper's head; or NaN. */
function coverSpot(game: BattleGame, i: number, tgt: number): number {
  const { pos } = game.core;
  const j = indexOf(tgt);
  const tx = pos.x[j],
    ty = pos.y[j] - 9;
  const away = pos.x[i] >= tx ? 1 : -1;
  for (let d = 8; d <= 56; d += 8) {
    const x = pos.x[i] + away * d;
    const y = game.terrain.surfaceY(x, pos.y[i] - 24);
    if (Math.abs(y - pos.y[i]) > 16) continue;
    if (!game.terrain.lineOfSight(tx, ty, x, y - 12)) return x;
  }
  return NaN;
}

/**
 * A trooper's shelter: a shield trooper on its own team within 20 px, between it and the fight, or NaN. The spot is
 * just behind the shield.
 */
export function shieldShelter(game: BattleGame, i: number): number {
  const shield = game.content.units.index("regime.shield");
  if (shield === 0) return NaN;
  const { pos, kind } = game.core;
  const n = game.world.spatial.inRadius(pos.x[i], pos.y[i] - 8, 20, only(game.core.team.id[i]), near);
  const f = game.c.unit.facing[i];
  for (let k = 0; k < n; k++) {
    const j = indexOf(near[k]);
    if (j === i || kind.def[j] !== shield || game.c.unit.flags[j] & UNIT_DEAD) continue;
    // In front of this trooper, toward the target it faces
    if ((pos.x[j] - pos.x[i]) * f <= 0) continue;
    return pos.x[j] - f * 6;
  }
  return NaN;
}

/** The trooper's AI with a foot unit's own numbers (the old generic infantry AI, game.ts:3760-3878). */
export function infantryAi(opts: InfantryOptions): AiMachine {
  const o = infantryOptions(opts);
  return {
    initial: "patrol",
    states: {
      patrol: {
        enter(game, _id, i) {
          game.c.intent.fire[i] = 0;
        },
        run(game, _id, i, dt) {
          if (infantryTarget(game, i, dt, o)) return "engage";
          // A gun post stays at its post
          if (o.fixed) game.c.intent.move[i] = 0;
          else patrolStep(game, i, o);
        },
      },
      engage: {
        run(game, id, i, dt) {
          const { intent, unit, ai } = game.c;
          const { pos, health } = game.core;
          const tgt = infantryTarget(game, i, dt, o);
          // Lost from sight: after it, to where it was last seen (a fixed unit just waits)
          if (!tgt) return o.fixed ? "patrol" : "chase";
          const j = indexOf(tgt);
          ai.home[i] = pos.x[j];
          const dx = pos.x[j] - pos.x[i];
          const face = dx >= 0 ? 1 : -1;
          unit.facing[i] = face;
          intent.fire[i] = 1;
          if (o.grenades) grenade(game, id, i, tgt);
          // A fixed unit holds its spot and never takes cover: it only turns to face
          if (o.fixed) {
            intent.move[i] = 0;
            return;
          }
          intent.move[i] = skirmish(game, i, o, pos.x[j], face, dt);
          // Hurt badly, or just hit: duck back into cover
          const hurt = health.hp[i] < health.max[i] * 0.4;
          if ((hurt || unit.hitT[i] > 0) && ai.cover[i] <= 0 && game.rng.ai.chance(hurt ? 0.3 : 0.15)) return "cover";
          ai.cover[i] -= dt;
        },
      },
      chase: {
        enter(game, _id, i) {
          game.c.intent.fire[i] = 0;
        },
        run(game, _id, i, dt) {
          const { intent, ai, unit } = game.c;
          const { pos } = game.core;
          if (infantryTarget(game, i, dt, o)) return "engage";
          const dx = ai.home[i] - pos.x[i];
          const dir = dx >= 0 ? 1 : -1;
          if (Math.abs(dx) < 10 || ai.t[i] > CHASE || !passable(game, pos.x[i], pos.y[i], dir)) {
            ai.home[i] = pos.x[i];
            return "patrol";
          }
          unit.facing[i] = dir;
          intent.move[i] = dir;
          if (game.c.motor.stuckT[i] > 0.5) intent.jump[i] = 1;
        },
      },
      cover: {
        enter(game, _id, i) {
          const tgt = game.c.intent.target[i];
          let spot = o.shelter ? o.shelter(game, i) : NaN;
          if (Number.isNaN(spot) && tgt) spot = coverSpot(game, i, tgt);
          // Where it's heading; with no cover in reach it just falls back a little way
          game.c.ai.home[i] = Number.isNaN(spot) ? game.core.pos.x[i] - game.c.unit.facing[i] * 24 : spot;
          game.c.intent.fire[i] = 0;
        },
        run(game, _id, i) {
          const { intent, ai } = game.c;
          const x = game.core.pos.x[i];
          const dx = ai.home[i] - x;
          intent.move[i] = Math.abs(dx) > 3 ? Math.sign(dx) : 0;
          if ((intent.move[i] === 0 && ai.t[i] > 1.2) || ai.t[i] > 2.4) {
            ai.cover[i] = 3;
            ai.home[i] = x;
            return "engage";
          }
        },
      },
    },
  };
}

export const INFANTRY_AI: AiMachine = infantryAi({ shelter: shieldShelter });

/** Compiled once: every trooper shares it. */
const THINK = machine(INFANTRY_AI);

export const TROOPER: UnitDef = {
  name: "Trooper",
  hw: 3,
  h: 15,
  hp: 2 * 1.6,
  team: TEAM_REGIME,
  score: 100,
  art: troopArt("jungle", "mook"),
  weapon: "regime.rifle",
  ai: { think: THINK, every: 3 },
  move: { speed: PUSH, jump: 230 },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "death.trooper",
  corpse: 1.4,
};
