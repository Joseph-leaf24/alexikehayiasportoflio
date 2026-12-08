/**
 * The squad's specials: each player fires a signature move now and then (P1's Pipeline to P8's
 * Agents), on its own cooldown, with its name over their head and a short white flash on them. They come on top of
 * the AI's grenades (`ai.ts`), not instead of them. Effects that last (a cluster bomb in flight, a turret, a lock, a
 * gravity well, the drones) are kept in the `SPECIALS` resource; `marks.ts` draws them.
 *
 * System: squad.specials (weapons).
 */
import { indexOf, LEVEL_H, materials, resource, TILE, type System } from "@/engine";
import { PLAYER_COLORS } from "@/data/squad";
import { registerShapeArt } from "../art";
import { mix } from "../art/sprites";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_ALLIED } from "../game/components";
import { TAG_ARMOURED, TAG_BOSS, TAG_INFANTRY, TAG_PROP, type ProjectileDef } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { FLOW } from "../flow";
import { LEVEL } from "../level";
import { knock } from "../physics/locomotion";
import { lobAt } from "../physics/weapons";
import { beam } from "../render/beams";
import { SQUAD, SQUAD_SIZE } from "./squad";
import { installTurret } from "./turret";

/** Seconds between a player's specials (± `JITTER`), and the first one's window into a level. */
const COOLDOWN = 20;
const JITTER = 4;
const FIRST: readonly [number, number] = [6, 12];
/** The tag's height over the player's feet, px. */
const TAG_Y = 24;
/** The white flash on the player as they fire one, s. */
const FLASH = 0.1;
/** Insight: how many, how far, how long, and the damage taken while marked. */
const MARK_MAX = 5;
const MARK_RANGE = 220;
const MARK_TIME = 6;
const MARK_BONUS = 1.5;
/** Clustering: reach, the group's radius, launch speed, burst height over the group, bomblets. */
const CLUSTER_RANGE = 250;
const CLUSTER_GROUP = 50;
const CLUSTER_SPEED = 160;
const CLUSTER_BURST = 30;
const CLUSTER_GRAVITY = 300;
const BOMBLETS = 6;
/** Deploy: how long the turret stands. */
const TURRET_TIME = 15;
/** Lock-on: how many, how far, the lock's time and each hit's damage. */
const LOCK_MAX = 3;
const LOCK_RANGE = 300;
export const LOCK_TIME = 0.8;
const LOCK_DAMAGE = 8;
/** Persuade: how many, how far, how long. */
const PERSUADE_MAX = 3;
const PERSUADE_RANGE = 160;
const PERSUADE_TIME = 10;
export const PERSUADE_GREEN = 0x5fe07aff;
/** Experiment: how far ahead, how long, its pull's reach and strength, the final blast. */
const WELL_AHEAD = 120;
const WELL_TIME = 3;
export const WELL_REACH = 90;
const WELL_PULL = 80;
const WELL_BLAST = 30;
/** Agents: drones, orbit radius px and speed rad/s, how long, reach, fire interval, bolt speed. */
export const AGENTS = 3;
export const AGENT_ORBIT = 18;
export const AGENT_SPIN = 2;
const AGENT_TIME = 12;
const AGENT_RANGE = 180;
const AGENT_EVERY = 0.6;
const AGENT_SPEED = 220;
/** Where the drones circle: this far above P8's feet. */
export const AGENT_Y = 12;

/** A special that lasts: which, whose, from and until when (`game.now`), where it acts, and who it acts on. */
export interface ActiveSpecial {
  kind: "cluster" | "turret" | "lock" | "well" | "agents";
  player: number;
  /** The player's entity when it fired (kills go to them). */
  owner: number;
  from: number;
  until: number;
  x: number;
  y: number;
  /** Entities it acts on: the cluster bomb, the turret, the locked targets. */
  ids: number[];
  /** The drones' fire timers (Agents). */
  t?: number[];
}

/** An enemy P6 talked round: the team it came from, and when it turns back (`game.now`). */
export interface Persuaded {
  team: number;
  until: number;
}

export class Specials {
  /** Seconds until each player's next special. */
  readonly cooldown: number[] = new Array<number>(SQUAD_SIZE).fill(0);
  readonly active: ActiveSpecial[] = [];
  /** Enemies P2 marked: entity → when the mark runs out (`game.now`). */
  readonly marks = new Map<number, number>();
  /** Enemies P6 persuaded, by entity. */
  readonly persuaded = new Map<number, Persuaded>();
}

export const SPECIALS = resource<Specials>("squad.specials");

/** A special: player `player` (entity `id`) fires it at its target. */
export type SpecialFn = (game: BattleGame, player: number, id: number, target: number) => void;

/** Each player's special, by player number (the tag is the name). */
export const SPECIAL_NAMES = [
  "PIPELINE",
  "INSIGHT",
  "CLUSTERING",
  "DEPLOY",
  "LOCK-ON",
  "PERSUADE",
  "EXPERIMENT",
  "AGENTS",
] as const;

/** The barricade's material in the biome at x: snow-covered in the cold, metal in the cities, else sandbags. */
const SNOWY = new Set(["snow", "tundra", "summit"]);
const URBAN = new Set(["city", "megacity", "suburbs", "industry", "hq", "refinery"]);
function barricade(game: BattleGame): number {
  const key = game.world.tryRes(LEVEL)?.biome.key ?? "";
  return SNOWY.has(key) ? materials.SNOW : URBAN.has(key) ? materials.METAL : materials.SANDBAG;
}

/** P1's Pipeline: a barricade 2 cells wide and 3 high, 16 px ahead on the surface, only into empty cells. */
const pipeline: SpecialFn = (game, _p, id) => {
  const i = indexOf(id);
  const t = game.terrain;
  const f = game.c.unit.facing[i] || 1;
  const x = game.core.pos.x[i] + f * 16;
  // From a little above the player's head, so an overhang overhead doesn't count as the ground
  const from = game.core.pos.y[i] - 40;
  const col0 = Math.floor(x / TILE);
  const mat = barricade(game);
  for (let c = 0; c < 2; c++) {
    const col = col0 + c * f;
    const sy = t.surfaceY(col * TILE + TILE / 2, from);
    // Nothing to stand it on over a chasm
    if (sy >= LEVEL_H) continue;
    const ground = sy / TILE;
    for (let r = 1; r <= 3; r++) if (t.get(col, ground - r) === materials.AIR) t.set(col, ground - r, mat);
  }
  const y = t.surfaceY(x, from);
  game.effect("impact.dust", x, y - 4);
};

/** P2's Insight: mark the 5 nearest enemies within 220 px for 6 s. */
const insight: SpecialFn = (game, _p, id) => {
  const i = indexOf(id);
  const marks = game.world.res(SPECIALS).marks;
  const { pos } = game.core;
  for (const e of nearest(game, pos.x[i], pos.y[i] - 8, MARK_RANGE, MARK_MAX)) marks.set(e, game.now + MARK_TIME);
};

const lob = { vx: 0, vy: 0 };

/** P3's Clustering: a bomb lobbed over the densest group within 250 px, bursting 30 px above them. */
const clustering: SpecialFn = (game, p, id) => {
  const i = indexOf(id);
  const { pos } = game.core;
  const pool = nearest(game, pos.x[i], pos.y[i] - 8, CLUSTER_RANGE, 24);
  if (pool.length === 0) return;
  // The densest group: the enemy with the most others within 50 px
  let best = pool[0],
    most = -1;
  for (const a of pool) {
    const ja = indexOf(a);
    let n = 0;
    for (const b of pool) {
      const jb = indexOf(b);
      if (b !== a && Math.hypot(pos.x[ja] - pos.x[jb], pos.y[ja] - pos.y[jb]) < CLUSTER_GROUP) n++;
    }
    if (n > most) {
      most = n;
      best = a;
    }
  }
  const j = indexOf(best);
  const gx = pos.x[i],
    gy = pos.y[i] - 12;
  const tx = pos.x[j],
    ty = pos.y[j] - CLUSTER_BURST;
  lobAt(gx, gy, tx, ty, CLUSTER_GRAVITY, CLUSTER_SPEED, lob);
  const shot = game.shoot("squad.cluster", gx, gy, lob.vx, lob.vy, { owner: id });
  if (!shot) return;
  const t = Math.max(0.4, Math.min(1.6, Math.abs(tx - gx) / CLUSTER_SPEED));
  start(game, p, id, "cluster", t, gx, gy, [shot]);
};

/** The cluster bomb bursts at (x, y) into six bomblets that scatter and go off where they land. */
function burst(game: BattleGame, a: ActiveSpecial): void {
  const r = game.rng.squad;
  for (let k = 0; k < BOMBLETS; k++)
    game.shoot("squad.bomblet", a.x, a.y, (r.next() * 2 - 1) * 60, -r.next() * 60, {
      owner: game.world.alive(a.owner) ? a.owner : 0,
    });
  game.effect("impact.dust", a.x, a.y);
  game.flash(a.x, a.y, 20, 0xffd27a, 1.2, 0.1);
}

/** P4's Deploy: the auto-turret, set down 14 px ahead for 15 s; a second one replaces the first. */
const deploy: SpecialFn = (game, p, id) => {
  const sp = game.world.res(SPECIALS);
  for (const a of sp.active) if (a.kind === "turret") a.until = game.now;
  expire(game, sp);
  const i = indexOf(id);
  const f = game.c.unit.facing[i] || 1;
  const x = game.core.pos.x[i] + f * 14;
  const y = game.terrain.surfaceY(x, game.core.pos.y[i] - 40);
  if (y >= LEVEL_H) return;
  const t = game.spawn("squad.turret", x, y, { facing: f, team: TEAM_SQUAD });
  if (!t) return;
  game.effect("impact.dust", x, y - 2);
  start(game, p, id, "turret", TURRET_TIME, x, y, [t]);
};

/** P5's Lock-on: box the 3 nearest enemies in sight within 300 px; 0.8 s later each takes 8 with a tracer. */
const lockOn: SpecialFn = (game, p, id) => {
  const i = indexOf(id);
  const { pos } = game.core;
  const x = pos.x[i],
    y = pos.y[i] - 10;
  const seen = (e: number) => {
    const j = indexOf(e);
    return game.terrain.lineOfSight(x, y, pos.x[j], pos.y[j] - 6);
  };
  const ids = nearest(game, x, y, LOCK_RANGE, LOCK_MAX, seen);
  if (ids.length) start(game, p, id, "lock", LOCK_TIME, x, y, ids);
};

/** The lock fires: a tracer from P5 (or where they stood) to each target still fighting, and 8 damage. */
function snipe(game: BattleGame, a: ActiveSpecial): void {
  const { pos } = game.core;
  let x = a.x,
    y = a.y;
  if (game.fighting(a.owner)) {
    const i = indexOf(a.owner);
    x = pos.x[i];
    y = pos.y[i] - 10;
  }
  for (const e of a.ids) {
    if (!game.fighting(e)) continue;
    const j = indexOf(e);
    const ty = pos.y[j] - game.unitDef(e).h / 2;
    beam(game, x, y, pos.x[j], ty, 0xffffffff, 1, 0.08);
    game.hurt(e, LOCK_DAMAGE, game.world.alive(a.owner) ? a.owner : 0);
  }
}

/** P6's Persuade: up to 3 infantry within 160 px (never bosses) fight for the squad for 10 s. */
const persuade: SpecialFn = (game, _p, id) => {
  const i = indexOf(id);
  const { pos, team } = game.core;
  const { intent, unit } = game.c;
  const sp = game.world.res(SPECIALS);
  const infantry = (e: number) => {
    const tags = game.unitDef(e).tags ?? 0;
    return (tags & TAG_INFANTRY) !== 0 && (tags & TAG_BOSS) === 0 && !sp.persuaded.has(e);
  };
  for (const e of nearest(game, pos.x[i], pos.y[i] - 8, PERSUADE_RANGE, PERSUADE_MAX, infantry)) {
    const j = indexOf(e);
    sp.persuaded.set(e, { team: team.id[j], until: game.now + PERSUADE_TIME });
    // The spatial hash reads the team afresh every tick, so they change sides at once
    team.id[j] = TEAM_SQUAD;
    intent.target[j] = 0;
    intent.fire[j] = 0;
    unit.flags[j] |= UNIT_ALLIED;
    game.popup("!", pos.x[j], pos.y[j] - game.unitDef(e).h - 4, PERSUADE_GREEN);
  }
};

/** Back to their own side: the original team, no target, no tint. */
function turnBack(game: BattleGame, e: number, was: Persuaded): void {
  if (!game.world.alive(e)) return;
  const j = indexOf(e);
  game.core.team.id[j] = was.team;
  game.c.intent.target[j] = 0;
  game.c.intent.fire[j] = 0;
  game.c.unit.flags[j] &= ~UNIT_ALLIED;
}

/** P7's Experiment: a gravity well 120 px ahead that drags enemies in for 3 s, then bursts. */
const experiment: SpecialFn = (game, p, id) => {
  const i = indexOf(id);
  const f = game.c.unit.facing[i] || 1;
  const x = game.core.pos.x[i] + f * WELL_AHEAD;
  const sy = game.terrain.surfaceY(x, game.core.pos.y[i] - 60);
  const y = (sy >= LEVEL_H ? game.core.pos.y[i] : sy) - 20;
  start(game, p, id, "well", WELL_TIME, x, y, []);
  game.flash(x, y, 30, 0xb070ff, 1, 0.2);
};

/** Each tick of the well: enemies within 90 px (not bosses or armour) pulled toward its centre, harder closer in. */
function pull(game: BattleGame, a: ActiveSpecial): void {
  const { pos } = game.core;
  const n = game.world.spatial.inRadius(a.x, a.y, WELL_REACH, hostileTo(TEAM_SQUAD), near);
  for (let k = 0; k < n; k++) {
    const e = near[k];
    if (!game.fighting(e) || (game.unitDef(e).tags ?? 0) & (TAG_BOSS | TAG_ARMOURED | TAG_PROP)) continue;
    const j = indexOf(e);
    const dx = a.x - pos.x[j],
      dy = a.y - (pos.y[j] - 6);
    const d = Math.hypot(dx, dy);
    if (d < 3) continue;
    const s = WELL_PULL * (1.5 - d / WELL_REACH);
    knock(game, e, (dx / d) * s, (dy / d) * s);
  }
}

/** P8's Agents: three drones orbit P8 for 12 s, each shooting the nearest enemy within 180 px every 0.6 s. */
const agents: SpecialFn = (game, p, id) => {
  const i = indexOf(id);
  const a = start(game, p, id, "agents", AGENT_TIME, game.core.pos.x[i], game.core.pos.y[i], []);
  a.t = Array.from({ length: AGENTS }, (_, k) => 0.2 * (k + 1));
};

/** Drone k's orbit point around (x, y) at time `now`, into `out`. */
export function agentAt(a: ActiveSpecial, k: number, now: number, x: number, y: number, out: { x: number; y: number }) {
  const ang = (now - a.from) * AGENT_SPIN + (k * Math.PI * 2) / AGENTS;
  out.x = x + Math.cos(ang) * AGENT_ORBIT;
  out.y = y - AGENT_Y + Math.sin(ang) * AGENT_ORBIT * 0.5;
}

const at = { x: 0, y: 0 };

/** The drones follow P8 and shoot on their timers; they fold away if P8 goes down. */
function fly(game: BattleGame, a: ActiveSpecial, dt: number): void {
  if (!game.fighting(a.owner)) {
    a.until = game.now;
    return;
  }
  const i = indexOf(a.owner);
  const { pos } = game.core;
  a.x = pos.x[i];
  a.y = pos.y[i];
  const t = a.t!;
  for (let k = 0; k < AGENTS; k++) {
    if ((t[k] -= dt) > 0) continue;
    t[k] = AGENT_EVERY;
    agentAt(a, k, game.now, a.x, a.y, at);
    const x = at.x,
      y = at.y;
    const seen = (e: number) => {
      const j = indexOf(e);
      return game.terrain.lineOfSight(x, y, pos.x[j], pos.y[j] - 6);
    };
    const e = nearest(game, x, y, AGENT_RANGE, 1, seen)[0];
    if (e === undefined) continue;
    const j = indexOf(e);
    const ang = Math.atan2(pos.y[j] - 6 - y, pos.x[j] - x);
    game.shoot("squad.agent.shot", x, y, Math.cos(ang) * AGENT_SPEED, Math.sin(ang) * AGENT_SPEED, {
      owner: a.owner,
    });
  }
}

/** Their functions, by player number. */
export const SPECIAL_FNS: (SpecialFn | null)[] = [
  pipeline,
  insight,
  clustering,
  deploy,
  lockOn,
  persuade,
  experiment,
  agents,
];

function between(game: BattleGame, lo: number, hi: number): number {
  return lo + game.rng.squad.next() * (hi - lo);
}

function start(
  game: BattleGame,
  player: number,
  owner: number,
  kind: ActiveSpecial["kind"],
  time: number,
  x: number,
  y: number,
  ids: number[]
): ActiveSpecial {
  const a: ActiveSpecial = { kind, player, owner, from: game.now, until: game.now + time, x, y, ids };
  game.world.res(SPECIALS).active.push(a);
  return a;
}

/** End whatever has run out: the cluster bursts, the turret folds away, the lock fires, the well blows. */
function expire(game: BattleGame, sp: Specials): void {
  let n = 0;
  for (const a of sp.active) {
    if (a.until > game.now) {
      sp.active[n++] = a;
      continue;
    }
    switch (a.kind) {
      case "cluster":
        if (game.world.alive(a.ids[0])) game.world.destroy(a.ids[0]);
        burst(game, a);
        break;
      case "turret":
        if (game.world.alive(a.ids[0])) {
          game.effect("impact.dust", a.x, a.y - 2);
          game.world.destroy(a.ids[0]);
        }
        break;
      case "lock":
        snipe(game, a);
        break;
      case "well":
        game.explode(a.x, a.y, { r: WELL_BLAST }, game.world.alive(a.owner) ? a.owner : 0, TEAM_SQUAD);
        break;
      case "agents":
        break;
    }
  }
  sp.active.length = n;
}

const near: number[] = [];

/** Up to `max` enemies still fighting within `r` px of (x, y), nearest first, that pass `ok`; props never count. */
export function nearest(
  game: BattleGame,
  x: number,
  y: number,
  r: number,
  max: number,
  ok?: (id: number) => boolean
): number[] {
  const { pos } = game.core;
  const n = game.world.spatial.inRadius(x, y, r, hostileTo(TEAM_SQUAD), near);
  const found: { id: number; d: number }[] = [];
  for (let k = 0; k < n; k++) {
    const id = near[k];
    if (!game.fighting(id) || (game.unitDef(id).tags ?? 0) & TAG_PROP || (ok && !ok(id))) continue;
    const j = indexOf(id);
    found.push({ id, d: Math.hypot(pos.x[j] - x, pos.y[j] - y) });
  }
  found.sort((a, b) => a.d - b.d);
  return found.slice(0, max).map((f) => f.id);
}

/** Damage taken × this: 1.5 while P2 has the unit marked (`physics/damage.ts`'s `hurt`), else 1. */
export function markBonus(game: BattleGame, id: number): number {
  const until = game.world.tryRes(SPECIALS)?.marks.get(id);
  return until !== undefined && until > game.now ? MARK_BONUS : 1;
}

/** A fresh level: every player's first special comes 6–12 s in, and nothing lasts over from the last one. */
function reset(game: BattleGame): void {
  const sp = game.world.res(SPECIALS);
  for (let p = 0; p < SQUAD_SIZE; p++) sp.cooldown[p] = between(game, FIRST[0], FIRST[1]);
  for (const a of sp.active) if (a.kind === "turret" && game.world.alive(a.ids[0])) game.world.destroy(a.ids[0]);
  for (const [e, was] of sp.persuaded) turnBack(game, e, was);
  sp.active.length = 0;
  sp.marks.clear();
  sp.persuaded.clear();
}

function specialsSystem(game: BattleGame): System {
  return {
    name: "squad.specials",
    phase: "weapons",
    run(w, dt) {
      const sp = w.res(SPECIALS);
      const sq = w.res(SQUAD);
      // Never during a finale: the scene is being blown up
      const playing = (w.tryRes(FLOW)?.phase ?? "play") === "play";
      const { intent, unit } = game.c;
      const { pos } = game.core;
      for (const [e, until] of sp.marks) if (until <= game.now || !game.fighting(e)) sp.marks.delete(e);
      for (const [e, was] of sp.persuaded)
        if (was.until <= game.now || !game.fighting(e)) {
          turnBack(game, e, was);
          sp.persuaded.delete(e);
        }
      // What lasts: the cluster bomb tracked in flight, the well's pull, the drones
      for (const a of sp.active) {
        if (a.kind === "cluster") {
          const shot = a.ids[0];
          if (!w.alive(shot)) a.until = game.now;
          else {
            const k = indexOf(shot);
            a.x = pos.x[k];
            a.y = pos.y[k];
          }
        } else if (a.kind === "turret" && !w.alive(a.ids[0])) a.until = game.now;
        else if (a.kind === "well") pull(game, a);
        else if (a.kind === "agents") fly(game, a, dt);
      }
      expire(game, sp);
      for (let p = 0; p < SQUAD_SIZE; p++) {
        // Chaos mode: specials two and a half times as often
        if ((sp.cooldown[p] -= dt * game.more(2.5)) > 0) continue;
        const fn = SPECIAL_FNS[p];
        const id = sq.players[p];
        if (!fn || !playing || id === undefined || !game.fighting(id)) continue;
        const i = indexOf(id);
        const target = intent.target[i];
        if (target === 0 || !game.fighting(target)) continue;
        game.popup(SPECIAL_NAMES[p], pos.x[i], pos.y[i] - TAG_Y, sq.colors[p]);
        unit.hitT[i] = FLASH;
        fn(game, p, id, target);
        sp.cooldown[p] = between(game, COOLDOWN - JITTER, COOLDOWN + JITTER);
      }
    },
  };
}

const P3 = 2,
  P8 = 7;
const rgba = (hex: string, a = 1) => ((parseInt(hex.slice(1), 16) << 8) | Math.round(a * 255)) >>> 0;

/** The cluster bomb, the bomblets (bounce once, then go off), and the drones' bolts. */
const PROJECTILES: Record<string, ProjectileDef> = {
  "squad.cluster": {
    speed: CLUSTER_SPEED,
    life: 3,
    damage: 0,
    gravity: CLUSTER_GRAVITY,
    radius: 2,
    look: { colors: [rgba(PLAYER_COLORS[P3]), 0x3a3a34ff, 0x3a3a3480], size: 2 },
  },
  "squad.bomblet": {
    speed: 60,
    life: 3,
    damage: 0,
    gravity: 620,
    radius: 1,
    bounce: 0.35,
    bounces: 1,
    explode: { r: 12 },
    look: { colors: [0xffe27aff, rgba(PLAYER_COLORS[P3], 0.6)], size: 1, blink: 0xff5030ff },
  },
  "squad.agent.shot": {
    speed: AGENT_SPEED,
    life: 1,
    damage: 1,
    chip: 1,
    impact: "hit.spark",
    look: { colors: [0xffffffff, rgba(PLAYER_COLORS[P8]), rgba(PLAYER_COLORS[P8], 0.4)] },
  },
};

/** The agent drone, 5×4: a body in P8's colour with a light dot, rotors out at the corners in two poses. */
const AGENT_BASE = PLAYER_COLORS[P8];
const AGENT_SHADOW = mix(AGENT_BASE, "#000000", 0.45);
function paintAgent(c: CanvasRenderingContext2D, pose: number): void {
  const px = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = col;
    c.fillRect(x, y, w, h);
  };
  // Rotors: wide in one pose, a blur at the tips in the other
  if (pose === 0) {
    px(-2, -4, 2, 1, "#c8ccd8");
    px(1, -4, 2, 1, "#c8ccd8");
  } else {
    px(-2, -4, 1, 1, "#8a90a0");
    px(2, -4, 1, 1, "#8a90a0");
  }
  px(-1, -3, 3, 1, AGENT_BASE);
  px(-2, -2, 5, 1, AGENT_SHADOW);
  px(0, -3, 1, 1, "#ffffff");
  px(-1, -1, 1, 1, "#0d0b14");
  px(1, -1, 1, 1, "#0d0b14");
}

export function installSpecials(game: BattleGame): void {
  const c = game.content;
  installTurret(game);
  for (const [id, def] of Object.entries(PROJECTILES)) c.projectiles.register(id, def);
  registerShapeArt(c, "squad.agent", { w: 7, h: 6, ox: 3, oy: 5, poses: 2, paint: paintAgent });
  game.world.setRes(SPECIALS, new Specials());
  game.world.addSystem(specialsSystem(game));
  game.world.events.on("levelStart", () => reset(game));
  game.world.events.on("originShift", (e) => {
    for (const a of game.world.res(SPECIALS).active) a.x += e.dx;
  });
}
