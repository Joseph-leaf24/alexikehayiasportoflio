/**
 * The Brood's boss, the Queen: a bloated, long-bodied creature that crawls in to 220 px ahead of the squad. Every 4 s
 * her egg sac opens and births 2–3 crawlers (at most 12 alive); every 3 s she lobs a volley of three acid globs
 * spread across the squad; every 15 s she burrows, tunnels 120 px toward them and erupts underneath in a blast that
 * throws them back. Her sac shrinks as she's hurt; at half health she shrieks and births every 3 s.
 */
import { BODY_UNINDEXED, indexOf } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { UNIT_DEAD, UNIT_HIDDEN } from "../../game/components";
import { machine } from "../../game/core";
import { TAG_BOSS, TAG_PROP, type AiMachine, type UnitDef } from "../../game/defs";
import { hostileTo, TEAM_REGIME } from "../../game/teams";
import { lobAt } from "../../physics/weapons";
import { LAYER } from "../../render/layers";
import { bossDown, type BossEntry } from "../bosses";
import { scratch } from "../state";
import { advanceX, leaveWreck } from "../vehicle";
import { ACID, BASE, LIGHT, OUTLINE, pen, SHADOW, splat, VIOLET, VIOLET_DARK, VIOLET_LIGHT, type Px } from "./palette";

const STAND = 220;
const BIRTH_EVERY = 4;
const BIRTH_ANGRY = 3;
const BIRTH_POSE = 0.5;
const BROOD_MAX = 12;
const VOLLEY_EVERY = 3;
const BURROW_EVERY = 15;
const SINK = 1;
const TUNNEL = 120;
const TUNNEL_SPEED = 60;
const CRAWL = 10;

/** Poses: 7 per sac size (big, mid, small): 4 crawling, birth, spit, burrowing. */
const PER = 7;
const POSE_BIRTH = 4;
const POSE_SPIT = 5;
const POSE_BURROW = 6;
const SACS = 3;

/** A filled ellipse in whole-pixel rows, centred at (cx, cy). */
function blob(px: Px, cx: number, cy: number, rx: number, ry: number, col: string): void {
  for (let y = -ry; y <= ry; y++) {
    const w = Math.round(rx * Math.sqrt(1 - (y * y) / (ry * ry)));
    if (w > 0) px(cx - w, cy + y, w * 2, 1, col);
  }
}

/** 72×42, facing right. */
function paintQueen(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const sac = Math.floor(pose / PER);
  const b = pose % PER;
  const crawl = b < 4 ? b : 0;
  // Half sunk while burrowing
  const sink = b === POSE_BURROW ? 14 : 0;
  c.save();
  c.translate(0, sink);
  // Six legs under the body, rippling front to back
  for (let k = 0; k < 3; k++) {
    const x = -22 + k * 14;
    const up = (crawl + k) % 2 === 1 && b < 4 ? 2 : 0;
    for (const s of [-1, 1]) {
      px(x + s * 3, -7, 2, 3 - up, SHADOW);
      px(x + s * 5, -4 - up, 2, 4, OUTLINE);
      px(x + s * 6, -1, 2, 1, OUTLINE);
    }
  }
  // The long segmented body, low to the ground
  px(-35, -17, 54, 13, OUTLINE);
  for (let s = 0; s < 5; s++) {
    const x = -34 + s * 10;
    px(x, -16, 9, 11, BASE);
    px(x, -16, 9, 2, LIGHT);
    px(x, -7, 9, 2, SHADOW);
    px(x + 4, -13, 1, 1, VIOLET);
  }
  // The broad head with a crown of violet horns; raised to spit, mouth open
  const hy = b === POSE_SPIT ? -6 : 0;
  px(17, -24 + hy, 17, 17, OUTLINE);
  px(18, -23 + hy, 15, 15, BASE);
  px(18, -23 + hy, 15, 3, LIGHT);
  px(18, -11 + hy, 15, 3, SHADOW);
  for (let k = 0; k < 4; k++) {
    const hx = 19 + k * 4;
    const tall = k === 1 || k === 2 ? 6 : 4;
    px(hx, -24 + hy - tall, 2, tall, VIOLET);
    px(hx, -24 + hy - tall, 1, 1, VIOLET_LIGHT);
  }
  px(27, -19 + hy, 2, 2, ACID);
  px(23, -19 + hy, 2, 2, ACID);
  // Mandibles
  px(33, -12 + hy, 3, 2, OUTLINE);
  px(33, (b === POSE_SPIT ? -6 : -9) + hy, 3, 2, OUTLINE);
  if (b === POSE_SPIT) px(34, -10 + hy, 2, 3, ACID);
  // The egg sac on her back: violet, pulsing between sizes, open and glowing for a birth
  const [rx, ry] = [
    [15, 12],
    [13, 10],
    [10, 8],
  ][sac];
  const cy = -16 - ry + 2;
  blob(px, -12, cy, rx + 1, ry + 1, OUTLINE);
  blob(px, -12, cy, rx, ry, VIOLET);
  blob(px, -15, cy - 3, Math.max(2, rx - 6), Math.max(2, ry - 5), VIOLET_LIGHT);
  blob(px, -10, cy + 3, Math.max(2, rx - 4), Math.max(1, ry - 7), VIOLET_DARK);
  if (b === POSE_BIRTH) {
    px(-16, cy - ry, 8, 3, OUTLINE);
    px(-15, cy - ry + 1, 6, 2, ACID);
  }
  c.restore();
}

const v = { vx: 0, vy: 0 };

const near: number[] = [];

/** Squad-side units in the fight within 280 px, nearest first, for the volley to spread across. */
function squadTargets(game: BattleGame, x: number, y: number): number[] {
  const n = game.world.spatial.inRadius(x, y - 20, 280, hostileTo(TEAM_REGIME), near);
  const out: number[] = [];
  for (let k = 0; k < n; k++)
    if (game.fighting(near[k]) && !((game.unitDef(near[k]).tags ?? 0) & TAG_PROP)) out.push(near[k]);
  return out.sort((a, b) => Math.abs(game.core.pos.x[indexOf(a)] - x) - Math.abs(game.core.pos.x[indexOf(b)] - x));
}

/** Crawlers alive now. */
function brood(game: BattleGame): number {
  const def = game.content.units.index("brood.crawler");
  const q = game.world.query(game.c.unit, game.core.kind);
  const n = q.collect(true);
  let count = 0;
  for (let k = 0; k < n; k++) {
    const i = q.idx[k];
    if (game.core.kind.def[i] === def && !(game.c.unit.flags[i] & UNIT_DEAD)) count++;
  }
  return count;
}

/** Hidden below ground (not drawn, out of reach), or back up. */
function under(game: BattleGame, i: number, on: boolean): void {
  if (on) {
    game.c.unit.flags[i] |= UNIT_HIDDEN;
    game.core.body.flags[i] |= BODY_UNINDEXED;
  } else {
    game.c.unit.flags[i] &= ~UNIT_HIDDEN;
    game.core.body.flags[i] &= ~BODY_UNINDEXED;
  }
}

/** Births, volleys and the shriek (scratch: a the next birth, b the next volley, c 1 once she's shrieked, n the birth pose's end). */
function fight(game: BattleGame, id: number, i: number, dt: number): void {
  const { pos, health } = game.core;
  const s = scratch(game, id);
  const x = pos.x[i],
    y = pos.y[i];
  game.c.unit.facing[i] = advanceX(game) >= x ? 1 : -1;
  const f = game.c.unit.facing[i];
  if (s.c === 0 && health.hp[i] < health.max[i] / 2) {
    s.c = 1;
    game.shake(3);
    game.popup("SHRIEK", x, y - 50, 0xb88ae0ff);
  }
  if ((s.a -= dt) <= 0) {
    s.a = s.c ? BIRTH_ANGRY : BIRTH_EVERY;
    s.n = game.now + BIRTH_POSE;
    if (brood(game) < BROOD_MAX) {
      const count = 2 + game.rng.spawn.int(2);
      game.at(BIRTH_POSE, (g) => {
        if (!g.fighting(id)) return;
        const ii = indexOf(id);
        const sx = g.core.pos.x[ii] - f * 12,
          sy = g.core.pos.y[ii] - 30;
        for (let k = 0; k < count; k++)
          g.spawn("brood.crawler", sx + (k - 1) * 6, sy, { facing: f, vx: f * (30 + k * 20), vy: -140, force: true });
        g.effect("brood.splat", sx, sy);
      });
    }
  }
  if ((s.b -= dt) <= 0) {
    s.b = VOLLEY_EVERY;
    const targets = squadTargets(game, x, y);
    if (targets.length === 0) return;
    for (let k = 0; k < 3; k++)
      game.at(k * 0.2, (g) => {
        const tgt = targets[k % targets.length];
        if (!g.fighting(id) || !g.fighting(tgt)) return;
        const ii = indexOf(id),
          jj = indexOf(tgt);
        const p = g.core.pos;
        const gx = p.x[ii] + g.c.unit.facing[ii] * 34,
          gy = p.y[ii] - 22;
        lobAt(gx, gy, p.x[jj] + (g.rng.combat.next() - 0.5) * 12, p.y[jj], 300, 140, v);
        g.shoot("brood.glob", gx, gy, v.vx, v.vy, { owner: id });
        g.effect("brood.acid", gx, gy);
      });
    s.x = game.now + 0.6;
  }
}

const QUEEN_AI: AiMachine = {
  initial: "advance",
  states: {
    advance: {
      run(game, id, i, dt) {
        const go = game.core.pos.x[i] > advanceX(game) + STAND;
        game.c.intent.move[i] = go ? -1 : 0;
        fight(game, id, i, dt);
        if (!go) return "fight";
      },
    },
    fight: {
      run(game, id, i, dt) {
        game.c.intent.move[i] = 0;
        fight(game, id, i, dt);
        if (game.c.ai.t[i] >= BURROW_EVERY) return "sink";
      },
    },
    sink: {
      run(game, _id, i) {
        game.c.intent.move[i] = 0;
        const { pos } = game.core;
        game.effect("brood.rumble", pos.x[i] + (game.rng.fx.next() - 0.5) * 60, pos.y[i]);
        if (game.c.ai.t[i] >= SINK) return "tunnel";
      },
    },
    tunnel: {
      enter(game, id, i) {
        under(game, i, true);
        game.c.motor.speed[i] = TUNNEL_SPEED;
        // y: where she set off from, in true px (it outlasts an origin shift)
        scratch(game, id).y = game.core.pos.x[i] + game.origin.x;
      },
      run(game, id, i) {
        const { pos } = game.core;
        const f = advanceX(game) >= pos.x[i] ? 1 : -1;
        game.c.intent.move[i] = f;
        game.effect("brood.rumble", pos.x[i], game.terrain.surfaceY(pos.x[i], pos.y[i] - 20));
        const gone = Math.abs(pos.x[i] + game.origin.x - scratch(game, id).y);
        if (gone >= TUNNEL || game.c.ai.t[i] > TUNNEL / TUNNEL_SPEED + 1) return "erupt";
      },
    },
    erupt: {
      enter(game, id, i) {
        under(game, i, false);
        game.c.motor.speed[i] = CRAWL;
        const { pos } = game.core;
        game.explode(pos.x[i], pos.y[i] - 6, { r: 30, dig: 0.5, damage: 4, knock: 320 }, id, TEAM_REGIME);
        game.shake(4);
        splat(game, pos.x[i], pos.y[i] - 10);
      },
      run(game, _id, i) {
        game.c.intent.move[i] = 0;
        if (game.c.ai.t[i] >= 0.6) return "fight";
      },
    },
  },
};

/** States, in key order + 1. */
const ST_SINK = 3;
const ST_ERUPT = 5;

export const QUEEN: UnitDef = {
  name: "Brood Queen",
  hw: 35,
  h: 40,
  hp: 500 * 1.6,
  team: TEAM_REGIME,
  score: 9000,
  art: "brood.queen",
  pose(game, i) {
    const { ai } = game.c;
    const { health } = game.core;
    const s = scratch(game, game.world.idOf(i));
    const hurtSac = health.hp[i] < health.max[i] / 2 ? 1 : 0;
    const sac = hurtSac + (Math.floor(game.now * 1.5) & 1);
    let b = game.core.vel.vx[i] !== 0 ? Math.floor(game.now * 4) % 4 : 0;
    if (ai.state[i] === ST_SINK || ai.state[i] === ST_ERUPT) b = POSE_BURROW;
    else if (game.now < s.n) b = POSE_BIRTH;
    else if (game.now < s.x) b = POSE_SPIT;
    return Math.min(SACS - 1, sac) * PER + b;
  },
  layer: LAYER.VEHICLES,
  ai: { think: machine(QUEEN_AI), every: 3 },
  move: { speed: CRAWL, jump: 0, climb: 0, stepUp: 4 },
  tags: TAG_BOSS,
  corpse: 0.05,
  draw(game, i, x, y, sink) {
    if (game.sky.night > 0.3) sink.light(x - 12, y - 26, 26, 0xb6ff3a, game.sky.night * 0.4);
  },
  onDeath(game, id) {
    const i = indexOf(id);
    const { pos } = game.core;
    for (let k = 0; k < 4; k++) splat(game, pos.x[i] + (k - 1.5) * 16, pos.y[i] - 14);
    leaveWreck(game, id, (SACS - 1) * PER + POSE_BURROW, 0, 1.6);
    bossDown(game, id);
  },
};

export const QUEEN_BOSS: BossEntry = { id: "brood.queen", name: "Brood Queen", air: false };

export function installQueen(game: BattleGame): void {
  registerShapeArt(game.content, "brood.queen", {
    w: 76,
    h: 48,
    ox: 38,
    oy: 48,
    poses: PER * SACS,
    paint: paintQueen,
  });
  game.content.units.register("brood.queen", QUEEN);
}
