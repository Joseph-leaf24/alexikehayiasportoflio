/**
 * Boss: the walker mech (`updateWalker`'s mech branch, game.ts:5677-5734; `drawMech`, art.ts:2715-2770). It strides
 * in, each step shaking the ground and kicking dust at both feet, to 150 px ahead of the squad; there it sways, rakes
 * them with its gun arm, fires three-rocket volleys from its pod, and stomps whoever comes within 40 px. Destroyed,
 * its legs buckle before it goes up, and its wreck stays for the rest of the level.
 */
import { indexOf } from "@/engine";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_ARMOURED, TAG_BOSS, type AiMachine, type UnitDef, type WeaponDef } from "../../game/defs";
import { TEAM_REGIME } from "../../game/teams";
import { MECH_AIMS, MECH_BUCKLE, MECH_STEPS, MECH_WRECK } from "../../art/vehicles";
import { LAYER } from "../../render/layers";
import { REGIME_RIFLE } from "../infantry";
import { scratch } from "../state";
import { advanceX, leaveWreck, scanFor, wreckPose } from "../vehicle";
import { bossDown, type BossEntry } from "./index";
import { nearestAim, raise } from "./tank";

const VOLLEY_EVERY = 3.2;
const STOMP_RANGE = 40;
const STOMP_EVERY = 2.5;
/** Walk frames per second. */
const STRIDE = 4;

export const WALKER_GUN: WeaponDef = {
  ...REGIME_RIFLE,
  name: "Walker gun",
  range: 280,
  speed: 190,
  cadence: 0.08,
  burst: 7,
  burstPause: 1.3,
  pauseJitter: 0,
  muzzleX: 30,
  muzzleY: -38,
};

/** Its walk frame now: from the clock while it walks. */
const step = (game: BattleGame, i: number) =>
  game.core.vel.vx[i] !== 0 ? Math.floor(game.now * STRIDE + i) % MECH_STEPS : 0;

function fight(game: BattleGame, id: number, i: number, dt: number): void {
  const { intent, ai, unit } = game.c;
  const { pos } = game.core;
  const s = scratch(game, id);
  // n: the last walk frame (a new one is a footfall); a: the volley; b: the stomp
  const fr = step(game, i);
  if (fr !== s.n && game.core.vel.vx[i] !== 0 && (fr === 0 || fr === MECH_STEPS / 2)) {
    game.shake(2);
    game.effect("dust.kick", pos.x[i] - 8, pos.y[i]);
    game.effect("dust.kick", pos.x[i] + 8, pos.y[i]);
  }
  s.n = fr;
  if ((ai.scanT[i] -= dt) <= 0) {
    ai.scanT[i] = 0.3;
    intent.target[i] = scanFor(game, i, 300, 220, false, 38);
  }
  const tgt = intent.target[i];
  if (tgt === 0 || !game.fighting(tgt)) {
    intent.target[i] = 0;
    intent.fire[i] = 0;
    return;
  }
  const j = indexOf(tgt);
  unit.facing[i] = pos.x[j] >= pos.x[i] ? 1 : -1;
  intent.fire[i] = 1;
  if ((s.b -= dt) <= 0 && Math.abs(pos.x[j] - pos.x[i]) < STOMP_RANGE && Math.abs(pos.y[j] - pos.y[i]) < 20) {
    s.b = STOMP_EVERY;
    game.explode(
      pos.x[i] + unit.facing[i] * 10,
      pos.y[i] - 2,
      { r: 22, dig: 0, damage: 4, knock: 260 },
      id,
      TEAM_REGIME
    );
    game.shake(3);
  }
  if ((s.a -= dt) > 0) return;
  s.a = VOLLEY_EVERY;
  for (let k = 0; k < 3; k++)
    game.at(k * 0.16, (g) => {
      if (!g.fighting(id) || !g.fighting(tgt)) return;
      const ii = indexOf(id),
        jj = indexOf(tgt);
      const p = g.core.pos;
      const x = p.x[ii] - g.c.unit.facing[ii] * 2,
        y = p.y[ii] - 50;
      const a = Math.atan2(p.y[jj] - 8 - y, p.x[jj] - x) + (g.rng.combat.next() - 0.5) * 0.25;
      g.shoot("regime.rocket", x, y, Math.cos(a) * 110, Math.sin(a) * 110 - 40, { owner: id });
      g.effect("enemies.puff", x, y);
    });
}

const WALKER_AI: AiMachine = {
  initial: "advance",
  states: {
    advance: {
      run(game, id, i, dt) {
        const go = game.core.pos.x[i] > advanceX(game) + 150;
        game.c.intent.move[i] = go ? -1 : 0;
        fight(game, id, i, dt);
        if (!go) return "fight";
      },
    },
    fight: {
      run(game, id, i, dt) {
        // A slow idle sway on the spot
        game.c.intent.move[i] = 0;
        fight(game, id, i, dt);
      },
    },
  },
};

export const WALKER: UnitDef = {
  name: "Walker",
  hw: 16,
  h: 56,
  hp: 300 * 1.6,
  team: TEAM_REGIME,
  score: 6000,
  art: "boss.mech",
  pose(game, i) {
    const tgt = game.c.intent.target[i];
    const aim = tgt !== 0 && game.fighting(tgt) ? nearestAim(MECH_AIMS, raise(game, i, tgt, 40)) : 0;
    const sway = game.core.vel.vx[i] === 0 ? Math.floor(game.now * 0.8 + i) & 1 : 0;
    return aim * MECH_STEPS + (game.core.vel.vx[i] !== 0 ? step(game, i) : sway);
  },
  layer: LAYER.VEHICLES,
  weapon: "boss.mech.gun",
  ai: { think: machine(WALKER_AI), every: 3 },
  move: { speed: 20, jump: 0, climb: 0, stepUp: 3 },
  tags: TAG_BOSS | TAG_ARMOURED,
  corpse: 0.05,
  onDeath(game, id) {
    // Its legs buckle, 0.3 s a stage, before the blasts take it; the wreck stays for the level
    const w = leaveWreck(game, id, MECH_BUCKLE, 0, 600);
    game.at(0.3, (g) => wreckPose(g, w, MECH_BUCKLE + 1));
    game.at(0.6, (g) => wreckPose(g, w, MECH_WRECK));
    bossDown(game, id, 0.6);
  },
};

export const WALKER_BOSS: BossEntry = { id: "boss.mech", name: "Walker", air: false };

export function installWalker(game: BattleGame): void {
  game.content.weapons.register("boss.mech.gun", WALKER_GUN);
  game.content.units.register("boss.mech", WALKER);
}
