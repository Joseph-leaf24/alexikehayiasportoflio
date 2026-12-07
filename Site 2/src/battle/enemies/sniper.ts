/**
 * The sniper (game.ts:3816-3822; its laser sight, PixelScene.tsx:2230): it holds its spot on high ground, paints its
 * target with a red laser for 0.9 s, then fires one hard, fast round. The laser runs steady and brighter just before
 * the shot, and at night the scope glints.
 */
import { indexOf, PARTICLE_EMISSIVE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_INFANTRY, type AiMachine, type ProjectileDef, type UnitDef, type WeaponDef } from "../game/defs";
import { UNIT_DEAD } from "../game/components";
import { TEAM_REGIME } from "../game/teams";
import { troopArt } from "../art";
import { infantryOptions, infantryTarget, patrolStep } from "./infantry";
import { scratch } from "./state";

const AIM = 0.9;
/** The last part of the aim, when the laser holds steady. */
const STEADY = 0.2;
const LASER = 0xff2a2aff;
const LASER_HOT = 0xff8a7aff;
const O = infantryOptions({ range: 290, reach: 200, grenades: false });

export const SNIPER_ROUND: ProjectileDef = {
  speed: 520,
  life: 0.8,
  damage: 2,
  chip: 1,
  impact: "hit.spark",
  look: { colors: [0xfff0e0ff, 0xff5a3aff, 0xff5a3aff, 0xb8321aff, 0xb8321aff], spacing: 1, flags: PARTICLE_EMISSIVE },
};

export const SNIPER_RIFLE: WeaponDef = {
  name: "Sniper rifle",
  range: 290,
  cadence: 2.4,
  spread: 0.02,
  projectile: "regime.sniper.round",
  flash: { color: 0xffc27a, radius: 26 },
  muzzleFx: "casing",
};

/** States, in order: their numbers (`ai.state` − 1) are what the laser checks. */
const SNIPER_AI: AiMachine = {
  initial: "patrol",
  states: {
    patrol: {
      enter(game, _id, i) {
        game.c.intent.fire[i] = 0;
      },
      run(game, _id, i, dt) {
        if (infantryTarget(game, i, dt, O)) return "aim";
        patrolStep(game, i, O);
      },
    },
    aim: {
      enter(game, id, i) {
        // a: when the shot goes (`game.now`), for the laser's last steady moment
        const s = scratch(game, id);
        s.a = game.now + Math.max(AIM, game.c.weapon.cd[i]);
        game.c.intent.fire[i] = 0;
        game.c.intent.move[i] = 0;
      },
      run(game, id, i, dt) {
        const tgt = infantryTarget(game, i, dt, O);
        if (!tgt) return "patrol";
        face(game, i, tgt);
        if (game.now >= scratch(game, id).a) return "fire";
      },
    },
    fire: {
      enter(game, id, i) {
        // n: the weapon's shot count when it squeezed the trigger: one more means the round is away
        scratch(game, id).n = game.c.weapon.shots[i];
        game.c.intent.fire[i] = 1;
      },
      run(game, id, i, dt) {
        const tgt = infantryTarget(game, i, dt, O);
        if (!tgt) return "patrol";
        face(game, i, tgt);
        if (game.c.weapon.shots[i] !== scratch(game, id).n || game.c.ai.t[i] > 1) {
          game.c.intent.fire[i] = 0;
          return "aim";
        }
      },
    },
  },
};

function face(game: BattleGame, i: number, tgt: number): void {
  game.c.unit.facing[i] = game.core.pos.x[indexOf(tgt)] >= game.core.pos.x[i] ? 1 : -1;
}

const AIMING = Object.keys(SNIPER_AI.states).indexOf("aim") + 1;

export const SNIPER: UnitDef = {
  name: "Sniper",
  hw: 3,
  h: 15,
  hp: 2 * 1.6,
  team: TEAM_REGIME,
  score: 200,
  art: troopArt("jungle", "sniper"),
  weapon: "regime.sniper.rifle",
  ai: { think: machine(SNIPER_AI), every: 3 },
  move: { speed: 20, jump: 200 },
  tags: TAG_INFANTRY,
  blastKills: true,
  deathFx: "death.trooper",
  corpse: 1.4,
  draw(game, i, x, y, sink) {
    if (game.c.unit.flags[i] & UNIT_DEAD) return;
    const f = game.c.unit.facing[i];
    const night = game.sky.night;
    if (night > 0.2) sink.light(x + f * 6, y - 10, 5, 0xffffff, night * 0.8);
    const tgt = game.c.intent.target[i];
    if (game.c.ai.state[i] !== AIMING || tgt === 0 || !game.fighting(tgt)) return;
    const id = game.world.idOf(i);
    const steady = scratch(game, id).a - game.now <= STEADY;
    const j = indexOf(tgt);
    const { pos, body } = game.core;
    const x0 = x + f * 7,
      y0 = y - 9;
    const dx = pos.x[j] - x0,
      dy = pos.y[j] - body.h[j] * 0.6 - y0;
    const len = Math.hypot(dx, dy);
    const steps = Math.floor(len / 3);
    const odd = Math.floor(game.now * 30) & 1;
    for (let k = 1; k <= steps; k++) {
      const px = x0 + (dx * k * 3) / len,
        py = y0 + (dy * k * 3) / len;
      if (game.terrain.solidAt(px, py)) break;
      if (!steady && ((k + odd) & 1) === 0) continue;
      sink.particle(Math.round(px), Math.round(py), 1, steady ? LASER_HOT : LASER, PARTICLE_EMISSIVE);
    }
  },
};

export function installSniper(game: BattleGame): void {
  const c = game.content;
  c.projectiles.register("regime.sniper.round", SNIPER_ROUND);
  c.weapons.register("regime.sniper.rifle", SNIPER_RIFLE);
  c.units.register("regime.sniper", SNIPER);
}
