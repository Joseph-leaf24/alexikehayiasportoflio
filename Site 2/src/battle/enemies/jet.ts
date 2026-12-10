/**
 * Jets on bombing runs: they streak right to left across the top of the view and drop their bombs over the squad. The
 * bomber, fighter and attacker carry a few; the heavy bomber flies high and slow and lays a carpet; the dive bomber
 * dives at the squad, lets go low down and pulls back up; the rocket jet fires three rockets ahead of it. Fighters
 * draw a pale streak at speed, low jets a shadow on the ground; shot down, they crash and explode where they land.
 */
import { indexOf, PARTICLE_EMISSIVE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_FLYING, type AiMachine, type ProjectileDef, type UnitDef } from "../game/defs";
import { UNIT_DEAD } from "../game/components";
import { TEAM_REGIME } from "../game/teams";
import { jetArt, JETS, type JetType } from "../art/vehicles";
import { GRAVITY } from "../physics/locomotion";
import { LAYER } from "../render/layers";
import type { ScheduleEntry } from "./schedule";
import { scratch } from "./state";
import { advanceX, crash } from "./vehicle";

interface Plane {
  speed: number;
  bombs: number;
  /** Up to this many more. */
  more: number;
  hp: number;
  hw: number;
  /** Seconds between bombs. */
  drop: number;
  high?: boolean;
  /** Weight in the mix of runs. */
  weight: number;
}

/** The jet types (hp × 1.6 below), with each one's share of the runs. */
const PLANES: Record<JetType, Plane> = {
  bomber: { speed: 170, bombs: 8, more: 4, hp: 4, hw: 26, drop: 0.25, weight: 2 },
  fighter: { speed: 300, bombs: 2, more: 0, hp: 2, hw: 14, drop: 0.25, weight: 2 },
  attacker: { speed: 230, bombs: 4, more: 0, hp: 2, hw: 15, drop: 0.25, weight: 2 },
  heavy: { speed: 120, bombs: 18, more: 8, hp: 7, hw: 40, drop: 0.12, high: true, weight: 1 },
  dive: { speed: 210, bombs: 1, more: 0, hp: 2, hw: 15, drop: 0.25, weight: 2 },
  rocketjet: { speed: 260, bombs: 3, more: 1, hp: 2, hw: 16, drop: 0.25, weight: 2 },
};

const BOMB: ProjectileDef = {
  art: "ord.bomb",
  speed: 0,
  life: 4,
  damage: 0,
  gravity: GRAVITY,
  radius: 1,
  explode: { r: 20 },
  look: { colors: [0x24242aff, 0x6a7080ff], spacing: 1, size: 2 },
};

/** Just past the squad, and a little behind it: the bombing window. */
const over = (game: BattleGame, x: number) => {
  const adv = advanceX(game);
  return x > adv - 80 && x < adv + 120;
};

function jetAi(type: JetType, p: Plane): AiMachine {
  return {
    initial: "run",
    states: {
      run: {
        enter(game, id, i) {
          // n: bombs (rockets) left; a: the next drop (`game.now`); c: the dive's stage; y: its cruising height
          const s = scratch(game, id);
          s.n = p.bombs + game.rng.ai.int(p.more + 1);
          // Off a carrier's deck, it climbs to cruise at the usual height
          s.y = Math.min(game.core.pos.y[i], game.camera.top + 50);
        },
        run(game, id, i) {
          const { intent } = game.c;
          const { pos, vel } = game.core;
          intent.move[i] = -1;
          const s = scratch(game, id);
          intent.up[i] = pos.y[i] > s.y + 3 ? 0.8 : 0;
          const x = pos.x[i];
          if (x < game.camera.left - 80) {
            game.world.destroy(id);
            return;
          }
          if (type === "rocketjet") {
            // Three rockets down at the ground ahead of the squad, once in range
            if (s.n > 0 && x < advanceX(game) + 260 && game.now >= s.a) {
              s.n--;
              s.a = game.now + 0.2;
              const tx = advanceX(game) + game.rng.ai.next() * 80;
              const a = Math.atan2(game.terrain.surfaceY(tx, pos.y[i]) - pos.y[i], tx - x);
              game.shoot("regime.rocket", x - 8, pos.y[i] + 4, Math.cos(a) * 110, Math.sin(a) * 110, { owner: id });
            }
            return;
          }
          if (type === "dive") {
            const ground = game.terrain.surfaceY(x, pos.y[i]);
            if (s.c === 0 && s.n > 0 && over(game, x + 60)) s.c = 1;
            if (s.c === 1) {
              intent.up[i] = -1;
              if (pos.y[i] >= ground - 64) {
                s.c = 2;
                s.n = 0;
                game.shoot("regime.bomb", x, pos.y[i] + 5, vel.vx[i] * 0.55, Math.max(60, vel.vy[i] * 0.8), {
                  owner: id,
                });
              }
            } else if (s.c === 2) {
              intent.up[i] = 0.7;
              if (pos.y[i] <= s.y) s.c = 3;
            }
            return;
          }
          if (s.n > 0 && over(game, x) && game.now >= s.a) {
            s.n--;
            s.a = game.now + p.drop;
            game.shoot("regime.bomb", x, pos.y[i] + 2, vel.vx[i] * 0.5, 0, { owner: id });
          }
        },
      },
    },
  };
}

function jetDef(type: JetType): UnitDef {
  const p = PLANES[type];
  return {
    name: `Jet (${type})`,
    hw: p.hw,
    h: 8,
    hp: p.hp * 1.6,
    team: TEAM_REGIME,
    score: Math.round(p.hp * 250),
    art: jetArt(type),
    pose: (game, i) => (game.c.unit.flags[i] & UNIT_DEAD ? 2 : Math.floor(game.now * 30) & 1),
    layer: LAYER.VEHICLES,
    ai: { think: machine(jetAi(type, p)), every: 2 },
    move: { fly: true, speed: p.speed },
    tags: TAG_FLYING,
    corpse: 12,
    draw(game, i, x, y, sink) {
      if (game.c.unit.flags[i] & UNIT_DEAD) return;
      const f = game.c.unit.facing[i];
      // A pale streak behind fighters
      if (type === "fighter")
        for (let k = 0; k < 8; k++)
          sink.particle(Math.round(x - f * (p.hw + 2 + k * 3)), Math.round(y - 4), 1, 0xe8f0ff60, PARTICLE_EMISSIVE);
      // A shadow on the ground under low jets
      const gy = game.terrain.surfaceY(x, y);
      const lift = gy - y;
      if (lift > 140) return;
      const half = Math.round(p.hw * (1 - lift / 200));
      for (let k = -half; k <= half; k += 2) sink.particle(Math.round(x + k), Math.round(gy - 1), 1, 0x0000004c, 0);
    },
    onDeath(game, id) {
      const i = indexOf(id);
      crash(game, id, 26, game.core.vel.vx[i] * 0.6);
    },
  };
}

const TOTAL = JETS.reduce((t, k) => t + PLANES[k].weight, 0);

/** One run at a time, the type by the mix. */
export const JET_ENTRY: ScheduleEntry = {
  id: "regime.jet.bomber",
  every: [25, 45],
  max: 1,
  counts: JETS.filter((k) => k !== "bomber").map((k) => `regime.jet.${k}`),
  air: true,
  spawn(game, x) {
    let r = game.rng.spawn.next() * TOTAL;
    let type: JetType = "bomber";
    for (const k of JETS)
      if ((r -= PLANES[k].weight) < 0) {
        type = k;
        break;
      }
    const top = game.camera.top;
    const y = PLANES[type].high ? top + 14 + game.rng.spawn.next() * 10 : top + 20 + game.rng.spawn.next() * 30;
    // Clear of anything standing up into the sky along its run (a peak, a tower), or it would fly through it
    let peak = Infinity;
    for (let px = game.camera.left - 100; px <= x + 60; px += 16) peak = Math.min(peak, game.terrain.surfaceY(px, 0));
    return game.spawn(`regime.jet.${type}`, x + 20, Math.min(y, peak - 24), { facing: -1 }) ? 1 : 0;
  },
};

export function installJets(game: BattleGame): void {
  game.content.projectiles.register("regime.bomb", BOMB);
  for (const type of JETS) game.content.units.register(`regime.jet.${type}`, jetDef(type));
}
