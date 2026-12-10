/**
 * Squad life between the shooting. Each player's stance drifts: now and then one pushes ahead of its slot or hangs
 * back (the flamethrower and the shotgun like it up front, the sniper and the rockets further back), and the whole
 * formation spreads out while a fight holds it up and closes up again on the march.
 *
 * Revives: when a player goes down, the nearest teammate on foot close by may run to them, kneel a moment and get
 * them back up where they fell, at half health, instead of the long wait for a parachute drop. A medic who goes down
 * or takes too long gives up, and the downed player drops back in as before.
 *
 * System: squad.life (late).
 */
import { BODY_GROUNDED, indexOf, type System } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { MODE_CHUTE, UNIT_DEAD, UNIT_HIDDEN } from "../game/components";
import { riding } from "./apc";
import { revive, SQUAD, SQUAD_SIZE } from "./squad";

/** Each player's lean off its slot, px: + ahead, − behind; a stance is picked within `STANCE_RANGE` of it. */
const STANCE_BIAS = [0, 8, -6, -10, -18, 14, -4, 4];
const STANCE_RANGE = 20;
/** Furthest a medic will run to a downed teammate, px across and up or down. */
const REACH_X = 170;
const REACH_Y = 48;
/** Chance a nearby teammate goes for a downed player at all. */
const REVIVE_CHANCE = 0.75;
/** Seconds kneeling to get someone up, and the most a medic spends on the job before giving up. */
export const KNEEL = 1.4;
const JOB = 6;

/** Called when a medic gets a teammate back up (chatter listens). */
export type ReviveListener = (medic: number, patient: number) => void;

export function lifeSystem(game: BattleGame, onRevive: ReviveListener): System {
  return {
    name: "squad.life",
    phase: "late",
    run(w, dt) {
      const sq = w.res(SQUAD);
      const r = game.rng.squad;
      const { pos, body } = game.core;
      const { unit, player, motor } = game.c;
      // Stances, and the formation's spread
      for (let p = 0; p < SQUAD_SIZE; p++) {
        if ((sq.stanceT[p] -= dt) <= 0) {
          sq.stanceT[p] = 5 + r.next() * 8;
          sq.stanceTo[p] = STANCE_BIAS[p] + (r.next() - 0.5) * 2 * STANCE_RANGE;
        }
        const d = sq.stanceTo[p] - sq.stance[p];
        sq.stance[p] += Math.max(-14 * dt, Math.min(14 * dt, d));
      }
      const wide = sq.holdT > 0 ? 1.25 : 1;
      sq.spread += (wide - sq.spread) * Math.min(1, dt * 0.8);

      // Medics on the job: kneel when there, give up when hit or too slow
      for (let m = 0; m < SQUAD_SIZE; m++) {
        const p = sq.patient[m];
        if (p < 0) continue;
        const mid = sq.players[m],
          pid = sq.players[p];
        if (mid === undefined || pid === undefined) continue;
        const mi = indexOf(mid),
          pi = indexOf(pid);
        const down = (unit.flags[pi] & UNIT_DEAD) !== 0 && !player.queued[pi];
        sq.jobT[m] += dt;
        if (!down || !game.fighting(mid) || sq.jobT[m] > JOB) {
          sq.patient[m] = -1;
          sq.medicOf[p] = -1;
          sq.kneelT[m] = 0;
          if (down) player.downT[pi] = Math.min(player.downT[pi], 0.6);
          continue;
        }
        const there = Math.abs(pos.x[mi] - pos.x[pi]) < 8 && Math.abs(pos.y[mi] - pos.y[pi]) < 14;
        const still = game.core.vel.vy[pi] === 0;
        if (there && still && body.flags[mi] & BODY_GROUNDED) sq.kneelT[m] += dt;
        if (sq.kneelT[m] < KNEEL) continue;
        sq.patient[m] = -1;
        sq.medicOf[p] = -1;
        sq.kneelT[m] = 0;
        revive(game, pid);
        game.flash(pos.x[pi], pos.y[pi] - 8, 30, 0x70ff98, 0.9, 0.5);
        game.popup(`P${p + 1} UP`, pos.x[pi], pos.y[pi] - 20, sq.colors[p]);
        onRevive(m, p);
      }

      // The newly downed: the nearest free teammate close by may come for them
      for (let p = 0; p < SQUAD_SIZE; p++) {
        const pid = sq.players[p];
        if (pid === undefined) continue;
        const pi = indexOf(pid);
        const down = (unit.flags[pi] & UNIT_DEAD) !== 0 && !player.queued[pi] && !(unit.flags[pi] & UNIT_HIDDEN);
        if (!down) {
          sq.tried[p] = 0;
          continue;
        }
        if (sq.tried[p] || sq.medicOf[p] >= 0) continue;
        sq.tried[p] = 1;
        if (!r.chance(REVIVE_CHANCE)) continue;
        let best = -1,
          bestD = REACH_X;
        for (let m = 0; m < SQUAD_SIZE; m++) {
          const mid = sq.players[m];
          if (m === p || mid === undefined || sq.patient[m] >= 0 || !game.fighting(mid) || riding(game, mid)) continue;
          const mi = indexOf(mid);
          if (motor.mode[mi] === MODE_CHUTE || Math.abs(pos.y[mi] - pos.y[pi]) > REACH_Y) continue;
          const d = Math.abs(pos.x[mi] - pos.x[pi]);
          if (d < bestD) {
            best = m;
            bestD = d;
          }
        }
        if (best < 0) continue;
        sq.patient[best] = p;
        sq.medicOf[p] = best;
        sq.kneelT[best] = 0;
        sq.jobT[best] = 0;
        // Hold the drop while help is on the way
        player.downT[pi] = JOB + 1;
      }
    },
  };
}
