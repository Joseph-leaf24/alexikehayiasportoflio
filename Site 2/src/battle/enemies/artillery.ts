/**
 * Artillery: the guns a level digs in behind sandbags (its "howitzer", "rocketpod",
 * "flakgun" and "samsite" spawns), and a battery the Regime brings up now and then. A piece never moves: it trains
 * on the nearest squad member in range and fires. The howitzer lobs a heavy shell, the rocket pod ripples off a
 * salvo of six, the flak gun pumps out airbursts (at anything flying first), the SAM site sends up a pair of homing
 * missiles. In chaos mode they reload twice as fast. Destroyed, a piece's ammunition cooks off in a few blasts and it
 * leaves a burning wreck.
 */
import { BODY_GROUNDED, indexOf } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { machine } from "../game/core";
import { TAG_ARMOURED, type AiMachine, type ProjectileDef, type UnitDef } from "../game/defs";
import { TEAM_REGIME } from "../game/teams";
import { GUN_AIMS, GUN_KINDS, GUN_WRECK, gunArt, type GunKind } from "../art/artillery";
import { lobAt } from "../physics/weapons";
import { muzzle } from "../render/beams";
import { LAYER } from "../render/layers";
import { homeMissile } from "./rocket";
import type { ScheduleEntry } from "./schedule";
import { scratch } from "./state";
import { leaveWreck, scanFor } from "./vehicle";

const SHELL_GRAVITY = 300;
const ROCKET_GRAVITY = 160;
const FLAK_SPEED = 360;

export const GUN_SHELL: ProjectileDef = {
  art: "ord.shell",
  speed: 260,
  life: 5,
  damage: 0,
  gravity: SHELL_GRAVITY,
  radius: 1.5,
  explode: { r: 26 },
  trail: "enemies.smoke",
  trailRate: 6,
  look: { colors: [0xffe27aff, 0x3a3f4fff], size: 3 },
  glow: { color: 0xffc860, radius: 10, intensity: 0.6 },
};

export const GUN_ROCKET: ProjectileDef = {
  art: "ord.rocket",
  speed: 220,
  life: 5,
  damage: 0,
  gravity: ROCKET_GRAVITY,
  explode: { r: 16 },
  trail: "enemies.smoke",
  trailRate: 30,
  look: { colors: [0x9aa08aff, 0x9aa08aff, 0xff9a2aff], spacing: 1 },
  glow: { color: 0xff9a2a, radius: 12, intensity: 0.8 },
};

/** The events director's rocket barrage: a bigger warhead on a longer, brighter trail, fired in from off the map. */
export const BARRAGE_ROCKET: ProjectileDef = {
  ...GUN_ROCKET,
  speed: 300,
  explode: { r: 20 },
  trailRate: 40,
  glow: { color: 0xff8a2a, radius: 16, intensity: 0.9 },
};

/** A flak round: bursts where its fuse is set to, near the target, not on what it passes. */
export const GUN_FLAK: ProjectileDef = {
  speed: FLAK_SPEED,
  life: 1,
  damage: 0,
  fuse: true,
  radius: 1,
  explode: { r: 13, dig: 0.4 },
  look: { colors: [0xffe27aff, 0xd8b048ff], size: 2 },
};

interface GunSpec {
  kind: GunKind;
  name: string;
  hp: number;
  score: number;
  range: number;
  /** How far up or down a target may be, px. */
  reach: number;
  /** Seconds between salvos, a random point in this range. */
  reload: readonly [number, number];
  /** Rounds per salvo, and seconds between them. */
  salvo: number;
  gap: number;
  /** The muzzle: the barrel's root from the pivot, its length, and how far the art turns it for an aim. */
  root: readonly [number, number];
  len: number;
  turn: number;
  fire: (game: BattleGame, id: number, gx: number, gy: number, tgt: number) => void;
}

const v = { vx: 0, vy: 0 };
const jitter = (game: BattleGame, d: number) => (game.rng.combat.next() - 0.5) * d;

function blast(game: BattleGame, gx: number, gy: number, color: number, shake: number): void {
  muzzle(game, gx, gy, color);
  game.flash(gx, gy, 30, color, 1.8, 0.1);
  game.effect("enemies.puff", gx, gy);
  game.shake(shake);
}

const SPECS: readonly GunSpec[] = [
  {
    kind: "howitzer",
    name: "Howitzer",
    hp: 40,
    score: 1400,
    range: 640,
    reach: 260,
    reload: [3.2, 4.4],
    salvo: 1,
    gap: 0,
    root: [-6, -15],
    len: 34,
    turn: 1,
    fire(game, id, gx, gy, tgt) {
      const j = indexOf(tgt);
      const { pos } = game.core;
      lobAt(gx, gy, pos.x[j] + jitter(game, 40), pos.y[j], SHELL_GRAVITY, 260, v);
      game.shoot("regime.gun.shell", gx, gy, v.vx, v.vy, { owner: id });
      blast(game, gx, gy, 0xffe27a, 2.5);
      game.effect("enemies.smoke", gx, gy);
    },
  },
  {
    kind: "rocketpod",
    name: "Rocket pod",
    hp: 30,
    score: 1200,
    range: 560,
    reach: 260,
    reload: [5.5, 7],
    salvo: 6,
    gap: 0.14,
    root: [-2, -20],
    len: 18,
    turn: 0.85,
    fire(game, id, gx, gy, tgt) {
      const j = indexOf(tgt);
      const { pos } = game.core;
      lobAt(gx, gy, pos.x[j] + jitter(game, 90), pos.y[j], ROCKET_GRAVITY, 220, v);
      game.shoot("regime.gun.rocket", gx, gy, v.vx, v.vy, { owner: id });
      blast(game, gx, gy, 0xff9a2a, 1.2);
      // The back blast
      const f = game.c.unit.facing[indexOf(id)];
      game.effect("enemies.puff", gx - f * 34, gy + 6, { vx: -f * 40 });
    },
  },
  {
    kind: "flakgun",
    name: "Flak gun",
    hp: 24,
    score: 900,
    range: 380,
    reach: 420,
    reload: [1.6, 2.4],
    salvo: 4,
    gap: 0.12,
    root: [1, -17],
    len: 26,
    turn: 1.45,
    fire(game, id, gx, gy, tgt) {
      const j = indexOf(tgt);
      const { pos, body } = game.core;
      const tx = pos.x[j] + jitter(game, 30),
        ty = pos.y[j] - body.h[j] / 2 + jitter(game, 30);
      const d = Math.hypot(tx - gx, ty - gy);
      const p = game.shoot("regime.gun.flak", gx, gy, ((tx - gx) / d) * FLAK_SPEED, ((ty - gy) / d) * FLAK_SPEED, {
        owner: id,
      });
      if (p) game.c.projectile.life[indexOf(p)] = d / FLAK_SPEED;
      blast(game, gx, gy, 0xffe27a, 0.8);
    },
  },
  {
    kind: "samsite",
    name: "SAM site",
    hp: 28,
    score: 1100,
    range: 560,
    reach: 420,
    reload: [4.5, 6],
    salvo: 2,
    gap: 0.5,
    root: [0, -19],
    len: 12,
    turn: 1.2,
    fire(game, id, gx, gy, tgt) {
      const j = indexOf(tgt);
      const { pos, body } = game.core;
      const f = game.c.unit.facing[indexOf(id)];
      const a = f > 0 ? -1 : Math.PI + 1;
      const p = game.shoot("regime.missile", gx, gy, Math.cos(a) * 150, Math.sin(a) * 150, { owner: id });
      if (p) homeMissile(game, p, pos.x[j], pos.y[j] - body.h[j] / 2);
      blast(game, gx, gy, 0xff5a3a, 1);
      game.effect("enemies.smoke", gx, gy);
    },
  },
];

/** Its barrel's angle at the target, facing right (negative is up): a lob for the guns that lob, else straight. */
function aimAt(game: BattleGame, spec: GunSpec, i: number, tgt: number): number {
  const { pos } = game.core;
  const j = indexOf(tgt);
  const dx = Math.abs(pos.x[j] - pos.x[i]);
  if (spec.kind === "howitzer" || spec.kind === "rocketpod") {
    lobAt(0, 0, dx, pos.y[j] - pos.y[i], spec.kind === "howitzer" ? SHELL_GRAVITY : ROCKET_GRAVITY, 240, v);
    return Math.atan2(v.vy, v.vx);
  }
  return Math.atan2(pos.y[j] - 10 - (pos.y[i] - 16), dx);
}

function gunAi(spec: GunSpec): AiMachine {
  return {
    initial: "fight",
    states: {
      fight: {
        run(game, id, i, dt) {
          const { intent, ai, unit } = game.c;
          const { pos, health } = game.core;
          intent.move[i] = 0;
          if (health.hp[i] < health.max[i] / 2 && game.rng.fx.chance(0.25))
            game.effect("enemies.smoke", pos.x[i], pos.y[i] - 14);
          // a: the reload; b: when it last fired (the recoil pose); c: the barrel's angle; n: rounds left; x: their clock
          const s = scratch(game, id);
          if ((ai.scanT[i] -= dt) <= 0) {
            ai.scanT[i] = 0.4;
            const air = spec.kind === "flakgun" || spec.kind === "samsite";
            intent.target[i] = game.camera.inViewX(pos.x[i], 40) ? pickTarget(game, i, spec, air) : 0;
          }
          const tgt = intent.target[i];
          if (tgt === 0 || !game.fighting(tgt)) {
            intent.target[i] = 0;
            s.n = 0;
            return;
          }
          const j = indexOf(tgt);
          unit.facing[i] = pos.x[j] >= pos.x[i] ? 1 : -1;
          s.c = aimAt(game, spec, i, tgt);
          if (s.n > 0) {
            if ((s.x -= dt) > 0) return;
            s.x = spec.gap;
            s.n--;
          } else {
            if ((s.a -= dt * game.more(2)) > 0) return;
            s.a = spec.reload[0] + game.rng.combat.next() * (spec.reload[1] - spec.reload[0]);
            s.n = spec.salvo - 1;
            s.x = spec.gap;
          }
          const f = unit.facing[i];
          const a = Math.max(-1.4, s.c);
          const gx = pos.x[i] + f * (spec.root[0] + Math.cos(a) * spec.len),
            gy = pos.y[i] + spec.root[1] + Math.sin(a) * spec.len;
          spec.fire(game, id, gx, gy, tgt);
          s.b = game.now;
        },
      },
    },
  };
}

/** The nearest squad member in range; the anti-air pieces look for anything flying first. */
function pickTarget(game: BattleGame, i: number, spec: GunSpec, air: boolean): number {
  if (air) {
    const up = scanFor(game, i, spec.range, spec.reach, false, 60);
    if (up && (game.core.body.flags[indexOf(up)] & BODY_GROUNDED) === 0) return up;
  }
  return scanFor(game, i, spec.range, spec.reach, false, 14);
}

/** The barrel angle nearest its aim, resting or (just after a shot) recoiled. */
function gunPose(spec: GunSpec) {
  return (game: BattleGame, i: number): number => {
    const s = scratch(game, game.world.idOf(i));
    const aim = s.c / spec.turn;
    let k = 0,
      best = Infinity;
    for (let a = 0; a < GUN_AIMS.length; a++) {
      const d = Math.abs(GUN_AIMS[a] - aim);
      if (d < best) {
        best = d;
        k = a;
      }
    }
    return k * 2 + (s.b > 0 && game.now - s.b < 0.16 ? 1 : 0);
  };
}

function gunDef(spec: GunSpec): UnitDef {
  return {
    name: spec.name,
    hw: 14,
    h: 18,
    hp: spec.hp * 1.6,
    team: TEAM_REGIME,
    score: spec.score,
    art: gunArt(spec.kind),
    pose: gunPose(spec),
    layer: LAYER.VEHICLES,
    ai: { think: machine(gunAi(spec)), every: 2 },
    move: { speed: 0, jump: 0, climb: 0 },
    tags: TAG_ARMOURED,
    armour: 0.5,
    corpse: 0.05,
    onDeath(game, id) {
      const i = indexOf(id);
      const x = game.core.pos.x[i],
        y = game.core.pos.y[i];
      // Its ammunition cooks off
      for (let k = 1; k <= 3; k++)
        game.at(k * 0.22, (g) => {
          const r = g.rng.fx;
          g.explode(x + (r.next() - 0.5) * 26, y - 6 - r.next() * 10, { r: 10 + r.next() * 8 }, 0, 0);
        });
      game.shake(3);
      leaveWreck(game, id, GUN_WRECK, 28);
    },
  };
}

export const GUNS: Readonly<Record<GunKind, UnitDef>> = Object.fromEntries(
  SPECS.map((s) => [s.kind, gunDef(s)])
) as Record<GunKind, UnitDef>;

/** The unit a level's gun spawn is. */
export const gunUnit = (kind: GunKind) => `regime.${kind}`;

/** Now and then a battery dug in ahead: one or two pieces. */
export const ARTILLERY_ENTRY: ScheduleEntry = {
  id: gunUnit("howitzer"),
  every: [40, 75],
  max: 2,
  counts: GUN_KINDS.filter((k) => k !== "howitzer").map(gunUnit),
  air: false,
  from: 2,
  spawn(game, x, y) {
    const r = game.rng.spawn;
    let n = 0;
    for (let k = r.chance(0.5) ? 2 : 1; k > 0; k--)
      if (game.spawn(gunUnit(GUN_KINDS[r.int(GUN_KINDS.length)]), x + k * 40, y, { facing: -1 })) n++;
    return n;
  },
};

export function installArtillery(game: BattleGame): void {
  const c = game.content;
  c.projectiles.register("regime.gun.shell", GUN_SHELL);
  c.projectiles.register("regime.gun.rocket", GUN_ROCKET);
  c.projectiles.register("regime.barrage.rocket", BARRAGE_ROCKET);
  c.projectiles.register("regime.gun.flak", GUN_FLAK);
  for (const s of SPECS) c.units.register(gunUnit(s.kind), GUNS[s.kind]);
}
