/**
 * The Brood's spitter: a hunched creature with a swollen throat sac that lobs a glob of acid every 2.2 s (+ up to
 * 1 s); the glob bursts in a small digging blast and leaves acid on the ground that flows and eats (the engine's
 * `ACID` liquid). It drips acid as it walks; the glob glows and trails at night.
 */
import { hash2, indexOf, materials, PARTICLE_EMISSIVE, TILE } from "@/engine";
import { registerShapeArt } from "../../art";
import type { BattleGame } from "../../game/BattleGame";
import { machine } from "../../game/core";
import { TAG_INFANTRY, type ProjectileDef, type UnitDef, type WeaponDef } from "../../game/defs";
import { TEAM_REGIME } from "../../game/teams";
import { humanoidPose, POSE_IDLE, POSE_JUMP } from "../../render/poses";
import { infantryAi } from "../infantry";
import { ACID, BASE, LIGHT, OUTLINE, pen, SHADOW, splat, VIOLET, VIOLET_DARK } from "./palette";

const RANGE = 200;
const EVERY = 2.2;
const CHARGE = 0.3;
/** Poses: 4 walking, the charge (sac bulged), the spit (head thrust out). */
const WALKS = 4;
const POSE_CHARGE = WALKS;
const POSE_SPIT = WALKS + 1;

/** 10×13, facing right: two legs, a hunched back, a long neck, a violet throat sac with acid glowing inside. */
function paintSpitter(c: CanvasRenderingContext2D, pose: number): void {
  const px = pen(c);
  const walk = pose < WALKS ? pose : 0;
  const bulge = pose === POSE_CHARGE ? 2 : 0;
  const spit = pose === POSE_SPIT;
  // Legs: bent back, stepping by turns
  const step = [1, 0, -1, 0][walk];
  px(-2 - step, -4, 2, 3, SHADOW);
  px(-3 - step, -1, 3, 1, OUTLINE);
  px(1 + step, -4, 2, 3, BASE);
  px(1 + step, -1, 3, 1, OUTLINE);
  // The hunched body
  px(-4, -10, 7, 7, OUTLINE);
  px(-3, -9, 5, 5, BASE);
  px(-3, -9, 4, 1, LIGHT);
  px(-3, -5, 5, 1, SHADOW);
  px(-4, -9, 1, 2, VIOLET);
  // The neck and head: up and forward, thrust out further for the spit
  const hx = spit ? 4 : 2,
    hy = spit ? -10 : -12;
  px(2, -10, 2, 3, BASE);
  px(hx, hy, 4, 3, OUTLINE);
  px(hx, hy + 1, 3, 1, BASE);
  px(hx + 1, hy, 1, 1, ACID);
  if (spit) px(hx + 4, hy + 1, 1, 1, ACID);
  // The throat sac under the neck: violet with acid inside, bulging before a shot
  px(2, -7, 3 + bulge, 3 + Math.min(1, bulge), VIOLET_DARK);
  px(3, -6, 1 + bulge, 1 + Math.min(1, bulge), VIOLET);
  px(3, -6, 1, 1, ACID);
}

export const BROOD_GLOB: ProjectileDef = {
  speed: 140,
  life: 3,
  damage: 0,
  gravity: 300,
  radius: 2,
  explode: { r: 12, damage: 2, fx: "brood.splat" },
  look: { colors: [0xb6ff3aff, 0x7fbf3fc0, 0x7fbf3f60], size: 2, flags: PARTICLE_EMISSIVE },
  glow: { color: 0xb6ff3a, radius: 10, intensity: 0.5 },
  trail: "brood.acid",
  trailRate: 12,
};

export const SPITTER_GLOB: WeaponDef = {
  name: "Acid glob",
  range: RANGE,
  cadence: EVERY,
  burstPause: EVERY,
  pauseJitter: 1 / EVERY,
  projectile: "brood.glob",
  lob: 140,
  muzzleX: 5,
  muzzleY: -11,
};

/** Who throws acid: blasts of theirs this size leave it on the ground. */
const ACID_THROWERS = ["brood.spitter", "brood.queen"];
const GLOB_R = 12;

/** 2–3 empty cells on the surface where a glob burst turned to acid, to flow and eat. */
function spill(game: BattleGame, x: number, y: number): void {
  const t = game.terrain;
  const col0 = Math.floor(x / TILE);
  const n = 2 + game.rng.combat.int(2);
  for (let k = 0; k < n; k++) {
    const col = col0 + k - 1;
    const sy = t.surfaceY(col * TILE + TILE / 2, y - 24);
    const row = Math.floor(sy / TILE) - 1;
    if (row > 0 && t.get(col, row) === materials.AIR) t.set(col, row, materials.ACID);
  }
}

const spitterAi = machine(infantryAi({ range: RANGE, push: 24, sight: false, grenades: false }));

/** Its thinking, and acid dripping from its mouth as it walks: in the simulation, so drawing never changes it. */
function spitterThink(game: BattleGame, id: number, i: number, dt: number): void {
  spitterAi(game, id, i, dt);
  if (game.core.vel.vx[i] !== 0 && hash2(i, game.world.time.tick) < 0.3) {
    const f = game.c.unit.facing[i];
    game.effect("brood.acid", game.core.pos.x[i] + f * 4, game.core.pos.y[i] - 10);
  }
}

export const SPITTER: UnitDef = {
  name: "Spitter",
  hw: 4,
  h: 12,
  hp: 4 * 1.6,
  team: TEAM_REGIME,
  score: 200,
  art: "brood.spitter",
  pose(game, i) {
    const { weapon, intent } = game.c;
    const cd = weapon.cd[i];
    if (intent.fire[i]) {
      if (cd > EVERY - 0.2) return POSE_SPIT;
      if (cd < CHARGE) return POSE_CHARGE;
    }
    const p = humanoidPose(game, i);
    return p === POSE_IDLE || p === POSE_JUMP ? 0 : p - 1;
  },
  weapon: "brood.spitter.glob",
  ai: { think: spitterThink, every: 3 },
  move: { speed: 24, jump: 190 },
  tags: TAG_INFANTRY,
  deathFx: "brood.splat",
  corpse: 0.8,
  draw(game, i, x, y, sink) {
    if (game.sky.night > 0.3) sink.light(x + game.c.unit.facing[i] * 3, y - 6, 6, 0xb6ff3a, game.sky.night * 0.4);
  },
  onDeath(game, id) {
    const i = indexOf(id);
    splat(game, game.core.pos.x[i], game.core.pos.y[i] - 6);
  },
};

export function installSpitter(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "brood.spitter", { w: 14, h: 14, ox: 5, oy: 14, poses: WALKS + 2, paint: paintSpitter });
  c.projectiles.register("brood.glob", BROOD_GLOB);
  c.weapons.register("brood.spitter.glob", SPITTER_GLOB);
  c.units.register("brood.spitter", SPITTER);
  const throwers = () => ACID_THROWERS.map((id) => c.units.index(id));
  let ids: number[] | null = null;
  game.world.events.on("blast", (e) => {
    if (e.r !== GLOB_R || e.source === 0 || !game.world.alive(e.source)) return;
    ids ??= throwers();
    if (ids.includes(game.core.kind.def[indexOf(e.source)])) spill(game, e.x, e.y);
  });
}
