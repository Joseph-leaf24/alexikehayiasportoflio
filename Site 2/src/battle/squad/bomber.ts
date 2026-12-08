/**
 * The nuclear strike, delivered the old way: a B-52 comes in high from behind the squad, its eight engines trailing
 * smoke, opens its bomb bay over the target and lets the bomb go. The bomb falls in an arc, tipping nose-down, and
 * goes off at the ground: the screen flashes white, a shockwave rolls out, the blast tears a huge crater and runs out
 * along the ground in rings either way, everything of the enemy's for a long way round is wiped out, and a mushroom
 * cloud climbs high over it all. Squad blasts spare the squad. Used by the squad's call-ins and the "nuke" finale.
 *
 * System: squad.bomber (effects). Pass: bomber (310).
 */
import { resource } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_DEAD } from "../game/components";
import { TAG_BOSS, type EffectDef, type ProjectileDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { highlight } from "../level/director";
import { dramatic } from "../level/optics";
import { artLookup, LAYER, type RenderPass } from "../render";

const SPEED = 230;
/** The bomb's fall: its pull, and how fast it drifts on with the plane's way. */
const PULL = 150;
const DRIFT = 70;
/** How far around ground zero the enemy is wiped out, px. */
const SWEEP = 520;
const UP = -Math.PI / 2;
const W = 100,
  H = 30;

interface Run {
  x: number;
  y: number;
  /** Where it lets the bomb go, and whether it has. */
  dropX: number;
  dropped: boolean;
  /** Seconds since the bay opened, or -1. */
  bay: number;
  tx: number;
  source: number;
}

class Bombers {
  readonly runs: Run[] = [];
}
const BOMBERS = resource<Bombers>("squad.bombers");

const EFFECTS: Readonly<Record<string, EffectDef>> = {
  /** The mushroom's cap: fire boiling up, then dark smoke. */
  "squad.nuke.cloud": {
    count: [8, 12],
    speed: [30, 80],
    angle: UP,
    spread: 1.3,
    life: [3, 5],
    gravity: -14,
    size: [6, 10],
    colors: [0xfff0b0ff, 0xff9a30ff, 0xc04a1aff, 0x4a3a36c0, 0x2a2628a0],
    ramp: true,
    fade: true,
  },
  /** The stem of dust and fire under it. */
  "squad.nuke.stem": {
    count: [4, 6],
    speed: [60, 120],
    angle: UP,
    spread: 0.2,
    life: [1.2, 1.8],
    gravity: -10,
    size: [4, 7],
    colors: [0xffd070ff, 0xa05030e0, 0x5a4a44a0],
    ramp: true,
    fade: true,
  },
  /** The base surge: dust rolling out along the ground. */
  "squad.nuke.surge": {
    count: [10, 14],
    speed: [90, 190],
    angle: 0,
    spread: Math.PI,
    life: [1.4, 2.4],
    gravity: 30,
    size: [3, 7],
    colors: [0xc8b090c0, 0x8a7a6aa0, 0x5a504860],
    ramp: true,
    fade: true,
  },
  /** The engines' smoke. */
  "squad.bomber.smoke": {
    count: 1,
    speed: [4, 12],
    angle: Math.PI,
    spread: 0.4,
    life: [0.8, 1.4],
    gravity: -4,
    size: [2, 3],
    colors: [0x5a5a60a0, 0x8a8a9060],
    ramp: true,
    fade: true,
  },
};

const NUKE_BOMB: ProjectileDef = {
  art: "ord.nuke",
  speed: 0,
  life: 8,
  damage: 0,
  gravity: PULL,
  radius: 2,
  ghost: true,
  glow: { color: 0xffe0a0, radius: 14, intensity: 0.6 },
};

/** Feet of the bomber's flight: high in the view, and well clear of the ground under the target. */
function altitude(game: BattleGame, tx: number): number {
  const cam = game.camera;
  return Math.min(cam.top + (cam.viewH / cam.zoom) * 0.14, game.terrain.surfaceY(tx, 0) - 160);
}

/**
 * Send a B-52 to drop a nuclear bomb on the ground at `tx`. Returns the seconds until it goes off. `source` is the
 * entity the kills count to (the caller), if still alive.
 */
export function b52Strike(game: BattleGame, tx: number, source = 0): number {
  const b = game.world.res(BOMBERS);
  const cam = game.camera;
  const y = altitude(game, tx);
  const gy = game.terrain.surfaceY(tx, 0);
  const fall = Math.sqrt((2 * Math.max(40, gy - y)) / PULL);
  const x = cam.left - W;
  const dropX = tx - DRIFT * fall;
  b.runs.push({ x, y, dropX, dropped: false, bay: -1, tx, source });
  // The director cuts to the target as the bomber comes in
  highlight(game, tx, "B-52 STRATOFORTRESS", 0, true, Math.min(6, fall + (dropX - x) / SPEED));
  game.banner("B-52 INBOUND", "Nuclear strike · heads down", 0xffd060ff, { hold: 2, priority: 15 });
  return Math.max(0, dropX - x) / SPEED + fall;
}

function detonate(game: BattleGame, x: number, gy: number, caller: number): void {
  const source = game.world.alive(caller) ? caller : 0;
  // The flash: everything white, then a long orange glow, a ring rolling out across the view
  const screen = game.screen;
  screen.flash = 1;
  screen.chroma = 1;
  screen.shockwave(x, gy - 30, 10);
  game.flash(x, gy - 40, 1400, 0xfff8e0, 8, 0.8);
  game.flash(x, gy - 80, 800, 0xff9a40, 4, 4);
  game.shake(28);
  // A fireball that clears everything breakable in reach (power 255), and the crater punched deep under it
  game.explode(x, gy - 8, { r: 170, damage: 600, dig: 1, power: 255, knock: 760, ignite: 0.9 }, source, TEAM_SQUAD);
  game.at(0.05, (g) => g.explode(x, gy + 56, { r: 110, damage: 0, dig: 1, power: 255, knock: 0 }, source, TEAM_SQUAD));
  highlight(game, x, "NUCLEAR DETONATION", 0, true);
  dramatic(game, x, gy - 60, 3.2, 1.25, 0.35);
  // The blast running out along the ground either way, tearing it up as it goes
  for (let k = 1; k <= 11; k++)
    game.at(k * 0.09, (g) => {
      for (const side of [-1, 1]) {
        const bx = x + side * (120 + k * 42);
        const by = g.terrain.surfaceY(bx, 0);
        // Hardest near the fireball, dying away as it runs out
        const rr = 52 - k * 2;
        g.explode(
          bx,
          by - 4,
          { r: rr, damage: 200, dig: 1, power: 40 - k * 2, knock: 500, ignite: 0.6 },
          source,
          TEAM_SQUAD
        );
        g.effect("squad.nuke.surge", bx, by - 4);
      }
    });
  // Everything of the enemy's for a long way round: gone (a boss only takes the blast)
  game.at(0.35, (g) => {
    const { unit } = g.c;
    const { pos, team } = g.core;
    const q = g.world.query(unit, team);
    const n = q.collect(true);
    for (let k = 0; k < n; k++) {
      const i = q.idx[k];
      if (team.id[i] === TEAM_SQUAD || unit.flags[i] & UNIT_DEAD || Math.abs(pos.x[i] - x) > SWEEP) continue;
      const id = g.world.idOf(i);
      if (!((g.unitDef(id).tags ?? 0) & TAG_BOSS)) g.kill(id, source, Math.sign(pos.x[i] - x) * 260, -220);
    }
  });
  // The mushroom: a stem climbing, the cap boiling up and spreading wide over it
  for (let k = 0; k < 46; k++)
    game.at(0.1 + k * 0.13, (g) => {
      const rise = Math.min(1, k / 26);
      g.effect("squad.nuke.stem", x + (g.rng.fx.next() - 0.5) * 14, gy - 10 - rise * 110);
      g.effect("squad.nuke.cloud", x + (g.rng.fx.next() - 0.5) * (30 + rise * 120), gy - 50 - rise * 160);
      if (k % 4 === 0) g.effect("squad.nuke.surge", x + (g.rng.fx.next() - 0.5) * 200, gy - 4);
    });
}

function bomberPass(): RenderPass {
  let art = -1;
  return {
    name: "bomber",
    order: 310,
    draw(g, f, v) {
      const b = g.world.tryRes(BOMBERS);
      if (!b || b.runs.length === 0) return;
      if (art < 0) art = artLookup(g)("squad.b52");
      for (const run of b.runs) {
        if (run.x < v.left - W || run.x > v.right + W) continue;
        const open = run.bay >= 0 && run.bay < 2.4 ? 1 : 0;
        const fr = g.art.frame(art, open, 1);
        if (fr >= 0) f.sprites.push(fr, Math.round(run.x), Math.round(run.y), LAYER.VEHICLES, 0, 0xffffffff, 1, 0);
        // Nav lights, red and blinking
        if (Math.floor(v.time * 2) % 2 === 0 && f.lights.count < g.budgets.maxLights)
          f.lights.push(run.x - W / 2 + 6, run.y - H + 3, 10, 0xff3b3b, 0.8);
      }
    },
  };
}

/** Paint the B-52, nose to the right: pose 0 with the bomb bay shut, 1 with it open. */
function paintB52(c: CanvasRenderingContext2D, pose: number): void {
  const R = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = col;
    c.fillRect(x - W / 2, y - H, w, h);
  };
  const TOP = "#7a8478",
    MID = "#5e6a60",
    BELLY = "#a8b0aa",
    DARK = "#2e3432";
  // Tall tail fin, its leading edge raked back
  for (let y = 0; y < 13; y++) R(3 + Math.floor(y * 0.2), y, 12 - Math.floor(y * 0.55), 1, y < 2 ? TOP : MID);
  R(5, 2, 2, 1, "#e8e4d8");
  R(8, 2, 3, 1, "#e8e4d8");
  // Tailplane
  R(1, 13, 14, 2, MID);
  // Fuselage: long and slim, lit on top, pale underneath
  R(6, 12, 84, 7, MID);
  R(6, 12, 84, 1, TOP);
  R(8, 17, 82, 2, BELLY);
  // Nose and radome
  R(90, 13, 4, 6, MID);
  R(94, 14, 3, 4, "#3a4040");
  R(97, 15, 2, 2, "#3a4040");
  // Cockpit glazing
  R(84, 12, 7, 2, DARK);
  R(85, 12, 1, 1, "#8ac0e0");
  R(88, 12, 1, 1, "#8ac0e0");
  // Shoulder wing seen edge-on, drooping, the far wing darker behind it
  R(30, 11, 40, 2, TOP);
  for (let k = 0; k < 18; k++) R(34 + k, 10 - Math.floor(k / 6), 24 - k, 1, DARK);
  // Four pairs of engines in pods hung under the wing
  for (const ex of [34, 50]) {
    R(ex, 19, 12, 4, "#4a5450");
    R(ex, 19, 12, 1, "#7a8478");
    R(ex + 11, 20, 2, 2, "#1e1e24");
    R(ex + 3, 18, 3, 1, DARK);
    R(ex + 4, 23, 8, 1, "#3a4440");
  }
  // Roundel and serial on the flank
  R(22, 14, 4, 3, "#e8e4d8");
  R(23, 15, 2, 1, "#3a5a9a");
  for (let x = 72; x < 80; x += 2) R(x, 15, 1, 1, "#e8e4d8");
  // Bomb bay: shut, or open with its doors swung down
  if (pose === 0) R(60, 18, 18, 1, "#7a8278");
  else {
    R(60, 18, 18, 2, "#0d0b14");
    R(59, 19, 2, 5, "#5e6a60");
    R(77, 19, 2, 5, "#5e6a60");
  }
  // Outrigger wheel housings and the main gear doors
  R(18, 19, 6, 1, DARK);
  R(80, 19, 6, 1, DARK);
}

export function installBomber(game: BattleGame): void {
  const content = game.content;
  for (const [id, def] of Object.entries(EFFECTS)) if (!content.effects.has(id)) content.effects.register(id, def);
  content.projectiles.register("squad.nuke.bomb", NUKE_BOMB);
  registerShapeArt(content, "squad.b52", { w: W, h: H, ox: W / 2, oy: H, poses: 2, paint: paintB52 });
  const b = game.world.setRes(BOMBERS, new Bombers());
  game.world.events.on("originShift", (e) => {
    for (const run of b.runs) {
      run.x += e.dx;
      run.dropX += e.dx;
      run.tx += e.dx;
    }
  });
  game.world.events.on("levelStart", () => (b.runs.length = 0));
  game.world.addSystem({
    name: "squad.bomber",
    phase: "effects",
    run(_w, dt) {
      for (let k = b.runs.length - 1; k >= 0; k--) {
        const run = b.runs[k];
        run.x += SPEED * dt;
        if (run.bay >= 0) run.bay += dt;
        else if (run.x >= run.dropX - SPEED * 0.6) run.bay = 0;
        // Eight engines' smoke
        if (game.rng.fx.chance(0.6 * game.detail))
          game.effect("squad.bomber.smoke", run.x - W / 2 + 34 + game.rng.fx.int(2) * 16, run.y - H + 21);
        if (!run.dropped && run.x >= run.dropX) {
          run.dropped = true;
          const sx = run.x + 19,
            sy = run.y - 9;
          const gy = game.terrain.surfaceY(run.tx, 0);
          const fall = Math.sqrt((2 * Math.max(40, gy - sy)) / PULL);
          const bomb = game.shoot("squad.nuke.bomb", sx, sy, DRIFT, 0, { team: TEAM_SQUAD });
          const tx = sx + DRIFT * fall;
          const source = run.source;
          game.at(fall, (g) => {
            if (bomb && g.world.alive(bomb)) g.world.destroy(bomb);
            detonate(g, tx, g.terrain.surfaceY(tx, 0), source);
          });
        }
        if (run.dropped && run.x > game.camera.right + W * 2) b.runs.splice(k, 1);
      }
    },
  });
  game.frames.add(bomberPass());
}

/** Bombers in the air, for tests. */
export function bombersOf(game: BattleGame): number {
  return game.world.tryRes(BOMBERS)?.runs.length ?? 0;
}
