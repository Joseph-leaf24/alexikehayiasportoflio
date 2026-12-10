/**
 * Spectacle, the rare big moments, each a few minutes apart and never two at once:
 * - in the background only: a titan striding along the far hills, its eye glowing and its shoulder gun lobbing
 *   shells over the horizon; a tornado twisting across open plains; and, wherever the sea is in view, a fleet
 *   action on the horizon (two lines of warships trading broadsides, waterspouts, one of them going down);
 * - over the battle (level 2 on, while a wave is being fought): an orbital laser that carves a smoking trench
 *   through the enemy ahead of the squad, and a mothership that darkens the sky and beams down troops for half a
 *   minute before it pulls out.
 * Background moments time themselves on the cosmetic stream, the battle ones on the story stream.
 *
 * System: level.spectacle (late, after the heavens). Pass: spectacle 52.
 */
import { materials as M, resource, SPRITE_ADDITIVE, SPRITE_EMISSIVE, SPRITE_FLIP_X } from "@/engine";
import { registerShapeArt } from "../art";
import { PUFFS } from "../art/distant";
import type { BattleGame } from "../game/BattleGame";
import { TEAM_SQUAD } from "../game/teams";
import { anyTroop } from "../enemies";
import { FLOW } from "../flow";
import { artLookup, LAYER, type RenderPass } from "../render";
import { beam } from "../render/beams";
import { SQUAD } from "../squad/squad";
import type { LevelSource } from "./generator";

export type Kind = "none" | "titan" | "tornado" | "fleet" | "laser" | "mothership";

const ROOFED = new Set(["cave", "hive", "depths", "inferno", "metroline"]);
const PLAINS = new Set(["savanna", "farmland", "badlands", "desert", "canyon", "tundra", "autumn", "suburbs", "swamp"]);
const LENGTH: Record<Kind, number> = { none: 0, titan: 75, tornado: 45, fleet: 55, laser: 4, mothership: 36 };
const NAME: Partial<Record<Kind, [string, string, number]>> = {
  titan: ["TITAN SIGHTED", "on the far ridge", 0xc8d0e0ff],
  tornado: ["TORNADO", "", 0xd0d8e0ff],
  fleet: ["FLEET ACTION", "off the coast", 0x9ec8ffff],
  laser: ["ORBITAL LASER", "", 0x9ff8f0ff],
  mothership: ["INVASION", "something is coming down", 0xb0ff90ff],
};
const TITAN_K = 0.06;
/** How big the titan is drawn. */
const TS = 1.7;
const TORNADO_K = 0.12;
const FLEET_K = 0.1;
const SHIPS = 6;

export class Spectacle {
  kind: Kind = "none";
  t = 0;
  len = 0;
  /** Seconds to the next background moment and the next battle one. */
  gapBg = 150;
  gapFight = 140;
  /** Parallax-space x of the titan or tornado (screen x = view left + u − camX·k). */
  u = 0;
  seed = 0;
  /** The laser's sweep, world px, and when it last fired. */
  x0 = 0;
  x1 = 0;
  tick = 0;
  /** Seconds to the next pod the mothership drops, and where its beam stands (world px) while it shows. */
  pod = 2;
  podX = 0;
  podT = 0;
  get strength(): number {
    return this.kind === "none" ? 0 : Math.max(0, Math.min(1, this.t / 4, (this.len - this.t) / 4));
  }
}

export const SPECTACLE = resource<Spectacle>("level.spectacle");

type Ctx = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

/** The titan: a hulking walker, in four strides. */
function titan(c: Ctx, pose: number): void {
  const s = [-1, 0, 1, 0][pose];
  c.fillStyle = "#fff";
  c.fillRect(-5, -90, 10, 8); // head
  c.fillRect(-12, -82, 24, 30); // torso
  c.fillRect(-19, -80, 38, 8); // shoulders
  c.fillRect(8, -88, 16, 4); // shoulder gun
  c.fillRect(-21, -74 + s * 2, 6, 30); // arms swing
  c.fillRect(15, -74 - s * 2, 6, 30);
  c.fillRect(-23, -46 + s * 2, 9, 6); // fists
  c.fillRect(14, -46 - s * 2, 9, 6);
  c.fillRect(-11, -54, 22, 8); // hips
  const legs = [-9 + s * 5, 2 - s * 5];
  legs.forEach((x, k) => {
    const lift = (k === 0 ? s : -s) > 0 ? 3 : 0;
    c.fillRect(x, -48, 8, 22 - lift);
    c.fillRect(x - 1, -27 - lift, 9, 25);
    c.fillRect(x - 3, -3 - lift, 13, 3); // feet
  });
  c.fillStyle = "rgba(0,0,0,0.35)";
  c.fillRect(-12, -66, 24, 2);
  c.fillRect(-11, -50, 22, 1);
}

/** Far warships by pose: battleship, destroyer, carrier. Waterline at y 0. */
function ship(c: Ctx, pose: number): void {
  c.fillStyle = "#fff";
  const L = [22, 15, 23][pose];
  c.fillRect(-L, -4, L * 2, 3);
  c.fillRect(-L + 2, -1, L * 2 - 4, 2);
  c.fillRect(L - 2, -6, 3, 2); // bow
  if (pose === 0) {
    c.fillRect(-7, -10, 13, 6);
    c.fillRect(-3, -14, 5, 4);
    c.fillRect(0, -18, 1, 4);
    c.fillRect(-17, -6, 7, 2);
    c.fillRect(10, -6, 7, 2);
    c.fillRect(12, -7, 6, 1);
    c.fillRect(-19, -7, 6, 1);
  } else if (pose === 1) {
    c.fillRect(-4, -8, 8, 4);
    c.fillRect(-1, -13, 2, 5);
    c.fillRect(6, -6, 5, 2);
  } else {
    c.fillRect(-L, -7, L * 2, 3);
    c.fillRect(8, -12, 5, 5);
    c.fillRect(10, -15, 1, 3);
  }
}

/** The mothership: a wide disc with a dome and a glowing belly. */
function mothership(c: Ctx): void {
  for (let y = -10; y <= 12; y++) {
    const w = y < 0 ? Math.round(30 * Math.sqrt(1 - (y / 11) ** 2)) : Math.round(80 * Math.sqrt(1 - (y / 13) ** 2));
    c.fillStyle = y < 0 ? "#c8ccd4" : y < 4 ? "#a8acb8" : y < 8 ? "#7c808c" : "#5a5e6a";
    c.fillRect(-w, y, w * 2, 1);
  }
  c.fillStyle = "#3c404a";
  c.fillRect(-80, 3, 160, 1);
  c.fillRect(-60, 8, 120, 1);
  c.fillStyle = "#9cff70";
  c.fillRect(-14, 11, 28, 2);
}

function dot(c: Ctx): void {
  c.fillStyle = "#fff";
  c.fillRect(-1, -1, 2, 2);
}

const hash01 = (a: number, b: number) => {
  const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return s - Math.floor(s);
};
const mod = (a: number, b: number) => ((a % b) + b) % b;
const rgba = (rgb: number, a: number) => ((rgb << 8) | Math.max(0, Math.min(255, Math.round(a * 255)))) >>> 0;

/** Whether open sea lies in view: water at the surface in at least three of a dozen columns across it. */
function seaInView(game: BattleGame): boolean {
  const cam = game.camera;
  let wet = 0;
  for (let k = 0; k < 12; k++) {
    const x = cam.left + ((k + 0.5) / 12) * (cam.right - cam.left);
    const y = game.terrain.surfaceY(x, Math.max(0, cam.top));
    if (y > cam.bottom) continue;
    const t = game.terrain;
    if (t.liquidAt(x, y - 2) === M.WATER || t.liquidAt(x, y + 2) === M.WATER) wet++;
  }
  return wet >= 3;
}

export function installSpectacle(game: BattleGame, level: LevelSource): Spectacle {
  const content = game.content;
  registerShapeArt(content, "spectacle.titan", { w: 50, h: 94, ox: 25, oy: 92, poses: 4, paint: titan });
  registerShapeArt(content, "spectacle.ship", { w: 50, h: 20, ox: 25, oy: 18, poses: 3, paint: ship });
  registerShapeArt(content, "spectacle.mother", { w: 164, h: 28, ox: 82, oy: 12, paint: mothership });
  registerShapeArt(content, "spectacle.px", { w: 2, h: 2, ox: 1, oy: 1, paint: dot });
  const sp = game.world.setRes(SPECTACLE, new Spectacle());
  const ev = game.world.events;
  ev.on("originShift", (e) => {
    sp.x0 += e.dx;
    sp.x1 += e.dx;
    sp.podX += e.dx;
  });
  ev.on("levelStart", () => {
    if (sp.kind === "laser" || sp.kind === "mothership") sp.kind = "none";
  });

  const start = (kind: Kind) => startSpectacle(game, sp, kind);

  game.world.addSystem({
    name: "level.spectacle",
    phase: "late",
    order: 950,
    run(w, dt) {
      const cam = game.camera;
      const key = level.biome.key;
      const open = game.sky.clouds && !ROOFED.has(key);
      const playing = w.tryRes(FLOW)?.phase === "play";
      // The battle moments keep their own clock, whatever the background is doing (that's dealt on the cosmetic dice)
      sp.gapFight -= dt * game.more(2);
      if (sp.kind === "none") {
        sp.gapBg -= dt;
        const story = game.rng.story;
        if (sp.gapFight <= 0) {
          sp.gapFight = 20;
          if (open && playing && game.level.no >= 2 && game.level.t > 30) {
            const advance = w.tryRes(SQUAD)?.advance ?? cam.left;
            const from = Math.max(cam.left + 60, advance + 120);
            if (story.next() < 0.5 && from < cam.right - 120) {
              start("laser");
              sp.x0 = from;
              sp.x1 = Math.min(cam.right + 40, from + 220 + story.next() * 160);
              sp.tick = 0;
            } else start("mothership");
            sp.pod = 4;
            sp.gapFight = 180 + story.next() * 120;
          }
        } else if (sp.gapBg <= 0 && sp.gapFight > 10) {
          const r = game.rng.sparkle;
          sp.gapBg = 12;
          if (!open) return;
          const sea = seaInView(game);
          const pick = sea && r.next() < 0.6 ? "fleet" : PLAINS.has(key) && r.next() < 0.55 ? "tornado" : "titan";
          start(pick);
          const W = cam.right - cam.left;
          const camX = game.camera.x + game.origin.x;
          // The titan walks in from the left, a tornado twists up on the right, a fleet lies off the middle
          if (pick === "titan") sp.u = camX * TITAN_K - 40;
          else if (pick === "tornado") sp.u = camX * TORNADO_K + W * (0.65 + r.next() * 0.3);
          else sp.u = camX * FLEET_K;
          sp.gapBg = 140 + r.next() * 120;
        }
        return;
      }
      // A battle moment due: the background one bows out over a few seconds
      if (sp.gapFight <= 0 && sp.kind !== "laser" && sp.kind !== "mothership") sp.t = Math.max(sp.t, sp.len - 4);
      sp.t += dt;
      if (sp.kind === "titan") sp.u += dt * 7;
      else if (sp.kind === "tornado") sp.u -= dt * (4 + 3 * Math.sin(sp.t * 0.3));
      else if (sp.kind === "laser") laser(game, sp, dt);
      else if (sp.kind === "mothership") {
        game.sky.dim = Math.max(game.sky.dim, 0.4 * sp.strength);
        if (playing && sp.strength > 0.8) drop(game, sp, dt);
      }
      sp.podT = Math.max(0, sp.podT - dt);
      if (sp.t >= sp.len) {
        if (sp.kind === "mothership") game.banner("INVASION REPELLED", "", 0xb0ff90ff);
        sp.kind = "none";
      }
    },
  });
  game.frames.add(spectaclePass(game, sp));
  return sp;
}

/** Begin a moment now, with its banner. */
export function startSpectacle(game: BattleGame, sp: Spectacle, kind: Kind): void {
  sp.kind = kind;
  sp.t = 0;
  sp.len = LENGTH[kind];
  sp.seed = game.rng.sparkle.int(1 << 20);
  const name = NAME[kind];
  if (name) game.banner(name[0], name[1], name[2]);
}

/** The laser sweeps from x0 to x1 over its length, blasting a trench as it goes. */
function laser(game: BattleGame, sp: Spectacle, dt: number): void {
  const top = game.camera.top - 10;
  const x = sp.x0 + (sp.x1 - sp.x0) * Math.min(1, sp.t / (sp.len - 0.5));
  const y = game.terrain.surfaceY(x, Math.max(0, top));
  // Thin for its first moment, then the full beam
  beam(game, x, top, x, y, 0x5ff0e0, sp.t < 0.25 ? 3 : 9, dt * 1.5);
  beam(game, x, top, x, y, 0xf0ffff, 3, dt * 1.5);
  if ((sp.tick -= dt) > 0) return;
  sp.tick = 0.08;
  game.explode(x, y, { r: 11, power: 4, dig: 1.3, damage: 40, knock: 120, ignite: 0.3 }, 0, TEAM_SQUAD);
  game.flash(x, y - 6, 60, 0x9ff8f0, 1.4, 0.15);
  game.shake(2);
}

/** The mothership beams a trooper down ahead of the squad every few seconds. */
function drop(game: BattleGame, sp: Spectacle, dt: number): void {
  if ((sp.pod -= dt) > 0) return;
  sp.pod = 2.6 + game.rng.story.next() * 2;
  const cam = game.camera;
  const advance = game.world.tryRes(SQUAD)?.advance ?? cam.left;
  const from = Math.max(cam.left + 40, advance + 100);
  if (from >= cam.right - 30) return;
  const x = from + game.rng.story.next() * (cam.right - 30 - from);
  sp.podX = x;
  sp.podT = 0.7;
  // The beam from the ship's belly (where the pass draws it: drifting across the middle of the view)
  const W = cam.right - cam.left;
  const mx = cam.left + W / 2 + (sp.t / sp.len - 0.5) * W * 0.5;
  beam(game, mx, cam.top + 46, x, game.terrain.surfaceY(x, Math.max(0, cam.top)), 0x9cff70, 3, 0.7);
  anyTroop(game, x, cam.top + 30);
}

function spectaclePass(game: BattleGame, sp: Spectacle): RenderPass {
  const art = artLookup(game);
  return {
    name: "spectacle",
    order: 52,
    draw(g, f, v) {
      if (sp.kind === "none" || sp.kind === "laser" || (!g.sky.clouds && sp.kind !== "mothership")) return;
      const sky = g.sky;
      const H = v.h / v.zoom;
      const W = v.w / v.zoom;
      const hz = sky.horizon;
      const B = sky.horizonY;
      const camX = f.camera.x + g.origin.x,
        camY = f.camera.y;
      const yAt = (k: number, lift: number) => H * hz - H / 2 + (H / 2 + B - H * hz) * k + lift + camY * (1 - k);
      const t = v.time;
      const night = sky.night;
      const a = sp.strength;
      const px = g.art.frame(art("spectacle.px"), 0, 1);
      const puff = art("sky.puff");
      const push = (
        frame: number,
        x: number,
        y: number,
        tint: number,
        scale = 1,
        flags = 0,
        layer: number = LAYER.SKY
      ) => {
        if (frame >= 0) f.sprites.push(frame, Math.round(x), Math.round(y), layer, flags, tint, scale, 0);
      };
      const light = (x: number, y: number, r: number, c: number, i: number) => {
        if (f.lights.count < g.budgets.maxLights >> 1) f.lights.push(x, y, r, c, i);
      };
      const sil = night > 0.5 ? 0x1a1e2a : 0x485064;

      if (sp.kind === "titan") {
        const x = v.left + sp.u - camX * TITAN_K;
        const y = yAt(TITAN_K, 10);
        const pose = Math.floor(sp.u / 5) & 3;
        const haze = night > 0.5 ? 0x283044 : 0x6c7488;
        push(g.art.frame(art("spectacle.titan"), pose, 1), x, y, rgba(haze, 0.78 * a), TS);
        push(px, x + 2 * TS, y - 86 * TS, rgba(0xff3a30, a), 0.7, SPRITE_EMISSIVE | SPRITE_ADDITIVE);
        light(x + 2 * TS, y - 86 * TS, 16, 0xff4030, 0.6 * a);
        // Every few seconds the shoulder gun fires a shell over the horizon
        const into = mod(t + sp.seed, 5.5);
        if (into < 0.15) {
          push(px, x + 25 * TS, y - 86 * TS, rgba(0xffe0a0, a), 2, SPRITE_EMISSIVE | SPRITE_ADDITIVE);
          light(x + 25 * TS, y - 86 * TS, 40, 0xffc070, a);
        }
        const boom = into - 1.6;
        if (boom > 0 && boom < 0.6 && puff >= 0) {
          const bx = x + 150 + hash01(Math.floor((t + sp.seed) / 5.5), 3) * 120;
          push(
            g.art.frame(puff, Math.min(PUFFS - 1, Math.floor(boom * 6)), 1),
            bx,
            yAt(0.1, 0) - boom * 20,
            rgba(0xffa050, (0.6 - boom) * a),
            1 + boom * 3,
            SPRITE_EMISSIVE
          );
          light(bx, yAt(0.1, 0) - 10, 60, 0xff9040, (0.6 - boom) * 1.5 * a);
        }
      } else if (sp.kind === "tornado" && puff >= 0) {
        const cx = v.left + sp.u - camX * TORNADO_K;
        const by = yAt(TORNADO_K, 14);
        const tall = 200;
        const grey = night > 0.5 ? 0x5a6274 : 0x6e6c72;
        // The wall cloud it hangs from: a dark, wide shelf
        for (let m = 0; m < 9; m++) {
          const dx = (m - 4) * 22 + Math.sin(t * 0.3 + m) * 4;
          push(
            g.art.frame(puff, 3, 1),
            cx + dx,
            by - tall - 6 - Math.abs(m - 4) * 3,
            rgba(grey, 0.92 * a),
            3.2 - Math.abs(m - 4) * 0.3
          );
        }
        // The funnel: rings of spinning cloud, a thin rope at the ground flaring wide into the cloud
        for (let m = 0; m < 44; m++) {
          const hh = (m / 44) * tall;
          const u = hh / tall;
          const wdt = 4 + Math.pow(u, 2.2) * 90;
          const sway = Math.sin(t * 0.7 + hh * 0.025) * (1 - u) * 22;
          const ang = t * 6 + m * 0.9;
          for (const side of [1, -1]) {
            const x = cx + sway + side * Math.cos(ang) * wdt * 0.5;
            push(
              g.art.frame(puff, Math.min(PUFFS - 1, 1 + Math.floor(u * 3)), 1),
              x,
              by - hh,
              rgba(grey, 0.85 * a),
              0.7 + u * 1.3
            );
          }
        }
        // A skirt of dust and wreckage whirling round its foot
        for (let m = 0; m < 5; m++)
          push(g.art.frame(puff, 3, 1), cx + Math.sin(t * 2 + m * 1.3) * 18, by - 3, rgba(0x8a7a64, 0.5 * a), 1.8);
        if (px >= 0)
          for (let m = 0; m < 14; m++) {
            const ang = t * (3 + hash01(m, 1) * 2) + m;
            const r = 10 + hash01(m, 2) * 26;
            const hh = hash01(m, 3) * 70;
            push(px, cx + Math.cos(ang) * r, by - hh - Math.sin(ang) * 3, rgba(0x302820, a), 0.6);
          }
      } else if (sp.kind === "fleet") {
        const frame = art("spectacle.ship");
        const sy = yAt(FLEET_K, 2);
        for (let s = 0; s < SHIPS; s++) {
          const side = s < 3 ? -1 : 1; // left line faces right, right line faces left
          const pose = s % 3;
          const x =
            v.left +
            W / 2 +
            sp.u -
            camX * FLEET_K +
            side * (40 + pose * 70 + hash01(sp.seed, s) * 20) +
            Math.sin(t * 0.1 + s) * 6;
          // The last of the right line is hit and goes down half way through
          const sink = s === SHIPS - 1 ? Math.max(0, sp.t - sp.len * 0.5) : 0;
          if (sink > 12) continue;
          const tint = rgba(sil, 0.85 * a * (1 - sink / 12));
          const flip = side > 0 ? SPRITE_FLIP_X : 0;
          const fr = g.art.frame(frame, pose, 1);
          if (fr >= 0)
            f.sprites.push(fr, Math.round(x), Math.round(sy + sink * 1.2), LAYER.SKY, flip, tint, 1, sink * 0.04);
          if (sink > 0 && puff >= 0)
            push(g.art.frame(puff, 2, 1), x, sy - 8 - mod(t * 12, 30), rgba(0x303034, 0.5 * a), 1.5);
          // Broadsides: a flash at the guns, and a waterspout by the enemy line a second later
          const into = mod(t + hash01(sp.seed, s + 10) * 4, 3 + hash01(s, 7) * 2);
          if (into < 0.12 && sink === 0) {
            push(px, x + side * -8, sy - 8, rgba(0xfff0c0, a), 1.5, SPRITE_EMISSIVE | SPRITE_ADDITIVE);
            light(x - side * 8, sy - 8, 34, 0xffd090, a);
          }
          const spout = into - 1.1;
          if (spout > 0 && spout < 0.8 && puff >= 0) {
            const tx = v.left + W / 2 - side * (60 + hash01(s, Math.floor(t / 3)) * 130);
            push(g.art.frame(puff, 1, 1), tx, sy - spout * 22, rgba(0xe8f0f8, (0.8 - spout) * a), 0.6 + spout);
          }
        }
      } else if (sp.kind === "mothership") {
        const frame = g.art.frame(art("spectacle.mother"), 0, 1);
        const drift = (sp.t / sp.len - 0.5) * W * 0.5;
        const x = v.left + W / 2 + drift;
        const y = v.top + 34 - (1 - a) * 80;
        push(frame, x, y, rgba(night > 0.5 ? 0x8890a0 : 0xffffff, 1), 1, 0, LAYER.BACK);
        // A ring of lights chasing round its rim, and the glow of its belly
        for (let m = 0; m < 12; m++) {
          const on = (Math.floor(t * 8) + m) % 4 === 0;
          push(
            px,
            x - 72 + m * 13,
            y + 4,
            rgba(on ? 0xd0ff90 : 0x4a8a3a, a),
            0.6,
            SPRITE_EMISSIVE | (on ? SPRITE_ADDITIVE : 0),
            LAYER.BACK
          );
        }
        light(x, y + 14, 120, 0x9cff70, 0.8 * a);
        if (sp.podT > 0) {
          const k = sp.podT / 0.7;
          const gy = game.terrain.surfaceY(sp.podX, Math.max(0, v.top));
          light(sp.podX, gy - 10, 50, 0x9cff70, k);
        }
      }
    },
  };
}
