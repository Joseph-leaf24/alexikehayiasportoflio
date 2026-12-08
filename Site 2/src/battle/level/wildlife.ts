/**
 * Life caught up in the war, all scenery: flocks of birds perched ahead that burst up and away as the squad comes
 * near or a shell lands close; deer grazing in open country that bolt; civilians on the city streets (the
 * generator's "road" spawns) who flee ahead of the fighting and cower when a blast goes off near them; and now and
 * then a whale surfacing in deep water with a spout. How many there are follows `game.detail`.
 *
 * System: level.wildlife (late). Pass: wildlife 157.
 */
import { SPRITE_FLIP_X, TILE } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import { SQUAD } from "../squad/squad";
import type { Spawn } from "./blocks";
import type { LevelSource } from "./generator";

type Ctx = CanvasRenderingContext2D;

interface Bird {
  /** True-column px. */
  x: number;
  y: number;
  vx: number;
  vy: number;
  flap: number;
}

interface Flock {
  x: number;
  up: boolean;
  birds: Bird[];
}

interface Runner {
  deer: boolean;
  x: number;
  y: number;
  vx: number;
  /** Seconds left cowering (civilians). */
  cower: number;
  fled: boolean;
  tint: number;
  step: number;
}

interface Whale {
  x: number;
  y: number;
  t: number;
}

/** Biomes with no open sky for birds, and the open country deer graze in. */
const ROOFED = new Set(["cave", "hive", "depths", "inferno", "metroline"]);
const GRAZING = new Set(["autumn", "sakura", "farmland", "tundra", "snow", "savanna", "village", "summit", "jungle"]);
const CLOTHES = [0xffffffff, 0xffd8b0ff, 0xc8d8ffff, 0xd8ffc8ff, 0xffc8d8ff, 0xe0e0e0ff];
const WHALE_LIFE = 3.2;

export function installWildlife(game: BattleGame, level: LevelSource): void {
  const c = game.content;
  registerShapeArt(c, "life.bird", { w: 7, h: 4, ox: 3, oy: 3, poses: 3, paint: bird });
  registerShapeArt(c, "life.deer", { w: 15, h: 13, ox: 7, oy: 12, poses: 2, paint: deer });
  registerShapeArt(c, "life.civ", { w: 7, h: 12, ox: 3, oy: 11, poses: 3, paint: civilian });
  registerShapeArt(c, "life.whale", { w: 30, h: 10, ox: 15, oy: 9, paint: whale });

  const flocks: Flock[] = [];
  const runners: Runner[] = [];
  const whales: Whale[] = [];
  const roads: Spawn[] = [];
  let flockT = 3,
    deerT = 8,
    whaleT = 15;
  level.onSpawn((s) => {
    if (s.kind === "road") roads.push(s);
  });
  game.world.events.on("levelStart", () => {
    flocks.length = runners.length = whales.length = 0;
  });
  game.world.events.on("blast", (e) => {
    const off = game.origin.cols * TILE;
    for (const fl of flocks) if (!fl.up && Math.abs(fl.x - off - e.x) < e.r + 160) scatter(game, fl);
    for (const r of runners) {
      const d = r.x - off - e.x;
      if (Math.abs(d) > e.r + 160) continue;
      // Away from the blast: deer bolt at once, people duck, then run for it
      r.fled = true;
      const away = d < 0 ? -1 : 1;
      if (r.deer) r.vx = away * (85 + game.rng.fx.next() * 25);
      else {
        r.cower = Math.abs(d) < e.r + 60 ? 0.8 + game.rng.fx.next() : 0;
        r.vx = away * (62 + game.rng.fx.next() * 18);
      }
    }
  });

  game.world.addSystem({
    name: "level.wildlife",
    phase: "late",
    run(w, dt) {
      const sq = w.tryRes(SQUAD);
      if (!sq) return;
      const rng = game.rng.fx;
      const off = game.origin.cols * TILE;
      const cam = game.camera;
      const key = level.biome.key;
      const many = game.detail;

      if ((flockT -= dt) <= 0) {
        flockT = (6 + rng.next() * 10) / many;
        const x = cam.right + 30 + rng.next() * 220;
        const y = game.terrain.surfaceY(x, 0);
        if (!ROOFED.has(key) && flocks.length < 4 && !game.terrain.liquidAt(x, y - 2) && y > cam.top) {
          const birds: Bird[] = [];
          for (let k = 3 + Math.floor(rng.next() * 6 * many); k > 0; k--) {
            const bx = x + (rng.next() - 0.5) * 40;
            birds.push({ x: bx + off, y: game.terrain.surfaceY(bx, 0), vx: 0, vy: 0, flap: rng.next() * 6 });
          }
          flocks.push({ x: x + off, up: false, birds });
        }
      }

      if ((deerT -= dt) <= 0) {
        deerT = (14 + rng.next() * 16) / many;
        if (GRAZING.has(key) && runners.length < 10) {
          const x = cam.right + 40 + rng.next() * 160;
          for (let k = 1 + Math.floor(rng.next() * 3); k > 0; k--)
            runners.push(runner(true, x + k * 14 + off, 0, 0xffffffff));
        }
      }

      // Civilians on the streets just ahead
      for (let k = roads.length - 1; k >= 0; k--) {
        const s = roads[k];
        if (s.x - off > cam.right + 300) continue;
        roads.splice(k, 1);
        if (s.x - off < cam.left || runners.length > 14) continue;
        for (let n = 1 + Math.floor(rng.next() * 3 * many); n > 0; n--)
          runners.push(runner(false, s.x + rng.next() * 160, (rng.next() - 0.5) * 16, rng.pick(CLOTHES)));
      }

      for (let k = flocks.length - 1; k >= 0; k--) {
        const fl = flocks[k];
        if (!fl.up && sq.advance > fl.x - off - 110) scatter(game, fl);
        let gone = fl.x - off < cam.left - 200;
        if (fl.up) {
          gone = true;
          for (const b of fl.birds) {
            b.vy -= 6 * dt;
            b.x += b.vx * dt;
            b.y += b.vy * dt;
            b.flap += dt * 14;
            if (b.y > cam.top - 30) gone = false;
          }
        }
        if (gone) flocks.splice(k, 1);
      }

      for (let k = runners.length - 1; k >= 0; k--) {
        const r = runners[k];
        const x = r.x - off;
        if (x < cam.left - 220 || x > cam.right + 420) {
          runners.splice(k, 1);
          continue;
        }
        if (!r.fled && sq.advance > x - (r.deer ? 160 : 210)) {
          r.fled = true;
          r.vx = r.deer ? 75 + rng.next() * 25 : 42 + rng.next() * 20;
        } else if (r.fled && !r.deer && Math.abs(r.vx) < 30) r.vx = (r.vx < 0 ? -1 : 1) * (42 + rng.next() * 20);
        if (r.cower > 0) {
          r.cower -= dt;
          continue;
        }
        const nx = r.x + r.vx * dt;
        const y = game.terrain.surfaceY(nx - off, Math.max(0, r.y - 24));
        // A wall or a drop it can't take: wait there
        if (Math.abs(y - r.y) > 14 && r.y > 0) r.vx = 0;
        else {
          r.x = nx;
          r.y = y;
        }
        r.step += Math.abs(r.vx) * dt;
      }

      if ((whaleT -= dt) <= 0) {
        whaleT = 18 + rng.next() * 24;
        const x = cam.left + rng.next() * (cam.right - cam.left);
        const floor = game.terrain.surfaceY(x, 0);
        let top = floor;
        while (top > floor - 240 && game.terrain.liquidAt(x, top - 4)) top -= TILE;
        if (floor - top >= 48 && top > cam.top) whales.push({ x: x + off, y: top, t: 0 });
      }
      for (let k = whales.length - 1; k >= 0; k--) {
        const wh = whales[k];
        const before = wh.t;
        wh.t += dt;
        if (before < 1 && wh.t >= 1)
          emitEffect(game, "level.splash", wh.x - off + 4, wh.y - 2, {
            count: 4,
            angle: -Math.PI / 2,
            spread: 0.3,
            speed: 1.6,
          });
        if (wh.t > WHALE_LIFE) whales.splice(k, 1);
      }
    },
  });
  game.frames.add(wildlifePass(flocks, runners, whales));

  function runner(isDeer: boolean, x: number, vx: number, tint: number): Runner {
    return {
      deer: isDeer,
      x,
      y: game.terrain.surfaceY(x - game.origin.cols * TILE, 0),
      vx,
      cower: 0,
      fled: false,
      tint,
      step: 0,
    };
  }
}

function scatter(game: BattleGame, fl: Flock): void {
  fl.up = true;
  const rng = game.rng.fx;
  for (const b of fl.birds) {
    b.vx = 30 + rng.next() * 50;
    b.vy = -40 - rng.next() * 50;
  }
}

function wildlifePass(flocks: Flock[], runners: Runner[], whales: Whale[]): RenderPass {
  let art: ((id: string) => number) | null = null;
  return {
    name: "wildlife",
    order: 157,
    draw(g, f, v) {
      art ??= artLookup(g);
      const off = g.origin.cols * TILE;
      const kb = art("life.bird"),
        kd = art("life.deer"),
        kc = art("life.civ"),
        kw = art("life.whale");
      for (const fl of flocks)
        for (const b of fl.birds) {
          const x = b.x - off;
          if (x < v.left - 10 || x > v.right + 10 || b.y < v.top - 10) continue;
          const pose = fl.up ? Math.floor(b.flap) % 2 : 2;
          const fr = g.art.frame(kb, pose, 1);
          if (fr >= 0) f.sprites.push(fr, Math.round(x), Math.round(b.y), LAYER.PROPS, 0, 0xffffffff, 1, 0);
        }
      for (const r of runners) {
        const x = r.x - off;
        if (x < v.left - 16 || x > v.right + 16) continue;
        const moving = Math.abs(r.vx) > 1 && r.cower <= 0;
        const pose = r.cower > 0 ? 2 : moving ? Math.floor(r.step / 5) % 2 : 0;
        const fr = g.art.frame(r.deer ? kd : kc, r.deer ? Math.min(pose, 1) : pose, 1);
        const flip = r.vx < -1 ? SPRITE_FLIP_X : 0;
        if (fr >= 0) f.sprites.push(fr, Math.round(x), Math.round(r.y), LAYER.PROPS, flip, r.tint, 1, 0);
      }
      for (const wh of whales) {
        const x = wh.x - off;
        if (x < v.left - 30 || x > v.right + 30) continue;
        // Up through the surface and back down
        const rise = Math.sin((Math.PI * wh.t) / WHALE_LIFE);
        const fr = g.art.frame(kw, 0, 1);
        if (fr >= 0)
          f.sprites.push(
            fr,
            Math.round(x),
            Math.round(wh.y + 9 - rise * 7),
            LAYER.BEHIND,
            wh.x & 1 ? SPRITE_FLIP_X : 0,
            0xffffffff,
            1,
            0
          );
      }
    },
  };
}

/* ------------------------------------------------------------------ art */

function bird(c: Ctx, pose: number): void {
  c.fillStyle = "#24242a";
  if (pose === 2) {
    c.fillRect(-1, -2, 3, 2);
    c.fillRect(1, -3, 1, 1);
    return;
  }
  c.fillRect(0, -1, 1, 1);
  if (pose === 0) {
    c.fillRect(-2, -2, 2, 1);
    c.fillRect(1, -2, 2, 1);
    c.fillRect(-3, -3, 1, 1);
    c.fillRect(3, -3, 1, 1);
  } else {
    c.fillRect(-2, -1, 2, 1);
    c.fillRect(1, -1, 2, 1);
    c.fillRect(-3, 0, 1, 1);
    c.fillRect(3, 0, 1, 1);
  }
}

function deer(c: Ctx, pose: number): void {
  c.fillStyle = "#8a5a32";
  c.fillRect(-5, -8, 10, 4);
  c.fillRect(4, -11, 2, 4);
  c.fillRect(5, -12, 3, 2);
  c.fillStyle = "#c89a6a";
  c.fillRect(-4, -5, 8, 1);
  c.fillStyle = "#f0e8d8";
  c.fillRect(-6, -8, 1, 2);
  c.fillStyle = "#5a3a1e";
  c.fillRect(5, -14, 1, 2);
  c.fillRect(7, -14, 1, 2);
  c.fillRect(8, -11, 1, 1);
  c.fillStyle = "#6a4426";
  if (pose === 0) {
    for (const lx of [-4, -3, 3, 4]) c.fillRect(lx, -4, 1, 4);
  } else {
    c.fillRect(-6, -4, 1, 2);
    c.fillRect(-7, -2, 1, 2);
    c.fillRect(-4, -4, 1, 3);
    c.fillRect(4, -4, 1, 2);
    c.fillRect(5, -2, 1, 2);
    c.fillRect(6, -4, 1, 2);
  }
}

function civilian(c: Ctx, pose: number): void {
  if (pose === 2) {
    // Crouched, arms over the head
    c.fillStyle = "#dcdcdc";
    c.fillRect(-2, -6, 4, 4);
    c.fillStyle = "#e8b890";
    c.fillRect(-1, -7, 3, 2);
    c.fillStyle = "#3c4250";
    c.fillRect(-2, -2, 5, 2);
    return;
  }
  c.fillStyle = "#e8b890";
  c.fillRect(-1, -11, 3, 3);
  c.fillStyle = "#4a3426";
  c.fillRect(-1, -11, 3, 1);
  c.fillStyle = "#dcdcdc";
  c.fillRect(-1, -8, 3, 4);
  c.fillRect(pose ? 2 : -2, -7, 1, 2);
  c.fillStyle = "#3c4250";
  if (pose === 0) {
    c.fillRect(-1, -4, 1, 4);
    c.fillRect(1, -4, 1, 4);
  } else {
    c.fillRect(-2, -4, 1, 2);
    c.fillRect(-3, -2, 1, 2);
    c.fillRect(1, -4, 1, 2);
    c.fillRect(2, -2, 1, 2);
  }
}

function whale(c: Ctx): void {
  c.fillStyle = "#3a4a5a";
  c.beginPath();
  c.ellipse(0, 0, 14, 7, 0, Math.PI, 0);
  c.fill();
  c.fillStyle = "#53687a";
  c.fillRect(-10, -5, 16, 1);
  c.fillStyle = "#3a4a5a";
  c.fillRect(-16, -3, 3, 2);
  c.fillRect(-15, -5, 1, 2);
  c.fillStyle = "#1c242c";
  c.fillRect(4, -7, 2, 1);
}
