/**
 * The metro's trains (the generator's "metro" spawns: a line's two ends, then each station's x). Each train shuttles
 * between the line's termini and calls at every station on the way: it brakes in, stops with its middle at the
 * platform, the doors slide open for a few seconds and close again, and it pulls away. The cars are lit inside, with
 * the seats, grab poles and passengers showing through the windows and the open doors, a headlight ahead, red tail
 * lights behind and sparks off the wheels as it brakes. Worked out tick by tick with no entities.
 *
 * System: level.metro (late). Pass: metro 153.
 */
import { SPRITE_EMISSIVE, SPRITE_FLIP_X, TILE } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { artLookup, emitEffect, LAYER, type RenderPass } from "../render";
import type { LevelSource } from "./generator";
import { hashOf, headBeam } from "./lightshow";
import { METRO_H } from "./blocks";

const CAR = 44;
const CAR_H = 24;
/** Cars a train: a short one in the city, a long one on a long line. */
const SHORT = 3;
const LONG = 5;
const TOP_SPEED = 110;
const ACCEL = 45;
/** Seconds at a station, and how long the doors take to slide. */
const DWELL = 5;
const DOORS = 0.6;
/** Door poses: shut, a third, two thirds, open. */
const DOOR_POSES = 4;
/** Strip lights along a tunnel's roof, px apart. */
const STRIP_GAP = 40;

interface Train {
  /** Middle of the train, true world px; heading (1 right, -1 left); speed px/s. */
  x: number;
  dir: 1 | -1;
  v: number;
  /** The station it's running to, an index into its line's stops. */
  next: number;
  /** Seconds standing at a station, or -1 on the move. */
  dwell: number;
  cars: number;
  look: number;
}

interface Line {
  x0: number;
  x1: number;
  /** Rail level, world px. */
  y: number;
  stops: number[];
  trains: Train[];
}

export class Metro {
  readonly lines: Line[] = [];
}

/** How far open the doors are at `dwell` seconds into a stop: 0 shut to 1 open. */
export function doorsAt(dwell: number): number {
  if (dwell < 0) return 0;
  const open = Math.min(1, Math.max(0, (dwell - 0.4) / DOORS));
  const shut = Math.min(1, Math.max(0, (DWELL - 0.5 - dwell) / DOORS));
  return Math.min(open, shut);
}

/** Step a train on its line by `dt`. */
export function stepTrain(line: Line, tr: Train, dt: number): void {
  if (tr.dwell >= 0) {
    if ((tr.dwell += dt) < DWELL) return;
    tr.dwell = -1;
    let k = tr.next + tr.dir;
    if (k < 0 || k >= line.stops.length) {
      tr.dir = tr.dir > 0 ? -1 : 1;
      k = tr.next + tr.dir;
    }
    tr.next = Math.max(0, Math.min(line.stops.length - 1, k));
    return;
  }
  const target = line.stops[tr.next];
  const d = (target - tr.x) * tr.dir;
  if (d <= 0.5) {
    tr.x = target;
    tr.v = 0;
    tr.dwell = 0;
    return;
  }
  tr.v = Math.min(TOP_SPEED, tr.v + ACCEL * dt, Math.sqrt(2 * ACCEL * d) + 2);
  tr.x += tr.dir * Math.min(d, tr.v * dt);
}

export function installMetro(game: BattleGame, level: LevelSource): void {
  registerMetroArt(game);
  const metro = new Metro();
  level.onSpawn((s) => {
    if (s.kind !== "metro") return;
    const ex = s.extra ?? [];
    const x0 = ex[0] ?? s.x - 200,
      x1 = ex[1] ?? s.x + 200;
    const stops = ex.length > 2 ? ex.slice(2) : [s.x];
    let line = metro.lines.find((l) => l.x0 === x0 && l.x1 === x1);
    if (!line) {
      line = { x0, x1, y: s.y, stops, trains: [] };
      metro.lines.push(line);
    }
    const long = x1 - x0 > 900;
    const room = Math.min(stops[0] - x0, x1 - stops[stops.length - 1]);
    // The first train sets off from the first station, a second one from the last, the other way
    const first = line.trains.length === 0;
    line.trains.push({
      x: first ? stops[0] : stops[stops.length - 1],
      dir: first ? 1 : -1,
      v: 0,
      next: first ? 0 : stops.length - 1,
      dwell: first ? 0 : DWELL * 0.5,
      // As long as fits standing at either end of the line
      cars: long ? Math.max(SHORT, Math.min(LONG, Math.floor((2 * room) / CAR))) : SHORT,
      look: line.trains.length,
    });
  });
  game.world.addSystem({
    name: "level.metro",
    phase: "late",
    run(_w, dt) {
      const off = game.origin.cols * TILE;
      const cam = game.camera;
      for (let k = metro.lines.length - 1; k >= 0; k--) {
        const line = metro.lines[k];
        if (line.x1 - off < cam.left - 600) {
          metro.lines.splice(k, 1);
          continue;
        }
        for (const tr of line.trains) {
          stepTrain(line, tr, dt);
          // Sparks off the wheels as it brakes into a station
          const x = tr.x - off;
          if (tr.dwell < 0 && tr.v > 20 && tr.v < 70 && x > cam.left && x < cam.right && game.rng.fx.chance(0.3))
            emitEffect(game, "level.ember", x + (game.rng.fx.next() - 0.5) * tr.cars * CAR, line.y - 2, { count: 1 });
        }
      }
    },
  });
  game.frames.add(metroPass(metro));
}

function metroPass(metro: Metro): RenderPass {
  let car = -1,
    cab = -1,
    strip = -1;
  return {
    name: "metro",
    order: 153,
    draw(g, f, v) {
      if (car < 0) {
        const art = artLookup(g);
        car = art("metro.car");
        strip = art("metro.strip");
        cab = art("metro.cab");
      }
      const off = g.origin.cols * TILE;
      const budget = g.budgets.maxLights - 6;
      for (const line of metro.lines) {
        if (line.x1 - off < v.left - 200 || line.x0 - off > v.right + 200) continue;
        // Strip lights along the tunnel roof, a few flickering, one in a while dead
        const roof = line.y - METRO_H * TILE + 1;
        const s0 = Math.max(line.x0 - off, Math.floor(v.left / STRIP_GAP) * STRIP_GAP),
          s1 = Math.min(line.x1 - off, v.right);
        for (let x = s0; x < s1; x += STRIP_GAP) {
          const tx = Math.round(x + off);
          const h = hashOf(tx, 5);
          if (h < 0.06) continue;
          const on = h > 0.85 ? (hashOf(Math.floor(v.time * 10), tx) < 0.55 ? 0.15 : 1) : 1;
          if (strip > 0) {
            const fr = g.art.frame(strip, 0, 1);
            if (fr >= 0)
              f.sprites.push(
                fr,
                x,
                roof,
                LAYER.PROPS,
                SPRITE_EMISSIVE,
                (0xffffff00 | Math.round(on * 255)) >>> 0,
                1,
                0
              );
          }
          if (on > 0.5 && f.lights.count < budget >> 1) f.lights.push(x + 4, roof + 6, 22, 0xe8f4ff, 0.35);
        }
        for (const tr of line.trains) {
          const len = tr.cars * CAR;
          const mid = tr.x - off;
          if (mid + len / 2 < v.left - 20 || mid - len / 2 > v.right + 20) continue;
          const door = Math.round(doorsAt(tr.dwell) * (DOOR_POSES - 1));
          const head = mid + (tr.dir * len) / 2;
          for (let k = 0; k < tr.cars; k++) {
            const cx = Math.round(head - tr.dir * (k + 0.5) * CAR);
            const end = k === 0 || k === tr.cars - 1;
            // The cabs face out from either end of the train
            const facing = k === 0 ? tr.dir : -tr.dir;
            const pose = end ? door : door + DOOR_POSES * ((k + tr.look) % 2);
            const fr = g.art.frame(end ? cab : car, pose, 1);
            if (fr >= 0)
              f.sprites.push(fr, cx, line.y, LAYER.PROPS, end && facing < 0 ? SPRITE_FLIP_X : 0, 0xffffffff, 1, 0);
            // Lit inside
            if (f.lights.count < budget) f.lights.push(cx, line.y - 12, 26, 0xfff0c8, door > 0 ? 0.75 : 0.5);
          }
          if (f.lights.count < budget) {
            f.lights.push(head + tr.dir * 10, line.y - 8, 34, 0xfff6d8, 0.9);
            headBeam(g, f, head + tr.dir * 2, line.y - 8, tr.dir, 1, v.time);
            f.lights.push(head - tr.dir * (len + 2), line.y - 8, 10, 0xff2a1a, 0.8);
          }
        }
      }
    },
  };
}

/* ---------------------------------------------------------------- art */

type Ctx = CanvasRenderingContext2D;

const BODY = "#c8ccd4",
  BODY_DK = "#8a909c",
  STRIPE = "#2a5ab0",
  ROOF = "#6a7080",
  GLASS = "#fff4c8",
  INSIDE = "#f8e8b0",
  SEAT = "#4a6ab8",
  DARK = "#1e2026";

/** One side of a car, nose to the right: windows lit from inside, two pairs of doors `open` 0–3, passengers by `look`. */
function paintCar(c: Ctx, open: number, look: number, cab: boolean): void {
  const R = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = col;
    c.fillRect(x - CAR / 2, y - CAR_H, w, h);
  };
  // Body, roof and skirt
  R(1, 3, CAR - 2, 17, BODY);
  R(1, 2, CAR - 2, 2, ROOF);
  R(4, 0, 6, 2, ROOF);
  R(CAR - 12, 0, 6, 2, ROOF);
  R(1, 19, CAR - 2, 2, BODY_DK);
  R(1, 15, CAR - 2, 2, STRIPE);
  // Bogies and wheels
  for (const bx of [5, CAR - 13]) {
    R(bx, 21, 8, 2, "#3a3e46");
    R(bx + 1, 22, 2, 2, DARK);
    R(bx + 5, 22, 2, 2, DARK);
  }
  // The lit inside: windows with seats and grab poles, passengers by look
  const win = (x: number, w: number) => {
    R(x, 6, w, 7, GLASS);
    R(x, 11, w, 2, SEAT);
    for (let k = 1; k < w; k += 4) R(x + k, 6, 1, 5, "#c8b880");
  };
  const front = cab ? CAR - 9 : CAR - 4;
  win(4, 7);
  win(19, 6);
  if (front - 33 >= 3) win(33, front - 33);
  // Passengers: heads and shoulders against the light
  const folk = look === 0 ? [6, 21, 35] : [8, 23, 36];
  const tones = ["#8a5a3a", "#e8b890", "#c89070", "#5a3a2a"];
  folk.forEach((x, k) => {
    if (x + 2 > front) return;
    R(x, 8, 3, 3, tones[(k + look) % tones.length]);
    R(x - 1, 10, 5, 3, ["#c8302a", "#3a6a3a", "#3a3a5a", "#d8a030"][(k + look * 2) % 4]);
  });
  // Doors: two pairs, sliding apart
  for (const dx of [11, 26]) {
    const gap = open * 2;
    R(dx, 5, 6, 14, DARK);
    if (gap > 0) {
      // The open doorway: floor and light inside, a passenger stepping out on the second pose
      R(dx + 3 - gap / 2, 5, gap, 14, INSIDE);
      R(dx + 3 - gap / 2, 17, gap, 2, "#a89870");
      if (open === DOOR_POSES - 1 && look === 1 && dx === 11) {
        R(dx + 2, 9, 2, 2, "#e8b890");
        R(dx + 1, 11, 4, 6, "#3a3a5a");
      }
    }
    R(dx - gap / 2, 5, 3, 14, BODY_DK);
    R(dx + 3 + gap / 2, 5, 3, 14, BODY_DK);
    R(dx - gap / 2 + 1, 7, 1, 4, GLASS);
    R(dx + 4 + gap / 2, 7, 1, 4, GLASS);
  }
  if (cab) {
    // The cab: a raked front, the driver's window lit, a headlight and the route board
    R(CAR - 9, 4, 7, 14, BODY);
    R(CAR - 8, 6, 5, 6, "#bfe4f8");
    R(CAR - 7, 8, 2, 3, "#5a3a2a");
    R(CAR - 3, 5, 2, 13, BODY_DK);
    R(CAR - 3, 15, 2, 2, "#fff6c8");
    R(CAR - 9, 3, 6, 2, "#ff8a1a");
  }
}

function registerMetroArt(game: BattleGame): void {
  // A strip light under the tunnel roof
  registerShapeArt(game.content, "metro.strip", {
    w: 8,
    h: 2,
    ox: 0,
    oy: 0,
    paint(c) {
      c.fillStyle = "#5a606a";
      c.fillRect(0, 0, 8, 1);
      c.fillStyle = "#f4fbff";
      c.fillRect(1, 1, 6, 1);
    },
  });
  registerShapeArt(game.content, "metro.car", {
    w: CAR,
    h: CAR_H,
    ox: CAR / 2,
    oy: CAR_H,
    poses: DOOR_POSES * 2,
    paint: (c, pose) => paintCar(c, pose % DOOR_POSES, Math.floor(pose / DOOR_POSES), false),
  });
  registerShapeArt(game.content, "metro.cab", {
    w: CAR,
    h: CAR_H,
    ox: CAR / 2,
    oy: CAR_H,
    poses: DOOR_POSES,
    paint: (c, pose) => paintCar(c, pose, 1, true),
  });
}
