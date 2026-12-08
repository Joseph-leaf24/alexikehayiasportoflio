/**
 * The director: when something big happens (a heavy blast, a dam going, a boss, a warship, a train or a giant rolling
 * in, a bomber's run) the shot cuts to it: letterbox bars, the moment slowed, a "DIRECTOR CAM" caption, and the camera
 * swinging over toward it (following it while it moves) for a few seconds before it settles back on the squad. When
 * nothing big has happened for a while it cuts away on its own to the most striking thing in or near the view. The
 * gap between cuts is dealt at random each time. Not while a boss holds the camera.
 *
 * System: level.director (late). Pass: none (the letterbox draws the bars and the caption).
 */
import { indexOf, resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { TAG_ARMOURED, TAG_BOSS, TAG_FLYING, TAG_PROP } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { LETTERBOX, LETTERBOX_TIME, letterbox } from "../render/letterbox";
import { SQUAD } from "../squad/squad";
import { closeUp, lookThrough, visionFor, VISION_NIGHT, VISION_THERMAL } from "./optics";

/** A blast at least this big is worth a cut. */
const BIG = 34;
/** Seconds between cuts, dealt at random in this range each time. */
const GAP: readonly [number, number] = [11, 20];
/** With nothing big going on, a cutaway of its own after this long, dealt in this range. */
const IDLE: readonly [number, number] = [16, 28];
const HOLD = 3.6;
/** Spawned units worth a cut as they arrive, by def id. */
const STAR = /battleship|carrier|airship|behemoth|train\.loco|colossus|queen|squad\.apc|squad\.gunship|squad\.tank/;

export class Director {
  /** When the last cut started, and the earliest the next may. */
  last = -Infinity;
  next = 0;
  /** When the next cutaway of its own is due. */
  idle = 20;
  /** The entity the shot follows (0 = a fixed point), and when the cut ends. */
  follow = 0;
  until = 0;
  cuts = 0;
}

export const DIRECTOR = resource<Director>("level.director");

const between = (game: BattleGame, r: readonly [number, number]) => r[0] + game.rng.fx.next() * (r[1] - r[0]);

/**
 * Cut to (x), or to entity `follow` as it moves, captioned `what`, for `hold` seconds, if the director is free to
 * call one. `force` is for the moments that can't be missed (a boss going down, a nuke): it cuts in whatever else is
 * on, a boss fight or another cut, and the shot goes over to it all the way.
 */
export function highlight(game: BattleGame, x: number, what = "", follow = 0, force = false, hold = HOLD): boolean {
  const sq = game.world.tryRes(SQUAD);
  const lb = game.world.tryRes(LETTERBOX);
  const d = game.world.tryRes(DIRECTOR);
  if (!sq || !lb || !d || !Number.isFinite(x)) return false;
  if (
    !force &&
    (!Number.isNaN(sq.focus) || game.now < d.next || (lb.start >= 0 && game.now - lb.start < LETTERBOX_TIME))
  )
    return false;
  d.last = game.now;
  d.next = game.now + HOLD + between(game, GAP);
  d.idle = game.now + HOLD + between(game, IDLE);
  d.follow = follow;
  d.until = game.now + hold;
  d.cuts++;
  sq.cutHard = force;
  // After dark (or underground) the cut is often through night vision or thermal, and now and then by day
  const look = visionFor(game.sky.night, game.camera.top > game.terrain.surfaceY(x, 0) + 24, game.rng.fx.next());
  if (look) lookThrough(game, look, hold);
  const tag = look === VISION_NIGHT ? " · NV" : look === VISION_THERMAL ? " · THERMAL" : "";
  letterbox(game, "", (what ? `DIRECTOR CAM · ${what}` : "DIRECTOR CAM") + tag);
  sq.cut = x;
  return true;
}

const near: number[] = [];

/** The most striking enemy in or just ahead of the view: a boss, then the toughest armour or aircraft. */
function striking(game: BattleGame): number {
  const cam = game.camera;
  const n = game.world.spatial.rect(cam.left, cam.top - 60, cam.right + 220, cam.bottom, hostileTo(TEAM_SQUAD), near);
  let best = 0,
    score = 0;
  for (let k = 0; k < n; k++) {
    const id = near[k];
    if (!game.fighting(id)) continue;
    const def = game.unitDef(id);
    const tags = def.tags ?? 0;
    if (tags & TAG_PROP) continue;
    const s = def.hp * (tags & TAG_BOSS ? 4 : tags & TAG_ARMOURED ? 1.6 : tags & TAG_FLYING ? 1.3 : 0.4);
    if (s > score) {
      score = s;
      best = id;
    }
  }
  return score >= 30 ? best : 0;
}

/** A short caption for a unit's def. */
function captionOf(game: BattleGame, id: number): string {
  return game.unitDef(id).name.toUpperCase();
}

export function installDirector(game: BattleGame): void {
  const d = game.world.setRes(DIRECTOR, new Director());
  game.world.events.on("blast", (e) => {
    if (e.r < BIG) return;
    // A warhead's blast always gets the cut; otherwise, when the director can't cut to it, a close-up in the corner
    const huge = e.r >= 90;
    if (
      !highlight(game, e.x, huge ? "NUCLEAR STRIKE" : "IMPACT", 0, huge, huge ? 5 : HOLD) &&
      !game.camera.inViewX(e.x, -game.camera.halfW * 0.4)
    )
      closeUp(game, e.x, e.y - 12, "CAM 2 · IMPACT");
  });
  game.world.events.on("unitSpawned", (e) => {
    const key = game.content.units.id(e.def);
    const def = game.content.units.get(e.def);
    if (!STAR.test(key) && !((def.tags ?? 0) & TAG_BOSS)) return;
    const id = e.id;
    if (game.world.alive(id)) highlight(game, game.core.pos.x[indexOf(id)], captionOf(game, id), id);
  });
  // A boss going down always gets the cut, and a long one
  game.world.events.on("unitKilled", (e) => {
    const def = game.content.units.get(e.def);
    if ((def.tags ?? 0) & TAG_BOSS) highlight(game, e.x, `${def.name.toUpperCase()} DOWN`, 0, true, 5);
  });
  game.world.events.on("levelStart", () => {
    d.next = game.now + 6;
    d.idle = game.now + between(game, IDLE);
    d.follow = 0;
    // A cut still running from the last level ends with it
    d.until = 0;
    const sq = game.world.tryRes(SQUAD);
    if (sq) {
      sq.cut = NaN;
      sq.cutHard = false;
    }
  });
  game.world.addSystem({
    name: "level.director",
    phase: "late",
    every: 4,
    run(w) {
      const sq = w.tryRes(SQUAD);
      if (!sq) return;
      if (!Number.isNaN(sq.cut)) {
        if (game.now >= d.until) {
          sq.cut = NaN;
          sq.cutHard = false;
          d.follow = 0;
        } else if (d.follow && game.world.alive(d.follow)) sq.cut = game.core.pos.x[indexOf(d.follow)];
        return;
      }
      if (game.now < d.idle || game.now < d.next) return;
      const id = striking(game);
      if (id) highlight(game, game.core.pos.x[indexOf(id)], captionOf(game, id), id);
      else d.idle = game.now + 4;
    },
  });
}
