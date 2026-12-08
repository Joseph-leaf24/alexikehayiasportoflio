/**
 * The moving front line: every few hundred px the squad takes, a flag in its colours goes up behind it ("SECTOR
 * SECURED" now and then), so the ground won is marked out along the way. At an enemy camp (the generator's
 * "outpost" spawns), once the squad is past it and nothing hostile is left near, the camp is taken: a flag goes up
 * and an allied MG nest digs in there, holding it against whatever comes back.
 *
 * System: level.front (late). Pass: front 156.
 */
import { indexOf, TILE } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { artLookup, LAYER, type RenderPass } from "../render";
import { SQUAD } from "../squad/squad";
import type { Spawn } from "./blocks";
import type { LevelSource } from "./generator";

interface Flag {
  /** True-column px, the foot of the pole. */
  x: number;
  y: number;
  t: number;
}

/** px between the front's flags, how many stand at once, and how near a hostile may be for a camp to count taken. */
const SECTOR = 520;
const KEEP = 8;
const CLEAR = 120;
const RAISE = 1.4;
/** px behind the camera a nest is cleared away. */
const BEHIND = 600;
const near: number[] = [];

export function installFront(game: BattleGame, level: LevelSource): void {
  registerShapeArt(game.content, "front.flag", { w: 14, h: 22, ox: 1, oy: 21, poses: 3, paint: flag });
  const flags: Flag[] = [];
  const camps: Spawn[] = [];
  /** The nests dug in so far, by entity id. */
  const nests: number[] = [];
  let next = SECTOR,
    sectors = 0;
  level.onSpawn((s) => {
    if (s.kind === "outpost") camps.push(s);
  });
  // Camps ahead and flags already up stay (the ground carries on across levels); the next sector counts from where
  // the squad starts the level
  game.world.events.on("levelStart", () => {
    next = NaN;
    sectors = 0;
  });

  const raise = (x: number, off: number) => {
    const y = game.terrain.surfaceY(x, Math.max(0, game.camera.top - 40));
    if (game.terrain.liquidAt(x, y - 2)) return false;
    flags.push({ x: x + off, y, t: 0 });
    if (flags.length > KEEP) flags.shift();
    return true;
  };

  game.world.addSystem({
    name: "level.front",
    phase: "late",
    every: 3,
    run(w, dt) {
      const sq = w.tryRes(SQUAD);
      if (!sq) return;
      const off = game.origin.cols * TILE;
      for (const f of flags) f.t += dt;
      if (Number.isNaN(next)) next = sq.advance + SECTOR;
      if (sq.advance >= next) {
        next = sq.advance + SECTOR;
        if (raise(sq.advance - 30, off) && ++sectors % 3 === 0)
          game.popup("SECTOR SECURED", sq.advance - 30, game.terrain.surfaceY(sq.advance - 30, 0) - 30, 0x9ad0ffff);
      }
      // A nest left far behind has done its job
      for (let k = nests.length - 1; k >= 0; k--) {
        const id = nests[k];
        if (!w.alive(id)) nests.splice(k, 1);
        else if (game.core.pos.x[indexOf(id)] < game.camera.left - BEHIND) {
          w.destroy(id);
          nests.splice(k, 1);
        }
      }
      for (let k = camps.length - 1; k >= 0; k--) {
        const s = camps[k];
        const x = s.x - off;
        if (x < game.camera.left - 200) {
          camps.splice(k, 1);
          continue;
        }
        if (sq.advance < x + 30) continue;
        const y = game.terrain.surfaceY(x, Math.max(0, game.camera.top - 40));
        if (w.spatial.inRadius(x, y - 8, CLEAR, hostileTo(TEAM_SQUAD), near) > 0) continue;
        camps.splice(k, 1);
        raise(x + 14, off);
        const nest = game.spawn("ally.nest", x, y, { facing: 1, team: TEAM_SQUAD });
        if (nest) nests.push(nest);
        game.popup("OUTPOST TAKEN", x, y - 34, 0x9ad0ffff);
      }
    },
  });
  game.frames.add(frontPass(flags));
}

function frontPass(flags: Flag[]): RenderPass {
  let k = -1;
  return {
    name: "front",
    order: 156,
    draw(g, f, v) {
      if (k < 0) k = artLookup(g)("front.flag");
      const off = g.origin.cols * TILE;
      for (const fl of flags) {
        const x = fl.x - off;
        if (x < v.left - 16 || x > v.right + 16) continue;
        // Up the pole, then waving
        const up = Math.min(1, fl.t / RAISE);
        const fr = g.art.frame(k, Math.floor(v.time * 6 + fl.x) % 3, 1);
        if (fr >= 0)
          f.sprites.push(fr, Math.round(x), Math.round(fl.y + (1 - up) * 14), LAYER.PROPS, 0, 0xffffffff, 1, 0);
      }
    },
  };
}

/** A pole with the squad's blue-grey flag, a white chevron on it, in three folds of the wind. */
function flag(c: CanvasRenderingContext2D, pose: number): void {
  c.fillStyle = "#c8c8c0";
  c.fillRect(0, -21, 1, 21);
  for (let x = 0; x < 11; x++) {
    const dy = Math.round(Math.sin(x * 0.7 + pose * 2.1) * 1.2);
    c.fillStyle = "#4a6a9a";
    c.fillRect(1 + x, -20 + dy, 1, 7);
    c.fillStyle = x > 2 && x < 8 ? "#f0f0e8" : "#4a6a9a";
    c.fillRect(1 + x, -17 + dy + (Math.abs(x - 5) > 1 ? 0 : 1), 1, 1);
  }
}
