/**
 * Defend: a radio beacon stands at the squad's advance + 300 from the level's start (the squad's own structure, so
 * the enemy goes for it). When the squad reaches it, it holds there for 45 s while the spawner runs at wave strength
 * 2.5, with a countdown at the top of the view that flashes in its last 10 s. Held: the mission is done. The beacon
 * destroyed: the mission fails. Its light pulses faster as it's worn down. Art drawn by hand (original).
 *
 * System: flow.defend (director).
 */
import { indexOf, resource } from "@/engine";
import { registerShapeArt } from "../art";
import type { BattleGame } from "../game/BattleGame";
import { TAG_STRUCTURE, type UnitDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { LAYER } from "../render/layers";
import { SQUAD } from "../squad/squad";
import { FLOW } from "./index";
import { completeMission, loseMission, MISSION, type Mission } from "./missions";

const SPOT = 300;
const LEAD = 60;
const HOLD = 45;
const WAVE = 2.5;
/** The squad stops this far past the beacon, and the hold starts once its advance is this close. */
const PAST = 12;
const REACH = 30;
const STILL = { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false };
const PULSES = 3;

export class Defence {
  beacon = 0;
  /** Seconds left to hold, or NaN before the squad reaches it. */
  left = Number.NaN;
}

export const DEFENCE = resource<Defence>("flow.defend");

const OUTLINE = "#14121a";
const BOX = "#5a6070";
const BOX_HI = "#7a8292";
const BOX_DARK = "#3a3e4a";
const MAST = "#9aa0ac";
const LIGHT = ["#3a5a70", "#6ab0d8", "#c8f0ff"];

/** 10×18 on its base: a box with a vent, a mast, a small antenna, and the light on top (dim, mid, bright). */
function paintBeacon(c: CanvasRenderingContext2D, pose: number): void {
  const px = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = col;
    c.fillRect(x, y, w, h);
  };
  px(-5, -6, 10, 6, OUTLINE);
  px(-4, -5, 8, 4, BOX);
  px(-4, -5, 8, 1, BOX_HI);
  px(3, -4, 1, 3, BOX_DARK);
  px(-3, -3, 3, 1, BOX_DARK);
  px(0, -16, 1, 10, MAST);
  px(-1, -8, 3, 1, BOX_DARK);
  // Antenna to one side
  px(2, -13, 1, 4, BOX_DARK);
  px(3, -14, 1, 1, MAST);
  // The light
  px(-1, -18, 3, 2, LIGHT[pose]);
  if (pose === 2) px(0, -19, 1, 1, "#ffffff");
}

export const BEACON: UnitDef = {
  name: "Beacon",
  hw: 5,
  h: 18,
  hp: 80,
  team: TEAM_SQUAD,
  score: 0,
  art: "mission.beacon",
  layer: LAYER.PROPS,
  // A pulse, quicker as its health drops: 1.2 a second whole, about 5 near the end
  pose(game, i) {
    const k = game.core.health.hp[i] / game.core.health.max[i];
    const ph = (game.now * (1.2 + 4 * (1 - k)) + i * 0.13) % 1;
    return ph < 0.2 ? 2 : ph < 0.45 ? 1 : 0;
  },
  draw(game, i, x, y, sink) {
    const k = game.core.health.hp[i] / game.core.health.max[i];
    const ph = (game.now * (1.2 + 4 * (1 - k)) + i * 0.13) % 1;
    if (ph < 0.2) sink.light(x, y - 17, 20, 0x6ab0d8, 0.8);
  },
  move: STILL,
  tags: TAG_STRUCTURE,
  deathFx: "impact.dust",
  corpse: 0.6,
  onDeath(game, id) {
    const d = game.world.res(DEFENCE);
    if (d.beacon !== id) return;
    const i = indexOf(id);
    game.explode(game.core.pos.x[i], game.core.pos.y[i] - 6, { r: 16 }, 0, TEAM_SQUAD);
    d.beacon = 0;
    game.world.res(SQUAD).holdAt = Infinity;
    if (game.world.res(MISSION).kind === "defend") loseMission(game, "The beacon fell");
  },
};

/** A defend level: the beacon's place ahead of the squad. */
export function placeDefend(game: BattleGame, m: Mission): void {
  m.places.push(game.world.res(SQUAD).advance + SPOT);
  m.left = 1;
  m.line = "Reach the beacon";
}

export function installDefend(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "mission.beacon", { w: 12, h: 20, ox: 5, oy: 19, poses: PULSES, paint: paintBeacon });
  c.units.register("mission.beacon", BEACON);
  game.world.setRes(DEFENCE, new Defence());
  game.world.events.on("levelStart", () => Object.assign(game.world.res(DEFENCE), { beacon: 0, left: Number.NaN }));
  game.world.addSystem({
    name: "flow.defend",
    phase: "director",
    run(w, dt) {
      const m = w.res(MISSION);
      if (m.kind !== "defend" || m.done || m.failed || w.res(FLOW).phase !== "play") return;
      const d = w.res(DEFENCE);
      const sq = w.res(SQUAD);
      if (d.beacon === 0 && m.places.length && m.places[0] < game.camera.right + LEAD) {
        const x = m.places.shift()!;
        d.beacon = game.spawn("mission.beacon", x, game.terrain.surfaceY(x, 0), { facing: 1, force: true }) ?? 0;
        if (d.beacon === 0) completeMission(game);
        return;
      }
      if (d.beacon === 0 || !w.alive(d.beacon)) return;
      const bx = game.core.pos.x[indexOf(d.beacon)];
      if (Number.isNaN(d.left)) {
        if (sq.advance < bx - REACH) return;
        // There: hold the line, and the enemy comes on in strength
        d.left = HOLD;
        sq.holdAt = bx + PAST;
        w.res(FLOW).kOverride = WAVE;
        game.banner("Hold the beacon", "45 seconds", 0xfff0c0ff, { hold: 1.6, priority: 12 });
      }
      d.left -= dt;
      const s = Math.max(0, Math.ceil(d.left));
      m.line = `HOLD ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      m.flash = d.left < 10;
      if (d.left > 0) return;
      sq.holdAt = Infinity;
      m.flash = false;
      completeMission(game);
    },
  });
}
