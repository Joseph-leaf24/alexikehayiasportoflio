/**
 * P4's Deploy: the auto-turret, a tripod gun in P4's colours that guards a spot for 15 s, turning to aim at
 * whatever it shoots, then folds away (the specials system removes it). Drawn by hand (original art).
 */
import { indexOf } from "@/engine";
import { PLAYER_COLORS } from "@/data/squad";
import { registerShapeArt } from "../art";
import { mix } from "../art/sprites";
import type { BattleGame } from "../game/BattleGame";
import { TAG_STRUCTURE, type UnitDef, type WeaponDef } from "../game/defs";
import { hostileTo, TEAM_SQUAD } from "../game/teams";
import { LAYER } from "../render/layers";

const RANGE = 220;
const STILL = { speed: 0, jump: 0, climb: 0, swim: false, autoJump: false, ladders: false };
/** Poses: deployed and firing, each at the level and the raised aim. */
const AIMS = 2;
const P4 = 3;

const C = PLAYER_COLORS[P4];
const BASE = C;
const SHADOW = mix(C, "#000000", 0.45);
const LIGHT = mix(C, "#ffffff", 0.35);
const OUTLINE = "#0d0b14";
const STEEL = "#3a3f4f";
const STEEL_HI = "#5d6578";
const LAMP = "#5fd16a";
const FLARE = "#fff0b0";

/** 10×10, feet at the bottom centre: three legs, a body in P4's colour, a dark barrel, a status light. */
function paintTurret(c: CanvasRenderingContext2D, pose: number): void {
  const firing = pose >= AIMS;
  const raised = pose % AIMS === 1;
  const px = (x: number, y: number, w: number, h: number, col: string) => {
    c.fillStyle = col;
    c.fillRect(x, y, w, h);
  };
  // Tripod
  px(-4, -1, 1, 1, OUTLINE);
  px(3, -1, 1, 1, OUTLINE);
  px(-3, -3, 1, 2, STEEL);
  px(2, -3, 1, 2, STEEL);
  px(-1, -3, 2, 3, STEEL_HI);
  // Body: outline, base, shadow low and right, light top and left
  px(-3, -8, 6, 5, OUTLINE);
  px(-2, -7, 4, 3, BASE);
  px(-2, -5, 4, 1, SHADOW);
  px(1, -7, 1, 3, SHADOW);
  px(-2, -7, 3, 1, LIGHT);
  // Barrel, level or raised
  if (raised) {
    px(2, -9, 2, 1, STEEL);
    px(4, -10, 1, 1, STEEL);
  } else px(3, -7, 3, 1, STEEL);
  // Status light, and the muzzle flare while firing
  px(-2, -9, 1, 1, LAMP);
  if (firing) px(raised ? 5 : 6, raised ? -11 : -8, 1, 1, FLARE);
}

export const TURRET_GUN: WeaponDef = {
  name: "Turret rifle",
  range: RANGE,
  cadence: 0.11,
  burst: 5,
  burstPause: 0.45,
  spread: 0.08,
  projectile: "squad.bullet",
  flash: { color: 0xffd27a, radius: 14 },
  muzzleX: 5,
  muzzleY: -7,
};

const near: number[] = [];

/** The nearest enemy still fighting within 220 px, in sight. */
function scan(game: BattleGame, i: number): number {
  const { pos } = game.core;
  const x = pos.x[i],
    y = pos.y[i] - 7;
  const n = game.world.spatial.inRadius(x, y, RANGE, hostileTo(TEAM_SQUAD), near);
  let best = 0,
    bestD = RANGE;
  for (let k = 0; k < n; k++) {
    const id = near[k];
    if (!game.fighting(id)) continue;
    const j = indexOf(id);
    const d = Math.hypot(pos.x[j] - x, pos.y[j] - y);
    if (d >= bestD || !game.terrain.lineOfSight(x, y, pos.x[j], pos.y[j] - 6)) continue;
    best = id;
    bestD = d;
  }
  return best;
}

export const TURRET: UnitDef = {
  name: "Auto-turret",
  hw: 4,
  h: 10,
  hp: 20,
  team: TEAM_SQUAD,
  art: "squad.turret",
  layer: LAYER.PLAYERS,
  pose(game, i) {
    const { intent, weapon } = game.c;
    const tgt = intent.target[i];
    let raised = 0;
    if (tgt !== 0 && game.fighting(tgt)) {
      const j = indexOf(tgt);
      const dy = game.core.pos.y[i] - 7 - (game.core.pos.y[j] - 6);
      raised = dy > Math.abs(game.core.pos.x[j] - game.core.pos.x[i]) * 0.3 ? 1 : 0;
    }
    const firing = intent.fire[i] && weapon.cd[i] > 0.06 && weapon.cd[i] < 0.11 ? AIMS : 0;
    return firing + raised;
  },
  weapon: "squad.turret.gun",
  ai: {
    think(game, _id, i) {
      const { intent, unit } = game.c;
      const t = scan(game, i);
      intent.target[i] = t;
      intent.fire[i] = t !== 0 ? 1 : 0;
      if (t !== 0) unit.facing[i] = game.core.pos.x[indexOf(t)] >= game.core.pos.x[i] ? 1 : -1;
    },
    every: 3,
  },
  move: STILL,
  tags: TAG_STRUCTURE,
  deathFx: "impact.dust",
  corpse: 0.6,
};

export function installTurret(game: BattleGame): void {
  const c = game.content;
  registerShapeArt(c, "squad.turret", { w: 12, h: 12, ox: 5, oy: 11, poses: AIMS * 2, paint: paintTurret });
  c.weapons.register("squad.turret.gun", TURRET_GUN);
  c.units.register("squad.turret", TURRET);
}
