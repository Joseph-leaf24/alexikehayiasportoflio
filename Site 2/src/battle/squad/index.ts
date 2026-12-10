/**
 * The squad feature: P1–P8 in their own colours and loadout sprites, each with the weapon of its number, the
 * formation's advance (each player's stance drifting off its slot), revives by a teammate (`revive.ts`), speech
 * bubbles (`chatter.ts`), respawns by parachute, grenades and the jetpack, supply crates (`supply.ts`), the level's
 * barrels and mines (`barrels.ts`), each player's special (`specials.ts`), and the camera's framing.
 *
 * Systems: squad.advance (director), squad.respawn and squad.supply (spawn), squad.rays and squad.specials (weapons),
 * squad.barrels (death); pass squad.marks (360); players think every tick through `ai.think`.
 */
import { indexOf, place, TILE } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { UnitDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { playerArt } from "../art";
import { playerThink } from "./ai";
import { equip, installArms } from "./arms";
import { installBarrels } from "./barrels";
import { marksPass } from "./marks";
import { installSpecials } from "./specials";
import { installCallIns } from "./callins";
import { drawJetpack, installSupply } from "./supply";
import { installTransport } from "./transport";
import { installApc } from "./apc";
import { installSupport } from "./support";
import { installChatter } from "./chatter";
import { lifeSystem } from "./revive";
import {
  advanceSystem,
  OFFSETS,
  openAir,
  PLAYER_HP,
  respawnSystem,
  SQUAD,
  Squad,
  SQUAD_SIZE,
  squadCamera,
  START_X,
} from "./squad";

export { ARSENAL, equip } from "./arms";
export { OFFSETS, PLAYER_HP, queueDrop, release, SQUAD, Squad, SQUAD_SIZE, START_X } from "./squad";

/** One def for all eight: each player's sprite is its own (`unit.art`), by player id and weapon. */
const PLAYER: UnitDef = {
  name: "Player",
  hw: 3,
  h: 15,
  hp: PLAYER_HP,
  team: TEAM_SQUAD,
  art: playerArt(0, 0),
  weapon: "squad.rifle",
  // Quicker on their feet than the troops they fight, so the squad keeps moving
  move: { speed: 74 },
  ai: { think: playerThink, every: 1 },
  draw: drawJetpack,
  // Fixed damage per blast, low enough that a squad member survives a few grenades
  blastTaken: 2,
  crushTaken: 2,
  corpse: 0,
};

/**
 * Bring the eight in under parachutes, staggered so they land one after another: over the landing zone for the first
 * level, and where the squad got to for each one after (the terrain runs on, so the next level is the ground ahead).
 */
function dropIn(game: BattleGame): void {
  const sq = game.world.res(SQUAD);
  const { player } = game.c;
  const x0 = sq.players.length === 0 ? START_X : Math.round(sq.advance);
  sq.advance = sq.best = x0;
  sq.stallT = 0;
  sq.holdT = 0;
  sq.queue.length = 0;
  for (let p = 0; p < SQUAD_SIZE; p++) {
    const x = x0 + OFFSETS[p];
    const ground = game.terrain.surfaceY(x, 0);
    const y = openAir(game, x, ground - 150 - p * 10, PLAYER.h);
    let id = sq.players[p];
    if (id === undefined) {
      id = game.spawn("squad.player", x, y, { chute: true });
      sq.players[p] = id;
      const i = indexOf(id);
      game.world.add(id, player);
      player.id[i] = p;
      // Player n starts with weapon n
      equip(game, id, p);
    } else place(game.world, id, x, y);
  }
  // Frame the landing zone straight away, then snap to the squad's framing on the first tick
  game.camera.place(x0 + game.camera.halfW * 0.36, game.terrain.surfaceY(x0, 0) - TILE * 4);
  game.camera.snap = true;
}

export function install(game: BattleGame): void {
  game.world.setRes(SQUAD, new Squad());
  installArms(game);
  game.content.units.register("squad.player", PLAYER);
  game.world.addSystem(advanceSystem(game));
  game.world.addSystem(respawnSystem(game));
  game.world.addSystem(lifeSystem(game, installChatter(game)));
  installTransport(game);
  installApc(game);
  installSupport(game);
  installSupply(game);
  installBarrels(game);
  installSpecials(game);
  installCallIns(game);
  game.frames.add(marksPass());
  game.camera.follow = squadCamera;
  // The first level drops the squad in; every later one carries on from where it stands
  game.world.events.on("levelStart", (e) => {
    if (!e.seamless || game.world.res(SQUAD).players.length === 0) dropIn(game);
  });
  game.world.events.on("originShift", (e) => {
    const sq = game.world.res(SQUAD);
    sq.advance += e.dx;
    sq.holdAt += e.dx;
    sq.focus += e.dx;
    sq.cut += e.dx;
  });
  game.world.events.on("playerDown", (e) =>
    game.popup(`P${e.player + 1} DOWN`, e.x, e.y - 20, game.world.res(SQUAD).colors[e.player])
  );
}
