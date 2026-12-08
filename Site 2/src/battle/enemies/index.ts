/**
 * The enemies feature: the Regime army. Foot soldiers are spawned ahead of the squad in groups spread well apart
 * (some by parachute anywhere over the view, now and then from behind to flank), by the theme's troop weights
 * (`ROSTER` maps a troop kind to its unit), in the theme's uniform, within the enemy budget, one in twenty a giant
 * (`giants.ts`), and cleared away once far behind. The events director (`events.ts`) brings set pieces on top. The foot soldiers the level placed (a stronghold's garrison, MG nests,
 * mortar pits) are spawned as the camera nears them.
 *
 * Systems: enemies.spawn and enemies.placed (spawn, every 15 ticks), enemies.cull (late, every 30 ticks).
 */
import { indexOf, LEVEL_H, TILE } from "@/engine";
import { FLOW } from "../flow";
import { tierOf } from "../flow/difficulty";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_COUNTED } from "../game/components";
import { TAG_INFANTRY } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { LEVEL } from "../level";
import { troopArt, type TroopKind } from "../art";
import type { Troop } from "../level/themes/types";
import { registerVehicleArt } from "../art/vehicles";
import { GUN_KINDS, registerArtilleryArt } from "../art/artillery";
import { registerShipArt } from "../art/ships";
import { THEMES } from "../level/themes";
import { installAllies } from "./allies";
import { ARTILLERY_ENTRY, gunUnit, installArtillery } from "./artillery";
import { installBosses, liveBoss } from "./bosses";
import { installShips, placeShip } from "./ships";
import { installTrains, spawnTrain, TRAIN_ENTRY } from "./train";
import { registerTrainArt } from "../art/trains";
import { GUNSHIP_BOSS, installGunship } from "./bosses/gunship";
import { installWalker, WALKER_BOSS } from "./bosses/mech";
import { installSiegeTank, SIEGE_BOSS } from "./bosses/tank";
import { installDog } from "./dog";
import { installEvents } from "./events";
import { installGiants, makeGiant } from "./giants";
import { DRONE_ENTRY, installDrone } from "./drone";
import { HELI_ENTRY, installHeli } from "./heli";
import { installJeep, JEEP_ENTRY } from "./jeep";
import { installJets, JET_ENTRY } from "./jet";
import { installSchedule } from "./schedule";
import { installTank, TANK_ENTRY } from "./tank";
import { installTruck, TRUCK_ENTRY } from "./truck";
import { installVehicles } from "./vehicle";
import { ROSTER, type FootKind } from "./roster";
import { installEffects } from "./effects";
import { installFlamer } from "./flamer";
import { installGrenadier } from "./grenadier";
import { installHeavy } from "./heavy";
import { REGIME_BULLET, REGIME_GRENADE, REGIME_RIFLE, TROOPER } from "./infantry";
import { installMg } from "./mg";
import { installMortar } from "./mortar";
import { installRocket } from "./rocket";
import { installShield } from "./shield";
import { installSniper } from "./sniper";
import { installScratch } from "./state";
import { installBrood, QUEEN_BOSS } from "./brood";
import {
  dealFaction,
  FACTION,
  factionOf,
  Factions,
  landFaction,
  pickFactionTroop,
  ROSTERS,
  type Faction,
  type FactionTroop,
} from "./factions";
import { COLOSSUS_BOSS, HOVER_ENTRY, installLegion } from "./legion";
import { beam } from "../render/beams";

export { ROSTER, type FootKind } from "./roster";
export { INFANTRY_AI, REGIME_BULLET, REGIME_GRENADE, REGIME_RIFLE, TROOPER, infantryAi } from "./infantry";

/** The jungle's `enemies`: the theme numbers scale the spawner relative to it. */
const BASE_ENEMIES = 4.8;

/** A troop kind by the theme's weights. */
export function pickTroop(game: BattleGame): Troop {
  const troops = game.world.tryRes(LEVEL)?.biome.troops ?? {};
  let total = 0;
  for (const k in troops) total += troops[k as Troop] ?? 0;
  if (total === 0) return "mook";
  const r = game.rng.spawn.next() * total;
  let acc = 0;
  for (const [kind, w] of Object.entries(troops)) {
    acc += w ?? 0;
    if (r < acc) return kind as Troop;
  }
  return "mook";
}

/** One of a faction's troops at x, on the ground (`chuteY` NaN) or under a parachute, with its arrival cue; or 0. */
function spawnFactionTroop(game: BattleGame, f: Faction, t: FactionTroop, x: number, chuteY: number): number {
  const chute = !Number.isNaN(chuteY) || t.chute === true;
  const ground = game.terrain.surfaceY(x, 0);
  if (!chute && ground >= LEVEL_H) return 0;
  const y = chute ? (Number.isNaN(chuteY) ? game.camera.top - 30 : chuteY) : ground;
  const id = game.spawn(t.id, x, y, { facing: -1, chute });
  if (!id || chute) return id;
  // Legion units arrive with a brief red scanline flicker; Brood ones with a shiver of dust from the ground
  if (f === "legion") {
    for (let k = 0; k < 3; k++)
      game.at(k * 0.06, (g) => beam(g, x - 6, ground - 2 - k * 4, x + 6, ground - 2 - k * 4, 0xff3b3bb0, 1, 0.05));
  } else game.effect("brood.rumble", x, ground);
  return id;
}

export interface EnemyOptions {
  /** Spawn troopers ahead of the squad (default true; tests turn it off to stage their own fights). */
  spawn?: boolean;
  /** Troopers wanted per 100 px of view width (default 2.5). */
  density?: number;
}

declare module "../game/options" {
  interface FeatureOptions {
    enemies?: EnemyOptions;
  }
}

const SPAWN_EVERY = 15;

/** The highest ground within 60 px of x (snipers like a view), as an x. */
function highGround(game: BattleGame, x: number): number {
  let best = x,
    bestY = game.terrain.surfaceY(x, 0);
  for (let d = -60; d <= 60; d += TILE) {
    const y = game.terrain.surfaceY(x + d, 0);
    if (y < bestY) {
      best = x + d;
      bestY = y;
    }
  }
  return best;
}

/** One foot soldier of `kind` at x, on the ground (`chuteY` NaN) or under a parachute, in the theme's uniform; or 0. */
function spawnTroop(game: BattleGame, kind: FootKind, x: number, chuteY: number): number {
  const look = game.world.tryRes(LEVEL)?.biome.look ?? "jungle";
  const unitId = ROSTER[kind] ?? "regime.trooper";
  const chute = !Number.isNaN(chuteY);
  if (kind === "sniper" && !chute) x = Math.floor(highGround(game, x) / TILE) * TILE + TILE / 2;
  const ground = game.terrain.surfaceY(x, 0);
  if (!chute && ground >= LEVEL_H) return 0;
  const id = game.spawn(unitId, x, chute ? chuteY : ground, { facing: -1, chute });
  if (!id || !((game.unitDef(id).tags ?? 0) & TAG_INFANTRY)) return id;
  // The theme's uniform for its kind, or the theme's plain one
  let art = game.art.index(troopArt(look, kind as TroopKind));
  if (art === 0) art = game.art.index(troopArt(look, "mook"));
  if (art !== 0) game.c.unit.art[indexOf(id)] = art;
  return id;
}

/** The share of spawned foot soldiers that come as giants (more in chaos mode). */
const GIANT_ODDS = 0.05;

/** A foot soldier of the side fighting now: the Regime's by the theme's weights, or the faction's. */
function anyTroop(game: BattleGame, x: number, chuteY: number, kind?: FootKind): number {
  const f = factionOf(game);
  if (f !== "regime" && !kind) return spawnFactionTroop(game, f, pickFactionTroop(game, ROSTERS[f]), x, chuteY);
  return spawnTroop(game, kind ?? pickTroop(game), x, chuteY);
}

export function install(game: BattleGame): void {
  const c = game.content;
  c.weapons.register("regime.rifle", REGIME_RIFLE);
  c.projectiles.register("regime.bullet", REGIME_BULLET);
  c.projectiles.register("regime.grenade", REGIME_GRENADE);
  c.units.register("regime.trooper", TROOPER);
  installScratch(game);
  installEffects(game);
  installDog(game);
  installHeavy(game);
  installRocket(game);
  installSniper(game);
  installShield(game);
  installFlamer(game);
  installGrenadier(game);
  installMortar(game);
  installMg(game);
  // The other factions: registered always, fielded on the levels theirs (`factions.ts`)
  installLegion(game);
  installBrood(game);
  game.world.setRes(FACTION, new Factions());
  game.world.events.on("levelStart", () => {
    const f = game.world.res(FACTION);
    const key = game.world.tryRes(LEVEL)?.biome.key ?? "";
    dealFaction(game, key);
    f.biome = key;
  });
  // Vehicles, in every theme's colours, and the schedule that brings them
  registerVehicleArt(c, [...new Set(Object.values(THEMES).map((t) => t.look))]);
  installVehicles(game);
  installJeep(game);
  installTruck(game);
  installTank(game);
  installHeli(game);
  installJets(game);
  installDrone(game);
  registerArtilleryArt(c);
  installArtillery(game);
  registerShipArt(c);
  installShips(game);
  registerTrainArt(c);
  installTrains(game);
  installGiants(game, (g, x, y) => void spawnTroop(g, pickTroop(g), x, y));
  installEvents(game, {
    troop: anyTroop,
    jet: JET_ENTRY,
    tank: TANK_ENTRY,
    jeep: JEEP_ENTRY,
    truck: TRUCK_ENTRY,
    heli: HELI_ENTRY,
    drone: DRONE_ENTRY,
    artillery: ARTILLERY_ENTRY,
    train: TRAIN_ENTRY,
  });
  installSchedule(game, [
    JEEP_ENTRY,
    TRUCK_ENTRY,
    TANK_ENTRY,
    HELI_ENTRY,
    JET_ENTRY,
    DRONE_ENTRY,
    HOVER_ENTRY,
    ARTILLERY_ENTRY,
    TRAIN_ENTRY,
  ]);
  // Bosses, by the themes' kinds, and the allies
  installSiegeTank(game);
  installWalker(game);
  installGunship(game);
  installBosses(
    game,
    { tank: SIEGE_BOSS, mech: WALKER_BOSS, gunship: GUNSHIP_BOSS },
    { legion: COLOSSUS_BOSS, brood: QUEEN_BOSS }
  );
  installAllies(game);
  const opts = game.options.feature.enemies ?? {};
  const { pos, team } = game.core;
  const { unit } = game.c;
  const q = game.world.query(unit, pos, team);

  if (opts.spawn !== false)
    game.world.addSystem({
      name: "enemies.spawn",
      phase: "spawn",
      every: SPAWN_EVERY,
      run() {
        const cam = game.camera;
        const r = game.rng.spawn;
        // A biome border inside a level can bring another faction (unless the level swapped to one outright)
        const fr = game.world.res(FACTION);
        const key = game.world.res(LEVEL).biome.key;
        if (key !== fr.biome) {
          fr.biome = key;
          if (fr.swap === null) fr.now = landFaction(key);
        }
        // How many are already in the fight ahead of the squad's back
        const n = q.collect(true),
          idx = q.idx;
        let ahead = 0;
        for (let k = 0; k < n; k++) {
          const i = idx[k];
          if (unit.flags[i] & UNIT_COUNTED && pos.x[i] > cam.left - 60) ahead++;
        }
        // The level's intensity wave scales it (none during a finale), and so does the theme's
        const k = game.world.tryRes(FLOW)?.k ?? 1;
        const theme = game.world.res(LEVEL).biome.enemies / BASE_ENEMIES;
        // The level's difficulty tier ramps it up level by level; chaos mode: three times as many, in bigger groups
        const tier = tierOf(game.level.no).k;
        const want = Math.min(
          game.enemyCap,
          Math.round(((cam.viewW / cam.zoom) * (opts.density ?? 2.25) * k * tier * theme * game.more(3)) / 100)
        );
        if (ahead >= want || game.now < 1.5) return;
        const group = Math.min(want - ahead, (2 + r.int(3)) * game.more(2));
        // Paratroopers, except under a roof of rock
        const chute = r.chance(0.25) && !game.world.res(LEVEL).biome.ceiling;
        // Now and then a group works round behind the squad; most come in ahead. Paratroopers come down anywhere
        // over the view, and everyone keeps well apart
        const flank = !chute && r.chance(0.1);
        const dir = flank ? -1 : 1;
        const x0 = flank ? cam.left - 30 : cam.right + 40 + r.next() * 160;
        const spot = (g: number) =>
          chute
            ? cam.left + 60 + r.next() * (cam.viewW / cam.zoom + 80)
            : x0 + dir * g * (20 + r.next() * 30) + dir * r.next() * 12;
        const giant = (id: number) => {
          if (id && r.chance(Math.min(0.3, GIANT_ODDS * game.more(1.6)))) makeGiant(game, id);
        };
        const faction = factionOf(game);
        if (faction !== "regime") {
          // The faction's roster by weight, in its pack sizes
          const t = pickFactionTroop(game, ROSTERS[faction]);
          const pack = t.pack[0] + r.int(t.pack[1] - t.pack[0] + 1);
          for (let g = 0; g < Math.min(pack, want - ahead + 2); g++) {
            const x = Math.floor(spot(g) / TILE) * TILE + TILE / 2;
            giant(spawnFactionTroop(game, faction, t, x, chute ? cam.top - 30 - g * 12 : NaN));
          }
          return;
        }
        // A group shares one kind 60% of the time (a sniper pair, a rocket team)
        const shared = r.chance(0.6) ? pickTroop(game) : null;
        let placed = 0;
        for (let g = 0; placed < group; g++) {
          const kind = shared ?? pickTroop(game);
          const x = Math.floor(spot(g) / TILE) * TILE + TILE / 2;
          const y = chute ? cam.top - 30 - g * 12 : NaN;
          giant(spawnTroop(game, kind, x, y));
          placed++;
          // Dogs come in pairs, 12 px apart
          if (kind === "dog") {
            spawnTroop(game, kind, x + 12, y - 6);
            placed++;
          }
        }
      },
    });

  // The level's other spawns: its gun pits and warships, by the kind it names
  const placers: Record<string, (x: number, y: number) => void> = {
    battleship: (x, y) => void placeShip(game, "regime.battleship", x, y),
    carrier: (x, y) => void placeShip(game, "regime.carrier", x, y),
    submarine: (x, y) => void placeShip(game, "regime.submarine", x, y),
    train: (x) => void spawnTrain(game, x),
  };
  for (const kind of GUN_KINDS)
    placers[kind] = (x) => {
      const ground = game.terrain.surfaceY(x, 0);
      if (ground < LEVEL_H) game.spawn(gunUnit(kind), x, ground, { facing: -1 });
    };
  if (opts.spawn !== false)
    game.world.addSystem({
      name: "enemies.placed",
      phase: "spawn",
      every: SPAWN_EVERY,
      run(w) {
        const level = w.tryRes(LEVEL);
        if (!level) return;
        const off = game.origin.cols * TILE;
        const cam = game.camera;
        const spawns = level.spawns;
        let n = 0;
        for (const s of spawns) {
          const x = s.x - off;
          const place = placers[s.kind];
          if ((!place && !(s.kind in ROSTER)) || x > cam.right + 120) spawns[n++] = s;
          else if (place) {
            // The Regime's guns, warships and trains; a faction's level goes without
            if (x > cam.left - 40 && factionOf(game) === "regime") place(x, s.y);
          } else if (x > cam.left - 40) {
            // A faction's level garrisons its own troops in the Regime's posts
            const f = factionOf(game);
            if (f === "regime") spawnTroop(game, s.kind as FootKind, x, NaN);
            else spawnFactionTroop(game, f, pickFactionTroop(game, ROSTERS[f]), x, NaN);
          }
        }
        spawns.length = n;
      },
    });

  game.world.addSystem({
    // Far behind the squad nobody will ever see them again: gone, without counting as kills
    name: "enemies.cull",
    phase: "late",
    every: 30,
    run(w) {
      const left = game.camera.left - 320;
      const boss = liveBoss(game);
      const n = q.collect(true),
        idx = q.idx;
      for (let k = 0; k < n; k++) {
        const i = idx[k];
        // Never a live boss: the squad stays until it's dead
        if (team.id[i] !== TEAM_SQUAD && pos.x[i] < left && w.idOf(i) !== boss) w.destroy(w.idOf(i));
      }
    },
  });
}
