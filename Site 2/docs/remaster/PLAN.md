# Site 2 remaster: the plan (lean version)

The owner asked for a remaster of Site 2's pixel battle on a new engine of our own, then asked to **keep it
simple, because tokens are limited**. This is the agreed scope. Anything not listed here is out of scope unless
the owner asks for it.

## Constraints

- **What we're building: a self-playing battle scene, not a game you play.** It runs behind the Site 2 portfolio and
  as the Wallpaper. Every unit, the 8-player squad included, is AI-driven, and visitors only watch: never add player
  controls (keyboard, gamepad or click-to-move). Their only influence stays the old `sceneState` one: the pointer, a
  click for a strike, holding for a barrage, zoom, scroll speed and the watching mode. "Playable" in B0's "playable
  slice" only means a runnable demo page; its keys are for testing.
- **Features first, tests last.** No new tests until phase F's last task (about 80% coverage is enough). Until
  then, keep the existing checks passing.
- **Who builds what.** Claude built A to B1 and, on 2026-11-30, finished B2 and did R, D and T. From then on the
  local model builds B3 and its F chunks in small chunks, one per session, from `briefs.md`, and Claude builds C1
  and C2 (the new art and systems, where the local model is weakest) alongside it. Then
  Claude does one final pass (R2): it reviews everything for bugs and refines it, without redoing what works.
- **Each task follows its brief** (`briefs.md`): the core first, then its extra polish once the checks pass.
  Nothing beyond the briefs.
- **The old engine is deleted** (it's in git at commit `fe7d154`, for porting). The art and level code the new game
  kept lives in `src/battle/art/` and `src/battle/level/`.
- **Original pixel art only.** Reuse the game's own painters (`src/battle/art/sprites.ts`, `catalog.ts`) and the old
  engine's in git; anything new is drawn by hand in code.
- **Code standard:** Prettier at 120 columns and ESLint clean (no unused variables); no `any`; short "why"
  comments; files under about 800 lines.
- **The owner commits.** Agents and Claude never commit or push. Only the `main` branch is used; no other
  branches or pull requests.

## Phases

| Phase | What | Who | Status |
|---|---|---|---|
| A | **Engine** in `src/engine/`: core (ECS, fixed 1/30 s tick, rng streams, spatial hash, events, loop, headless), terrain (destructible cells, physics, structural collapse) and a WebGL2 renderer (atlas, sprites, GPU terrain, lights, post FX, text, Canvas 2D fallback, debug overlay, demo) | Claude | Done |
| B0 | **Game skeleton** in `src/battle/`: architecture, locomotion, projectiles, explosions, damage, render extraction, camera, art book, a demo page (`battle-dev.html`) | Claude | Done |
| B1 | **World:** port the level generator and themes, terrain tiles and props art, parallax backdrops, weather and day/night | Claude | Done |
| B2 | **Squad and flow:** the 8 players, the 17 weapons, supply crates, respawns, intensity waves, banners, two finales (salvo and nuke) with the white-out and level card | Local model, Claude | Done |
| B3 | **Army:** the core Regime roster (infantry variants, snipers, riot shields, flamers, grenadiers, dogs, jeeps, trucks, tanks, helicopters, jets, drones), 3 bosses (siege tank, walker, gunship) and allies | Local model | Planned |
| C1 | **Factions:** Iron Legion and the Brood, each with 4 units and a boss, plus faction choice per level | Claude | Planned |
| C2 | **Squad specials and missions:** one special per player; 4 mission types (assault, sabotage, rescue, defend) with a mission card; boss intros (letterbox and title); an orbital strike | Claude | Planned |
| R | **Review:** Claude reviews and fixes everything the local model built | Claude | Done |
| T | **Tests:** tests for the game code, about 80% coverage, with fixed seeds | Claude | Done (about 97%) |
| D | **Switch-over:** a `BattleScene.tsx` replacing `PixelScene.tsx` behind the same `sceneState` contract; e2e tests updated; the Wallpaper rebuilt on it | Claude | Done |
| F | **Final:** fix the known bugs, then tests for everything B3–C2 added, so coverage stays at 80% or more | Local model | Planned |
| R2 | **Review and refine:** every bug fixed, each feature refined toward its brief, the scene checked, the Wallpaper rebuilt | Claude | Planned |

## Deferred, cut for budget (only if the owner asks later)

- From the old game: metro, freight and armoured trains, mine carts, road traffic, ships, submarines, SAMs, the
  gunship ferry, the worm and airship bosses, and the three other finales.
- From the big remaster design: the other three factions (Black Tide, Ashen Cult, Hollow Signal), faction wars,
  ultimates, ranks, medals, callouts, revives, vehicles, the war map and tours, the Director, the other seven
  mission types, titans, new weather events.

## The two new factions (C1)

1. **Iron Legion** (machines; gunmetal with red optics):
   - Units: scuttler (a leaping spider drone), sentry (a turret with a laser burst), hover tank (a beam), arc
     trooper (chaining shots).
   - Boss: **the Colossus** (a walking siege engine with a core weak point).
2. **The Brood** (creatures; sickly green and violet):
   - Units: crawler (pounces), spitter (acid that eats terrain), burrower (erupts from the ground), brute
     (armoured, charges).
   - Boss: **the Brood Queen** (births crawlers, burrows).

The Regime (the old army) is the third faction. A level's faction is picked to suit its theme.

## Squad specials (C2)

One each, on a cooldown, with a short tag over the player when it fires:

| Player | Special | Effect |
|---|---|---|
| P1 Engineer | Pipeline | A barricade as cover |
| P2 Analyst | Insight | Marks enemies, which take extra damage |
| P3 Scientist | Clustering | A cluster bomb |
| P4 ML Engineer | Deploy | An auto-turret |
| P5 Vision | Lock-on | Snipes 3 targets marked with detection boxes |
| P6 Language | Persuade | Turns a few enemies to the squad's side for a while |
| P7 Research | Experiment | A gravity well |
| P8 Agents | Agents | 3 orbiting drones |

## Missions (C2)

The level card shows `MISSION · SABOTAGE — Destroy the 3 relay masts`.

| Mission | Objective | Ends |
|---|---|---|
| Assault | Push to the stronghold | The finale |
| Sabotage | Destroy N targets | Chain blasts |
| Rescue | Free the caged hostages, who follow the squad | Extraction |
| Defend | Hold a beacon for T seconds | Fails if the beacon dies; a "Mission failed" card, then the next level |
