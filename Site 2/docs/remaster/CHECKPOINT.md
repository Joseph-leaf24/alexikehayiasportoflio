# Remaster checkpoint

**Read this first.** It's the shared state of the Site 2 remaster: what's done, what's being worked on and what's
next. Keep it current after every task.

**What we're building: a self-playing battle scene, not a game you play.** It runs behind the Site 2 portfolio and as
the Wallpaper. Every unit, the 8-player squad included, is AI-driven, and visitors only watch: never add player
controls (keyboard, gamepad or click-to-move). Their only influence is through `sceneState`: the pointer, a click for
a strike, holding for a barrage, zoom, scroll speed and the watching mode.

**Who builds it:** since 2026-11-30 the local model (in LM Studio) builds B3 and its F chunks, one per session,
from its brief in [briefs.md](briefs.md). Claude builds C1 and C2 (marked *(Claude only)*), in chat sessions,
alongside it. When the local model is done, Claude does one final pass (R2): it reviews the local model's work for
bugs and refines it, without redoing what works. Every check must pass before a chunk is ticked.

**Working side by side:** each keeps to the files on its own "In progress" line, and keeps every check passing after
each change, since the other runs the same checks on the same files. Claude's order: C2's specials, missions and
orbital strike first, and C1's art; then each C1 unit once the B3 chunk it builds on is ticked (`infantryAi`: B3.2;
the vehicle schedule: B3.12; the boss director: B3.19); C2.15 after B3.19; C1.11 last.

_Last updated: 2026-11-30: B3, C1 and C2 are back, for the local model (Claude, in chat)._

## Where things stand

| Phase | Status | Where |
|---|---|---|
| A: Engine | ✅ Done | `src/engine/`. See [engine-notes.md](engine-notes.md) and [engine-spec.md](engine-spec.md). |
| B0: Game skeleton | ✅ Done | `src/battle/`. The map of the code is [battle-notes.md](battle-notes.md). |
| B1: World | ✅ Done | `src/battle/level/` |
| B2: Squad and flow | ✅ Done | `src/battle/squad/`, `src/battle/flow/` |
| R, D, T | ✅ Done | The review, the switch-over (Site 2 and the Wallpaper run on `src/components/BattleScene.tsx`) and the tests (385, about 97% coverage) |
| B3: Army | Not started | `src/battle/enemies/` |
| C1: Factions | Not started | `src/battle/enemies/` (Claude) |
| C2: Specials and missions | Not started | `src/battle/squad/`, `src/battle/flow/` (Claude) |
| F: Final | Not started | Known bugs, then tests for everything new |
| R2: Review and refine | Not started | Claude only, after F |

## Known bugs

One line per bug: where it is and what goes wrong. Chunk F.1a fixes them all, and Claude checks again in R2.

_(none known)_

## In progress


Before starting a chunk, whoever does it adds one line here, `**Local model:** <chunk>. Files: <files>. Left: <what's
left>` (or the same with `**Claude:**`), keeps "Left:" current and removes the line when the chunk is done. Nobody
touches the files on someone else's line. A line still here when a session starts was
cut off: the next session carries on with it.

**Claude:** C2.1a–C2.9a (the specials). Files: `src/battle/squad/specials.ts`, `src/battle/squad/turret.ts`,
`src/battle/squad/index.ts`, `src/battle/physics/damage.ts`. Left: C2.1a onwards.


## Next tasks, in order

- **One chunk per session**, in this order. A chunk is small (a few files, about 150 lines at most); if one runs over,
  its "Left:" note says where it stopped. A chunk marked *(blocked)* is skipped.
- **Every chunk has its brief** in [briefs.md](briefs.md): the chunk under its id (`### B3.3b — …`) and its feature
  above it (`## B3.3 — …`: the goal, the old code, the numbers and the art). Read both first, and the shared recipes
  (R1–R6, at the top) it uses. Do exactly the chunk's steps: nothing from other chunks.
- **Polish chunks** (`Polish: …`) come after their feature works: do the items in order, running the checks after
  each.
- **Features first, tests last:** no new tests before phase F. Keep the existing checks passing; change an existing
  test only where your task deliberately changes what it checks, as little as possible, and say so in the log.
- **Porting from the old engine:** it was deleted on 2026-11-30 but is kept in git at commit `fe7d154`. Read its files
  in parts, for example `git show fe7d154:"Site 2/src/components/pixel/game.ts" | sed -n '2000,2150p'`.
  [old-engine-map.md](old-engine-map.md) says where everything is (its line numbers match that commit). The old art
  and level code that the new game kept now lives in `src/battle/art/` (`sprites.ts`, `catalog.ts`, `assets.ts`) and
  `src/battle/level/` (`blocks.ts`, `buildings.ts`).
- Tick a task (`[x]`) when it's done and the checks pass.

### B3: Army (`src/battle/enemies/`)

- [x] **B3.1a** A roster and a weighted pick
- [ ] **B3.1b** Uniforms by theme
- [ ] **B3.1c** Polish: groups and density
- [ ] **B3.2a** `infantryAi(opts)`
- [ ] **B3.2b** Fixed and lobbing soldiers
- [ ] **B3.3a** The dog unit and its chase
- [ ] **B3.3b** The leap and the bite
- [ ] **B3.3c** Polish: the dog
- [ ] **B3.4a** The heavy unit
- [ ] **B3.4b** Polish: the heavy
- [ ] **B3.5a** Rockets
- [ ] **B3.5b** Homing missiles
- [ ] **B3.5c** Polish: rockets
- [ ] **B3.6a** The sniper unit
- [ ] **B3.6b** The laser sight
- [ ] **B3.6c** Polish: the sniper
- [ ] **B3.7a** The shield trooper and its block
- [ ] **B3.7b** Polish: the shield trooper
- [ ] **B3.8a** The flamer unit
- [ ] **B3.8b** Polish: the flamer
- [ ] **B3.9a** The grenadier unit
- [ ] **B3.10a** The mortar unit
- [ ] **B3.10b** Polish: the incoming whistle
- [ ] **B3.11a** The MG nest unit
- [ ] **B3.11b** Polish: sandbags
- [ ] **B3.12a** The schedule
- [ ] **B3.13a** The jeep's art
- [ ] **B3.13b** The jeep unit
- [ ] **B3.13c** The burning wreck
- [ ] **B3.13d** Polish: the jeep
- [ ] **B3.14a** The truck's art
- [ ] **B3.14b** The truck drives and parks
- [ ] **B3.14c** Unloading
- [ ] **B3.14d** Polish: the truck
- [ ] **B3.15a** The tank's art
- [ ] **B3.15b** The tank unit and its MG
- [ ] **B3.15c** The cannon
- [ ] **B3.15d** Polish: the tank
- [ ] **B3.16a** The helicopter's art
- [ ] **B3.16b** Flight
- [ ] **B3.16c** Its guns
- [ ] **B3.16d** Shot down
- [ ] **B3.16e** Polish: the helicopter
- [ ] **B3.17a** The jets' art
- [ ] **B3.17b** The run
- [ ] **B3.17c** Bombs
- [ ] **B3.17d** Shot down
- [ ] **B3.17e** Polish: jets
- [ ] **B3.18a** The drone's art
- [ ] **B3.18b** The swarm
- [ ] **B3.18c** Its attacks
- [ ] **B3.18d** Polish: drones
- [ ] **B3.19a** The director
- [ ] **B3.19b** Holding the finale
- [ ] **B3.19c** A boss's death
- [ ] **B3.19d** The boss bar
- [ ] **B3.20a** Its art
- [ ] **B3.20b** The unit and its MG
- [ ] **B3.20c** The cannon
- [ ] **B3.20d** Polish: the siege tank
- [ ] **B3.21a** Its art
- [ ] **B3.21b** Walking
- [ ] **B3.21c** Its weapons
- [ ] **B3.21d** Polish: the mech
- [ ] **B3.22a** Its art
- [ ] **B3.22b** Hovering
- [ ] **B3.22c** Its weapons
- [ ] **B3.22d** The crash
- [ ] **B3.22e** Polish: the gunship
- [ ] **B3.23a** The scout car's art
- [ ] **B3.23b** Following the squad
- [ ] **B3.23c** Fighting
- [ ] **B3.23d** Polish: allies

### C1: Factions (`src/battle/enemies/`)

- [ ] *(Claude only)* **C1.1a** Its art
- [ ] *(Claude only)* **C1.1b** The unit and its chase
- [ ] *(Claude only)* **C1.1c** The leap and its sting
- [ ] *(Claude only)* **C1.1d** Polish: the scuttler
- [ ] *(Claude only)* **C1.2a** Its art
- [ ] *(Claude only)* **C1.2b** Landing and unfolding
- [ ] *(Claude only)* **C1.2c** Laser bursts
- [ ] *(Claude only)* **C1.2d** Polish: the sentry
- [ ] *(Claude only)* **C1.3a** Its art
- [ ] *(Claude only)* **C1.3b** Floating and advancing
- [ ] *(Claude only)* **C1.3c** The beam
- [ ] *(Claude only)* **C1.3d** Polish: the hover tank
- [ ] *(Claude only)* **C1.4a** Its art
- [ ] *(Claude only)* **C1.4b** The unit and its arc
- [ ] *(Claude only)* **C1.4c** Polish: the arc trooper
- [ ] *(Claude only)* **C1.5a** Its art
- [ ] *(Claude only)* **C1.5b** Walking, as a boss
- [ ] *(Claude only)* **C1.5c** The cannons
- [ ] *(Claude only)* **C1.5d** The weak point
- [ ] *(Claude only)* **C1.5e** The core laser
- [ ] *(Claude only)* **C1.5f** Polish: the Colossus
- [ ] *(Claude only)* **C1.6a** Its art
- [ ] *(Claude only)* **C1.6b** The unit and its pounce
- [ ] *(Claude only)* **C1.6c** Polish: the crawler
- [ ] *(Claude only)* **C1.7a** Its art
- [ ] *(Claude only)* **C1.7b** The unit and its glob
- [ ] *(Claude only)* **C1.7c** The acid
- [ ] *(Claude only)* **C1.7d** Polish: the spitter
- [ ] *(Claude only)* **C1.8a** Its art
- [ ] *(Claude only)* **C1.8b** Tunnelling
- [ ] *(Claude only)* **C1.8c** Erupting and fighting
- [ ] *(Claude only)* **C1.8d** Polish: the burrower
- [ ] *(Claude only)* **C1.9a** Its art
- [ ] *(Claude only)* **C1.9b** The unit
- [ ] *(Claude only)* **C1.9c** The charge
- [ ] *(Claude only)* **C1.9d** Polish: the brute
- [ ] *(Claude only)* **C1.10a** Her art
- [ ] *(Claude only)* **C1.10b** Crawling, as a boss
- [ ] *(Claude only)* **C1.10c** Births
- [ ] *(Claude only)* **C1.10d** The acid volley
- [ ] *(Claude only)* **C1.10e** Burrowing
- [ ] *(Claude only)* **C1.10f** Polish: the Queen
- [ ] *(Claude only)* **C1.11a** The faction resource
- [ ] *(Claude only)* **C1.11b** The faction's units
- [ ] *(Claude only)* **C1.11c** Polish: factions

### C2: Specials and missions (`src/battle/squad/`, `src/battle/flow/`)

- [ ] *(Claude only)* **C2.1a** The system
- [ ] *(Claude only)* **C2.2a** Pipeline
- [ ] *(Claude only)* **C2.3a** The marks
- [ ] *(Claude only)* **C2.3b** The brackets
- [ ] *(Claude only)* **C2.4a** Clustering
- [ ] *(Claude only)* **C2.5a** Deploy
- [ ] *(Claude only)* **C2.6a** Lock-on
- [ ] *(Claude only)* **C2.7a** Persuade
- [ ] *(Claude only)* **C2.8a** Experiment
- [ ] *(Claude only)* **C2.9a** Agents
- [ ] *(Claude only)* **C2.10a** Polish: specials
- [ ] *(Claude only)* **C2.11a** The mission and its card
- [ ] *(Claude only)* **C2.11b** Missions decide the ending
- [ ] *(Claude only)* **C2.12a** The mast
- [ ] *(Claude only)* **C2.12b** Placing them and winning
- [ ] *(Claude only)* **C2.12c** Polish: sabotage
- [ ] *(Claude only)* **C2.13a** The art
- [ ] *(Claude only)* **C2.13b** Cages and freeing
- [ ] *(Claude only)* **C2.13c** Following
- [ ] *(Claude only)* **C2.13d** Extraction
- [ ] *(Claude only)* **C2.13e** Polish: rescue
- [ ] *(Claude only)* **C2.14a** The beacon
- [ ] *(Claude only)* **C2.14b** Holding it
- [ ] *(Claude only)* **C2.14c** Losing it
- [ ] *(Claude only)* **C2.14d** Polish: defend
- [ ] *(Claude only)* **C2.15a** The letterbox
- [ ] *(Claude only)* **C2.15b** The title
- [ ] *(Claude only)* **C2.15c** Polish: boss intros
- [ ] *(Claude only)* **C2.16a** Targeting
- [ ] *(Claude only)* **C2.16b** The strike
- [ ] *(Claude only)* **C2.16c** Polish: the orbital strike

### F: Final

- [ ] **F.1a** Fix the known bugs
- [ ] **F.2a** Tests: the infantry
- [ ] **F.2b** Tests: vehicles and aircraft
- [ ] **F.2c** Tests: bosses
- [ ] *(Claude only)* **F.2d** Tests: the factions
- [ ] *(Claude only)* **F.2e** Tests: specials and missions
- [ ] *(Claude only)* **F.2f** Coverage

### R2: Review and refine (Claude only)

- [ ] *(Claude only)* **R2a** Review and refine

## Checks (run from `Site 2/`)

```sh
npm run typecheck
npm run lint
npm run format:check
npx vitest run --maxWorkers=1   # all tests, one worker: with the local model loaded, more run this PC out of memory
```

## Running unattended

The autopilot (`local-llm/autopilot.ps1`) works through these chunks by itself, one per session on the local model;
when none is left it hands over to Claude for R2, pausing whenever Claude's usage reaches 95%, and stops when
CHECKPOINT.md says `REMASTER COMPLETE`. Run the VS Code task "Remaster: dashboard" and press Start; Stop ends it within about 10
seconds. Details: [local-llm/LOCAL-MODEL.md](local-llm/LOCAL-MODEL.md).

## Local model log

- 2026-11-30: B3.1a — Added `ROSTER` map (`{ mook: "regime.trooper" }`) and `pickTroop(game)` weighted picker from biome's `troops`; wired into `enemies.spawn`. Files: `src/battle/enemies/index.ts`, `CHECKPOINT.md`; checks: all pass (typecheck, lint, format:check, 385 tests).

The local model adds one line per finished chunk: `- YYYY-MM-DD: <id>: what changed (files); checks: pass or fail`.
Claude reviews every line in R2 and marks it `(reviewed)`.

## Reference docs in this folder

| File | What it is |
|---|---|
| [briefs.md](briefs.md) | The brief for every chunk: read yours first |
| [PLAN.md](PLAN.md) | The scope and phases |
| [battle-notes.md](battle-notes.md) | The map of the battle code: structure, defs, API, and the site contract |
| [old-engine-map.md](old-engine-map.md) | Where everything was in the old engine (in git at `fe7d154`), for porting |
| [engine-notes.md](engine-notes.md) | Engine facts game code must follow |
| [engine-spec.md](engine-spec.md) | The engine's design contract |
| [local-llm/LOCAL-MODEL.md](local-llm/LOCAL-MODEL.md) | The autopilot, the local model and the dashboard |

## Working rules for this project

- **The owner commits and pushes.** Never commit, push, branch, reset or stash. Only `main` exists.
- **Never delete files, and never touch `src/engine/`.** The game is built in `src/battle/` on top of the engine.
- **All art stays original:** pixel art drawn in code, no copied sprites, characters or designs.
- **No browsers.** Never open, start or close a browser, and don't run the browser tests or build the Wallpaper: the
  owner does those.
- **Self-playing only:** never add player controls.
