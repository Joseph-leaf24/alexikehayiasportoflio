# Alexi Kehayias — Portfolio (Site 2, pixel edition)

A copy of the portfolio with the same content (projects, domains, toolbox, CV) and a
completely different look: a pixel-art co-op action game. Eight players fight their way
through random levels behind the page, styled after classic 2D run-and-gun games.

This copy **runs locally only**. It has no GitHub Actions, no GitHub Pages deploy and no
Docker setup, and it is served from the root path (`/`), not `/alexikehayiasportoflio/`.

## Run it

```bash
npm install        # first time only
npm run dev        # http://localhost:8081 (opens the browser)
```

To try the production build locally:

```bash
npm run build
npm run preview    # http://localhost:4174
```

The main site's dev server uses port 8080, so both can run side by side.

## What's different from the main site

The background is an eight-player run-and-gun. Eight AI-controlled players fight their way
through a side-scrolling level behind the page, each in their own colour. P1 to P4 are the
four domains, P5 to P7 are project specialisations, and P8 is the LLM and agents engineer:

| Player | Role | Weapon |
| --- | --- | --- |
| P1 | Data Engineer (Data Engineering) | Rifle |
| P2 | Data Analyst (Data Analytics) | Shotgun |
| P3 | Data Scientist (Data Science & AI) | Plasma |
| P4 | ML Engineer (MLOps & Deployment) | Rockets |
| P5 | CV Engineer (Computer Vision projects) | Sniper |
| P6 | NLP Engineer (Natural Language Processing projects) | Flamethrower |
| P7 | Researcher (Research Methods projects) | Grenade launcher |
| P8 | LLM Engineer (LLMs and agents) | Minigun |

- **It plays itself:** every player and every enemy is AI-driven; visitors only watch.
- **A world that doesn't repeat:** 31 lands, chosen by a climate in the style of Minecraft's world
  generation. Five smooth noise fields (temperature, humidity, continentalness, erosion and
  weirdness) run along the world, and at each border the next land is the one nearest the climate
  there, so neighbours make sense together (desert by savanna, snow by tundra) and the route never
  repeats. The same fields raise plateaus, sink basins, roughen or flatten the hills, shift the mix
  of buildings and set pieces from stretch to stretch, and bring rain where it's humid. The lands:
  jungles, a lost temple, monsoon rivers, desert, canyons, snow, fortresses, refineries,
  cities and a megacity, an alien hive, missile silos, savanna, autumn woods, a blossom valley,
  tundra, farmland, suburbs, an airbase, an archipelago, mangroves and more. Each has its own sky,
  parallax backdrop, terrain, buildings cut away to show every floor, props, weather and time of
  day. The land runs on from one level into the next.
- **Destructible ground:** every blast takes a bite out of the terrain; sand and loose blocks
  fall, buildings collapse when what holds them up goes, and fire, smoke and waterfall mist rise
  from the scenery. The squad swims across water.
- **The squad:** each player starts with their own weapon and picks up others from supply crates
  that parachute in, from 17 in all: rifle, shotgun, plasma, rockets, sniper, flamethrower,
  grenades, minigun, laser, a tesla gun whose lightning jumps between enemies, dual pistols, an
  explosive crossbow, ricocheting saw blades, a mortar, a pulse rifle, a death ray and a prism
  beam. Some crates hold jetpacks. Barrels and mines go off in chains. Players who go down are
  flown back in by a transport jet and parachute out over the squad.
- **How a level plays:** a level runs five to seven minutes. The fight comes in waves (lull,
  skirmish, assault, onslaught) dealt at random, the big pushes likelier as it goes on. Every half
  minute or so an event is called out: an air raid, an armoured column, an airborne assault, an
  artillery barrage, gunships, a drone swarm, a counter-attack from behind, giants, a convoy, a gun
  battery, snipers, a massed assault, a super-heavy Behemoth tank or a bomber airship, never one of
  the last four again. Then comes the finale, an ICBM salvo, one enormous nuke, a carpet of bombs
  or an artillery barrage, never the same twice running: the scene goes up, the screen whites out, the "Level complete" card shows and the next level begins. Switch
  on **Endless** in the scene controls and the finale never comes. Opening a project page starts
  a new level.
- **Spectate:** below the contact section is open ground to leave the battle running in. The
  screen is kept awake there (where the browser supports it), and the scene controls appear:
  pause, resume, speed from ½× to 8×, zoom, Endless and **Chaos** (far more troops, vehicles,
  ships, air strikes and bosses). "Watch" in the menu goes straight there.
- **Heavy metal:** artillery dug in behind sandbags (howitzers, rocket pods, flak guns, SAM
  sites), battleships and aircraft carriers that launch jets and helicopters, and armoured trains
  hauling fuel tankers that go up in chains, troop coaches and flak cars. Bosses always fight to
  the death before the squad moves on. Now and then a foot soldier comes as a giant, twice the size
  with five times the health. The enemy spreads out: groups come in well apart, paratroopers land
  all over the view, some work round behind, and each soldier keeps its own distance and steps away
  from a comrade at its elbow.
- **A living backdrop:** many lands have a railway across the middle distance (a stone viaduct, or
  a steel trestle in the cities) with freight, passenger and tanker trains running both ways, and
  behind it the war goes on: aircraft crossing, flak barrages, tracers, fires on the horizon and
  searchlights at night.
- **You can join in:** click anywhere off the buttons to call in a blast, or hold for a barrage.
- **Smooth:** it runs at your screen's refresh rate, up to 120 frames a second.
- **Quiet HUD:** just the section, the menu and the scroll meter; the game's stats stay in the
  spectator panel. The intro shows "Portfolio Website" and the eight players down the side; the
  name is the page's heading for screen readers only.
- **Design:** Press Start 2P, Silkscreen and Pixelify Sans fonts, notched pixel frames,
  press-down buttons, inventory-slot skills, stat bars, an ID-card portrait, an 8-player
  title-screen line-up, a squad select on the Domains cards, a diagonal block wipe between
  pages, and pictures that resolve from big blocks to sharp.
- With reduced motion the scene shows one still frame, with no white-out. Without WebGL2 it
  draws with a 2D canvas instead.

`?quality=low|mid` picks a lighter budget (fewer enemies and particles) for testing,
`?finale` sets off a finale after three seconds, `?theme=city` (any theme key) starts in that
land, and `?chaos` starts in chaos mode.

## Where things live

- `src/engine/`: our own engine: entities and systems, a fixed 30 Hz tick, seeded randomness,
  destructible cell terrain with physics, and a WebGL2 renderer with a Canvas 2D fallback
- `src/battle/`: the game, one folder per feature: `art/` (the procedural pixel art; there are no
  image files), `level/` (the level generator, themes, props, weather), `squad/` (the players,
  weapons, specials, crates, the jet), `enemies/` (the Regime's troops, vehicles and bosses, the
  Iron Legion and the Brood), `physics/`, `render/` and `flow/` (waves, missions and finales)
- `src/components/BattleScene.tsx`: puts the battle behind the page, and passes the visitor's
  input and the page's state through `sceneState` (`src/lib/store.ts`)
- `src/components/Watch.tsx`: the spectator space and its level-intel panel (and the screen wake lock)
- `src/data/squad.ts`: the eight players and what they stand for
- `src/components/fx/PixelImage.tsx`: the mosaic reveal
- `src/index.css`: the whole pixel theme

## Checks

```bash
npm run lint
npm run typecheck
npm test             # unit tests (vitest)
npm run test:coverage  # the same, with coverage (80% thresholds)
npm run test:e2e     # build + browser tests (Playwright, uses your installed Chrome)
```
