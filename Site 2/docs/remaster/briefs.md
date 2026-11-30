# Task briefs

The spec for every chunk in [CHECKPOINT.md](CHECKPOINT.md). Work is split into **chunks**, one per session: each has
an id like `B3.3b` and does one small, checkable thing (a few files, about 150 lines at most).

**How to read your chunk:**

1. Find it: Grep for `^### B3.3b ` in this file.
2. Read the chunk, then its **feature** above it (the `## B3.3 ` section): the goal, the old code, the numbers and
   the art. Those apply to every chunk of the feature.
3. Read the shared recipes the chunk names (R1–R6, below).
4. Read the code it builds on (Grep first, then Read in parts), and the old code it ports (`git show`, in parts).
5. Do exactly the chunk's steps, in order. Then the checks. Then tick it.

**Ground rules for every chunk:**

- **Numbers:** use the brief's exactly. Old hit points are multiplied by 1.6 (as `TROOPER`'s `hp: 2 * 1.6`).
- **Old code** is at commit `fe7d154`: `git show fe7d154:"Site 2/src/components/pixel/game.ts" | sed -n '4124,4150p'`.
  Old art: the same with `art.ts`; the old renderer: `PixelScene.tsx`. Read it to port its behaviour faithfully, then
  write it the new way (R2); never paste old code into new files except a painter (R3).
- **Polish chunks** (`Polish: …`) come after a feature works. Do the listed items in order; skip one you can't do
  cleanly and say so in the log. Never break the core for polish.
- **Quality bar:** follow the existing patterns exactly (read the files the chunk names); short "why" comments; no
  `any`, no TODOs, no dead code, files under about 800 lines; Prettier at 120 columns; ESLint clean.
- **Done** means every "Done when" item is true and every check passes.

---

## Shared recipes

### R1. A new unit

`src/battle/enemies/infantry.ts` is the worked example: read it in full the first time.

1. **One file per unit**, named in the chunk. It exports the `UnitDef` (and its own `WeaponDef`s and
   `ProjectileDef`s, if any) and an `installX(game)` that registers them; `enemies/index.ts`'s `install` calls each
   `installX` (add the call next to `regime.trooper`'s registration). Content registers only at install time.
2. **`UnitDef`** (`src/battle/game/defs.ts`): `name`, `hw` (half width, px), `h` (height, px; `pos` is the feet),
   `hp`, `team` (`TEAM_REGIME`; allies `TEAM_SQUAD`), `score`, `art` (an art id), `weapon` (a weapon id), `ai: { think,
   every: 3 }`, `move: { speed, jump, fly, … }` (`MoveSpec` in `physics/locomotion.ts`), `tags` (`TAG_INFANTRY`,
   `TAG_ARMOURED`, `TAG_FLYING`, `TAG_BOSS`, `TAG_STRUCTURE`), and as needed: `armour` (incoming damage × this),
   `blastKills` (light infantry die to any blast), `deathFx`, `corpse` (seconds the body lies), `layer`, `pose`
   (`(game, i) => frame`), `draw` (extra sprites after the body), `onSpawn`, `onHurt` (return the damage to apply),
   `onDeath`.
3. **The AI** is an `AiMachine`: `{ initial, states: { name: { enter?, run } } }`; `run(game, id, i, dt)` returns the
   next state's name, or nothing to stay. Compile it once at module level with `machine()`. `ai.t[i]` is the seconds
   in the current state.
4. **The AI only writes intent:** `intent.move[i]` (−1..1, × `move.speed`), `intent.up[i]` (fliers: −1..1 vertical,
   up positive), `intent.jump[i] = 1` (a jump now), `intent.fire[i]` (1: the weapon fires on its own cadence at
   `intent.target[i]`, or at `intent.aimX/aimY[i]`), `intent.target[i]` (an entity id, 0 for none). Movement,
   gravity, jumping, swimming, parachutes and firing are the engine's. For a leap, set the velocity directly:
   `game.core.vel.vx[i]`, `game.core.vel.vy[i]` (negative is up), only when grounded
   (`game.core.body.flags[i] & BODY_GROUNDED`).
5. **Columns** (`i` = `indexOf(id)`): `game.core.pos.x/y`, `game.core.vel.vx/vy`, `game.core.health.hp/max`,
   `game.core.team.id`, `game.core.body.h`, `game.c.unit.facing/flags/hitT/art`, `game.c.ai.scanT/alert/home/cover/t`,
   `game.c.weapon.alt` (a free cooldown).
6. **Finding a target:** copy the pattern of `scan` in `infantry.ts` (`game.world.spatial.inRadius` with
   `hostileTo(team)`, skip the dead, the line-of-sight test), with your own range and height limit.
7. **The game API** (`game/BattleGame.ts`): `spawn(id, x, y, { facing, chute })` → id; `shoot(projectile, x, y, vx, vy,
   { owner })`; `explode(x, y, { r, damage, knock, dig, ignite }, source, team)`; `hurt(id, dmg, source)`;
   `kill(id)`; `effect(id, x, y)`; `flash(x, y, radius, color, intensity, life)`; `shake(n)`; `popup(text, x, y,
   color)`; `banner(title, sub, color, { hold, priority })`; `at(seconds, (g) => …)` (check the unit still lives
   inside: `g.fighting(id)`); `game.now`, `game.level.t`. Also `lobAt` (`physics/weapons.ts`), and `beam`, `zap`,
   `muzzle` (`render/beams.ts`). Resources: `game.world.res(SQUAD)` (`advance`, `holdAt`, `players`, `colors`),
   `game.world.res(FLOW)`, `game.world.res(LEVEL).biome` (the theme now).
8. **Randomness:** `game.rng.ai` in AI, `game.rng.spawn` in spawning, `game.rng.fx` for looks; `.next()`, `.int(n)`,
   `.chance(p)`. Never `Math.random()`: the battle must replay the same from the same seed.
9. **Colours** are RGBA numbers (`0xff3b3bff`); art palettes are CSS strings.

### R2. Translating old code

| Old | New |
|---|---|
| `e.vx = e.facing * 105` | `intent.move[i] = facing` with `move.speed: 105` (a fraction for slower) |
| `this.integrate(e, dt, hw, hh)` | nothing: locomotion does it |
| `if (e.ground) e.vy = -150` | `if (grounded) game.core.vel.vy[i] = -150` (R1.4) |
| `this.enemyShot(e, p, 170, 1, 0.18, 16)` | a `WeaponDef`: `projectile` (speed 170, damage 1), `spread: 0.18`, `muzzleY: -16`; then `intent.fire[i] = 1` |
| `e.fireCd = e.burst % 6 === 0 ? 1.4 : 0.09` | `cadence: 0.09, burst: 6, burstPause: 1.4` |
| `e.fireCd = 2.6 + r()` | `cadence: 2.6, pauseJitter` (or a timer in `weapon.alt` for a second attack) |
| `this.shots.push({ kind: GRENADE, … })` | `game.shoot("regime.grenade", x, y, vx, vy, { owner: id })` |
| `lobAt(x, y, tx, ty, GRAV, 150)` | `lobAt(x, y, tx, ty, GRAVITY, 150, out)` (`physics/weapons.ts`), or `lob: 150` on the weapon |
| `this.popups.push({ text: "!" … })` | `game.popup("!", x, y, 0xff3b3bff)` |
| `this.at(0.14, () => …)` | `game.at(0.14, (g) => { if (!g.fighting(id)) return; … })` |
| `this.shake = Math.max(this.shake, 3)` | `game.shake(3)` |
| `this.flashes.push({ … })` | `game.flash(x, y, radius, color, intensity, life)` or `muzzle(game, x, y, color)` |
| `this.puff(x, y, n)` | `game.effect("smoke", x, y)` (find the effect ids registered in `render/effects.ts`) |
| `this.rand()` | `game.rng.ai.next()` |
| `this.advance` | `game.world.res(SQUAD).advance` |
| `view.x`, `view.w`, `view.y` | `game.camera.left`, `game.camera.viewW / game.camera.zoom`, `game.camera.top` |
| `this.nearestPlayer(e, 230, false, 60)` | a scan (R1.6): range 230, 60 px up or down, no sight test |
| `SIZE[k] = [hw, hh]` | `hw: hw, h: hh` (old `hh` was the full height) |

### R3. Vehicle and boss art from an old painter

1. Create **`src/battle/art/vehicles.ts`** in the first chunk that needs it; later chunks add to it. Header comment:
   "The old vehicle and boss painters, restored from the old engine for the army's units".
2. Copy the painter (lines in the chunk) from `git show fe7d154:"Site 2/src/components/pixel/art.ts"` unchanged,
   exported. It may call helpers: if one still exists in `sprites.ts` (`painter`, `disc`, …) import it; if not, copy
   it from the old file into `vehicles.ts`, not exported. The typecheck tells you what's missing.
3. Register its art, as `squad/barrels.ts` does with `drawTanker`:
   `registerShapeArt(c, "vehicle.jeep", { w, h, ox, oy, poses, paint: (ctx, pose) => drawJeep(ctx, 0, 0, …) })`.
   The painters draw up from (x, y) = the vehicle's feet, centred, so `ox = w / 2` and `oy = h`. Size the canvas to
   fit it all: read the painter's `fillRect` calls for its widest reach and its highest point, and add 2 px. Too small
   cuts it off; check the numbers twice.
4. **Poses** are frames of its animation: read how the painter uses `anim` or `t` (for example `Math.floor(anim) % 2`
   is 2 frames) and paint one pose per frame. Turret angles (`aim`) are more poses: pose = frame + angle × frames.
5. The unit's `pose` hook picks the frame: from `game.now` while it moves (`(game, i) => Math.floor(game.now * 8) % 4`),
   and the angle from its aim.
6. Old vehicles face left. If the art book mirrors sprites for the other facing, a left-facing painter needs its
   facing set to −1 at spawn (`spawn(…, { facing: -1 })`).

### R4. Original hand-drawn art

All new art (C1, C2) is original pixel art in code, drawn like `paintJet` in `squad/transport.ts`: translate by the
pivot, then `ctx.fillStyle = …; ctx.fillRect(x, y, w, h)` on whole pixels. Register with `registerShapeArt`.

- **Palette** as named constants at the top of the file (the chunk gives it): for each material a shadow, a base and a
  highlight tone, the light from the top left.
- **Silhouette first:** fill the shape in the base tone, then the shadow along the bottom and right edges, the
  highlight along the top and left, then a 1 px outline in the darkest tone round the outside.
- **One bright accent** that reads at a glance (optics, a core, a light), and the details the chunk lists.
- **Poses:** each pose is a full redraw with the moving parts shifted 1–2 px (legs alternate, a body bobs 1 px).
- **Scale:** players are 6×15 px. Keep to the size the chunk gives.
- No gradients, no anti-aliasing, no text in sprites, nothing copied from any game.

### R5. Spawning

- **Infantry** comes through the spawner (`enemies/index.ts`): from B3.1 it picks a troop kind by the theme's
  weights and spawns `ROSTER[kind]`. A new infantry unit adds its kind to `ROSTER`.
- **Vehicles and aircraft** come through the **vehicle schedule** (B3.12): an entry per unit with how often it comes,
  how many at once and whether it flies. A new vehicle adds its entry.
- **Bosses** come through the boss director (B3.19). A new boss adds itself to its map.
- **Factions** (C1.11) swap which rosters, schedule entries and bosses a level uses.

### R6. Drawing extras: render passes, lines, bars and boxes

- A **render pass** is `game.frames.add({ name, order, draw(game, frame, view) })`, registered at install; it only
  reads state. Examples: `beamsPass` in `render/beams.ts` (lines of emissive pixels) and the weather pass in
  `level/weather.ts` (particles across the view). Use them as templates.
- A **unit's own extras** (a laser sight, a flame, a light) go in its `draw` hook: `(game, i, x, y, sink) => …` with
  `sink.sprite`, `sink.particle(x, y, size, color, flags)` and `sink.light(x, y, radius, color, intensity)`.
- **Lines** are particles every 2–3 px between two points (`PARTICLE_EMISSIVE` for a glow at night), or `beam()`.
- **Bars and boxes** (a boss bar, brackets, the letterbox) are rows of particles, or rectangles a pass pushes; find
  how `render/banners.ts` and `render/screen.ts` draw their overlays and do the same.

---

## B3: Army

## B3.1 — The spawner uses the theme's troop mix and uniforms

- **Goal:** each level's infantry comes in its theme's mix (dogs in the jungle, snipers in the canyon), in its uniform.
- **Old code:** `Game.troop()` (game.ts:1372-1379) and level.ts `enemies()` (level.ts:1202-1208).
- **Numbers:** `theme.troops` is `Partial<Record<Troop, number>>`, weights by kind; `theme.enemies` scales density.

### B3.1a — A roster and a weighted pick

- **Files:** `enemies/index.ts`.
- **Steps:**
  1. Export `ROSTER: Partial<Record<Troop, string>>` = `{ mook: "regime.trooper" }` (import `Troop` from
     `../level/themes`), with a comment: "Troop kind → unit id; each new infantry unit adds its kind."
  2. Add `pickTroop(game: BattleGame): Troop`: the theme now is `game.world.res(LEVEL).biome`; sum its `troops`
     weights, roll `game.rng.spawn.next() * total`, walk the entries; `"mook"` if the theme lists none.
  3. In `enemies.spawn`, for each member of a group: `const kind = pickTroop(game)`, spawn
     `ROSTER[kind] ?? "regime.trooper"` instead of `"regime.trooper"`.
- **Done when:** spawning goes through `pickTroop` and `ROSTER`; troopers still come (all other kinds fall back);
  checks pass.

### B3.1b — Uniforms by theme

- **Files:** `enemies/index.ts`.
- **Steps:**
  1. After each `game.spawn` in `enemies.spawn`, if the unit has `TAG_INFANTRY`, set its art to the theme's uniform:
     `game.c.unit.art[indexOf(id)] = game.art.index(troopArt(theme.look, kind))`. If the unit's own kind has no art
     of that name, use `"mook"`.
  2. Check `art/index.ts`: `registerTroopArt` registers every kind for every look already (the level feature calls it
     for each theme), so the index is never 0; if it is, keep the def's art.
- **Done when:** troopers in a desert level wear the desert uniform; checks pass.

### B3.1c — Polish: groups and density

1. A group shares one kind 60% of the time (a sniper pair, a rocket team), else each member is picked on its own.
2. The theme's `enemies` number scales `want` (as the old `t.enemies × width / 12`): find the jungle's value and
   scale so the jungle stays as it is now.

## B3.2 — A reusable infantry AI

- **Goal:** every foot soldier fights like the trooper (patrol, engage at its range, take cover, grenades), with its
  own numbers, without copying the AI.
- **Old code:** the generic infantry AI (game.ts:3760-3878): per-kind `ranges`, `ADV` speeds, `fixed` kinds, who
  throws grenades.

### B3.2a — `infantryAi(opts)`

- **Files:** `enemies/infantry.ts`.
- **Steps:**
  1. Turn `INFANTRY_AI` into a factory `infantryAi(opts: InfantryOptions): AiMachine` with `InfantryOptions`:
     `range` (default 150), `push` (px/s, default 34), `patrol` (default 15), `want` (preferred gap, default
     `range × 0.55`), `reach` (how far up or down it sees, default 120), `sight` (needs line of sight, default true),
     `fixed` (never moves while engaged, default false), `grenades` (throws the odd grenade, default true).
  2. `scan`, `target`, `grenade`, `coverSpot` take what they need from `opts` (pass it down; no module globals).
  3. `export const INFANTRY_AI = infantryAi({})` and `THINK = machine(INFANTRY_AI)` stay, so the trooper is
     unchanged.
- **Done when:** the trooper behaves exactly as before (the existing tests pass unchanged), and a new unit can get its
  own AI with `machine(infantryAi({ range: 210, push: 24 }))`; checks pass.

### B3.2b — Fixed and lobbing soldiers

- **Files:** `enemies/infantry.ts`.
- **Steps:**
  1. `fixed: true`: in `engage`, `intent.move` stays 0, and there's no `cover` state (it holds its spot); it still
     turns to face its target.
  2. `sight: false` (mortars, grenadiers): `scan` skips the line-of-sight test.
  3. `grenades: false`: no extra grenades (snipers, flamers, units whose weapon is a grenade).
- **Done when:** the options work as described; the trooper is unchanged; checks pass.

## B3.3 — The attack dog

- **Goal:** dogs sprint at the squad, leap at whoever is close, and bite.
- **Old code:** `updateDog` (game.ts:4124-4150); `HP` (885), `SIZE` (941), `SCORE` (830).
- **Numbers:** hp 2 × 1.6; `hw` 5, `h` 8; speed 105; sees 230 px across and 60 px up or down, no line of sight; leaps
  when within 30 px: `vy` −150, then 1.2 s before the next leap; jumps walls: `jump: 190`, `autoJump: true`; bites
  when within 9 px across and 12 px up or down: 1 damage, then 0.7 s before the next bite; score 80;
  `TAG_INFANTRY`, `blastKills`; art `troopArt(look, "dog")`.

### B3.3a — The dog unit and its chase

- **Files:** `enemies/dog.ts`, `enemies/index.ts`.
- **Steps:**
  1. `DOG: UnitDef` with the numbers above; no weapon.
  2. Its AI, states `idle` and `chase`. `idle`: stands (`move` 0), scans every 0.15 s (R1.6, range 230, height 60,
     no sight test); a target → "!" popup on first sight (as `target()` in `infantry.ts`) and `chase`. `chase`: faces
     the target, `move` = facing; the target gone or dead → `idle`.
  3. `installDog(game)` registers `regime.dog`; call it from `enemies/index.ts`; add `dog: "regime.dog"` to `ROSTER`.
- **Done when:** dogs spawn in themes that list them and run at the squad; checks pass.

### B3.3b — The leap and the bite

- **Files:** `enemies/dog.ts`.
- **Steps:**
  1. In `chase`: grounded, within 30 px of the target and the leap cooldown (`weapon.alt[i]`) at 0 → `vel.vy` −150,
     `vel.vx` = facing × 105; cooldown 1.2 s.
  2. The bite: within 9 px across and 12 px up or down of the target and its own cooldown at 0 →
     `game.hurt(target, 1, id)`; cooldown 0.7 s. Keep both cooldowns in columns the dog doesn't otherwise use
     (`weapon.alt` and `ai.cover`), with a comment saying which is which.
- **Done when:** dogs leap at and bite squad members; checks pass.

### B3.3c — Polish: the dog

1. Dogs come in pairs: when the spawner picks `dog`, it spawns two, 12 px apart.
2. A small dust kick (`game.effect` with the dust effect) when it leaps.
3. A "YIP" popup in white when it dies (`onDeath`).

## B3.4 — The heavy

- **Goal:** heavies lumber forward firing long bursts.
- **Old code:** game.ts:3760-3878 (`heavy` range 170, `ADV` 18, patrol 9); `enemyFire`'s default burst
  (game.ts:4111-4122).
- **Numbers:** hp 9 × 1.6; `hw` 5, `h` 17; speed 18, patrol 9; range 170; bursts of 6 at 0.09 s, then 1.5 s ×
  (0.8–1.3); bullets as the trooper's (speed 170), spread 0.18; score 300; art `troopArt(look, "heavy")`.

### B3.4a — The heavy unit

- **Files:** `enemies/heavy.ts`, `enemies/index.ts`.
- **Steps:** `HEAVY_RIFLE: WeaponDef` (copy `REGIME_RIFLE`, change `cadence`, `burst`, `burstPause`, `pauseJitter`);
  `HEAVY: UnitDef` with `ai: { think: machine(infantryAi({ range: 170, push: 18, patrol: 9 })) }`; register
  `regime.heavy` and its weapon; `ROSTER.heavy`.
- **Done when:** heavies spawn and fire 6-shot bursts; checks pass.

### B3.4b — Polish: the heavy

1. Its bursts shake the view a little (`game.shake(0.5)`) when it's on screen (`muzzleFx` or a weapon `fire` hook).
2. It shrugs off the first hit of each burst of damage it takes (a brief flinch pose instead of the hit flash).

## B3.5 — The rocket trooper

- **Goal:** rocket troopers fire slow rockets that explode, and now and then a homing missile.
- **Old code:** `enemyFire`'s rocket branches (game.ts:4040-4070); missiles (`updateMissiles`, game.ts:6532).
- **Numbers:** hp 3 × 1.6; `hw` 3, `h` 15; speed 24; range 210; a rocket every 3 s + up to 1 s: launch speed 110,
  accelerating, exploding (`r` 18) on impact; from 11 px up; score 150; art `troopArt(look, "rocket")`.
- Missiles (40% of shots, B3.5b): speed 150 rising to 420, aimed at the ground under the target.

### B3.5a — Rockets

- **Files:** `enemies/rocket.ts`, `enemies/index.ts`.
- **Steps:** `REGIME_ROCKET: ProjectileDef` (copy `"squad.rocket"` from `squad/guns.ts:143`; its explode `r` 18);
  `ROCKET_LAUNCHER: WeaponDef` (`range` 210, `cadence` 3, `pauseJitter` 0.33, `muzzleY` −11, `projectile`
  `"regime.rocket"`, a smoke `muzzleFx` if there is one); `ROCKET_TROOPER` with `infantryAi({ range: 210, push: 24 })`;
  register; `ROSTER.rocket`.
- **Done when:** rocket troopers fire rockets that explode; checks pass.

### B3.5b — Homing missiles

- **Files:** `enemies/rocket.ts`.
- **Steps:**
  1. A second projectile `"regime.missile"` (speed 150, accelerating to at most 420, `explode r` 22).
  2. The rocket trooper's weapon gets a `fire` hook: 40% of shots launch `"regime.missile"` instead, with its target
     remembered (keep a small `Map<projectileId, {tx, ty}>` in a resource, or a column if projectiles have a free
     one: check `physics/projectiles.ts`).
  3. A system `enemies.missiles` (phase `"weapons"`) turns each tracked missile's velocity toward its target point by
     up to 3 rad/s, keeping its speed; drop the entry when the projectile is gone.
- **Done when:** some rockets curve onto their targets; checks pass.

### B3.5c — Polish: rockets

1. A smoke trail on rockets and missiles (`trail` with a smoke effect, `trailRate` 30).
2. The launcher's back-blast: a puff behind the trooper on each shot.

## B3.6 — The sniper

- **Goal:** snipers stay put, paint their target with a red laser, and fire one hard shot.
- **Old code:** game.ts:3816-3822 (the aim, then the shot); the laser sight in the old renderer (PixelScene.tsx:2230).
- **Numbers:** hp 2 × 1.6; `hw` 3, `h` 15; range 290; sees 200 px up or down; never moves while engaged; aims 0.9 s,
  then a bullet at 520 px/s, damage 2, spread 0.02; 2.4 s between shots; score 200; art `troopArt(look, "sniper")`.

### B3.6a — The sniper unit

- **Files:** `enemies/sniper.ts`, `enemies/index.ts`.
- **Steps:**
  1. `"regime.sniper.round"` (speed 520, damage 2) and `SNIPER_RIFLE` (`range` 290, `spread` 0.02, `cadence` 2.4).
  2. Its AI: `patrol` (as the trooper's, with range 290 and height 200) → `aim`: faces the target, `intent.fire` 0,
     after 0.9 s → `fire`: `intent.fire` 1 for one shot (check how the weapon's cooldown shows a shot went), then back
     to `aim`. Target lost → `patrol`.
  3. Register `regime.sniper`; `ROSTER.sniper`.
- **Done when:** a sniper waits 0.9 s on target before each shot; checks pass.

### B3.6b — The laser sight

- **Files:** `enemies/sniper.ts`.
- **Steps:** a `draw` hook (R6): while in `aim`, particles every 3 px from the muzzle (x + facing × 7, y − 9) to the
  target's chest, `0xff2a2aff`, `PARTICLE_EMISSIVE`, skipping every other dot on alternate frames so it flickers; stop
  the line where the terrain blocks it (`game.terrain.lineOfSight`, or step and test `solidAt`).
- **Done when:** a visible red laser runs from each aiming sniper to its target; checks pass.

### B3.6c — Polish: the sniper

1. The laser turns brighter and steady in the last 0.2 s before the shot.
2. A lens glint at night: a small white light at the scope.
3. Snipers spawn on high ground: the highest surface within 60 px of their spawn x.

## B3.7 — The riot shield trooper

- **Goal:** shield troopers advance behind a shield that sparks off bullets from the front.
- **Old code:** generic infantry (shield: range 150, speed 22, wants a 50 px gap), the shield block (game.ts:6128-6140).
- **Numbers:** hp 4 × 1.6; `hw` 4, `h` 15; speed 22; range 150; closes to 50 px; single shots, 1.1 s × (0.8–1.3);
  score 250; art `troopArt(look, "shield")`.

### B3.7a — The shield trooper and its block

- **Files:** `enemies/shield.ts`, `enemies/index.ts`.
- **Steps:**
  1. `SHIELD` with `infantryAi({ range: 150, push: 22, want: 50 })` and a single-shot rifle.
  2. `onHurt(game, id, dmg, source)`: if `source` is a unit in front of it (the side it faces) and `dmg ≤ 2` (bullets;
     blasts and flames hit harder or come without a source: check `physics/damage.ts` and `physics/explosions.ts` and
     adjust the rule so they still hurt), spray 3 sparks (`game.effect` with the spark effect, or particles in yellow
     and white) at the shield and return 0; otherwise return `dmg`.
  3. Register `regime.shield`; `ROSTER.shield`.
- **Done when:** bullets from the front don't hurt it, everything else does; checks pass.

### B3.7b — Polish: the shield trooper

1. A shield bash: a squad member within 12 px in front takes 1 damage and a shove (`vel.vx` 120 away), every 2 s.
2. Troopers within 20 px behind a shield trooper stay behind it instead of taking cover elsewhere.

## B3.8 — The flamer

- **Goal:** flamers rush in and hose fire.
- **Old code:** `enemyFire`'s flamer branch (game.ts:4071-4095).
- **Numbers:** hp 4 × 1.6; `hw` 3, `h` 15; speed 46; closes to 40 px; range 75; bursts of 24 shots 0.05 s apart, each
  2 flames in a 0.3 rad cone at 130–170 px/s, life 0.45, damage 1; then 1.6 s + up to 1 s; score 200; art
  `troopArt(look, "flamer")`.

### B3.8a — The flamer unit

- **Files:** `enemies/flamer.ts`, `enemies/index.ts`.
- **Steps:** `"regime.flame"` (copy `"squad.flame"`, `squad/guns.ts:165`, damage 1); `FLAMETHROWER` (`pellets` 2,
  `spread` 0.3, `speedJitter` 40, `cadence` 0.05, `burst` 24, `burstPause` 1.6, `pauseJitter` 0.6); `FLAMER` with
  `infantryAi({ range: 75, push: 46, want: 40, grenades: false })`; register; `ROSTER.flamer`.
- **Done when:** flamers close in and spray fire; checks pass.

### B3.8b — Polish: the flamer

1. Its fuel tank bursts when it dies: `game.explode(x, y − 8, { r: 22, ignite: 0.5 })`.
2. While firing, a flickering orange light at the nozzle.

## B3.9 — The grenadier

- **Goal:** grenadiers lob grenades from range.
- **Old code:** `enemyFire`'s grenadier branch (game.ts:4096-4110).
- **Numbers:** hp 3 × 1.6; speed 26; range 210; a grenade every 2.6 s + up to 1 s at the target ± 12 px, launch speed
  150 (lobbed: no line of sight needed); score 150; art `troopArt(look, "grenadier")`.

### B3.9a — The grenadier unit

- **Files:** `enemies/grenadier.ts`, `enemies/index.ts`.
- **Steps:** `GRENADE_LAUNCHER` (`projectile` `"regime.grenade"`, `lob` 150, `cadence` 2.6, `pauseJitter` 0.38,
  `spread` small); `GRENADIER` with `infantryAi({ range: 210, push: 26, sight: false, grenades: false })`; register;
  `ROSTER.grenadier`.
- **Done when:** grenadiers lob grenades at the squad; checks pass.

## B3.10 — The mortar team

- **Goal:** mortar teams shell the squad from far off.
- **Old code:** `enemyFire`'s mortar branch (game.ts:4064-4070).
- **Numbers:** hp 3 × 1.6; `hw` 5, `h` 10; fixed; range 330; a shell every 3.4 s + up to 1 s at the target ± 20 px,
  launch speed 150 (lobbed), `explode r` 24, life 4; a smoke puff at launch; score 200; art `troopArt(look, "mortar")`.

### B3.10a — The mortar unit

- **Files:** `enemies/mortar.ts`, `enemies/index.ts`.
- **Steps:** `"regime.mortar.shell"` (gravity as grenades, `explode r` 24, life 4, a dark dot); `MORTAR_TUBE` (`lob`
  150, `cadence` 3.4, `pauseJitter` 0.3, `spread` for ± 20 px, a smoke `muzzleFx`, `muzzleY` −8); `MORTAR` with
  `infantryAi({ range: 330, fixed: true, sight: false, grenades: false })`; register; `ROSTER.mortar`.
- **Done when:** mortars stay put and lob shells that explode; checks pass.

### B3.10b — Polish: the incoming whistle

1. 0.6 s before a shell lands, a short falling streak of pale particles above the impact point (compute the landing
   point when it's fired; draw it with a pass or schedule the particles with `game.at`).

## B3.11 — The machine-gun nest

- **Goal:** MG nests hold a spot and rake the squad.
- **Old code:** `enemyFire`'s default burst for "mg" (game.ts:4111-4122).
- **Numbers:** hp 12 × 1.6; `hw` 7, `h` 12; fixed; range 230; bursts of 8 at 0.07 s, then 1.5 s; bullet speed 170,
  spread 0.18, from 7 px up; score 300; art `troopArt(look, "mg")`.

### B3.11a — The MG nest unit

- **Files:** `enemies/mg.ts`, `enemies/index.ts`.
- **Steps:** `MG_GUN` (`cadence` 0.07, `burst` 8, `burstPause` 1.5, `muzzleY` −7); `MG_NEST` with
  `infantryAi({ range: 230, fixed: true, grenades: false })`; register `regime.mg`; `ROSTER.mg`.
- **Done when:** nests stay put and fire long bursts; checks pass.

### B3.11b — Polish: sandbags

1. On landing (`onSpawn`, or its first think once grounded), it builds a sandbag wall in front: `SANDBAG` cells
   (`src/engine/terrain/materials.ts`) 2 columns wide and 2 high, 1 column in front of it, on the surface
   (`game.terrain.set(col, row, SANDBAG)` on empty cells only).

## B3.12 — The vehicle schedule

- **Goal:** vehicles and aircraft arrive on their own timers, within the enemy budget.
- **Old code:** the ambient spawns (game.ts:6630-7227).

### B3.12a — The schedule

- **Files:** `enemies/schedule.ts`, `enemies/index.ts`.
- **Steps:**
  1. `export interface ScheduleEntry { id: string; every: [number, number]; max: number; air: boolean; group?: [number,
     number] }` and `export const SCHEDULE: ScheduleEntry[] = []`, with a comment: "Each vehicle or aircraft adds its
     entry here."
  2. A system `enemies.schedule` (phase `"spawn"`, every 15 ticks): for each entry a countdown (first one at a random
     point in its `every` range); when it runs out and fewer than `max` of that id are alive and the enemy budget has
     room and the flow is in `"play"`: spawn it (a `group` range spawns that many, 14 px apart) at
     `game.camera.right + 60`, on the surface (`game.terrain.surfaceY`) or, if `air`, 40 px below the view's top; reset
     the countdown.
  3. Count live units by def id: find how the cull or the budget counts units, and do the same.
- **Done when:** the system runs with an empty schedule and nothing changes; checks pass.


## B3.13 — The jeep

- **Goal:** jeeps drive up, stop short of the squad and hose it with a mounted gun.
- **Old code:** `updateJeep` (game.ts:5600-5619); painter `drawJeep` (art.ts:2239-2262).
- **Numbers:** hp 14 × 1.6; `hw` 14, `h` 14; drives left at 26 px/s while between the squad's advance + 90 and + 320,
  otherwise waits; gun: bursts of 6 at 0.09 s, then 1.4 s, bullet speed 180, spread 0.2, from 16 px up; range 210;
  score 500; `TAG_ARMOURED`, armour 0.7; schedule every 30–50 s, at most 1.

### B3.13a — The jeep's art

- **Files:** `art/vehicles.ts` (new, R3), `enemies/jeep.ts` (new: only its `installJeep` registering the art for now).
- **Steps:** restore `drawJeep` (R3); register `"vehicle.jeep"` with a pose per wheel frame (read how it uses `anim`),
  painted with `look` `"jungle"`; call `installJeep` from `enemies/index.ts`.
- **Done when:** the art registers with its whole outline inside the canvas; checks pass.

### B3.13b — The jeep unit

- **Files:** `enemies/jeep.ts`, `enemies/schedule.ts`.
- **Steps:**
  1. `JEEP_GUN` (bullet speed 180, `spread` 0.2, `cadence` 0.09, `burst` 6, `burstPause` 1.4, `muzzleY` −16,
     `range` 210); `JEEP: UnitDef` (`move: { speed: 26 }`, art `"vehicle.jeep"`, `pose`: wheel frames while it moves).
  2. Its AI: `drive`: `move` −1 while its x is between advance + 90 and + 320, else 0 (and it waits, beyond); scans
     every 0.3 s (range 210, sight needed); with a target, `intent.fire` 1.
  3. Register `regime.jeep`; add `{ id: "regime.jeep", every: [30, 50], max: 1, air: false }` to `SCHEDULE`.
- **Done when:** jeeps arrive on schedule, stop short and fire; checks pass.

### B3.13c — The burning wreck

- **Files:** `enemies/jeep.ts`.
- **Steps:** `onDeath`: `game.explode(x, y − 8, { r: 26 })`; a long `corpse` (6 s) drawn darkened (a tint, or a
  second art pose painted with the hit flag), with smoke rising from it every 0.3 s while it lies (a `draw` hook
  emitting smoke particles, or `game.at` puffs).
- **Done when:** a destroyed jeep explodes and leaves a smoking wreck; checks pass.

### B3.13d — Polish: the jeep

1. Its art in the theme's look: register one set per look on first use (as `registerTroopArt` does for troops), and
   pick it at spawn from `game.world.res(LEVEL).biome.look`.
2. A dust trail from the rear wheel while it drives.
3. The gunner can be killed separately (it has the first 4 hp of damage): then the jeep stops firing and only drives.

## B3.14 — The troop truck

- **Goal:** trucks park near the squad and troops pile out of the back.
- **Old code:** `updateTruck` (game.ts:5478-5506); `drawTruck` (art.ts:2304-2363, `open` lowers the tailgate).
- **Numbers:** hp 20 × 1.6; `hw` 20, `h` 18; drives left at 30 px/s while between advance + 190 and + 400; once parked
  it unloads up to 5 troops, 0.35 s apart, only within the enemy budget: 20% rocket, 12% heavy, 13% grenadier, the rest
  the trooper (each by `ROSTER`, falling back to the trooper); each appears at x + 18 with velocity (30, −110) and is
  already alert; score 800; `TAG_ARMOURED`, armour 0.8; schedule every 40–70 s, at most 1.

### B3.14a — The truck's art

- **Files:** `art/vehicles.ts`, `enemies/truck.ts`.
- **Steps:** restore `drawTruck`; register `"vehicle.truck"`: wheel frames × 2 (`open` false, true).
- **Done when:** the art registers and fits; checks pass.

### B3.14b — The truck drives and parks

- **Files:** `enemies/truck.ts`, `enemies/schedule.ts`.
- **Steps:** `TRUCK: UnitDef` (no weapon); AI `drive` (as the old: `move` −1 between advance + 190 and + 400) →
  `parked` once it's stopped within advance + 260; register `regime.truck`; its `SCHEDULE` entry.
- **Done when:** trucks drive up and park; checks pass.

### B3.14c — Unloading

- **Files:** `enemies/truck.ts`.
- **Steps:** in `parked`: the tailgate pose open; every 0.35 s, while it has unloaded fewer than 5 and the enemy
  budget has room, spawn a trooper by the mix above at x + 18, y − 4, set its velocity (30, −110) and `ai.alert` 1, and
  its `ai.home` to x + 30. Count unloads in a column (`weapon.alt` as a counter, with a comment).
- **Done when:** a parked truck unloads up to 5 troops who then fight; checks pass.

### B3.14d — Polish: the truck

1. Empty, it drives back off to the right (`move` +1) and is removed off screen.
2. Exhaust smoke puffs from its back while the engine runs.
3. A burning wreck on death, as the jeep's (B3.13c), with the troops still in it killed.

## B3.15 — The tank

- **Goal:** light tanks roll in, stop at range and shell the squad, with a machine gun for close work.
- **Old code:** `updateArmour` (game.ts:4202-4446; the `lighttank` numbers, and its firing further down);
  `drawLightTank` (art.ts:2379-2391).
- **Numbers:** hp 36 × 1.6; `hw` 20, `h` 14; speed 30, stops at advance + 240; score 1500; `TAG_ARMOURED`, armour
  0.6; the cannon and MG as the old `lighttank` fires them (read them); schedule every 50–90 s, at most 1.

### B3.15a — The tank's art

- **Files:** `art/vehicles.ts`, `enemies/tank.ts`.
- **Steps:** restore `drawLightTank`; register `"vehicle.tank"` with track frames × 3 turret angles (aims −0.6, −0.3,
  0 rad: level and two raised).
- **Done when:** all poses register and fit; checks pass.

### B3.15b — The tank unit and its MG

- **Files:** `enemies/tank.ts`, `enemies/schedule.ts`.
- **Steps:** `TANK: UnitDef` with a coaxial MG weapon (from the old code); AI `advance` (`move` −1 until advance + 240)
  → `fight` (scan range 260; fire the MG at a target); `pose` hook: track frame while moving × the turret angle nearest
  its aim at the target; register `regime.tank`; its `SCHEDULE` entry.
- **Done when:** tanks arrive, stop and fire their MG; checks pass.

### B3.15c — The cannon

- **Files:** `enemies/tank.ts`.
- **Steps:** a second attack on its own cooldown (`weapon.alt`, the old interval): a lobbed shell
  (`"regime.tank.shell"`, `explode r` 26) from the turret's muzzle at the target (`lobAt`); `muzzle()` flash,
  `game.shake(1.5)`, a smoke puff.
- **Done when:** tanks fire shells that arc and explode; checks pass.

### B3.15d — Polish: the tank

1. A recoil pose (the turret 1 px back) for 0.15 s after each shell.
2. Smoke from the hull below half health.
3. A burning wreck (as the jeep's).
4. In levels 4 and later, 30% of tanks are the old medium tank (its numbers) with a darker hull tint.

## B3.16 — The helicopter

- **Goal:** helicopters fly in, hover over the front and strafe, and can be shot down.
- **Old code:** `updateHeli` (game.ts:5620-5639); arrivals (game.ts:6921-6936); `drawHeli` (art.ts:2183-2209; `t`
  turns the rotor).
- **Numbers:** hp 24 × 1.6; `hw` 16, `h` 12; flies (`move: { fly: true, speed: 60 }`), `TAG_FLYING`; hovers at 68% ±
  10% across the view (drifting slowly: `sin(time × 0.4)`), 30–60 px below its top (its own height, picked at spawn),
  bobbing ± 3 px; stays 20–30 s, then leaves right and is removed; at squad members within 220 px: bursts of 4 at
  0.12 s, then 1.4 s; score 1000; schedule every 35–60 s, at most 1.

### B3.16a — The helicopter's art

- **Files:** `art/vehicles.ts`, `enemies/heli.ts`.
- **Steps:** restore `drawHeli` (enemy colours); register `"vehicle.heli"` with 4 rotor frames.
- **Done when:** the art registers and fits; checks pass.

### B3.16b — Flight

- **Files:** `enemies/heli.ts`, `enemies/schedule.ts`.
- **Steps:** `HELI: UnitDef`; AI `hover`: steer toward its hover point with `intent.move` and `intent.up` (both from
  the gap, clamped to −1..1, eased: `gap / 40`); after its stay (20–30 s, kept in `ai.home` or a column) → `leave`:
  `move` +1 until 60 px past `camera.right`, then `game.world.destroy(id)` (not a kill). `pose`: rotor frames from
  `game.now`. Register `regime.heli`; its `SCHEDULE` entry with `air: true`.
- **Done when:** helicopters fly in, hover and leave; checks pass.

### B3.16c — Its guns

- **Files:** `enemies/heli.ts`.
- **Steps:** `HELI_GUN` (bullet speed 170, `spread` 0.18, `cadence` 0.12, `burst` 4, `burstPause` 1.4, `range` 220,
  fired downward: `muzzleY` +4); scan for squad members within 220 px (sight needed); fire while hovering.
- **Done when:** helicopters strafe the squad; checks pass.

### B3.16d — Shot down

- **Files:** `enemies/heli.ts`.
- **Steps:** `onDeath`: it doesn't vanish: it tumbles (check `MODE_TUMBLE` in `physics/locomotion.ts`) or falls with
  gravity, spinning (alternate facing every 0.1 s), trailing smoke, and explodes when it hits the ground
  (`r` 30, `game.shake(3)`). If the engine removes dead units at once, spawn a falling wreck unit instead.
- **Done when:** a downed helicopter falls smoking and explodes on the ground; checks pass.

### B3.16e — Polish: the helicopter

1. A door gunner's muzzle flash at the side door while it fires.
2. At night, a searchlight: a cone of faint light particles from its nose to the ground.
3. A pair of rockets every 6 s at the densest group of the squad (the rocket trooper's rocket).

## B3.17 — Jets on bombing runs

- **Goal:** jets streak across the top of the view and drop bombs on the squad.
- **Old code:** `PLANES`, `PLANE_MIX` (game.ts:224-268); the runs in `ambient` (game.ts:6694-6920); `drawPlane`
  (art.ts:4220-4361).
- **Numbers (old `PLANES`, hp × 1.6):** bomber speed 170, 8 bombs (+ up to 4), hp 4; fighter 300, 2 bombs, hp 2;
  attacker 230, 4 bombs, hp 2. They fly right to left 20–50 px below the view's top; bombs drop over the squad, about
  0.25 s apart; a bomb falls with gravity and explodes with `r` 20; `TAG_FLYING`; schedule every 25–45 s, 1 run at a
  time, the type picked from bomber 2, fighter 2, attacker 2.

### B3.17a — The jets' art

- **Files:** `art/vehicles.ts`, `enemies/jet.ts`.
- **Steps:** restore `drawPlane` (and its `PlaneType` if needed); register `"vehicle.jet.bomber"`, `.fighter`,
  `.attacker` (enemy colours, `ally` false; a frame or two of `t` for engine flicker).
- **Done when:** the three register and fit; checks pass.

### B3.17b — The run

- **Files:** `enemies/jet.ts`, `enemies/schedule.ts`.
- **Steps:** one `UnitDef` per type (`move: { fly: true, speed }`); spawned at `camera.right + 80` at its height; AI
  `run`: `move` −1 at full speed, `up` 0; past `camera.left − 80` → destroyed (not a kill). The schedule entry spawns
  one type by the weights (add a small `pick` to the entry, or one entry per type with longer intervals: choose the
  simpler).
- **Done when:** jets cross the view on schedule; checks pass.

### B3.17c — Bombs

- **Files:** `enemies/jet.ts`.
- **Steps:** `"regime.bomb"` (gravity as grenades, `explode r` 20, a dark dot with a fin pixel); during the run, when
  it's within 120 px ahead of the squad's advance and has bombs left, drop one every 0.25 s from its belly with its
  own speed × 0.5 forward.
- **Done when:** bombs fall and explode around the squad; checks pass.

### B3.17d — Shot down

- **Files:** `enemies/jet.ts`.
- **Steps:** as the helicopter (B3.16d): it falls trailing smoke along its path and explodes where it lands (`r` 26).
- **Done when:** a downed jet crashes and explodes; checks pass.

### B3.17e — Polish: jets

1. The other old types: the dive bomber (dives at the squad, releases, pulls up: old `phase`), the heavy bomber
   (high, slow, a carpet of 18 bombs), the rocket jet (fires 3 rockets ahead of it).
2. A pale streak behind fighters at speed.
3. A small shadow on the ground under low jets.

## B3.18 — Drone swarms

- **Goal:** swarms of small drones hover over the front of the squad, shooting and dropping grenades.
- **Old code:** `updateDrone` (game.ts:5454-5477); arrivals (game.ts:7063); `drawDrone` (art.ts:2281-2303).
- **Numbers:** hp 2 × 1.6; `hw` 6, `h` 5; flies; each holds a spot at advance + 50 + (its number × 37 mod 130), 26 px
  below the view's top plus its own hover height (0–30 px), wobbling ± 5 px at 3 rad/s; stays 18–26 s, then leaves
  right; every 0.9–1.5 s at a squad member within 160 px across: directly above (within 14 px), 50% a dropped grenade,
  else a bullet; score 120; `TAG_FLYING`, `blastKills`; schedule: swarms of 3–6 every 45–80 s, at most 6 alive.

### B3.18a — The drone's art

- **Files:** `art/vehicles.ts`, `enemies/drone.ts`.
- **Steps:** restore `drawDrone`; register `"vehicle.drone"` with its rotor frames.
- **Done when:** the art registers and fits; checks pass.

### B3.18b — The swarm

- **Files:** `enemies/drone.ts`, `enemies/schedule.ts`.
- **Steps:** `DRONE: UnitDef`; at spawn each drone gets its number (0–5: `ai.home`) and hover height; AI `hover`:
  steer toward its spot (eased as the helicopter); after its stay → `leave` → destroyed off screen; the `SCHEDULE`
  entry with `group: [3, 6]`, `air: true`.
- **Done when:** swarms arrive, spread over the squad's front and leave; checks pass.

### B3.18c — Its attacks

- **Files:** `enemies/drone.ts`.
- **Steps:** a light gun (bullet speed 170, spread 0.15); every 0.9–1.5 s (a timer in `weapon.alt`) at a squad member
  within 160 px: directly above → 50% `game.shoot("regime.grenade", x, y + 5, 0, 20, { owner: id })`; else one shot
  at it.
- **Done when:** drones shoot and drop grenades; checks pass.

### B3.18d — Polish: drones

1. A blinking red light on each (a light, at night).
2. Drones keep 10 px apart (nudge away from the nearest).
3. A drone below half health dives at the nearest squad member and explodes on contact (`r` 14).

## B3.19 — The boss director

- **Goal:** halfway through some levels a boss arrives with a warning, holds the squad up, and the finale waits until
  it's destroyed.
- **Old code:** `spawnBoss` (game.ts:2451-2469); the boss beat in `flow()` (game.ts:1577-1598); `BOSS_NAMES`
  (game.ts:358-368); the boss death chain (game.ts:5828-5842); the boss bar (PixelScene.tsx:2604-2628).
- **Numbers:** at level time 60 s; 80% of levels whose biome lists a registered boss; spawned at `camera.right + 40`
  on the surface (air bosses 48 px below the view's top); the squad holds (`holdAt = advance + 40`) until it dies or
  45 s pass; once per level; names from the old `BOSS_NAMES`.

### B3.19a — The director

- **Files:** `enemies/bosses/index.ts` (new), `enemies/index.ts`.
- **Steps:**
  1. `BOSS` resource: `id` (the boss now, 0), `since`, `done` (this level's boss came already), and a map
     `BOSSES: Partial<Record<BossKind, { id: string; name: string; air: boolean }>>` (empty now; each boss adds itself).
  2. A system `bosses.director` (phase `"director"`): at `game.level.t ≥ 60` in `"play"`, not `done`: the biome's
     `bosses` filtered to registered ones; none → `done`; else 80% (`game.rng.spawn`): spawn one, `banner("Warning!",
     name, 0xff3b3bff, { hold: 2.6, priority: 25 })`, `shake(3)`, set the hold; `done` either way.
  3. Reset on `levelStart`.
- **Done when:** the director runs (with no bosses registered it does nothing); checks pass.

### B3.19b — Holding the finale

- **Files:** `enemies/bosses/index.ts`.
- **Steps:** while `BOSS.id` lives: the squad holds; after 45 s, or when it dies, the hold is lifted
  (`holdAt = Infinity`). The finale waits while a boss lives: at install, register a hold on it,
  `game.world.res(FLOW).holds.push((g) => <a boss is alive>)` (see `holds` in `flow/index.ts`). Don't edit
  `flow/index.ts`: C2's missions use the same hook.
- **Done when:** a live boss delays the finale and holds the squad; checks pass.

### B3.19c — A boss's death

- **Files:** `enemies/bosses/index.ts`.
- **Steps:** when the boss dies: 6 blasts over 1 s scattered over its body (`r` 16–28), `shake(5)`, a flash, a banner
  "<name> destroyed" in gold (`0xffcc33ff`), then the hold lifts.
- **Done when:** a boss dies with a chain of blasts and a banner; checks pass.

### B3.19d — The boss bar

- **Files:** `enemies/bosses/bar.ts` (new), `enemies/bosses/index.ts`.
- **Steps:** a render pass (R6) while a boss lives: top centre of the view, its name in the game's pixel text above a
  120 × 4 px bar (dark background, red fill by its health, a 1 px light border).
- **Done when:** a live boss shows its bar; checks pass.

## B3.20 — Boss: the siege tank

- **Goal:** a heavy siege tank rolls in, rakes the squad and lobs big shells.
- **Old code:** `updateWalker`'s tank branch (game.ts:5677-5734); `drawTank` (art.ts:2679-2714).
- **Numbers:** hp 240 × 1.6; `hw` 28, `h` 26; drives left at 26 px/s until advance + 170; MG: bursts of 4 at 0.08 s,
  then 1.3 s, bullet speed 190, from 20 px up; every 2.2 s a lobbed cannon shell (`explode r` 32, launch speed 220)
  from 30 px ahead, with a flash, smoke and `shake(2.5)`; score 5000; `TAG_BOSS | TAG_ARMOURED`, armour 0.7; old
  `BossKind` `"tank"`.

### B3.20a — Its art

- **Files:** `art/vehicles.ts`, `enemies/bosses/tank.ts`.
- **Steps:** restore `drawTank`; register `"boss.tank"`: track frames × 3 aims.
- **Done when:** registered, fits; checks pass.

### B3.20b — The unit and its MG

- **Files:** `enemies/bosses/tank.ts`, `enemies/bosses/index.ts`.
- **Steps:** `SIEGE_TANK` with its MG; AI `advance` → `fight`; `pose` by tracks and aim; register `boss.tank` and add
  `tank: { id: "boss.tank", name: "Siege tank", air: false }` to `BOSSES`.
- **Done when:** in a theme listing `"tank"`, it arrives at 60 s and fires its MG; checks pass.

### B3.20c — The cannon

- **Files:** `enemies/bosses/tank.ts`.
- **Steps:** the shell every 2.2 s (as the old: `lobAt` from the muzzle at the target), flash, smoke, `shake(2.5)`.
- **Done when:** it fires big shells; checks pass.

### B3.20d — Polish: the siege tank

1. Smoke and sparks from the hull below half health.
2. The wreck stays, burning, for the rest of the level.
3. The camera eases a little toward it while it's alive (find `squadCamera` in `squad/squad.ts`; add a small pull
   toward the boss, less than a quarter of the view).

## B3.21 — Boss: the walker mech

- **Goal:** a towering walker strides in, shaking the ground, with machine guns and rocket volleys.
- **Old code:** `updateWalker` (game.ts:5677-5734, the mech branch); `drawMech` (art.ts:2715-2770).
- **Numbers:** hp 300 × 1.6; `hw` 16, `h` 56; walks at 20 px/s until advance + 150; each stride `shake(2)` and dust at
  both feet; MG bursts of 7 at 0.08 s, then 1.3 s, from 38 px up, bullet speed 190; every 3.2 s 3 rockets 0.16 s apart
  from 50 px up, speed 110 with 40 px/s extra lift, spread 0.25; score 6000; `TAG_BOSS | TAG_ARMOURED`; `"mech"`.

### B3.21a — Its art

- **Files:** `art/vehicles.ts`, `enemies/bosses/mech.ts`.
- **Steps:** restore `drawMech`; register `"boss.mech"` with 6 walk frames (and the aim as the tank).
- **Done when:** registered, fits; checks pass.

### B3.21b — Walking

- **Files:** `enemies/bosses/mech.ts`, `enemies/bosses/index.ts`.
- **Steps:** `WALKER` unit; AI `advance` (walking) → `fight` (standing, a slow idle sway); on each new walk frame
  (compare the frame now with last tick's, kept in a column), `shake(2)` and dust at both feet; register and add
  `mech` to `BOSSES`.
- **Done when:** it strides in shaking the ground; checks pass.

### B3.21c — Its weapons

- **Files:** `enemies/bosses/mech.ts`.
- **Steps:** the MG as a weapon; the rocket volley on its own cooldown (3 rockets with `game.at`, 0.16 s apart,
  checking it's alive), using `"regime.rocket"`.
- **Done when:** both weapons fire; checks pass.

### B3.21d — Polish: the mech

1. A stomp when a squad member is within 40 px: a blast at its feet that doesn't dig (`dig` 0) and knocks back.
2. On death its legs buckle (2 poses sinking) before the death chain.

## B3.22 — Boss: the gunship

- **Goal:** a heavy gunship hovers over the battle, raking it and firing rocket salvos.
- **Old code:** `updateGunship` (game.ts:5640-5676); `drawGunship` (art.ts:2210-2238).
- **Numbers:** hp 260 × 1.6; `hw` 30, `h` 16; flies at 48 px below the view's top, easing toward 70% ± 12% across
  (`sin(time × 0.35)`), bobbing ± 6 px; at squad members within 300 px: bursts of 8 at 0.07 s, then 1.2 s, bullet speed
  200; every 3.2 s 4 rockets 0.14 s apart, speed 120, spread 0.3; score 5500; `TAG_BOSS | TAG_FLYING`; `"gunship"`.

### B3.22a — Its art

- **Files:** `art/vehicles.ts`, `enemies/bosses/gunship.ts`.
- **Steps:** restore `drawGunship`; register `"boss.gunship"` with rotor frames.
- **Done when:** registered, fits; checks pass.

### B3.22b — Hovering

- **Files:** `enemies/bosses/gunship.ts`, `enemies/bosses/index.ts`.
- **Steps:** `GUNSHIP` unit (`fly`); AI `hover` (eased steering, as the helicopter); add `gunship` to `BOSSES` with
  `air: true`.
- **Done when:** it arrives and hovers over the squad; checks pass.

### B3.22c — Its weapons

- **Files:** `enemies/bosses/gunship.ts`.
- **Steps:** the gun as a weapon (fired downward); the 4-rocket salvo on its own cooldown.
- **Done when:** both fire; checks pass.

### B3.22d — The crash

- **Files:** `enemies/bosses/gunship.ts`.
- **Steps:** on death it falls burning (as B3.16d) and crashes with a big blast (`r` 44, `shake(6)`), after the
  director's death chain.
- **Done when:** a destroyed gunship falls and crashes; checks pass.

### B3.22e — Polish: the gunship

1. Below half health it drops 2–4 paratroopers (`spawn` with `chute: true`).
2. A spotlight at night, sweeping the ground.

## B3.23 — Allies: scout cars

- **Goal:** blue-grey allied scout cars fight alongside the squad.
- **Old code:** `manageAllies`, `makeAlly`, `updateAlly` (game.ts:4739-4900); `drawArmor` (art.ts:3538-3696, its
  scout car, ally colours).
- **Numbers:** up to 2 at a time, arriving from behind (`camera.left − 20`) every 20–40 s; each keeps a slot 40 or 80
  px behind the squad's advance; MG at enemies within 200 px: bursts of 5 at 0.1 s, then 1.2 s; hp 28 × 1.6;
  `team: TEAM_SQUAD`; blue-grey `#7a8aa0` with a white star and a blue marker; score 0.

### B3.23a — The scout car's art

- **Files:** `art/vehicles.ts`, `enemies/allies.ts` (new).
- **Steps:** restore `drawArmor` (only what the scout car needs, if it's a big switch: keep its other kinds out);
  register `"ally.scoutcar"` facing right, in the ally colours, with wheel frames.
- **Done when:** registered, fits; checks pass.

### B3.23b — Following the squad

- **Files:** `enemies/allies.ts`, `enemies/index.ts`.
- **Steps:** `SCOUT_CAR: UnitDef` (`TEAM_SQUAD`, `move: { speed: 52 }`); its own system `allies.arrive` (not the
  enemy spawner or budget): fewer than 2 alive → after 20–40 s spawn one at `camera.left − 20`; AI `follow`: steer to
  its slot (advance − 40 for the first, − 80 for the second).
- **Done when:** scout cars arrive and keep pace behind the squad; checks pass.

### B3.23c — Fighting

- **Files:** `enemies/allies.ts`.
- **Steps:** its MG; scan for hostiles within 200 px (sight needed); fire at them. Enemies already target any unit of
  the squad's team: check they shoot the cars too.
- **Done when:** the cars shoot enemies and get shot at; checks pass.

### B3.23d — Polish: allies

1. Now and then (every 60–90 s), an allied main battle tank instead (old `mbt` numbers, `drawArmor`'s tank).
2. A burning wreck on death, as the jeep's.


---

## C1: Factions

Two new factions, all original: units with their own look and tactics, built as R1 on `TEAM_REGIME`, drawn by hand
(R4). Until C1.11 decides which levels they fight in, they're registered but don't spawn; that's fine.

**Iron Legion** (machines). Palette: gunmetal `#4a5058` base, `#2a2e34` shadow, `#7a828c` highlight, `#14161a` outline,
trim `#c8ced9`, optics `#ff3b3b` (emissive: a small red light at night). Shapes: hard angles, plates, rivets as single
light pixels. Death: sparks and a small blast, no blood.

**The Brood** (creatures). Palette: green `#7fbf3f` base, `#3d5a1e` shadow, `#c8e08a` highlight, `#1e2a10` outline,
violet `#8a4fbf` (carapace, sacs), acid `#b6ff3a` (emissive). Shapes: rounded, segmented, claws. Death: a green splat
(particles in the acid and green tones), no sparks.

## C1.1 — Iron Legion: the scuttler

- **Goal:** spider drones that skitter at the squad in packs and leap onto it.
- **Numbers:** `hw` 6, `h` 8; hp 3 × 1.6; speed 60; sees 200 px (60 px up or down); leaps at a target within 80 px:
  velocity (± 160, −220), then 1 s before the next; 1 damage on contact, then 0.8 s; on death a small blast (`r` 10,
  no dig); score 120; `TAG_INFANTRY`, `blastKills`.
- **Art (12×8 px, pivot bottom centre):** a flat oval body 8×3 at the top, gunmetal plates with a trim ridge; a red eye
  slit (3×1) at the front; four legs, 2 px thick, bending down to the ground at the corners; 4 walk poses (front and
  back legs alternate: up 1 px and forward 1 px), a leap pose (legs tucked under the body).

### C1.1a — Its art

- **Files:** `enemies/legion/scuttler.ts` (new; the art and `installScuttler` registering it), `enemies/index.ts`.
- **Done when:** `"legion.scuttler"` registers with 5 poses; checks pass.

### C1.1b — The unit and its chase

- **Files:** `enemies/legion/scuttler.ts`.
- **Steps:** `SCUTTLER: UnitDef`; AI `patrol` (as the trooper's patrol) → `chase` (face and run at the target);
  `pose`: walk frames from `game.now` while moving; register `legion.scuttler`.
- **Done when:** it chases squad members; checks pass.

### C1.1c — The leap and its sting

- **Files:** `enemies/legion/scuttler.ts`.
- **Steps:** the leap and the contact damage as the dog's (B3.3b), with these numbers; the leap pose while airborne;
  `onDeath`: the small blast and sparks.
- **Done when:** it leaps onto squad members and stings; checks pass.

### C1.1d — Polish: the scuttler

1. Sparks when it lands from a leap.
2. It clings to a wall it runs into for 0.5 s (no gravity) before dropping or climbing over.

## C1.2 — Iron Legion: the sentry

- **Goal:** turrets dropped onto the field that unfold and fire laser bursts.
- **Numbers:** `hw` 5, `h` 12; hp 10 × 1.6; fixed; arrives by parachute; unfolds over 0.8 s after landing (it can't
  fire until then); range 260; bursts of 3 laser bolts 0.12 s apart, then 1.8 s; bolt speed 420, damage 1.5, a red
  emissive streak 4 px long; score 300; `TAG_STRUCTURE` (not infantry: blasts damage it rather than kill it outright).
- **Art (12×14 px):** a tripod (three 1 px legs splayed to 10 px wide), a boxy head 8×6 with a red lens 2×2 at the
  front and a trim stripe; poses: folded (legs together, head down), 2 unfolding, deployed, firing (lens bright, a
  1 px recoil).

### C1.2a — Its art

- **Files:** `enemies/legion/sentry.ts`, `enemies/index.ts`.
- **Done when:** `"legion.sentry"` registers with 5 poses; checks pass.

### C1.2b — Landing and unfolding

- **Files:** `enemies/legion/sentry.ts`.
- **Steps:** `SENTRY: UnitDef` (no movement: `move: { speed: 0 }`); AI `landing` (until grounded) → `unfold` (0.8 s,
  the unfold poses) → `watch`; register `legion.sentry`.
- **Done when:** it lands, unfolds and waits; checks pass.

### C1.2c — Laser bursts

- **Files:** `enemies/legion/sentry.ts`.
- **Steps:** `"legion.laser"` projectile and `SENTRY_LASER` (`cadence` 0.12, `burst` 3, `burstPause` 1.8, `range`
  260); in `watch`, scan (sight needed) and fire; the firing pose during a burst.
- **Done when:** it fires laser bursts at the squad; checks pass.

### C1.2d — Polish: the sentry

1. The lens turns to aim (2 extra head poses: up and down) by the angle to its target.
2. While searching, a faint red scan line sweeps the ground in front of it (R6).

## C1.3 — Iron Legion: the hover tank

- **Goal:** a floating tank that charges up and fires a sustained beam.
- **Numbers:** `hw` 17, `h` 14; floats 4 px above the ground (each tick: `pos.y` = the surface under it − 4, no
  gravity: `move.fly`); hp 45 × 1.6; speed 28, stops at advance + 240; the beam: a 0.8 s charge (a red dot at the
  muzzle growing from 1 to 4 px), then 0.4 s of beam along its aim to the first squad member or the ground, 1 damage
  every 0.1 s to whoever is in it and a small dig where it ends (a blast `r` 6 with no damage, each 0.1 s); 3.5 s
  between beams; score 1800; `TAG_ARMOURED`, armour 0.6; schedule (Iron Legion levels): every 50–80 s, at most 1.
- **Art (36×16 px):** a wedge hull, low and long, sloping up at the front; plates in two tones with a trim line; a
  glowing red underside strip (the hover drive) 20×1 under the hull; a short emitter barrel on top; poses: idle (the
  strip dim), charging (the strip and the emitter tip bright), firing.

### C1.3a — Its art

- **Files:** `enemies/legion/hovertank.ts`, `enemies/index.ts`.
- **Done when:** `"legion.hovertank"` registers with 3 poses; checks pass.

### C1.3b — Floating and advancing

- **Files:** `enemies/legion/hovertank.ts`, `enemies/schedule.ts`.
- **Steps:** `HOVER_TANK: UnitDef`; each think, hold its height over the ground (set `intent.up` toward surface − 4, or
  the position if fliers allow); AI `advance` → `hold` at advance + 240; register `legion.hovertank`; a `SCHEDULE`
  entry, marked for the Legion (add an optional `faction` field to the entry; C1.11 uses it).
- **Done when:** it floats over uneven ground and stops at range; checks pass.

### C1.3c — The beam

- **Files:** `enemies/legion/hovertank.ts`.
- **Steps:** states `charge` (0.8 s, the dot) → `fire` (0.4 s: each 0.1 s trace from the muzzle along its aim, step
  2 px, stop at the first squad member within 4 px or solid ground; `beam()` from the muzzle to there in red, width 2;
  hurt that member 1; the small dig at the end) → `hold` for 3.5 s.
- **Done when:** it charges visibly and fires a beam that hurts and scorches; checks pass.

### C1.3d — Polish: the hover tank

1. The underglow lights the ground under it at night (a red light).
2. Heat shimmer: faint particles drifting down from the drive.
3. Below half health it backs off 40 px before its next beam.

## C1.4 — Iron Legion: the arc trooper

- **Goal:** troopers whose shots arc from one squad member to the next.
- **Numbers:** `hw` 3, `h` 15; hp 4 × 1.6; speed 26; range 180; every 1.6 s an arc to its target that jumps to up to 2
  more squad members within 60 px of the last, 1 damage each; score 300; `TAG_INFANTRY`, `blastKills`.
- **Art (8×16 px, poses like a trooper's: idle, 4 run, firing):** a humanoid in gunmetal plate, a visored helmet with
  a red visor line; a coil backpack (two 2×6 coils, trim tone, with blue-white `#9ff0ff` pixels between them); the
  firing pose has the arm out and the coils bright.

### C1.4a — Its art

- **Files:** `enemies/legion/arc.ts`, `enemies/index.ts`.
- **Done when:** `"legion.arc"` registers; checks pass.

### C1.4b — The unit and its arc

- **Files:** `enemies/legion/arc.ts`.
- **Steps:** `ARC_TROOPER` with `infantryAi({ range: 180, push: 26, grenades: false })`; its weapon's `fire` hook (read
  how the squad's tesla gun chains in `squad/rays.ts`, and copy the approach for the hostile side): hurt the target,
  then the nearest other squad member within 60 px of it, then once more; `zap()` each leg, blue-white.
- **Done when:** its arcs chain between bunched-up squad members; checks pass.

### C1.4c — Polish: the arc trooper

1. The coils glow brighter as its next shot charges (2 more poses).
2. An arc that finds nobody forks down to the ground.

## C1.5 — Iron Legion's boss: the Colossus

- **Goal:** a walking siege engine whose glowing core is the only place it's really hurt.
- **Numbers:** `hw` 30, `h` 70; hp 600 × 1.6; walks at 14 px/s until advance + 200; each step `shake(2.5)`; hits
  within 10 px of the core (the chest, 44 px up) take × 3, elsewhere × 0.3; twin cannons: a lobbed shell every 2.5 s
  (`explode r` 30); every 8 s the core laser sweeps the ground from far to near over 1.5 s, 1 damage every 0.1 s to
  squad members in the beam; score 9000; `TAG_BOSS | TAG_ARMOURED`.
- **Art (64×72 px):** four armoured legs (thick at the hip, a clawed foot), a broad body with overlapping plates and
  two cannon barrels on the shoulders; the red core in the chest, 6×6, with a 1 px pulse ring; 6 walk poses (legs in
  pairs), a firing pose (cannons recoiled 2 px), a sweep pose (the core flared to 8×8, bright).

### C1.5a — Its art

- **Files:** `enemies/legion/colossus.ts`, `enemies/index.ts`.
- **Done when:** `"legion.colossus"` registers with 8 poses; checks pass.

### C1.5b — Walking, as a boss

- **Files:** `enemies/legion/colossus.ts`, `enemies/bosses/index.ts`.
- **Steps:** `COLOSSUS: UnitDef`; AI `advance` (walk frames; a shake each step, as the mech's) → `fight`; add it to
  the director under a new key for the Legion (the director's map may need a faction key: add `faction` to its
  entries, used by C1.11).
- **Done when:** it can be spawned by the director, walks in and stops; checks pass.

### C1.5c — The cannons

- **Files:** `enemies/legion/colossus.ts`.
- **Steps:** a shell every 2.5 s from each shoulder in turn (`lobAt`), `muzzle()` flash, the firing pose.
- **Done when:** it shells the squad; checks pass.

### C1.5d — The weak point

- **Files:** `enemies/legion/colossus.ts`.
- **Steps:** `onHurt`: find where the hit landed (the source's position or the projectile's: check what `hurt`
  receives); within 10 px of the core × 3, else × 0.3, with sparks off the armour on a weak hit.
- **Done when:** core hits hurt it far more than body hits; checks pass.

### C1.5e — The core laser

- **Files:** `enemies/legion/colossus.ts`.
- **Steps:** every 8 s a `sweep` state: 1.5 s, the beam's ground end moves from its far reach (220 px ahead) to 20 px
  ahead; `beam()` from the core to that point, red, width 3; squad members within 6 px of the beam line take 1 damage
  each 0.1 s; the sweep pose.
- **Done when:** the sweep crosses the ground and hurts who it touches; checks pass.

### C1.5f — Polish: the Colossus

1. Armour plates break off at 75%, 50% and 25% health (a burst of gunmetal particles and a pose with a plate missing).
2. On death it sinks to its knees (2 poses) and the core blows out (a bright flash and a big blast) before the chain.

## C1.6 — The Brood: the crawler

- **Goal:** fast bugs that swarm in numbers and pounce.
- **Numbers:** `hw` 5, `h` 6; hp 2 × 1.6; speed 70; sees 180 px; pounces within 50 px: velocity (± 140, −180), then
  0.9 s; 1 damage on contact, then 0.9 s; score 50; packs of 4–8; `TAG_INFANTRY`, `blastKills`; on death a green splat.
- **Art (10×6 px):** a low segmented body (3 segments), green with a violet back stripe, two small mandibles at the
  front, six 1 px legs; 4 scuttle poses (legs ripple), a pounce pose (body stretched, mandibles open).

### C1.6a — Its art

- **Files:** `enemies/brood/crawler.ts`, `enemies/index.ts`.
- **Done when:** `"brood.crawler"` registers with 5 poses; checks pass.

### C1.6b — The unit and its pounce

- **Files:** `enemies/brood/crawler.ts`.
- **Steps:** `CRAWLER` (as the scuttler: chase, pounce, bite, with these numbers; reuse the scuttler's leap code if it
  fits by moving the shared part into `enemies/leap.ts`); the green splat on death (particles).
- **Done when:** crawlers chase, pounce and bite; checks pass.

### C1.6c — Polish: the crawler

1. They climb walls (`move.climb`) instead of jumping them.
2. The splat stains the ground (a few green particles that stay 3 s).

## C1.7 — The Brood: the spitter

- **Goal:** hunched creatures that lob acid that eats the ground.
- **Numbers:** `hw` 4, `h` 12; hp 4 × 1.6; speed 24; range 200; a glob (launch speed 140, lobbed) every 2.2 s + up to
  1 s; on impact a small blast that digs (`r` 12, damage 2) and acid for 2 s; score 200; `TAG_INFANTRY`.
- **Art (10×13 px):** hunched on two legs, a long neck and a swollen throat sac (violet, glowing acid pixels inside);
  4 walk poses, a charge pose (the sac bulged 2 px), a spit pose (the head thrust forward, mouth open).

### C1.7a — Its art

- **Files:** `enemies/brood/spitter.ts`, `enemies/index.ts`.
- **Done when:** `"brood.spitter"` registers with 6 poses; checks pass.

### C1.7b — The unit and its glob

- **Files:** `enemies/brood/spitter.ts`.
- **Steps:** `"brood.glob"` (gravity, `explode r` 12, an acid-green dot that glows); `SPITTER` with `infantryAi({ range:
  200, push: 24, sight: false, grenades: false })` and a lobbing weapon; the charge pose for 0.3 s before each shot.
- **Done when:** spitters lob globs that blast small holes; checks pass.

### C1.7c — The acid

- **Files:** `enemies/brood/spitter.ts`.
- **Steps:** where a glob lands: if the engine has `ACID` (`src/engine/terrain/materials.ts`, a liquid), set 2–3 empty
  cells on the surface to it, so it flows and eats; otherwise a puddle: for 2 s, squad members within 10 px take 0.5
  damage every 0.5 s, with rising acid particles.
- **Done when:** the acid lingers and hurts; checks pass.

### C1.7d — Polish: the spitter

1. Acid drips from its mouth while it walks.
2. The glob leaves a short glowing trail at night.

## C1.8 — The Brood: the burrower

- **Goal:** creatures that tunnel under the ground and burst out beside the squad.
- **Numbers:** `hw` 5, `h` 10; hp 6 × 1.6; underground it's hidden (not drawn, not targetable) and moves at 50 px/s
  toward a squad member, with rumble particles (dust) at the surface above it every 0.2 s; within 30 px it erupts: a
  blast that only digs (`r` 14, damage 0, its own team spared), a leap (`vy` −260), 2 damage on contact; it then
  fights like a crawler and burrows again after 6 s; score 250; `TAG_INFANTRY`.
- **Art (12×11 px):** a horned head (two violet horns), heavy foreclaws, a segmented green body with dirt-coloured
  specks; 4 walk poses, an erupting pose (claws up, body arched).

### C1.8a — Its art

- **Files:** `enemies/brood/burrower.ts`, `enemies/index.ts`.
- **Done when:** `"brood.burrower"` registers with 5 poses; checks pass.

### C1.8b — Tunnelling

- **Files:** `enemies/brood/burrower.ts`.
- **Steps:** `BURROWER`; state `tunnel`: hidden (find how `UNIT_HIDDEN` works in `squad/transport.ts` and
  `game/components.ts`, and whether hidden units are skipped by targeting; if not, make the spatial scan skip
  them), no gravity, moving along under the surface toward the nearest squad member; rumble particles above it.
- **Done when:** it travels hidden toward the squad with a visible rumble; checks pass.

### C1.8c — Erupting and fighting

- **Files:** `enemies/brood/burrower.ts`.
- **Steps:** within 30 px: unhide at the surface, the dig blast, the leap, the eruption pose; then `fight` (as the
  crawler, with 2 damage); after 6 s back to `tunnel` (it sinks: a dig blast at its feet and hide).
- **Done when:** it erupts out of a fresh hole, fights, and burrows again; checks pass.

### C1.8d — Polish: the burrower

1. The ground cracks 0.5 s before it erupts: dust and a few loosened surface cells.
2. A deep rumble shake (`shake(1)`) when it erupts on screen.

## C1.9 — The Brood: the brute

- **Goal:** a hulking armoured beast that winds up and charges through the squad.
- **Numbers:** `hw` 7, `h` 22; hp 30 × 1.6; armour 0.5 from the front, full from behind; speed 22; a target 40–160 px
  away: a 1.2 s wind-up (pawing the ground, dust), then a charge at 140 px/s for up to 1 s, 2 damage and a knock-back
  (260 px/s away, 120 up) to each squad member it hits once per charge; hitting a wall stuns it for 1 s; score 900;
  `TAG_ARMOURED`.
- **Art (16×23 px):** hunched, huge forearms, a bony violet head plate, small eyes in acid green; poses: 4 walk,
  wind-up (head low, a forearm raised), charge (leaning far forward), stunned (head tilted, eyes dim).

### C1.9a — Its art

- **Files:** `enemies/brood/brute.ts`, `enemies/index.ts`.
- **Done when:** `"brood.brute"` registers with 7 poses; checks pass.

### C1.9b — The unit

- **Files:** `enemies/brood/brute.ts`.
- **Steps:** `BRUTE`; AI `patrol` → `approach` (walks at its target); the front armour in `onHurt` (as the shield
  trooper's side test, any damage type).
- **Done when:** it approaches and shrugs off frontal fire; checks pass.

### C1.9c — The charge

- **Files:** `enemies/brood/brute.ts`.
- **Steps:** `windup` (1.2 s, dust) → `charge` (`move` facing at 140 px/s: raise its speed for the charge, or set
  `vel.vx` each tick; hits as described, remembered per charge) → `stunned` on a wall (1 s) or back to `approach` after
  1 s.
- **Done when:** it winds up, charges, knocks the squad about and stuns on walls; checks pass.

### C1.9d — Polish: the brute

1. The charge smashes weak terrain cells in its way (wood, glass: find the weak materials).
2. Spinning stars (3 yellow pixels circling) over its head while stunned.

## C1.10 — The Brood's boss: the Brood Queen

- **Goal:** a bloated queen that births crawlers, spits acid and burrows under the squad.
- **Numbers:** `hw` 35, `h` 40; hp 500 × 1.6; crawls at 10 px/s until advance + 220; births 2–3 crawlers from her sac
  every 4 s (at most 12 alive); a volley of 3 globs every 3 s; every 15 s she burrows (sinks over 1 s, travels 120 px
  underground toward the squad, erupts with a blast `r` 30 that knocks the squad back); score 9000; `TAG_BOSS`.
- **Art (72×42 px):** a long segmented body low to the ground, six legs, a crown of violet horns on a broad head, a
  huge violet egg sac on her back that pulses (2 sizes); poses: 4 crawl, birth (the sac open, glowing), spit (the
  head raised), burrowing (half sunk).

### C1.10a — Her art

- **Files:** `enemies/brood/queen.ts`, `enemies/index.ts`.
- **Done when:** `"brood.queen"` registers with 7 poses; checks pass.

### C1.10b — Crawling, as a boss

- **Files:** `enemies/brood/queen.ts`, `enemies/bosses/index.ts`.
- **Steps:** `QUEEN: UnitDef`; AI `advance` → `fight`; add her to the director for the Brood.
- **Done when:** the director can spawn her and she crawls in; checks pass.

### C1.10c — Births

- **Files:** `enemies/brood/queen.ts`.
- **Steps:** every 4 s in `fight`: the birth pose 0.5 s, then 2–3 `brood.crawler` spawned at the sac with a small
  upward toss, if fewer than 12 crawlers are alive.
- **Done when:** she births crawlers; checks pass.

### C1.10d — The acid volley

- **Files:** `enemies/brood/queen.ts`.
- **Steps:** every 3 s 3 `"brood.glob"` lobbed 0.2 s apart at squad members (spread across them), the spit pose.
- **Done when:** volleys land among the squad; checks pass.

### C1.10e — Burrowing

- **Files:** `enemies/brood/queen.ts`.
- **Steps:** every 15 s: `sink` (1 s, the burrowing pose, dust) → `tunnel` (hidden, 120 px toward the squad, rumble) →
  `erupt` (the knock-back blast, `shake(4)`) → `fight`.
- **Done when:** she burrows and erupts under the squad; checks pass.

### C1.10f — Polish: the Queen

1. The sac shrinks as she's hurt (a third, smaller sac size below half health).
2. At half health she shrieks (`shake(3)`, a "SHRIEK" popup in violet) and births every 3 s instead.

## C1.11 — A faction per level

- **Goal:** each level is fought against the faction that suits its land, named on its banner.
- **Numbers:** the Brood for `hive`, `swamp`, `mangrove`, `deepjungle`, `depths`, `inferno`; the Iron Legion for
  `refinery`, `industry`, `silos`, `megacity`, `airbase`, `hq`, `fortress`; the Regime for the rest; 25% of levels after
  the first swap to a random other faction. Rosters (weights): Legion scuttler 4, arc trooper 3, sentry 2 (dropped
  by parachute); Brood crawler 5, spitter 3, burrower 2, brute 1 (crawlers in packs of 4–8, scuttlers 3–5).
  Vehicles: the Legion's hover tank; the Brood none; the Regime its own. Bosses: the Colossus, the Queen.

### C1.11a — The faction resource

- **Files:** `enemies/factions.ts` (new), `enemies/index.ts`.
- **Steps:** `type Faction = "regime" | "legion" | "brood"`; a `FACTION` resource set on `levelStart` from the biome's
  key by the mapping above (`game.rng.spawn` for the 25% swap); the level banner's sub-line gains the faction's name
  for the Legion and the Brood ("Iron Legion territory", "Brood infestation") — find where `startLevel` sets the
  banner and append it after the faction is chosen (or show a second banner 2.6 s later).
- **Done when:** each level has a faction, announced; checks pass.

### C1.11b — The faction's units

- **Files:** `enemies/index.ts`, `enemies/schedule.ts`, `enemies/bosses/index.ts`.
- **Steps:** the spawner, for the Legion and the Brood, picks from that faction's roster (its weights and pack sizes)
  instead of the theme's troops; the schedule skips entries of other factions (Regime entries have no `faction`); the
  director picks the faction's boss for those levels (at 60 s, 80%, as for the Regime).
- **Done when:** Legion and Brood levels field their units, vehicles and boss; checks pass.

### C1.11c — Polish: factions

1. A biome border inside a level can change the faction (when the new biome maps to another).
2. Arrival cues: Legion units arrive with a brief red scanline flicker where they spawn; Brood units with a shiver of
   dust from the ground.


---

## C2: Specials and missions

## C2.1 — The squad specials system

- **Goal:** each player fires a signature special now and then, with a short tag over their head.
- **Old code:** the old hard-coded special grenade (game.ts:3025-3029), which this system takes over from for the
  squad's AI (find where `squad/ai.ts` throws its grenade; specials don't replace it).
- **Numbers:** each player's special has its own cooldown, 20 s ± 4 (the first 6–12 s into a level); it fires only when
  the player has a target and is alive, never during a finale; the tag is the special's name in capitals in the
  player's colour (`SQUAD.colors[p]`), 24 px above them (`game.popup`). Player p's special is the table in PLAN.md
  ("Squad specials").

### C2.1a — The system

- **Files:** `squad/specials.ts` (new), `squad/index.ts`.
- **Steps:**
  1. `SPECIALS` resource: `cooldown: number[]` (8), and an `active` list for effects that last (each `{ kind, player,
     until, … }`).
  2. `type SpecialFn = (game: BattleGame, player: number, id: number, target: number) => void` and a table
     `SPECIAL_FNS: (SpecialFn | null)[]` by player number, all `null` now, with the names (`"PIPELINE"`, …).
  3. A system `squad.specials` (phase `"weapons"`): count down; a player whose cooldown ran out, alive, with a target
     (`intent.target`), not in a finale, and with a function → the tag, call it, reset the cooldown. Reset all on
     `levelStart`.
  4. Install from `squad/index.ts`.
- **Done when:** the system runs (no specials yet); checks pass.

## C2.2 — P1's Pipeline

- **Goal:** P1 throws up a barricade as cover.
- **Numbers:** 16 px in front of P1, on the surface: `SANDBAG` cells (`src/engine/terrain/materials.ts`) 2 columns wide
  and 3 high, only where cells are empty; a puff of dust as it appears.

### C2.2a — Pipeline

- **Files:** `squad/specials.ts`.
- **Steps:** its `SpecialFn`: find the column 16 px ahead of P1 (by facing), the surface row there
  (`game.terrain.surfaceY`), set the cells (`game.terrain.set`), dust.
- **Done when:** P1's special builds a barricade that stops shots; checks pass.

## C2.3 — P2's Insight

- **Goal:** P2 marks enemies, who take extra damage, shown by blinking brackets.
- **Numbers:** up to 5 enemies within 220 px of P2, for 6 s; marked enemies take × 1.5 damage; red corner brackets
  (2 px arms) around each, blinking at 4 Hz.

### C2.3a — The marks

- **Files:** `squad/specials.ts`, `physics/damage.ts`.
- **Steps:** its `SpecialFn` adds marks (entity id → expiry) to `SPECIALS`; export `markBonus(game, id): number` (1.5
  while marked, else 1); call it where damage is applied in `physics/damage.ts`'s `hurt` (before `onHurt`), using
  `tryRes` so it works without the squad feature.
- **Done when:** marked enemies take half as much damage again; checks pass.

### C2.3b — The brackets

- **Files:** `squad/specials.ts` (or `squad/marks.ts`).
- **Steps:** a render pass (R6): for each live marked enemy, four corner brackets around its box (from `hw` and `h`),
  red, emissive, blinking.
- **Done when:** marked enemies show blinking brackets; checks pass.

## C2.4 — P3's Clustering

- **Goal:** P3 lobs a cluster bomb that bursts over a group of enemies.
- **Numbers:** at the densest group within 250 px (the enemy with the most others within 50 px); the bomb arcs there
  (launch speed 160), bursts 30 px above them into 6 bomblets that scatter (± 60 px/s across, 0 to −60 up) and explode
  on landing (`r` 12 each).

### C2.4a — Clustering

- **Files:** `squad/specials.ts`.
- **Steps:** `"squad.cluster"` (a projectile that bursts by `fuse` timed to its arc, or by a check in the specials
  system when it's 30 px above its target) and `"squad.bomblet"`; the `SpecialFn` picks the group and launches.
- **Done when:** the cluster bomb bursts and its bomblets blast the group; checks pass.

## C2.5 — P4's Deploy

- **Goal:** P4 sets down an auto-turret that guards a spot for a while.
- **Numbers:** `squad.turret`: `TEAM_SQUAD`, hp 20, fixed, a rifle like P1's starting weapon, range 220, lasts 15 s,
  then folds away (removed, no blast); at most one at a time.
- **Art (10×10 px):** a tripod gun in P4's colour (base, shadow and highlight from it), a dark barrel, a small status
  light; a deployed and a firing pose.

### C2.5a — Deploy

- **Files:** `squad/turret.ts` (new), `squad/specials.ts`, `squad/index.ts`.
- **Steps:** the art (R4), the unit (fixed; AI: scan and fire), registered at install; the `SpecialFn` spawns it in
  front of P4 and records its expiry in `SPECIALS`; the specials system removes it when it expires.
- **Done when:** P4's turret deploys, fights for 15 s and folds away; checks pass.

## C2.6 — P5's Lock-on

- **Goal:** P5 locks onto three enemies, boxes them, then snipes all three.
- **Numbers:** the 3 nearest enemies within 300 px (in sight); a detection box (corner brackets with a small "LOCK"
  text above) on each for 0.8 s, then each takes 8 damage with a tracer line from P5.

### C2.6a — Lock-on

- **Files:** `squad/specials.ts`.
- **Steps:** the `SpecialFn` picks them and stores the lock (with the time it fires) in `SPECIALS`; draw the boxes in
  the brackets' pass (C2.3b), in P5's colour; when the time comes, `game.hurt` each still alive and `beam()` a tracer
  (white, width 1, 0.08 s).
- **Done when:** three boxed enemies are hit together; checks pass.

## C2.7 — P6's Persuade

- **Goal:** P6 talks a few enemies into fighting for the squad for a while.
- **Numbers:** up to 3 infantry enemies within 160 px (never bosses or vehicles), for 10 s; they join the squad's
  team, shown by a green "!" popup and a green tint; then they turn back.

### C2.7a — Persuade

- **Files:** `squad/specials.ts`.
- **Steps:** the `SpecialFn` sets their `game.core.team.id` to `TEAM_SQUAD` and records (id, old team, until); check
  how the spatial hash and targeting read the team (it must take effect at once: if the hash keeps a copy, update it
  the way the engine does on spawn); their targets reset (`intent.target` 0); the tint by a `draw` hook or the unit's
  tint column if there is one; when it runs out, the old team back, reset again.
- **Done when:** persuaded enemies fight their own side, then turn back; checks pass.

## C2.8 — P7's Experiment

- **Goal:** P7 opens a gravity well that drags enemies in and bursts.
- **Numbers:** 120 px ahead of P7, for 3 s: enemies within 90 px are pulled toward its centre (velocity toward it,
  80 px/s, stronger closer in); particles spiral in (violet and white); then a blast (`r` 30).

### C2.8a — Experiment

- **Files:** `squad/specials.ts`.
- **Steps:** the well as an `active` effect; each tick of the specials system pulls enemies (`vel.vx/vy`) and emits
  spiral particles; at the end `game.explode`.
- **Done when:** the well pulls enemies in and bursts; checks pass.

## C2.9 — P8's Agents

- **Goal:** P8 launches three small drones that orbit them and shoot.
- **Numbers:** 3 drones orbiting P8 at 18 px (a third of a turn apart, 2 rad/s) for 12 s; each shoots the nearest enemy
  within 180 px every 0.6 s (bullet speed 220, damage 1).
- **Art (5×4 px):** a tiny quad-drone in P8's colour, a light dot; 2 rotor poses.

### C2.9a — Agents

- **Files:** `squad/specials.ts`.
- **Steps:** the art; the drones as an `active` effect drawn by a pass (sprites at their orbit points) and firing
  with `game.shoot` (owner P8, so kills count for P8) on their timers.
- **Done when:** three drones orbit P8 and shoot for 12 s; checks pass.

## C2.10 — Polish: specials

### C2.10a — Polish: specials

1. A short white flash on the player as they fire a special.
2. The barricade's material by theme (sandbags; snow-covered in snow themes; metal in cities).
3. The cluster bomblets bounce once before exploding.
4. The turret turns to aim (aim poses).
5. The lock-on boxes shrink onto their targets over the 0.8 s.
6. Persuaded enemies get a small green mark over their head; the agent drones leave faint trails.

## C2.11 — Missions

- **Goal:** each level has a mission, announced on a card, that decides how it ends.
- **Numbers:** level 1 is always assault; after it: assault 40%, sabotage 20%, rescue 20%, defend 20%. The card shows
  2.6 s after the level banner: `MISSION · ASSAULT` with the sub-line `Push to the stronghold` (sabotage `Destroy the
  3 relay masts`, rescue `Free the 3 hostages`, defend `Hold the beacon for 45 seconds`).

### C2.11a — The mission and its card

- **Files:** `flow/missions.ts` (new), `flow/index.ts`.
- **Steps:** a `MISSION` resource (`kind`, `goal` text, `done`, `failed`, `left` for counts); chosen on `levelStart`
  (`game.rng.level` or the level's own stream: check which one levels use); the card as a banner 2.6 s later (white,
  priority above the level banner). Install from the flow feature, before its `onBoot`.
- **Done when:** every level announces its mission; checks pass.

### C2.11b — Missions decide the ending

- **Files:** `flow/index.ts`, `flow/missions.ts`.
- **Steps:** register a hold on the timed finale (`FLOW.holds`, as the boss director does) that keeps it back unless
  the mission is assault; other missions start it when `MISSION.done` (export `completeMission(game)`: sets `done`
  and starts the finale). Add `failLevel(game)` to `flow/index.ts`: the white-out
  and a "Mission failed" card in red, then the next level, as `clearLevel` but without the warheads or the blasts.
- **Done when:** assault plays as before; a mission marked done triggers the finale, and `failLevel` works; checks
  pass.

## C2.12 — Sabotage

- **Goal:** destroy 3 relay masts along the way; the last sets off a chain of blasts.
- **Numbers:** masts at the squad's advance + 600, + 1,000 and + 1,400 (from the level's start), on the surface; each a
  structure unit (`TAG_STRUCTURE`, `TEAM_REGIME`, hp 40, never moves or fires; the squad attacks it like any enemy);
  when the last falls: 8 blasts in a chain toward it over 1.5 s (`r` 18–30), then `completeMission`.
- **Art (12×42 px):** a lattice mast: two uprights with diagonal cross-bracing (1 px), a dish near the top, a red light
  on the tip that blinks (2 poses); metal grey with a darker shadow side.

### C2.12a — The mast

- **Files:** `flow/sabotage.ts` (new), `flow/index.ts`.
- **Steps:** the art and the mast unit, registered at install.
- **Done when:** `"mission.mast"` registers; checks pass.

### C2.12b — Placing them and winning

- **Files:** `flow/sabotage.ts`, `flow/missions.ts`.
- **Steps:** on a sabotage level's start, spawn the 3 masts at their places (each spawned when the camera nears it, if
  spawning far ahead isn't possible: check how far ahead the terrain exists); `MISSION.left` counts them down
  (`onDeath`); the last → the chain, then `completeMission`. An objective line (`2 masts left`) at the top of the view
  (a pass, or banners).
- **Done when:** destroying the third mast sets off the chain and the finale; checks pass.

### C2.12c — Polish: sabotage

1. 2–3 guards (troopers) spawn round each mast.
2. A mast topples when destroyed (3 poses leaning further) before it bursts.

## C2.13 — Rescue

- **Goal:** free caged hostages, who then follow the squad until they're flown out.
- **Numbers:** 3 cages at advance + 500, + 900 and + 1,300; a cage (hp 10, `TEAM_REGIME`, a structure) breaks and frees
  its hostage; a hostage (`TEAM_SQUAD`, hp 6, no weapon) follows the squad 20–40 px behind it; when all 3 are free, the
  transport jet (`squad/transport.ts`) flies over and lifts them out ("RESCUED" popups, then hidden and removed), then
  `completeMission`. A hostage killed: a new one waits in the next cage spot ahead (so the mission can still be won).
- **Art:** the cage (14×14 px): dark bars every 2 px, a top and a base bar, a lock pixel; the hostage (6×15 px):
  plain civilian clothes (a light shirt, dark trousers), bare head; 4 walk poses, a waving pose.

### C2.13a — The art

- **Files:** `flow/rescue.ts` (new), `flow/index.ts`.
- **Done when:** `"mission.cage"` and `"mission.hostage"` register; checks pass.

### C2.13b — Cages and freeing

- **Files:** `flow/rescue.ts`.
- **Steps:** the cage unit, and the hostage unit (spawned inside it, held still); a broken cage frees its hostage
  ("FREED" popup).
- **Done when:** breaking a cage frees the hostage; checks pass.

### C2.13c — Following

- **Files:** `flow/rescue.ts`.
- **Steps:** the hostage's AI `follow`: keeps 20–40 px behind the squad's advance (each hostage its own offset), walks
  and jumps like a player (`move` with `autoJump`), ducks (stands still) when hurt.
- **Done when:** freed hostages follow the squad; checks pass.

### C2.13d — Extraction

- **Files:** `flow/rescue.ts`.
- **Steps:** all 3 freed → the jet flies over (find what `squad/transport.ts` exports to call a pass, or add a small
  export), and as it passes over each hostage, "RESCUED", hide and remove it; then `completeMission`.
- **Done when:** the hostages are flown out and the finale follows; checks pass.

### C2.13e — Polish: rescue

1. Hostages wave when the jet comes.
2. A hostage that's shot at runs to the nearest squad member.

## C2.14 — Defend

- **Goal:** hold a beacon against waves of enemies; if it falls, the mission fails.
- **Numbers:** the beacon at advance + 300 (`TEAM_SQUAD`, hp 80, a structure: enemies target it); when the squad
  reaches it, it holds there (`SQUAD.holdAt`) for 45 s while the spawner runs at wave strength 2.5 (`FLOW.k`); a
  countdown (`HOLD 0:45`) at the top of the view; survived → `completeMission`; destroyed → `failLevel`.
- **Art (10×18 px):** a radio beacon: a box base, a mast, a light on top that pulses (3 poses: dim, mid, bright), a
  small antenna.

### C2.14a — The beacon

- **Files:** `flow/defend.ts` (new), `flow/index.ts`.
- **Steps:** the art and the unit, registered.
- **Done when:** `"mission.beacon"` registers; checks pass.

### C2.14b — Holding it

- **Files:** `flow/defend.ts`, `flow/index.ts`.
- **Steps:** spawned on a defend level; when the squad reaches it: the hold, the countdown, the stronger waves (let
  `FLOW.k` read a mission override); 45 s survived → release the hold, `completeMission`.
- **Done when:** the squad holds at the beacon for 45 s and wins; checks pass.

### C2.14c — Losing it

- **Files:** `flow/defend.ts`.
- **Steps:** the beacon destroyed → `failLevel` (a "Mission failed" card, then the next level).
- **Done when:** losing the beacon fails the level; checks pass.

### C2.14d — Polish: defend

1. The light pulses faster as its health drops.
2. The countdown flashes in its last 10 seconds.

## C2.15 — Boss intros

- **Goal:** a boss's arrival is a moment: the view letterboxes and its name comes up.
- **Numbers:** black bars ease in from the top and bottom over 0.35 s to 12% of the view's height each, hold 2.6 s,
  ease out over 0.35 s; "WARNING" in red above the boss's name in large text (white with a red outline).

### C2.15a — The letterbox

- **Files:** `render/letterbox.ts` (new), `render/index.ts`.
- **Steps:** a `LETTERBOX` resource (`start` time, or −1) and a render pass drawing the two bars (find how
  `render/screen.ts` draws its full-view overlays); `letterbox(game)` starts it.
- **Done when:** calling `letterbox(game)` shows the bars for 3.3 s; checks pass.

### C2.15b — The title

- **Files:** `enemies/bosses/index.ts`.
- **Steps:** when the director spawns a boss: `letterbox(game)`, and the title banner (in place of the plain "Warning!"
  banner, large, centred).
- **Done when:** every boss arrives with the letterbox and its title; checks pass.

### C2.15c — Polish: boss intros

1. The battle slows to 0.6 × speed for the first 0.8 s (find the slow-motion control in `world.time`).
2. A heartbeat pulse of the title's red.

## C2.16 — The orbital strike

- **Goal:** now and then a beam from orbit hits the thickest group of enemies.
- **Numbers:** every 45–75 s of play (never in a finale), at the densest enemy group in view (4 or more within 60 px):
  a thin flickering targeting line from the top of the view to the ground for 1.2 s, then a 0.5 s white-cyan beam
  (width 6, `#e8ffff` core, `#5ff0e0` edges), a blast (`r` 44, deep dig), `shake(5)`, a flash, an "ORBITAL STRIKE"
  popup.

### C2.16a — Targeting

- **Files:** `flow/orbital.ts` (new), `flow/index.ts`.
- **Steps:** an `ORBITAL` resource and a system: its timer; pick the group (as Clustering's pick, C2.4a); the targeting
  line (`beam()` thin and faint, renewed every 0.1 s, flickering) for 1.2 s.
- **Done when:** a targeting line appears over enemy groups now and then; checks pass.

### C2.16b — The strike

- **Files:** `flow/orbital.ts`.
- **Steps:** after the 1.2 s: the beam (two `beam()` calls, core and edges) for 0.5 s, the blast, the shake, the flash,
  the popup.
- **Done when:** strikes land on enemy groups; checks pass.

### C2.16c — Polish: the orbital strike

1. The ground glows where it hit for a second (a light).
2. Ash particles drift down after it.

---

## F: Final (the local model)

## F.1 — Fix the known bugs

### F.1a — Fix the known bugs

Every line under "Known bugs" in CHECKPOINT.md, one at a time: find the cause, fix it in the smallest clean way, run
the checks, remove the line. A bug you can't fix stays, with what you found added to it.

## F.2 — Tests for everything new

Tests with fixed seeds, in new files in `src/test/`, following `battle-flow.test.ts` and `battle-combat.test.ts`
(staged fights: `stagedGame` in `battle-fixtures.ts`). Never weaken an existing test.

### F.2a — Tests: the infantry

Each B3 infantry unit spawns, finds a target and fires its own weapon; the dog leaps and bites; the shield blocks
bullets from the front but not blasts; the sniper waits 0.9 s on target. File `src/test/battle-army.test.ts`.

### F.2b — Tests: vehicles and aircraft

The schedule spawns each vehicle; the jeep and the tank stop short of the squad; the truck unloads troops; the
helicopter hovers and leaves; jets drop bombs; drones swarm. File `src/test/battle-vehicles.test.ts`.

### F.2c — Tests: bosses

The director spawns a boss at 60 s in a theme that lists it, holds the squad and the finale, and lifts both when it
dies; each boss fires its weapons. File `src/test/battle-bosses.test.ts`.

### F.2d — Tests: the factions

Each faction's units spawn and fight; the faction follows the theme; the Colossus's core takes more damage; the
Queen births crawlers. File `src/test/battle-factions.test.ts`.

### F.2e — Tests: specials and missions

Each special fires and does its effect; each mission ends its way (sabotage and rescue complete, defend wins and
fails). File `src/test/battle-missions.test.ts`.

### F.2f — Coverage

Run `npx vitest run --coverage --maxWorkers=1`; for each file under 80%, add tests for what's uncovered until the
thresholds pass.

---

## R2: Claude's final pass

## R2 — Review and refine

### R2a — Review and refine (Claude only)

Claude reviews everything the local model built: fixes every bug, refines each feature toward its brief (numbers,
behaviour, art, code quality) without redoing what works, finishes small blocked chunks, checks the scene headless,
rebuilds the Wallpaper, and marks the remaster complete. The autopilot's prompt for Claude has the details.
