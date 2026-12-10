/**
 * The story the run tells over many levels (all from level 2, on the story stream):
 * - a rival: an enemy commander, a big heavy with his name over his head, turns up once in a while; beaten down he
 *   throws a smoke bomb and gets away ("he'll be back"), and only on the third meeting does he go down for good,
 *   after which a new one takes up the grudge;
 * - a convoy to escort: an allied tank and scout car fall in behind the squad for a level;
 * - mutators: some levels come with a twist, announced at the start: low gravity, everything that dies blowing up,
 *   giants everywhere, a meteor shower, or the ground shaking;
 * - seasons: every few minutes of the run the year turns (spring, summer, autumn, winter), tinting the light and
 *   filling the air with petals, motes, leaves or snow.
 *
 * System: level.story (late). Pass: story 655.
 */
import { indexOf, PARTICLE_ADDITIVE, PARTICLE_EMISSIVE, resource } from "@/engine";
import { convoy } from "../enemies/allies";
import { anyTroop } from "../enemies";
import { makeGiant } from "../enemies/giants";
import type { BattleGame } from "../game/BattleGame";
import { UNIT_DEAD } from "../game/components";
import { TAG_INFANTRY, TAG_BOSS, type EffectDef } from "../game/defs";
import { TEAM_SQUAD } from "../game/teams";
import { FLOW } from "../flow";
import { beam } from "../render/beams";
import { TEXT_LAYER, type RenderPass } from "../render";
import { SQUAD } from "../squad/squad";
import { season } from "./palette";
import type { LevelSource } from "./generator";

const RIVALS = ["COL. VEX", "MAJ. KROSS", "GEN. HALVORD", "CPT. ASHGRAVE", "COL. MERRIC", "BARON STEEL"];
const TAUNTS = ["You again!", "Not this time!", "I'll be back!", "Fall back!", "This isn't over!"];
const ESCAPE = 0.35;

type Mutator = "lowgrav" | "volatile" | "giants" | "meteors" | "quake";
const MUTATORS: readonly Mutator[] = ["lowgrav", "volatile", "giants", "meteors", "quake"];
const MUT_NAME: Record<Mutator, [string, string]> = {
  lowgrav: ["LOW GRAVITY", "mutator"],
  volatile: ["VOLATILE", "mutator: everything explodes"],
  giants: ["LAND OF GIANTS", "mutator"],
  meteors: ["METEOR SHOWER", "mutator"],
  quake: ["EARTHQUAKES", "mutator"],
};

type Season = "spring" | "summer" | "autumn" | "winter";
const SEASONS: readonly Season[] = ["spring", "summer", "autumn", "winter"];
/** Seconds of run a season lasts. */
const SEASON_LEN = 420;
const SEASON_LOOK: Record<Season, { tint: number; sat: number; fx: string; name: string }> = {
  spring: { tint: 0xffd0e8, sat: 1.08, fx: "season.petal", name: "SPRING" },
  summer: { tint: 0xffe090, sat: 1.12, fx: "season.mote", name: "SUMMER" },
  autumn: { tint: 0xff9a50, sat: 1.1, fx: "season.leaf", name: "AUTUMN" },
  winter: { tint: 0xd8ecff, sat: 0.9, fx: "season.flake", name: "WINTER" },
};
/** Lands the seasons don't reach: underground, in the cities' glare or in the hell lands. */
const SEASONLESS = new Set(["cave", "hive", "depths", "inferno", "metroline", "city", "megacity"]);

const drift = (colors: number[], speed: [number, number], size: [number, number]): EffectDef => ({
  count: 1,
  speed,
  angle: Math.PI * 0.62,
  spread: 0.5,
  life: [3, 5],
  gravity: 6,
  drag: 0.2,
  size,
  colors,
  fade: true,
  jitter: 10,
});

const EFFECTS: Readonly<Record<string, EffectDef>> = {
  "season.petal": drift([0xffc0d8e0, 0xffe0ecd0, 0xf8a0c0e0], [20, 40], [1, 2]),
  "season.leaf": drift([0xe8803ae0, 0xc85a28e0, 0xf0b040e0, 0xa04020d0], [24, 46], [1, 2]),
  "season.flake": drift([0xffffffe0, 0xe8f2ffd0], [14, 30], [1, 1]),
  "season.mote": {
    ...drift([0xfff0a0a0, 0xffe070a0], [4, 10], [1, 1]),
    gravity: -2,
    flags: PARTICLE_EMISSIVE | PARTICLE_ADDITIVE,
  },
  "story.smoke": {
    count: [26, 34],
    speed: [30, 90],
    angle: -Math.PI / 2,
    spread: Math.PI,
    life: [1.4, 2.4],
    gravity: -12,
    drag: 2,
    size: [3, 5],
    colors: [0xd8d8d4e0, 0xb8b8b4d0, 0x9a9a98c0],
    fade: true,
    jitter: 10,
  },
};

export class Story {
  /** The rival: his unit (0 when not in the field), name, meetings so far, and whether he's due this level. */
  rival = 0;
  name = RIVALS[0];
  met = 0;
  nameNo = 0;
  rivalDue = -1;
  /** The tag's line and how long it shows. */
  line = "";
  lineT = 0;
  mutator: Mutator | null = null;
  /** Units low gravity has lightened, to put right when the level ends: gravity and jump as set, and as they were. */
  light = new Map<number, [number, number, number, number]>();
  /** Seconds to the next meteor or quake. */
  next = 0;
  convoy: number[] = [];
  season: Season = "summer";
  seasonT = 0;
  seasonK = 0;
}

export const STORY = resource<Story>("level.story");

export function installStory(game: BattleGame, level: LevelSource): Story {
  for (const [id, def] of Object.entries(EFFECTS)) game.content.effects.register(id, def);
  const st = game.world.setRes(STORY, new Story());
  st.seasonT = SEASON_LEN * 0.6;
  const ev = game.world.events;
  const rng = game.rng.story;

  ev.on("levelStart", (e) => {
    endMutator(game, st);
    st.convoy.length = 0;
    st.rival = 0;
    st.rivalDue = -1;
    if (e.no < 2) return;
    // A twist for some levels, the rival on others, a convoy now and then
    const r = rng.next();
    if (r < 0.3) {
      st.mutator = MUTATORS[rng.int(MUTATORS.length)];
      st.next = 4;
      const [name, sub] = MUT_NAME[st.mutator];
      game.at(2.5, () => game.banner(name, sub, 0xffd870ff));
      if (st.mutator === "lowgrav") for (const id of liveUnits(game)) lighten(game, st, id);
    }
    if (rng.next() < 0.4) st.rivalDue = 40 + rng.next() * 50;
    if (rng.next() < 0.25)
      game.at(8, () => {
        st.convoy = convoy(game);
        if (st.convoy.length) game.banner("CONVOY", "escort it through", 0x9ad0ffff);
      });
  });
  ev.on("levelEnd", () => {
    if (st.convoy.some((id) => game.fighting(id))) game.banner("CONVOY THROUGH", "", 0x9ad0ffff);
    endMutator(game, st);
  });
  ev.on("unitSpawned", (e) => {
    if (!st.mutator) return;
    const id = e.id,
      team = e.team,
      def = game.content.units.get(e.def);
    if (st.mutator === "lowgrav") lighten(game, st, id);
    else if (
      st.mutator === "giants" &&
      team !== TEAM_SQUAD &&
      def &&
      (def.tags ?? 0) & TAG_INFANTRY &&
      rng.next() < 0.35
    )
      makeGiant(game, id);
  });
  ev.on("unitKilled", (e) => {
    if (e.id === st.rival) {
      st.rival = 0;
      if (st.met < 3) {
        game.banner(`${st.name} IS DRAGGED OFF`, "he'll be back", 0xff7060ff);
        return;
      }
      game.banner(`${st.name} IS DOWN`, "the rival is beaten", 0xff7060ff);
      st.met = 0;
      st.nameNo++;
      return;
    }
    if (st.mutator === "volatile" && e.team !== TEAM_SQUAD) {
      const def = game.content.units.get(e.def);
      if (def && !((def.tags ?? 0) & TAG_BOSS))
        game.at(0.15, () => game.explode(e.x, e.y - 4, { r: 14, damage: 12, dig: 0.3, ignite: 0.3 }, 0, TEAM_SQUAD));
    }
  });

  game.world.addSystem({
    name: "level.story",
    phase: "late",
    run(w, dt) {
      const playing = w.tryRes(FLOW)?.phase === "play";
      st.lineT = Math.max(0, st.lineT - dt);
      if (playing && st.rivalDue > 0 && (st.rivalDue -= dt) <= 0) bringRival(game, st);
      if (st.rival) watchRival(game, st);
      if (playing && st.mutator) runMutator(game, st, dt);
      seasons(game, st, level, dt);
    },
  });
  game.frames.add(storyPass(st));
  return st;
}

function liveUnits(game: BattleGame): number[] {
  const out: number[] = [];
  const q = game.world.query(game.c.unit, game.c.motor);
  const n = q.collect(true);
  for (let k = 0; k < n; k++) if (!(game.c.unit.flags[q.idx[k]] & UNIT_DEAD)) out.push(game.world.idOf(q.idx[k]));
  return out;
}

export function lighten(game: BattleGame, st: Story, id: number): void {
  if (st.light.has(id) || !game.world.has(id, game.c.motor)) return;
  const i = indexOf(id);
  const { grav, jump } = game.c.motor;
  const g0 = grav[i],
    j0 = jump[i];
  grav[i] *= 0.45;
  jump[i] *= 1.15;
  st.light.set(id, [grav[i], g0, jump[i], j0]);
}

export function endMutator(game: BattleGame, st: Story): void {
  const { grav, jump } = game.c.motor;
  for (const [id, [g1, g0, j1, j0]] of st.light)
    if (game.world.alive(id) && game.world.has(id, game.c.motor)) {
      // Something else may have set them since (a leaper's wall-cling, a floating barrel): then leave them be
      const i = indexOf(id);
      if (grav[i] === g1) grav[i] = g0;
      if (jump[i] === j1) jump[i] = j0;
    }
  st.light.clear();
  st.mutator = null;
}

function runMutator(game: BattleGame, st: Story, dt: number): void {
  if ((st.next -= dt) > 0) return;
  const rng = game.rng.story;
  const cam = game.camera;
  if (st.mutator === "meteors") {
    st.next = 1.2 + rng.next() * 1.6;
    const advance = game.world.tryRes(SQUAD)?.advance ?? cam.left;
    const from = Math.max(cam.left + 40, advance + 110);
    if (from >= cam.right - 20) return;
    const x = from + rng.next() * (cam.right - 20 - from);
    const y = game.terrain.surfaceY(x, Math.max(0, cam.top));
    if (y > cam.bottom + 40) return;
    // A streak slanting in from the upper left, then the hit
    beam(game, x - 60, cam.top - 10, x, y, 0xffb060, 3, 0.25);
    beam(game, x - 60, cam.top - 10, x, y, 0xfff0d0, 1, 0.25);
    game.at(0.2, () => {
      game.explode(x, y, { r: 13, damage: 30, dig: 0.8, power: 3, ignite: 0.5 }, 0, TEAM_SQUAD);
      game.flash(x, y - 6, 70, 0xffa050, 1.6, 0.2);
    });
  } else if (st.mutator === "quake") {
    st.next = 7 + rng.next() * 7;
    game.shake(9);
    game.banner("TREMOR", "", 0xd8c8a0ff, { hold: 0.8, priority: -1 });
    // Dust shaken off the ground right across the view
    for (let k = 0; k < 10; k++) {
      const x = cam.left + (k + game.rng.sparkle.next()) * ((cam.right - cam.left) / 10);
      const y = game.terrain.surfaceY(x, Math.max(0, cam.top));
      if (y < cam.bottom) game.effect("impact.dust", x, y, { rng: game.rng.sparkle });
    }
  }
}

export function bringRival(game: BattleGame, st: Story): void {
  const cam = game.camera;
  const x = cam.right - 40;
  const id = anyTroop(game, x, cam.top + 20, "heavy");
  if (!id) {
    st.rivalDue = 5;
    return;
  }
  makeGiant(game, id, 1.35);
  st.rival = id;
  st.met++;
  st.name = RIVALS[st.nameNo % RIVALS.length];
  const third = st.met >= 3;
  game.banner(st.name, third ? "third time — no escape" : st.met === 1 ? "enemy commander" : "he's back", 0xff7060ff);
  st.line = TAUNTS[(st.met + st.nameNo) % TAUNTS.length];
  st.lineT = 3;
}

/** Beaten down before the third meeting, the rival smokes out and is gone. */
function watchRival(game: BattleGame, st: Story): void {
  const id = st.rival;
  if (!game.world.alive(id)) {
    st.rival = 0;
    return;
  }
  const i = indexOf(id);
  if (game.c.unit.flags[i] & UNIT_DEAD || st.met >= 3) return;
  const { hp, max } = game.core.health;
  if (hp[i] > max[i] * ESCAPE) return;
  const x = game.core.pos.x[i],
    y = game.core.pos.y[i];
  game.effect("story.smoke", x, y - 8, { rng: game.rng.sparkle });
  game.popup("I'LL BE BACK!", x, y - 30, 0xff7060ff);
  game.banner(`${st.name} ESCAPES`, "he'll be back", 0xff7060ff);
  game.world.destroy(id);
  st.rival = 0;
}

function seasons(game: BattleGame, st: Story, level: LevelSource, dt: number): void {
  st.seasonT += dt;
  if (st.seasonT >= SEASON_LEN) {
    st.seasonT = 0;
    st.season = SEASONS[(SEASONS.indexOf(st.season) + 1) % SEASONS.length];
    if (!SEASONLESS.has(level.biome.key)) game.banner(SEASON_LOOK[st.season].name, "the season turns", 0xf0e8d0ff);
  }
  const look = SEASON_LOOK[st.season];
  const want = SEASONLESS.has(level.biome.key) || !game.sky.clouds ? 0 : 1;
  st.seasonK += Math.sign(want - st.seasonK) * Math.min(Math.abs(want - st.seasonK), dt * 0.2);
  season.tint = look.tint;
  season.sat = look.sat;
  season.k = st.seasonK;
  if (st.season === "winter") game.sky.snow = Math.min(1, game.sky.snow + dt * 0.01 * st.seasonK);
  const cam = game.camera;
  const r = game.rng.sparkle;
  if (r.next() < dt * 6 * st.seasonK * game.detail)
    game.effect(look.fx, cam.left + r.next() * (cam.right - cam.left + 80), cam.top - 4, { rng: r });
}

/** The rival's name over his head, and his taunt when he shows. */
function storyPass(st: Story): RenderPass {
  return {
    name: "story",
    order: 655,
    draw(g, f, v) {
      if (!st.rival || !g.overlays || !g.world.alive(st.rival)) return;
      const i = indexOf(st.rival);
      const x = (g.core.pos.x[i] - v.left) * v.zoom;
      const y = (g.core.pos.y[i] - g.core.body.h[i] - v.top) * v.zoom - 10;
      if (x < -40 || x > v.w + 40 || y < -10 || y > v.h) return;
      f.text.push(st.name, x, y, 0xff7060ff, 1, 1, TEXT_LAYER.POPUPS);
      if (st.lineT > 0) f.text.push(`"${st.line}"`, x, y - 8, 0xffe8d0ff, 1, 1, TEXT_LAYER.POPUPS);
    },
  };
}
