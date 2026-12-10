/**
 * The level feature: deals the first level's theme (each biome after it follows the climate, `climate.ts`), fills
 * terrain columns from the generator, registers every theme's
 * backdrop and uniforms, shows the backdrop of the biome the camera is in (fading over the last one at a biome
 * border) with its light and weather (`weather.ts`), makes the props burn, smoke and spray
 * (`ambient.ts`), puts life in the backdrop (its railway's trains and the war in the distance, `distant.ts`), and
 * makes sure the ground exists before anything spawns on it.
 *
 * Systems: level.ambient (effects, every 2 ticks), level.weather (effects), level.biome (late).
 */
import { BASE_ROW, CITY_LANDS } from "@/battle/level/blocks";
import { hash } from "./noise";
import { resource, TILE } from "@/engine";
import { backdropArt, registerBackdropArt, registerTroopArt, warmBackdrop } from "../art";
import type { BattleGame } from "../game/BattleGame";
import type { BackdropLayer } from "../render/sky";
import { ambientSystem, registerAmbientEffects } from "./ambient";
import { installDistant, railLayer } from "./distant";
import { installHeavens } from "./heavens";
import { installPalette } from "./palette";
import { installHavoc } from "./havoc";
import { installSpectacle } from "./spectacle";
import { installStory } from "./story";
import { installLife } from "./life";
import { LevelSource, levelGenerator } from "./generator";
import { registerDrawnArt } from "./drawn";
import { propsPass } from "./props";
import { installTraffic } from "./traffic";
import { installAirport } from "./airport";
import { installMines } from "./mines";
import { installDams } from "./dams";
import { installWildlife } from "./wildlife";
import { installStorms } from "./storms";
import { installNight } from "./night";
import { installFront } from "./front";
import { installUnderground } from "./underground";
import { installMetro } from "./metro";
import { installWorks } from "./works";
import { installDirector } from "./director";
import { installOptics } from "./optics";
import { installLightshow } from "./lightshow";
import { THEMES, ROTATION, themeDeck, variant, type Backdrop, type Theme } from "./themes";
import { climateAt, nextBiome, RECENT_LANDS } from "./climate";
import { installWeather, skyLook } from "./weather";

export { LevelSource } from "./generator";

interface LevelOptions {
  /** Play this theme (a `THEMES` key) instead of dealing one from the deck. */
  theme?: string;
}

declare module "../game/options" {
  interface FeatureOptions {
    level?: LevelOptions;
  }
}

/** The level's layout, for features that place things by it (`game.world.res(LEVEL)`). */
export const LEVEL = resource<LevelSource>("level");

/** The backdrop layers, far to near: parallax factor, and how far below the horizon each stands. */
const LAYERS = [
  { layer: "peaks", factor: 0.04, lift: 6 },
  { layer: "far", factor: 0.08, lift: 20 },
  { layer: "mid", factor: 0.2, lift: 24 },
  { layer: "near", factor: 0.4, lift: 30 },
] as const;
/** Backdrops with a roof over them: no clouds drift there. */
const ROOFED: ReadonlySet<Backdrop> = new Set(["cave", "volcano", "hive"]);

/** A backdrop's parallax layers, and its railway where it has one; the cave's far rock hangs from the top of the view. */
export function backdropLayers(kind: Backdrop): BackdropLayer[] {
  const layers: BackdropLayer[] = LAYERS.map(({ layer, factor, lift }) => ({
    art: backdropArt(kind, layer),
    factor,
    lift,
    top: kind === "cave" && layer === "far",
  }));
  const rail = railLayer(kind);
  if (rail) layers.push(rail);
  return layers;
}

/** Show a biome's sky: its backdrop and light, faded in or at once, and clouds unless it's roofed over. */
function showBiome(game: BattleGame, theme: Theme, fadeIn: boolean): void {
  game.sky.show(backdropLayers(theme.backdrop), fadeIn, skyLook(theme));
  game.sky.clouds = !ROOFED.has(theme.backdrop);
}

export function install(game: BattleGame): void {
  const rand = () => game.rng.level.next();
  const deck = themeDeck(rand);
  const key = game.options.feature.level?.theme;
  // Every level, and every biome border inside one, is a random variant of a dealt theme
  const theme = variant(key ? THEMES[key] : deck(), rand);
  const level = game.world.setRes(LEVEL, new LevelSource(theme, game.options.seed));
  // Past the first, each biome is the land nearest the climate at its border (`climate.ts`), not the deck's next
  const recent: string[] = [];
  const CITY_ROTATION = ROTATION.filter((k) => CITY_LANDS.has(k));
  const counts: Record<string, number> = { [theme.key]: 1 };
  level.old.pickTheme = (cur) => {
    const col = level.old.next;
    // A city goes on through its districts most of the time before it gives way to open country
    const city = CITY_LANDS.has(cur.key) && hash(level.old.seed + 29, col, 91) < 0.75;
    const key = nextBiome(level.old.seed, col, cur.key, recent, city ? CITY_ROTATION : ROTATION, counts);
    counts[key] = (counts[key] ?? 0) + 1;
    recent.push(key);
    if (recent.length > RECENT_LANDS) recent.shift();
    return variant(THEMES[key], rand, climateAt(level.old.seed, col)[1]);
  };
  game.level.generate = levelGenerator(level, () => game.origin.cols);
  // Any theme can follow at a border: its art is painted when first drawn, the first level's at boot
  for (const t of Object.values(THEMES)) {
    registerBackdropArt(game.content, t.backdrop, t.backdrop === theme.backdrop);
    registerTroopArt(game.content, t.look);
  }
  registerDrawnArt(game.content);
  showBiome(game, theme, false);
  game.sky.horizonY = BASE_ROW * TILE;
  game.frames.add(propsPass(game, level));
  installTraffic(game, level);
  installAirport(game, level);
  installMines(game, level);
  installDams(game, level);
  installWildlife(game, level);
  installStorms(game, level);
  installNight(game, level);
  installFront(game, level);
  installUnderground(game, level);
  installMetro(game, level);
  installWorks(game, level);
  installDirector(game);
  installOptics(game, () => level.biome.key);
  installLightshow(game, () => !!level.biome.ceiling);
  installDistant(game, () => level.biome.distant);
  installHeavens(game, () => level.biome);
  installPalette(game, () => level.biome);
  installHavoc(game, level);
  installSpectacle(game, level);
  installStory(game, level);
  installLife(game);
  registerAmbientEffects(game.content);
  game.world.addSystem(ambientSystem(game, level));
  installWeather(game, level);
  game.world.addSystem({
    name: "level.biome",
    phase: "late",
    run() {
      const cam = game.camera;
      if (level.enter(Math.floor((cam.left + cam.right) / 2 / TILE) + game.origin.cols))
        showBiome(game, level.biome, true);
    },
  });
  game.world.events.on("levelStart", () => {
    game.terrain.ensure(Math.ceil((game.camera.right + 600) / TILE));
  });
  // The land past the next border, its backdrop painted in idle time while the border is still a way off
  let warmed = "";
  game.world.addSystem({
    name: "level.warm",
    phase: "late",
    every: 30,
    run() {
      const next = level.old.borders[0]?.theme.backdrop;
      if (!next || next === warmed) return;
      warmed = next;
      warmBackdrop(game, next);
    },
  });
}
