/**
 * The battle behind the site, on the engine (`src/engine/` and `src/battle/`). It talks to the page through
 * `sceneState` (`src/lib/store.ts`): the canvas and pixel scale, zoom steps and the `scenezoom` event, a strike on
 * a click and a barrage while held, pause, speed, a new level on a page change, endless mode, and the numbers the
 * page reads back. It runs at the screen's refresh rate, up to 120 fps (or the Wallpaper's own cap), at any
 * resolution up to 4K and past it: the pixel scale follows the screen's height and pixel ratio, and a frame
 * governor turns the effects' detail, then the frame cap, down when a machine can't keep up, and back up when it
 * can. It's self-playing: visitors only watch. With reduced motion it shows one still frame; without WebGL2 or a
 * 2D canvas it adds `no-canvas` to <html> and draws nothing.
 */
import { useEffect, useRef } from "react";
import { createFrame, createRenderer, FrameGovernor, indexOf, Loop, type Renderer } from "@/engine";
import { getQuality } from "@/lib/device";
import { prefersReducedMotion } from "@/lib/smoothScroll";
import { sceneState } from "@/lib/store";
import { BattleGame, budgetsFromQuality, UNIT_DEAD } from "@/battle";
import { FLOW, startFinale, startLevel, tierOf } from "@/battle/flow";
import { LEVEL } from "@/battle/level";
import { THEMES } from "@/battle/level/themes";
import { SQUAD } from "@/battle/squad";

/** About this many rows of scene pixels on any screen. */
const TARGET_ROWS = 360;
const BEST_KEY = "battle.bestLevel";
/** The highest level reached on this device (0 when storage is off). */
function readBest(): number {
  try {
    return Math.max(0, Number(localStorage.getItem(BEST_KEY)) || 0);
  } catch {
    return 0;
  }
}
function writeBest(no: number): void {
  try {
    localStorage.setItem(BEST_KEY, String(no));
  } catch {
    // Storage blocked: the record lasts the visit
  }
}

/** The most frames a second: the screen's refresh rate, up to this. */
const MAX_FPS = 120;

/** The most a blast whitens the screen behind the page's copy (the Spectate space gets it all). */
const QUIET_WHITE = 0.25;

export default function BattleScene() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const quality = getQuality();
    const reduced = prefersReducedMotion();
    const params = new URLSearchParams(window.location.search);
    let renderer: Renderer;
    try {
      renderer = createRenderer(canvas, {
        pixelScale: 2,
        quality: quality.tier,
        maxSprites: 16384,
        maxParticles: 16384,
        // The GPU's frame time too, where the browser reports it, for the frame governor: at 4K the GPU is the limit
        gpuTiming: true,
      });
    } catch {
      sceneState.canvas = false;
      sceneState.ready = true;
      document.documentElement.classList.add("no-canvas");
      return;
    }

    let scale = 2;
    let zoomed = -1;
    let scaleK = -1;
    /** Fit the pixel scale to the screen, the zoom steps and `scaleK`. */
    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      const base = Math.max(2, Math.round((window.innerHeight * dpr) / TARGET_ROWS));
      const least = Math.max(1, Math.ceil((window.innerHeight * dpr) / 1000));
      const steps = Math.max(0, Math.min(sceneState.zoom, base - least));
      const want = Math.max(1, (base - steps) * sceneState.scaleK);
      scale = Math.abs(want - Math.round(want)) < 0.12 ? Math.round(want) : want;
      sceneState.zoom = zoomed = steps;
      scaleK = sceneState.scaleK;
      window.dispatchEvent(
        new CustomEvent("scenezoom", {
          detail: { pct: Math.round((scale / base) * 100), canIn: steps > 0, canOut: base - steps > least },
        })
      );
      renderer.resize(window.innerWidth, window.innerHeight, dpr, scale);
    };
    resize();

    // ?theme=<key> starts in that land; ?chaos starts in chaos mode (both for testing)
    const theme = params.get("theme") ?? "";
    if (params.has("chaos")) sceneState.chaos = true;
    const game = new BattleGame({
      seed: 1 + Math.floor(Math.random() * 100000),
      // Every visit starts somewhere new: a random land (unless ?theme=) at a random hour
      timeOfDay: Math.random(),
      viewW: renderer.width,
      viewH: renderer.height,
      budgets: budgetsFromQuality(quality),
      unattended: true,
      ...(theme in THEMES ? { feature: { level: { theme } } } : {}),
    });
    game.paintArt(renderer.atlas);
    if (params.has("finale")) game.at(3, (g) => startFinale(g));
    // The run's record: levels finished, the last few with their kills and times, and the best level on this device
    const intel = sceneState.intel;
    intel.best = readBest();
    let levelKills0 = 0;
    game.world.events.on("levelStart", (e) => {
      levelKills0 = game.stats.kills;
      if (e.no > intel.best) writeBest((intel.best = e.no));
    });
    game.world.events.on("levelEnd", (e) => {
      intel.cleared++;
      intel.log.unshift({ no: e.no, name: e.name, kills: game.stats.kills - levelKills0, time: e.time });
      if (intel.log.length > 5) intel.log.length = 5;
    });
    const frame = createFrame();

    /** The pointer (normalised -1..1) in world px, through the camera the last frame used. */
    const pointerWorld = () => {
      const v = game.frames.view;
      const sx = ((sceneState.pointer.x + 1) / 2) * renderer.width;
      const sy = ((1 - sceneState.pointer.y) / 2) * renderer.height;
      return { x: v.left + sx / v.zoom, y: v.top + sy / v.zoom };
    };

    let lastOverride = sceneState.override;
    let lastBurst = sceneState.burst;
    let holdT = 0;
    let strikeT = 0;
    let shown = false;

    const quiet = () => sceneState.captions === "watch" && !sceneState.watching;
    const held = () => sceneState.covered || sceneState.paused || (reduced && shown);

    /** Visitor input and page state, once per frame. */
    const steer = (dt: number) => {
      if (sceneState.zoom !== zoomed || sceneState.scaleK !== scaleK) {
        resize();
        game.resize(renderer.width, renderer.height);
        loop.invalidate();
      }
      if (sceneState.override !== lastOverride) {
        // A page change starts a new level behind the page transition
        lastOverride = sceneState.override;
        startLevel(game, game.level.no + 1, game.world.res(LEVEL).biome.name, false);
        loop.invalidate();
      }
      game.world.res(FLOW).endless = sceneState.endless;
      game.chaos = sceneState.chaos;
      game.overlays = !quiet();
      if (sceneState.burst !== lastBurst) {
        lastBurst = sceneState.burst;
        const p = pointerWorld();
        game.explode(p.x, p.y, { r: 22, power: 6 });
      }
      if (sceneState.press) {
        holdT += dt;
        if (holdT > 0.25 && (strikeT -= dt) <= 0) {
          strikeT = 0.08 + game.rng.fx.next() * 0.07;
          const p = pointerWorld();
          game.explode(p.x + (game.rng.fx.next() - 0.5) * 60, p.y + (game.rng.fx.next() - 0.5) * 30, { r: 16 });
        }
      } else holdT = 0;
    };

    /** The numbers the page reads back, after each frame. */
    const report = () => {
      const v = game.frames.view;
      sceneState.cam.x = Math.round(v.left);
      sceneState.cam.y = Math.round(v.top);
      sceneState.cam.z = scale;
      sceneState.kills = game.stats.kills;
      sceneState.booms = game.stats.booms;
      sceneState.level = game.level.no;
      sceneState.stage = game.level.name;
      sceneState.white = reduced ? 0 : game.screen.white;
      intel.wave = game.world.res(FLOW).waveName;
      intel.tier = tierOf(game.level.no).name;
      intel.levelKills = game.stats.kills - levelKills0;
      intel.hostiles = game.stats.enemies;
      intel.levelTime = game.level.t;
      intel.uptime = game.now;
      const sq = game.world.res(SQUAD);
      const { player, unit } = game.c;
      const { health } = game.core;
      sq.players.forEach((id, p) => {
        const i = indexOf(id);
        const s = sceneState.players[p];
        if (!s) return;
        s.score = player.score[i];
        s.hp = health.max[i] ? health.hp[i] / health.max[i] : 0;
        s.alive = !(unit.flags[i] & UNIT_DEAD);
      });
      sceneState.frames++;
      sceneState.ready = true;
    };

    let last = performance.now();
    // The frame governor, for the cap in force (the Wallpaper may set a lower one)
    let govMax = sceneState.maxFps || MAX_FPS;
    let governor = new FrameGovernor(govMax);
    const govern = (dt: number) => {
      const max = sceneState.maxFps || MAX_FPS;
      if (max !== govMax) governor = new FrameGovernor((govMax = max));
      // The frame's work on the CPU, or the GPU's time where the browser reports it and it's longer
      const gpu = renderer.stats.gpuMs ?? -1;
      governor.sample(Math.max(game.world.stats.frame.last, gpu), dt);
      game.detail = governor.detail;
      loop.maxFps = governor.cap;
    };
    const loop = new Loop(game.world, {
      maxFps: MAX_FPS,
      // Held (paused, covered, or reduced motion's one frame shown): time stands still and the loop sleeps, waking
      // to redraw after a resize and to take a zoom or a page change
      slowmo: () => (held() ? 0 : sceneState.speed),
      sleep: () => {
        if (!held()) return false;
        if (sceneState.zoom === zoomed && sceneState.scaleK === scaleK && sceneState.override === lastOverride)
          return true;
        loop.invalidate();
        return false;
      },
      render(alpha) {
        game.buildFrame(frame, alpha);
        // Off the spectator space the scene sits behind the page's copy: no text, bars, inset or
        // full-screen white over it, which would wash the copy out (and flash at the reader)
        if (quiet()) {
          frame.text.clear();
          const fx = frame.effects;
          fx.letterbox = 0;
          fx.inset = null;
          fx.white = Math.min(fx.white, QUIET_WHITE);
          fx.flash = Math.min(fx.flash, QUIET_WHITE);
          if (fx.silhouette) fx.silhouette = Math.min(fx.silhouette, QUIET_WHITE);
        }
        renderer.render(frame);
        shown = true;
      },
      onFrame() {
        const now = performance.now();
        const dt = Math.min(0.25, (now - last) / 1000);
        last = now;
        steer(dt);
        report();
        sceneState.velocity *= Math.exp(-dt * 3);
        govern(dt);
      },
    });
    loop.start();

    const onResize = () => {
      resize();
      game.resize(renderer.width, renderer.height);
      loop.invalidate();
    };
    window.addEventListener("resize", onResize);
    // Dragged to a screen with another pixel ratio (a 4K monitor beside a laptop): a resize may not fire, this does
    let ratio: MediaQueryList | null = null;
    const watchRatio = () => {
      ratio?.removeEventListener("change", onRatio);
      ratio =
        typeof window.matchMedia === "function"
          ? window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`)
          : null;
      ratio?.addEventListener("change", onRatio);
    };
    const onRatio = () => {
      onResize();
      watchRatio();
    };
    watchRatio();

    return () => {
      loop.stop();
      window.removeEventListener("resize", onResize);
      ratio?.removeEventListener("change", onRatio);
      game.dispose();
      // Its GPU programs, buffers and textures, freed rather than left to the next mount (StrictMode, hot reload)
      renderer.destroy();
    };
  }, []);

  return (
    <div className="pixel-stage" aria-hidden="true">
      <canvas ref={canvasRef} className="pixel-canvas" />
    </div>
  );
}
