/**
 * Shared app state: a tiny reactive store for the UI (loader, HUD, menu) and a plain
 * mutable object the WebGL scene reads every frame.
 */
import { useSyncExternalStore } from "react";

/* ------------------------------------------------------------------ */
/* Reactive store                                                      */
/* ------------------------------------------------------------------ */

type Listener = () => void;

/** A minimal observable store: `set` merges a patch and notifies only if a value changed. */
export function createStore<T extends object>(initial: T) {
  let state = initial;
  const listeners = new Set<Listener>();
  return {
    get: () => state,
    set(patch: Partial<T>) {
      let changed = false;
      for (const k in patch) {
        if (!Object.is(state[k], patch[k])) {
          changed = true;
          break;
        }
      }
      if (!changed) return;
      state = { ...state, ...patch };
      listeners.forEach((l) => l());
    },
    subscribe(l: Listener) {
      listeners.add(l);
      return () => listeners.delete(l);
    },
  };
}

/** Subscribe a component to a slice of a store. */
export function useStore<T extends object, S>(store: ReturnType<typeof createStore<T>>, select: (s: T) => S): S {
  return useSyncExternalStore(
    store.subscribe,
    () => select(store.get()),
    () => select(store.get())
  );
}

/* ------------------------------------------------------------------ */
/* UI state                                                            */
/* ------------------------------------------------------------------ */

/** UI state for the loader, HUD and phone menu. */
export const ui = createStore({
  /** Loader finished and the page is revealed. */
  ready: false,
  /** Index and label shown in the HUD for the section or page currently in view. */
  sectionIndex: "00",
  sectionLabel: "INTRO",
  /** Mobile menu is open. */
  menuOpen: false,
});

/** Run `cb` once the loader has finished (immediately if it already has). */
export function onAppReady(cb: () => void): () => void {
  if (ui.get().ready) {
    cb();
    return () => {};
  }
  let done = false;
  const unsub = ui.subscribe(() => {
    if (!done && ui.get().ready) {
      done = true;
      unsub();
      cb();
    }
  });
  return () => {
    done = true;
    unsub();
  };
}

/* ------------------------------------------------------------------ */
/* WebGL scene state — mutable on purpose, read every frame            */
/* ------------------------------------------------------------------ */

/**
 * Formations the cubes morph between: one per home section (village → shatter → clusters →
 * network → bars → villageTop), plus "cube" for project pages and "lost" for the 404.
 */
export const LAYOUT_KEYS = ["village", "shatter", "clusters", "network", "bars", "villageTop", "cube", "lost"] as const;
export type LayoutKey = (typeof LAYOUT_KEYS)[number];
export const isLayoutKey = (s: string | undefined): s is LayoutKey =>
  (LAYOUT_KEYS as readonly string[]).includes(s ?? "");

/** Written by the pages and input handlers and read by the scene on every frame. Not reactive. */
export const sceneState = {
  /** Scroll positions where each home section becomes dominant. */
  stops: [] as { y: number; layout: LayoutKey }[],
  /** Set on the detail and 404 pages: the scene ignores scroll and holds this layout. */
  override: null as LayoutKey | null,
  /** Pointer in normalised device coords (-1..1); lastMove is performance.now() of the last mouse move. */
  pointer: { x: 0, y: 0, lastMove: -1e9 },
  /** Hold-to-shatter on the hero. */
  press: false,
  /** A page-wipe transition is running; very slow devices skip the hidden 3D frames meanwhile. */
  transition: false,
  /** A full-screen overlay such as the image viewer hides the scene, so there is no need to draw. */
  covered: false,
  /** performance.now() / 1000 of the last ripple pulse. */
  pulse: -100,
  /** Scroll velocity in px/s, written by the smooth-scroll driver and decayed by the scene. */
  velocity: 0,
  /** Scene has compiled and rendered its first frame. */
  ready: false,
  /** False if WebGL is unavailable — the site still works without it. */
  webgl: true,
  /** Number of cubes in the scene, shown by the loader and HUD. */
  blocks: 0,
  /** Hovered domain card, as an index into the clusters formation's anchors; -1 for none. */
  highlight: -1,
  /** Incremented on every click — the scene answers with a burst of ice dust. */
  burst: 0,
  /** Dominant formation and camera position, read by the HUD telemetry. */
  formation: "village" as LayoutKey,
  cam: { x: 0, y: 0, z: 0 },
};

/* ------------------------------------------------------------------ */
/* Navigation within this page load                                    */
/* ------------------------------------------------------------------ */

/**
 * Whether the visitor has moved within the site since the page loaded, through a page-transition
 * link or the browser's back and forward buttons. Until then the home page opens on the intro:
 * the router state and the saved scroll position describe moves within the site, but both
 * survive a reload.
 */
export const nav = { inApp: false };
// Registered at import, before the router's own listener, so it is set before the new route renders
if (typeof window !== "undefined") window.addEventListener("popstate", () => (nav.inApp = true));

/** Sends a ripple through the scene, e.g. on loader exit, page transitions, card hovers and tab changes. */
export const triggerPulse = () => {
  sceneState.pulse = performance.now() / 1000;
};
