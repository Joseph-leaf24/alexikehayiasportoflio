/** Engine 2: the generic engine (no React, no game content). Each area adds its own exports here. */

// core, frame loop, headless runs
export * from "./core";
export * from "./loop";
export * from "./governor";
export * from "./headless";

// destructible terrain (material ids and tables under `materials`, e.g. `materials.STONE`)
export * from "./terrain";
export * as materials from "./terrain/materials";

// renderer (WebGL2 with a Canvas 2D fallback), pixel font, debug overlay
export * from "./render";
