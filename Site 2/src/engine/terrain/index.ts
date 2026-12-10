/** The destructible cell terrain. Materials are re-exported as a namespace from the engine root (`materials`). */
export * from "./constants";
export { Terrain, type TerrainGenerator, type TerrainOptions } from "./grid";
export { type PhysicsConfig } from "./physics";
export { type StructureConfig } from "./structure";
export { FallingChunk } from "./falling";
export { createCarveResult, type CarveResult } from "./carve";
export { createRayHit, type RayHit } from "./query";
export { TerrainRng, hashCell } from "./random";
