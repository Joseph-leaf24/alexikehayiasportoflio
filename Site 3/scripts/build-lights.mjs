/**
 * Rebuild only public/data/lights.bin, from the place files build-data.mjs already wrote (no
 * downloads): `node scripts/build-lights.mjs`. build-data.mjs writes the same file in its own run.
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import { buildLights } from "./lights.mjs";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "public", "data");
const meta = JSON.parse(fs.readFileSync(path.join(OUT, "meta.json"), "utf8"));
const dir = path.join(OUT, "places");
const places = [];
for (const f of fs.readdirSync(dir)) {
  if (!f.endsWith(".json")) continue;
  for (const [, x, y, pop] of JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"))) places.push({ x, y, pop });
}
const bytes = buildLights(places, meta.terrain);
fs.writeFileSync(path.join(OUT, "lights.bin"), zlib.deflateSync(bytes, { level: 9 }));
console.log(
  "lights    ",
  places.length,
  "places,",
  (fs.statSync(path.join(OUT, "lights.bin")).size / 1024).toFixed(0) + "k"
);
