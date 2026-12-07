/**
 * The boss bar (the old one, PixelScene.tsx:2604-2628): while a boss lives, its name at the top centre of the view
 * over a 120 × 4 px bar, red by its health on a dark ground, in a light 1 px border.
 *
 * Pass: bosses.bar (690, under the banners).
 */
import { indexOf, PARTICLE_EMISSIVE } from "@/engine";
import type { RenderPass } from "../../render/extract";
import { TEXT_LAYER } from "../../render/layers";
import { BOSS, liveBoss } from "./index";

const W = 120;
const H = 4;
const BORDER = 0xe8e4dcff;
const GROUND = 0x1a161eff;
const FILL = 0xff3b3bff;
const FILL_HI = 0xff8a7aff;

export function bossBarPass(): RenderPass {
  return {
    name: "bosses.bar",
    order: 690,
    draw(g, f, v) {
      const id = liveBoss(g);
      if (id === 0) return;
      const i = indexOf(id);
      const { hp, max } = g.core.health;
      const k = Math.max(0, Math.min(1, hp[i] / max[i]));
      const name = g.world.res(BOSS).name || g.unitDef(id).name;
      f.text.push(name.toUpperCase(), v.w / 2, 6, 0xffe8e0ff, 1, 1, TEXT_LAYER.BANNERS);
      // The bar in world pixels under the name, at the view's top centre
      const z = v.zoom;
      const x0 = Math.round((v.left + v.right) / 2 - W / 2),
        y0 = Math.round(v.top + 15 / z);
      const fill = Math.round(W * k);
      const p = f.particles;
      for (let x = -1; x <= W; x++) {
        p.push(x0 + x, y0 - 1, 1, BORDER, PARTICLE_EMISSIVE);
        p.push(x0 + x, y0 + H, 1, BORDER, PARTICLE_EMISSIVE);
      }
      for (let y = 0; y < H; y++) {
        p.push(x0 - 1, y0 + y, 1, BORDER, PARTICLE_EMISSIVE);
        p.push(x0 + W, y0 + y, 1, BORDER, PARTICLE_EMISSIVE);
        for (let x = 0; x < W; x++)
          p.push(x0 + x, y0 + y, 1, x < fill ? (y === 0 ? FILL_HI : FILL) : GROUND, PARTICLE_EMISSIVE);
      }
    },
  };
}
