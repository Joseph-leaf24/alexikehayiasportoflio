/**
 * The boss intro: black bars ease in from the top and bottom over 0.35 s to 12% of the view's height each (the
 * renderer draws them from `screen.letterbox`), hold 2.6 s and ease out over 0.35 s, with "WARNING" in red, beating
 * like a heart, over the boss's name in large white text outlined in red. The battle slows to 0.6× for its first
 * 0.8 s.
 *
 * System: fx.letterbox (effects). Pass: letterbox.title (700).
 */
import { resource } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import type { RenderPass } from "./extract";
import { TEXT_LAYER } from "./layers";

const IN = 0.35;
const HOLD = 2.6;
const OUT = 0.35;
export const LETTERBOX_TIME = IN + HOLD + OUT;
const SLOW = 0.6;
const SLOW_TIME = 0.8;
const RED = 0xff3b3b00;

export class Letterbox {
  /** When it started (`game.now`), or −1. */
  start = -1;
  title = "";
  /** A small line in the bottom bar (the director's "DIRECTOR CAM"), or "". */
  caption = "";
}

export const LETTERBOX = resource<Letterbox>("fx.letterbox");

/** Start the letterbox now, with `title` (a boss's name) in it, and `caption` small in the bottom bar. */
export function letterbox(game: BattleGame, title = "", caption = ""): void {
  const lb = game.world.tryRes(LETTERBOX);
  if (!lb) return;
  lb.start = game.now;
  lb.title = title.toUpperCase();
  lb.caption = caption.toUpperCase();
  game.world.time.slowmo = SLOW;
}

/** How far in the bars are at `t` seconds since the start, 0..1, eased. */
export function letterboxAt(t: number): number {
  if (t < 0 || t >= LETTERBOX_TIME) return 0;
  const u = t < IN ? t / IN : t < IN + HOLD ? 1 : (LETTERBOX_TIME - t) / OUT;
  return u * u * (3 - 2 * u);
}

/** A heartbeat: two quick beats, then a rest, every 0.8 s; 0..1. */
function heartbeat(t: number): number {
  const p = t % 0.8;
  const beat = (c: number) => Math.max(0, 1 - Math.abs(p - c) / 0.08);
  return Math.max(beat(0.08), 0.7 * beat(0.28));
}

function titlePass(): RenderPass {
  return {
    name: "letterbox.title",
    order: 700,
    draw(g, f, v) {
      const lb = g.world.tryRes(LETTERBOX);
      if (!lb || lb.start < 0 || (!lb.title && !lb.caption)) return;
      const k = letterboxAt(v.time - lb.start);
      if (k <= 0) return;
      const a = Math.round(k * 255);
      if (!lb.title) {
        // The director's caption, with a blinking red "recording" dot, in the bottom bar
        const y = Math.round(v.h * (1 - 0.06 * k)) - 3;
        if (Math.floor((v.time - lb.start) * 2) % 2 === 0)
          f.text.push("REC", 10, y, (RED | a) >>> 0, 1, 0, TEXT_LAYER.BANNERS);
        f.text.push(lb.caption, 30, y, (0xffffff00 | a) >>> 0, 1, 0, TEXT_LAYER.BANNERS);
        return;
      }
      const cx = v.w / 2,
        cy = Math.round(v.h * 0.32);
      const pulse = 0.55 + 0.45 * heartbeat(v.time - lb.start);
      f.text.push("WARNING", cx, cy - 14, (RED | Math.round(a * pulse)) >>> 0, 1, 1, TEXT_LAYER.BANNERS);
      // The name, large: a red outline (the text pushed a pixel each way), white over it
      for (const [dx, dy] of [
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
      ])
        f.text.push(lb.title, cx + dx, cy + dy, (RED | a) >>> 0, 2, 1, TEXT_LAYER.BANNERS);
      f.text.push(lb.title, cx, cy, (0xffffff00 | a) >>> 0, 2, 1, TEXT_LAYER.BANNERS);
    },
  };
}

export function installLetterbox(game: BattleGame): void {
  const lb = game.world.setRes(LETTERBOX, new Letterbox());
  game.world.addSystem({
    name: "fx.letterbox",
    phase: "effects",
    run(w) {
      if (lb.start < 0) return;
      const t = game.now - lb.start;
      if (t >= SLOW_TIME && w.time.slowmo === SLOW) w.time.slowmo = 1;
      const k = letterboxAt(t);
      game.screen.letterbox = game.screen.letterboxTarget = k;
      if (t >= LETTERBOX_TIME) lb.start = -1;
    },
  });
  game.world.events.on("levelStart", () => {
    if (lb.start >= 0 && game.world.time.slowmo === SLOW) game.world.time.slowmo = 1;
    lb.start = -1;
    game.screen.letterbox = game.screen.letterboxTarget = 0;
  });
  game.frames.add(titlePass());
}
