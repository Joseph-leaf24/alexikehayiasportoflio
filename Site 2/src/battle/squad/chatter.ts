/**
 * Squad chatter: short speech bubbles over the players' heads. Each one talks shop in quiet moments (the engineer
 * about pipelines, the scientist about overfitting, the agents player about tool calls), calls a kill streak or a
 * boss going down, shouts when a teammate falls, says so when running to help, thanks the medic after a revive, quips
 * on landing after a drop, and looks up when the sky goes strange. A bubble lasts a couple of seconds and follows
 * its speaker; each player waits long between lines, one bubble on screen at a time, so it's rare. Bubbles are page
 * overlays: they hide while the visitor reads the page (`game.overlays`), like the boss bar.
 *
 * System: squad.chatter (late). Pass: chatter 650 (screen space, under the popups).
 */
import { indexOf, measureText, type System } from "@/engine";
import type { BattleGame } from "../game/BattleGame";
import { MODE_CHUTE, UNIT_HIDDEN } from "../game/components";
import { TAG_BOSS } from "../game/defs";
import { makeCanvas } from "../art/sprites";
import type { RenderPass } from "../render/extract";
import { TEXT_LAYER } from "../render/layers";
import { SQUAD, SQUAD_SIZE } from "./squad";

/** What each player talks about, P1–P8: their role in the data lifecycle. */
export const QUIPS: readonly (readonly string[])[] = [
  ["PIPELINE SECURED", "SCHEMA ENFORCED!", "DATA LAKE AHEAD", "JOINING ON ENEMY_ID", "BACKFILLING THE TRENCH"],
  ["THAT'S AN OUTLIER!", "ENEMIES TRENDING DOWN", "P-VALUE: VERY LOW", "PLOT TWIST INCOMING", "PIVOT TABLE THAT!"],
  [
    "OVERFITTING DETECTED!",
    "GRADIENT DESCENDING!",
    "HYPOTHESIS: BOOM",
    "NULL HYPOTHESIS REJECTED",
    "TUNING HYPERPARAMS",
  ],
  ["SHIPPING TO PROD!", "DEPLOYING ORDNANCE", "ROLLBACK! ROLLBACK!", "LATENCY: ZERO", "IT WORKS ON MY MACHINE"],
  ["TARGET CLASSIFIED", "BOUNDING BOX LOCKED", "CONFIDENCE: 0.99", "I SEE YOU...", "SEGMENTING THE FIELD"],
  [
    "TOKENIZING THEM!",
    "ATTENTION IS ALL I NEED",
    "LOST IN TRANSLATION",
    "SAY HELLO TO MY EMBEDDING",
    "STOP WORDS: STOP!",
  ],
  ["FOR SCIENCE!", "CITATION NEEDED", "PEER REVIEW THIS!", "PUBLISH OR PERISH", "FURTHER RESEARCH NEEDED"],
  ["SPAWNING SUBAGENTS", "TOOL CALL: MINIGUN", "CONTEXT WINDOW CLEAR", "RETRYING WITH MORE AMMO", "AGENT LOOP ENGAGED"],
];

/** Lines for moments anyone can call; `{p}` is the teammate concerned. */
export const LINES = {
  streak: ["TRIPLE KILL!", "ON A ROLL!", "BATCH PROCESSED!", "LOSS GOING DOWN!", "CAN'T STOP ME!"],
  boss: ["BIG ONE DOWN!", "BOSS DEFEATED!", "AND STAY DOWN!", "GG!"],
  down: ["MEDIC!", "MAN DOWN!", "{p} IS DOWN!", "COVER ME!", "NOOO, {p}!"],
  going: ["I GOT YOU {p}!", "HANG ON {p}!", "COMING!", "STAY WITH ME!"],
  thanks: ["THANKS!", "BACK ONLINE", "REBOOTED!", "OWE YOU ONE", "GOOD AS NEW"],
  medic: ["UP YOU GET!", "PATCHED UP!", "YOU'RE GOOD!"],
  landed: ["MISS ME?", "BACK IN!", "HOT RELOAD!", "RESTORED FROM BACKUP"],
  start: ["LOCK AND LOAD!", "MOVE OUT!", "NEW DATASET, LET'S GO!", "SQUAD, ADVANCE!"],
  sky: ["WHOA, LOOK UP!", "WHO TURNED OFF THE SUN?", "IS THAT A GOOD SIGN?", "MAKE A WISH!"],
} as const;

/** Seconds a bubble shows; a player's wait before talking again; the least gap between any two lines. */
const LIFE = 2.6;
const OWN_GAP = 40;
const ANY_GAP = 12;
const MAX_BUBBLES = 1;
/** Bubble widths painted: from `BUBBLE_MIN` px in steps of 4. */
const BUBBLE_MIN = 12;
const BUBBLES = 34;
const BUBBLE_H = 14;

interface Bubble {
  p: number;
  text: string;
  t: number;
}

export class Chatter {
  readonly bubbles: Bubble[] = [];
  readonly cd = new Float32Array(SQUAD_SIZE);
  gap = 0;
  idleT = 6;
  /** The last three kill times per player, for streaks. */
  readonly kills: number[][] = Array.from({ length: SQUAD_SIZE }, () => []);
  /** The sky line was said for the current oddity. */
  skySaid = false;
}

/** A line from `list`, `{p}` filled in. */
function pick(game: BattleGame, list: readonly string[], mate = -1): string {
  const s = list[Math.floor(game.rng.sparkle.next() * list.length) % list.length];
  return s.replace("{p}", mate >= 0 ? `P${mate + 1}` : "HIM");
}

/** Player `p` says `text`, unless they spoke lately or the squad is busy talking (`force` skips both). */
export function say(c: Chatter, p: number, text: string, force = false): boolean {
  if (!force && (c.cd[p] > 0 || c.gap > 0)) return false;
  const own = c.bubbles.findIndex((b) => b.p === p);
  if (own >= 0) c.bubbles.splice(own, 1);
  if (c.bubbles.length >= MAX_BUBBLES) c.bubbles.shift();
  c.bubbles.push({ p, text, t: 0 });
  c.cd[p] = OWN_GAP;
  c.gap = ANY_GAP;
  return true;
}

/** The fighting players, nearest first to world x (or all, in order, with x NaN). */
function fighters(game: BattleGame, x = NaN): number[] {
  const sq = game.world.res(SQUAD);
  const out: number[] = [];
  for (let p = 0; p < sq.players.length; p++) {
    const id = sq.players[p];
    if (id !== undefined && game.fighting(id) && game.c.motor.mode[indexOf(id)] !== MODE_CHUTE) out.push(p);
  }
  if (!Number.isNaN(x)) {
    const px = game.core.pos.x;
    out.sort((a, b) => Math.abs(px[indexOf(sq.players[a])] - x) - Math.abs(px[indexOf(sq.players[b])] - x));
  }
  return out;
}

function chatterSystem(game: BattleGame, c: Chatter): System {
  return {
    name: "squad.chatter",
    phase: "late",
    run(_w, dt) {
      for (let p = 0; p < SQUAD_SIZE; p++) c.cd[p] = Math.max(0, c.cd[p] - dt);
      c.gap = Math.max(0, c.gap - dt);
      for (let k = c.bubbles.length - 1; k >= 0; k--) if ((c.bubbles[k].t += dt) >= LIFE) c.bubbles.splice(k, 1);
      // Something strange overhead: an eclipse coming on
      const odd = game.sky.dim > 0.4;
      if (odd && !c.skySaid) {
        const who = fighters(game);
        if (who.length > 0)
          c.skySaid = say(c, who[Math.floor(game.rng.sparkle.next() * who.length)], pick(game, LINES.sky), true);
      } else if (!odd) c.skySaid = false;
      // Shop talk in a quiet moment
      if ((c.idleT -= dt) > 0) return;
      c.idleT = (game.chaos ? 5 : 8) + game.rng.sparkle.next() * 7;
      const who = fighters(game);
      if (who.length === 0 || c.bubbles.length > 0) return;
      const p = who[Math.floor(game.rng.sparkle.next() * who.length)];
      say(c, p, pick(game, QUIPS[p]));
    },
  };
}

/** A speech bubble `w` px wide: dark glass, a light rim with its corners cut, a tail down to the speaker. */
function paintBubble(w: number): HTMLCanvasElement {
  const [cv, c] = makeCanvas(w, BUBBLE_H);
  const box = BUBBLE_H - 3;
  c.fillStyle = "rgba(14,16,28,0.88)";
  c.fillRect(1, 1, w - 2, box - 2);
  c.fillStyle = "rgba(232,228,220,0.95)";
  c.fillRect(1, 0, w - 2, 1);
  c.fillRect(1, box - 1, w - 2, 1);
  c.fillRect(0, 1, 1, box - 2);
  c.fillRect(w - 1, 1, 1, box - 2);
  // The tail, left of centre, with the rim gapped where it leaves the box
  const tx = (w >> 1) - 2;
  c.clearRect(tx, box - 1, 4, 1);
  c.fillStyle = "rgba(14,16,28,0.88)";
  c.fillRect(tx, box - 1, 4, 1);
  c.fillRect(tx + 1, box, 2, 1);
  c.fillStyle = "rgba(232,228,220,0.95)";
  c.fillRect(tx - 1, box - 1, 1, 1);
  c.fillRect(tx + 4, box - 1, 1, 1);
  c.fillRect(tx, box, 1, 1);
  c.fillRect(tx + 3, box, 1, 1);
  c.fillRect(tx + 1, box + 1, 2, 1);
  c.fillRect(tx + 2, box + 2, 1, 1);
  return cv;
}

/** The bubble pose that fits text `tw` px wide with 3 px of room each side. */
export function bubblePose(tw: number): number {
  return Math.max(0, Math.min(BUBBLES - 1, Math.ceil((tw + 6 - BUBBLE_MIN) / 4)));
}

function chatterPass(c: Chatter): RenderPass {
  let set = 0;
  return {
    name: "chatter",
    order: 650,
    draw(g, f, v) {
      if (!g.overlays) return;
      const sq = g.world.res(SQUAD);
      const { pos, prev } = g.core;
      const { unit } = g.c;
      set ||= g.art.index("fx.bubble");
      const W = v.w;
      const screen = (p: number) => {
        const id = sq.players[p];
        if (id === undefined) return null;
        const i = indexOf(id);
        if (unit.flags[i] & UNIT_HIDDEN) return null;
        const x = prev.x[i] + (pos.x[i] - prev.x[i]) * v.alpha;
        const y = prev.y[i] + (pos.y[i] - prev.y[i]) * v.alpha;
        return { x: (x - v.left) * v.zoom, y: (y - v.top) * v.zoom };
      };
      for (const b of c.bubbles) {
        const at = screen(b.p);
        if (!at) continue;
        const a = Math.round(255 * Math.max(0, Math.min(1, b.t / 0.12, (LIFE - b.t) / 0.3)));
        if (a <= 0) continue;
        const tw = measureText(b.text, 1);
        const pose = bubblePose(tw);
        const bw = BUBBLE_MIN + pose * 4;
        const tipY = Math.round(at.y - 24 * v.zoom);
        const x = Math.round(Math.max(bw / 2 + 2, Math.min(W - bw / 2 - 2, at.x)));
        if (tipY < BUBBLE_H || tipY > v.h + 4) continue;
        const frame = set > 0 ? g.art.frame(set, pose, 1) : -1;
        if (frame >= 0) f.overlay.push(frame, x, tipY, TEXT_LAYER.POPUPS - 1, 0, (0xffffff00 | a) >>> 0, 1, 0);
        f.text.push(b.text, x, tipY - 10, ((sq.colors[b.p] & 0xffffff00) | a) >>> 0, 1, 1, TEXT_LAYER.POPUPS);
      }
      // A medic at work: a green cross pulsing over the one they're getting up
      const blink = Math.floor(v.time * 4) & 1;
      for (let m = 0; m < SQUAD_SIZE; m++) {
        const p = sq.patient[m];
        if (p < 0 || sq.kneelT[m] <= 0 || !blink) continue;
        const at = screen(p);
        if (at) f.text.push("+", at.x, at.y - 14 * v.zoom, 0x70ff98ff, 1, 1, TEXT_LAYER.POPUPS);
      }
    },
  };
}

/** Install the chatter; returns what to call when a medic gets someone up. */
export function installChatter(game: BattleGame): (medic: number, patient: number) => void {
  const c = new Chatter();
  game.content.art.register("fx.bubble", {
    paint: () =>
      Array.from({ length: BUBBLES }, (_, k) => {
        const w = BUBBLE_MIN + k * 4;
        return { canvas: paintBubble(w), ox: w >> 1, oy: BUBBLE_H - 1 };
      }),
  });
  game.world.addSystem(chatterSystem(game, c));
  game.frames.add(chatterPass(c));
  const ev = game.world.events;
  ev.on("unitKilled", (e) => {
    const p = e.player;
    if (p < 0 || p >= SQUAD_SIZE) return;
    if ((game.content.units.get(e.def).tags ?? 0) & TAG_BOSS) {
      say(c, p, pick(game, LINES.boss), true);
      return;
    }
    const k = c.kills[p];
    k.push(game.now);
    if (k.length > 3) k.shift();
    if (k.length === 3 && game.now - k[0] < 2.5) {
      k.length = 0;
      say(c, p, pick(game, LINES.streak));
    }
  });
  ev.on("playerDown", (e) => {
    const sq = game.world.res(SQUAD);
    const id = sq.players[e.player];
    const x = id !== undefined ? game.core.pos.x[indexOf(id)] : NaN;
    const who = fighters(game, x);
    if (who.length > 0) say(c, who[0], pick(game, LINES.down, e.player));
  });
  ev.on("playerRespawned", (e) => {
    // Only a drop by parachute; a revive has its own lines
    const id = game.world.res(SQUAD).players[e.player];
    if (id === undefined || game.c.motor.mode[indexOf(id)] !== MODE_CHUTE) return;
    if (game.rng.sparkle.chance(0.3)) say(c, e.player, pick(game, LINES.landed));
  });
  ev.on("levelStart", (e) => {
    if (e.seamless) return;
    c.bubbles.length = 0;
    c.idleT = 9;
  });
  // A medic heading off says so; the patient thanks them once up
  let lastGoing = -1;
  game.world.addSystem({
    name: "squad.chatter.medics",
    phase: "late",
    every: 6,
    run() {
      const sq = game.world.res(SQUAD);
      for (let m = 0; m < SQUAD_SIZE; m++) {
        const p = sq.patient[m];
        if (p < 0 || sq.jobT[m] > 0.4 || lastGoing === m * 8 + p) continue;
        lastGoing = m * 8 + p;
        say(c, m, pick(game, LINES.going, p), true);
      }
    },
  });
  return (medic, patient) => {
    say(c, medic, pick(game, LINES.medic), true);
    game.at(0.9, () => say(c, patient, pick(game, LINES.thanks), true));
  };
}
