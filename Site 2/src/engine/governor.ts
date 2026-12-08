/**
 * A frame-rate governor, so the scene holds its frame rate on any machine and at any resolution, up to 4K at 120 fps.
 * Each frame it's told how long the frame's work took (simulation ticks, building the frame and rendering it) and
 * keeps a rolling average against the budget for the frame cap it's aiming at, with some headroom left for the
 * browser. Frames running over turn a detail level down (0.25 to 1: fewer particles, lighter backdrop effects), and
 * at the lowest detail it lowers the cap a step (120, 90, 60, 45, 30). With plenty of room it raises the cap again
 * first, then the detail. It acts after a run of frames, never on one slow frame, and comes back up more slowly than
 * it goes down, so it doesn't flicker between settings.
 *
 * The rendering itself scales with the screen on its own: the scene draws at a fixed few hundred rows and one blit
 * scales it up, so a 4K screen costs the GPU little more than a small one.
 */

/** The frame caps it steps between, highest first. */
export const FPS_STEPS = [120, 90, 60, 45, 30] as const;
/** The share of a frame's budget the work may use before it counts as over, and under which it counts as room. */
const OVER = 0.8;
const ROOM = 0.5;
/** Seconds over before stepping down, and with room before stepping up. */
const DOWN_AFTER = 0.5;
const UP_AFTER = 3;
const DETAIL_DOWN = 0.15;
const DETAIL_UP = 0.1;
/** Weight of the newest frame in the rolling average. */
const EMA = 0.1;

export class FrameGovernor {
  /** How much detail to draw, minDetail..1. */
  detail = 1;
  /** The frame cap it's aiming at now. */
  cap: number;
  /** The rolling average of the frames' work, ms. */
  workMs = 0;
  private over = 0;
  private room = 0;
  private readonly steps: number[];

  constructor(
    readonly maxFps = 120,
    readonly minDetail = 0.25
  ) {
    this.steps = FPS_STEPS.filter((f) => f <= maxFps);
    if (this.steps.length === 0 || this.steps[0] !== maxFps) this.steps.unshift(maxFps);
    this.cap = this.steps[0];
  }

  /** The budget for a frame at `fps`, ms. */
  static budget(fps: number): number {
    return 1000 / fps;
  }

  /** One frame: its work in ms and the real seconds since the last. True when the detail or the cap changed. */
  sample(workMs: number, dt: number): boolean {
    if (!(workMs >= 0) || !(dt > 0)) return false;
    this.workMs = this.workMs === 0 ? workMs : this.workMs + (workMs - this.workMs) * EMA;
    const budget = FrameGovernor.budget(this.cap);
    if (this.workMs > budget * OVER) {
      this.over += dt;
      this.room = 0;
    } else if (this.workMs < budget * ROOM) {
      this.room += dt;
      this.over = 0;
    } else {
      this.over = Math.max(0, this.over - dt);
      this.room = Math.max(0, this.room - dt);
    }
    if (this.over >= DOWN_AFTER) {
      this.over = 0;
      return this.down();
    }
    if (this.room >= UP_AFTER) {
      this.room = 0;
      return this.up();
    }
    return false;
  }

  private down(): boolean {
    if (this.detail > this.minDetail) {
      this.detail = Math.max(this.minDetail, this.detail - DETAIL_DOWN);
      return true;
    }
    const k = this.steps.indexOf(this.cap);
    if (k >= 0 && k < this.steps.length - 1) {
      this.cap = this.steps[k + 1];
      return true;
    }
    return false;
  }

  private up(): boolean {
    // The higher cap only when the work would still have room in its smaller budget
    const k = this.steps.indexOf(this.cap);
    if (k > 0 && this.workMs < FrameGovernor.budget(this.steps[k - 1]) * ROOM) {
      this.cap = this.steps[k - 1];
      return true;
    }
    if (k <= 0 && this.detail < 1) {
      this.detail = Math.min(1, this.detail + DETAIL_UP);
      return true;
    }
    return false;
  }
}
