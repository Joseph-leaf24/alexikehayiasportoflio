/**
 * The frame governor: it turns the detail down, then the frame cap, when frames run over their budget for a while,
 * and brings them back when there's room, the cap first; one slow frame does nothing.
 */
import { describe, expect, it } from "vitest";
import { FrameGovernor, FPS_STEPS } from "@/engine";

/** Feed `s` seconds of frames at `fps`, each taking `ms` of work. */
const run = (g: FrameGovernor, ms: number, s: number, fps = g.cap) => {
  for (let t = 0; t < s; t += 1 / fps) g.sample(ms, 1 / fps);
};

describe("the frame governor", () => {
  it("starts at full detail and the top cap, and holds them while frames fit", () => {
    const g = new FrameGovernor(120);
    expect([g.detail, g.cap]).toEqual([1, 120]);
    run(g, 3, 10);
    expect([g.detail, g.cap]).toEqual([1, 120]);
  });

  it("ignores one slow frame", () => {
    const g = new FrameGovernor(120);
    run(g, 3, 1);
    g.sample(40, 1 / 120);
    run(g, 3, 1);
    expect([g.detail, g.cap]).toEqual([1, 120]);
  });

  it("turns the detail down first, then the cap, step by step, and never below its floors", () => {
    const g = new FrameGovernor(120);
    run(g, 12, 2);
    expect(g.detail).toBeLessThan(1);
    expect(g.cap).toBe(120);
    run(g, 40, 30);
    expect(g.detail).toBe(g.minDetail);
    expect(g.cap).toBe(FPS_STEPS[FPS_STEPS.length - 1]);
  });

  it("comes back up with room to spare: the cap first, then the detail", () => {
    const g = new FrameGovernor(120);
    run(g, 40, 30);
    run(g, 2, 8);
    expect(g.cap).toBeGreaterThan(30);
    expect(g.detail).toBe(g.minDetail);
    run(g, 2, 60);
    expect([g.detail, g.cap]).toEqual([1, 120]);
  });

  it("keeps to a lower cap it's given (the Wallpaper's)", () => {
    const g = new FrameGovernor(60);
    expect(g.cap).toBe(60);
    run(g, 2, 30);
    expect(g.cap).toBe(60);
    run(g, 60, 30);
    expect(g.cap).toBe(30);
  });
});
