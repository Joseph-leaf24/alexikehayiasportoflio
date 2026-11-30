import { render } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import BattleScene from "@/components/BattleScene";
import { WAVES } from "@/battle/flow";
import { sceneState } from "@/lib/store";
import { mockCanvas2d } from "./canvas-mock";
import { media } from "./setup";
import { advance, resetState, useAnimationTimers } from "./utils";

const REDUCED = "(prefers-reduced-motion: reduce)";

beforeEach(() => {
  resetState();
  sceneState.frames = 0;
  delete media[REDUCED];
  useAnimationTimers();
});

describe("the battle scene", () => {
  it("plays the battle behind the page by itself and reports back what it does", () => {
    mockCanvas2d();
    const { unmount } = render(<BattleScene />);
    advance(3000);
    expect(sceneState.ready).toBe(true);
    expect(sceneState.canvas).toBe(true);
    expect(sceneState.frames).toBeGreaterThan(30);
    expect(sceneState.level).toBe(1);
    expect(sceneState.stage).toBeTruthy();
    expect(WAVES.map((w) => w.name)).toContain(sceneState.intel.wave);
    expect(sceneState.intel.uptime).toBeGreaterThan(1);
    expect(sceneState.cam.z).toBeGreaterThan(0);
    expect(sceneState.players.every((p) => p.alive && p.hp > 0)).toBe(true);
    // The squad pushes on, and the camera with it
    const x = sceneState.cam.x;
    advance(8000);
    expect(sceneState.cam.x).toBeGreaterThan(x);
    // Unmounted, it stops drawing
    unmount();
    const frames = sceneState.frames;
    advance(1000);
    expect(sceneState.frames).toBe(frames);
  });

  it("a click calls in a blast, holding brings a barrage, and a page change starts the next level", () => {
    mockCanvas2d();
    render(<BattleScene />);
    advance(1000);
    const booms = sceneState.booms;
    sceneState.burst++;
    advance(200);
    expect(sceneState.booms).toBeGreaterThan(booms);
    const afterClick = sceneState.booms;
    sceneState.press = true;
    advance(1500);
    expect(sceneState.booms).toBeGreaterThan(afterClick + 3);
    sceneState.press = false;
    sceneState.override = "lost";
    advance(200);
    expect(sceneState.level).toBe(2);
  });

  it("pauses, changes speed, and zooms in steps, announcing each zoom", () => {
    mockCanvas2d();
    const zooms: { pct: number; canIn: boolean; canOut: boolean }[] = [];
    const onZoom = (e: Event) => zooms.push((e as CustomEvent).detail);
    window.addEventListener("scenezoom", onZoom);
    render(<BattleScene />);
    advance(500);
    expect(zooms[0]).toMatchObject({ pct: 100, canIn: false });
    sceneState.zoom = 1;
    advance(100);
    expect(zooms.at(-1)!.pct).toBeLessThan(100);
    expect(zooms.at(-1)!.canIn).toBe(true);
    sceneState.paused = true;
    advance(300);
    const frames = sceneState.frames;
    advance(1000);
    expect(sceneState.frames).toBe(frames);
    sceneState.paused = false;
    sceneState.speed = 4;
    const t = sceneState.intel.uptime;
    advance(1000);
    expect(sceneState.intel.uptime - t).toBeGreaterThan(3);
    window.removeEventListener("scenezoom", onZoom);
  });

  it("with ?finale, the finale comes a few seconds in; endless mode is passed on", () => {
    mockCanvas2d();
    window.history.replaceState({}, "", "/?finale");
    sceneState.endless = true;
    render(<BattleScene />);
    advance(1000);
    expect(sceneState.intel.wave).not.toBe("");
    advance(3000);
    // During a finale there's no wave
    expect(sceneState.intel.wave).toBe("");
  });

  it("with reduced motion it shows one still frame, with no white-out", () => {
    mockCanvas2d();
    media[REDUCED] = true;
    render(<BattleScene />);
    advance(2000);
    expect(sceneState.frames).toBe(1);
    expect(sceneState.white).toBe(0);
  });

  it("without any canvas it marks the page and draws nothing", () => {
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(() => null);
    render(<BattleScene />);
    advance(500);
    expect(sceneState.canvas).toBe(false);
    expect(sceneState.ready).toBe(true);
    expect(document.documentElement.classList.contains("no-canvas")).toBe(true);
  });
});
