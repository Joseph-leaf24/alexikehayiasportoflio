import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";
import FlashWarning from "@/components/chrome/FlashWarning";
import RunStats from "@/components/chrome/RunStats";
import { sceneState } from "@/lib/store";
import { resetState, useAnimationTimers } from "./utils";

beforeEach(resetState);

describe("photosensitivity warning", () => {
  it("pops up on load, and goes when closed", () => {
    useAnimationTimers();
    render(<FlashWarning />);
    expect(screen.getByRole("alert").textContent).toMatch(/flashing lights/i);
    fireEvent.click(screen.getByRole("button", { name: "Close the warning" }));
    act(() => void vi.advanceTimersByTime(400));
    expect(screen.queryByRole("alert")).toBeNull();
    vi.useRealTimers();
  });

  it("goes by itself after a while, or on Escape", () => {
    useAnimationTimers();
    const { unmount } = render(<FlashWarning />);
    act(() => void vi.advanceTimersByTime(11_000));
    expect(screen.getByRole("alert")).toBeTruthy();
    act(() => void vi.advanceTimersByTime(1_500));
    // (then it fades out)
    act(() => void vi.advanceTimersByTime(400));
    expect(screen.queryByRole("alert")).toBeNull();
    unmount();
    render(<FlashWarning />);
    fireEvent.keyDown(window, { key: "Escape" });
    act(() => void vi.advanceTimersByTime(400));
    expect(screen.queryByRole("alert")).toBeNull();
    vi.useRealTimers();
  });
});

describe("battle statistics", () => {
  it("shows the level, its difficulty, the kills and the last levels while the spectator space is in view", () => {
    render(<RunStats />);
    expect(screen.queryByRole("complementary", { name: "Battle statistics" })).toBeNull();
    Object.assign(sceneState, { watching: true, ready: true, level: 4, stage: "Desert", kills: 120 });
    Object.assign(sceneState.intel, { tier: "Hard", levelKills: 17, cleared: 3, best: 6 });
    sceneState.intel.log.push({ no: 3, name: "Jungle", kills: 40, time: 312 });
    act(() => void window.dispatchEvent(new Event("scenewatch")));
    const panel = screen.getByRole("complementary", { name: "Battle statistics" });
    expect(panel.textContent).toMatch(/Level 4 · Hard/);
    expect(panel.textContent).toMatch(/Desert/);
    expect(panel.textContent).toMatch(/Level kills17/);
    expect(panel.textContent).toMatch(/Total kills120/);
    expect(panel.textContent).toMatch(/Cleared3/);
    expect(panel.textContent).toMatch(/BestLevel 6/);
    expect(panel.textContent).toMatch(/L3 Jungle · 40 kills · 5:12/);
  });
});
