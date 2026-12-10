import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import SearchBox from "../components/SearchBox";
import type { Result } from "../map/search";

const results: Result[] = [
  { type: "place", place: { name: "Brugge", x: 0.5, y: 0.3, pop: 118509, kind: 2, minZoom: 5, cc: "BE" } },
  { type: "place", place: { name: "Brüggen", x: 0.5, y: 0.3, pop: 16105, kind: 1, minZoom: 8, cc: "DE" } },
];

describe("<SearchBox>", () => {
  it("lists matches and picks one with the keyboard", async () => {
    vi.useFakeTimers();
    const query = vi.fn(async () => results);
    const onPick = vi.fn();
    render(<SearchBox search={{ query }} onPick={onPick} />);
    const input = screen.getByRole("combobox", { name: "Search places" });
    fireEvent.change(input, { target: { value: "Brug" } });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(query).toHaveBeenCalledWith("Brug");
    const options = screen.getAllByRole("option");
    expect(options).toHaveLength(2);
    expect(options[1]).toHaveTextContent("Town, DE · 16,105 people");
    fireEvent.keyDown(input, { key: "ArrowDown" });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onPick).toHaveBeenCalledWith(results[1]);
    expect(input).toHaveValue("Brüggen");
    vi.useRealTimers();
  });

  it("shows nothing for an empty query", async () => {
    const query = vi.fn(async () => results);
    render(<SearchBox search={{ query }} onPick={() => {}} />);
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "  " } });
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(query).not.toHaveBeenCalled();
  });
});
