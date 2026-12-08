import { useEffect, useRef, type PointerEvent, type RefObject } from "react";

/**
 * Mouse tilt for a card: `write` gets the pointer's position over the element as fractions of its box (0 to 1), at
 * most once a frame however fast pointer events come. The box is measured once as the pointer comes in (the tilt
 * written since would skew a fresh measurement) and again after the page scrolls under it. `reset` runs on leave.
 */
export function usePointerTilt<T extends HTMLElement>(
  ref: RefObject<T | null>,
  write: (el: T, x: number, y: number) => void,
  reset: (el: T) => void
) {
  const s = useRef({ rect: null as DOMRect | null, x: 0, y: 0, raf: 0 });

  useEffect(() => {
    const state = s.current;
    const stale = () => (state.rect = null);
    window.addEventListener("scroll", stale, { passive: true });
    return () => {
      window.removeEventListener("scroll", stale);
      cancelAnimationFrame(state.raf);
    };
  }, []);

  const onPointerMove = (e: PointerEvent<T>) => {
    const el = ref.current;
    if (!el || e.pointerType !== "mouse") return;
    const state = s.current;
    const r = (state.rect ??= el.getBoundingClientRect());
    state.x = r.width ? (e.clientX - r.left) / r.width : 0.5;
    state.y = r.height ? (e.clientY - r.top) / r.height : 0.5;
    // Not laid out yet: measure again next time rather than keep an empty box
    if (!r.width || !r.height) state.rect = null;
    if (state.raf) return;
    state.raf = requestAnimationFrame(() => {
      state.raf = 0;
      write(el, state.x, state.y);
    });
  };

  const onPointerLeave = () => {
    const el = ref.current;
    const state = s.current;
    cancelAnimationFrame(state.raf);
    state.raf = 0;
    state.rect = null;
    if (el) reset(el);
  };

  return { onPointerMove, onPointerLeave };
}
