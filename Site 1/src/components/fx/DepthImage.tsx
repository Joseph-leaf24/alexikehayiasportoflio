import { useEffect, useRef, useState, type CSSProperties } from "react";
import { cn } from "@/lib/utils";
import { usePointerTilt } from "@/lib/tilt";

interface Props {
  src: string;
  alt: string;
  /** "cover" crops to fill; "contain" keeps the whole picture and fills the space behind it */
  fit?: "cover" | "contain";
}

const PARTICLES = 5;

/**
 * A picture as a small parallax 3D scene under a HUD layer of grid, glint and particles; the
 * stage drifts and tilts toward the mouse. Cover-fit pictures get a sharpened focal region in
 * front; contain-fit ones float whole over a blurred copy. Animations pause while off screen.
 */
export default function DepthImage({ src, alt, fit = "cover" }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [live, setLive] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setLive(e.isIntersecting), { rootMargin: "80px 0px" });
    io.observe(el);
    return () => io.disconnect();
  }, []);

  const tilt = usePointerTilt(
    ref,
    (el, x, y) => {
      el.style.setProperty("--dx", `${(0.5 - y) * 10}deg`);
      el.style.setProperty("--dy", `${(x - 0.5) * 14}deg`);
    },
    (el) => {
      el.style.setProperty("--dx", "0deg");
      el.style.setProperty("--dy", "0deg");
    }
  );

  return (
    <div
      ref={ref}
      className={cn("depth", `depth--${fit}`)}
      data-live={live ? "" : undefined}
      onPointerMove={tilt.onPointerMove}
      onPointerLeave={tilt.onPointerLeave}
    >
      {fit === "contain" ? (
        <img className="depth__back" src={src} alt="" aria-hidden="true" loading="lazy" decoding="async" />
      ) : null}
      <div className="depth__stage">
        <div className="depth__drift">
          <img className="depth__mid" src={src} alt={alt} loading="lazy" decoding="async" />
          {fit === "cover" ? (
            <img className="depth__front" src={src} alt="" aria-hidden="true" loading="lazy" decoding="async" />
          ) : null}
          <span className="depth__grid" aria-hidden="true" />
          <span className="depth__glint" aria-hidden="true" />
          <span className="depth__particles" aria-hidden="true">
            {Array.from({ length: PARTICLES }, (_, i) => (
              <i key={i} style={{ "--i": i } as CSSProperties} />
            ))}
          </span>
        </div>
      </div>
    </div>
  );
}
