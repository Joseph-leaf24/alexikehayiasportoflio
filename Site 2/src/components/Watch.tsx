import { useEffect, useRef, useState } from "react";
import { sceneState } from "@/lib/store";
import SectionHead from "@/components/fx/SectionHead";

type Awake = "on" | "off" | "unsupported";

/**
 * Keep the screen from dimming and locking while `active`, through the Screen Wake Lock API where
 * the browser has one. The browser drops the lock whenever the tab is hidden, so it is taken again on
 * return. Returns whether the screen is being kept awake.
 */
function useWakeLock(active: boolean): Awake {
  const supported = typeof navigator !== "undefined" && "wakeLock" in navigator;
  const [state, setState] = useState<Awake>(supported ? "off" : "unsupported");
  useEffect(() => {
    if (!active || !supported) return;
    let lock: WakeLockSentinel | null = null;
    let done = false;
    const request = () => {
      if (done || document.visibilityState !== "visible" || (lock && !lock.released)) return;
      navigator.wakeLock.request("screen").then(
        (l) => {
          if (done) {
            l.release().catch(() => {});
            return;
          }
          lock = l;
          setState("on");
          l.addEventListener("release", () => {
            if (!done) setState("off");
          });
        },
        () => setState("off")
      );
    };
    request();
    document.addEventListener("visibilitychange", request);
    return () => {
      done = true;
      document.removeEventListener("visibilitychange", request);
      if (lock && !lock.released) lock.release().catch(() => {});
      setState("off");
    };
  }, [active, supported]);
  return state;
}

/**
 * The spectator space at the bottom of the page: open ground to leave the battle running in. While
 * it's in view the scene keeps its full frame rate, the screen is kept awake, the scene controls
 * appear, and the HUD fades with each end-of-level white-out.
 */
export default function Watch() {
  const stageRef = useRef<HTMLDivElement>(null);
  const [inView, setInView] = useState(false);
  useWakeLock(inView);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    // "In view" once the open ground reaches the top of the screen, so the footer above has scrolled away
    // before the run stats and the scene's captions come in
    const io = new IntersectionObserver(([e]) => setInView(e.isIntersecting), { rootMargin: "0px 0px -85% 0px" });
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    sceneState.watching = inView;
    window.dispatchEvent(new Event("scenewatch"));
    if (!inView) return;
    const root = document.documentElement;
    const tick = () => root.classList.toggle("is-whiteout", sceneState.white > 0.6);
    tick();
    const id = window.setInterval(tick, 250);
    return () => {
      window.clearInterval(id);
      sceneState.watching = false;
      window.dispatchEvent(new Event("scenewatch"));
      root.classList.remove("is-whiteout");
    };
  }, [inView]);

  return (
    <section
      id="watch"
      className="section section--watch"
      data-scene="watch"
      data-section="06|Watch"
      aria-labelledby="watch-title"
    >
      <div className="container-x">
        <SectionHead index="06" label="Watch" />
        <h2 id="watch-title" className="display-2">
          Watch the battle
        </h2>
        <p className="watch__text">
          The battle behind the page plays itself. Leave it running here: the controls at the bottom pause it, speed it
          up, zoom out or turn on Chaos.
        </p>
      </div>
      <div ref={stageRef} className="watch__stage" />
    </section>
  );
}
