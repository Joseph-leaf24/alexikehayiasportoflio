import { useEffect, useState } from "react";
import { Pause, TriangleAlert, X } from "lucide-react";
import { setScenePaused } from "@/lib/store";

/** Seconds the warning stays up unless it's closed sooner. */
const SHOW_FOR = 12;

/**
 * A photosensitivity warning that pops up at the top of the page as the site loads, since the battle behind it
 * flashes (explosions, lightning, muzzle flashes). It goes by itself after a while, or with its close button or
 * Escape. Shown on every load.
 */
export default function FlashWarning() {
  const [state, setState] = useState<"shown" | "leaving" | "gone">("shown");
  const close = () => setState((s) => (s === "shown" ? "leaving" : s));
  useEffect(() => {
    if (state === "shown") {
      const id = window.setTimeout(close, SHOW_FOR * 1000);
      const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
      window.addEventListener("keydown", onKey);
      return () => {
        window.clearTimeout(id);
        window.removeEventListener("keydown", onKey);
      };
    }
    if (state === "leaving") {
      const id = window.setTimeout(() => setState("gone"), 300);
      return () => window.clearTimeout(id);
    }
  }, [state]);

  if (state === "gone") return null;
  return (
    <div className={state === "leaving" ? "flash-warning is-leaving" : "flash-warning"} role="alert">
      <TriangleAlert className="flash-warning__icon h-4 w-4" aria-hidden="true" />
      <p>
        <strong>Photosensitivity warning:</strong> the animated battle on this site has flashing lights and explosions.
        Pause it here, with the Pause button at the top, or with P.
      </p>
      <button
        type="button"
        className="flash-warning__pause"
        onClick={() => {
          setScenePaused(true);
          close();
        }}
      >
        <Pause className="h-3.5 w-3.5" aria-hidden="true" />
        Pause
      </button>
      <button type="button" onClick={close} aria-label="Close the warning">
        <X className="h-3.5 w-3.5" aria-hidden="true" />
      </button>
    </div>
  );
}
