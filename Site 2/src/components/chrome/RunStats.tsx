import { useEffect, useState } from "react";
import { sceneState } from "@/lib/store";

/** m:ss, or h:mm:ss past the hour. */
const clock = (s: number) => {
  const t = Math.max(0, Math.floor(s));
  const h = Math.floor(t / 3600),
    m = Math.floor((t % 3600) / 60),
    sec = String(t % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
};

/**
 * The run's statistics, shown with the scene controls while the spectator space is in view: the level and its
 * difficulty, the land, the wave, the level's clock and kills, the totals, the best level on this device and the
 * last few levels finished. Read from the scene's numbers twice a second.
 */
export default function RunStats() {
  const [watching, setWatching] = useState(sceneState.watching);
  const [, setTick] = useState(0);
  useEffect(() => {
    const on = () => setWatching(sceneState.watching);
    window.addEventListener("scenewatch", on);
    return () => window.removeEventListener("scenewatch", on);
  }, []);
  useEffect(() => {
    if (!watching) return;
    const id = window.setInterval(() => setTick((t) => t + 1), 500);
    return () => window.clearInterval(id);
  }, [watching]);

  if (!sceneState.canvas || !watching || !sceneState.ready) return null;
  const intel = sceneState.intel;
  const rows: [string, string][] = [
    ["Wave", intel.wave || "Finale"],
    ["Level time", clock(intel.levelTime)],
    ["Level kills", String(intel.levelKills)],
    ["Total kills", String(sceneState.kills)],
    ["Cleared", String(intel.cleared)],
    ["Best", `Level ${Math.max(intel.best, sceneState.level)}`],
    ["Running", clock(intel.uptime)],
  ];
  return (
    <aside className="run-stats" aria-label="Battle statistics">
      <p className="run-stats__level">
        Level {sceneState.level}
        {intel.tier && <span> · {intel.tier}</span>}
      </p>
      {sceneState.stage && <p className="run-stats__stage">{sceneState.stage}</p>}
      <dl className="run-stats__rows">
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      {intel.log.length > 0 && (
        <ol className="run-stats__log" aria-label="Last levels">
          {intel.log.slice(0, 3).map((l) => (
            <li key={l.no}>
              L{l.no} {l.name} · {l.kills} kills · {clock(l.time)}
            </li>
          ))}
        </ol>
      )}
    </aside>
  );
}
