/**
 * The difficulty ramp: each level is a step harder than the one before, from Easy on the first to Extremely hard
 * from the seventh on. A tier scales how many enemies the spawner keeps in the fight (`k`) and how often vehicles and
 * aircraft arrive (`vehicles`); the level banner names it.
 */
export interface Tier {
  readonly name: string;
  readonly k: number;
  readonly vehicles: number;
}

export const TIERS: readonly Tier[] = [
  { name: "Easy", k: 0.55, vehicles: 0.55 },
  { name: "Normal", k: 0.75, vehicles: 0.75 },
  { name: "Hard", k: 0.92, vehicles: 0.95 },
  { name: "Very hard", k: 1.08, vehicles: 1.1 },
  { name: "Brutal", k: 1.25, vehicles: 1.25 },
  { name: "Extreme", k: 1.42, vehicles: 1.4 },
  { name: "Extremely hard", k: 1.6, vehicles: 1.6 },
];

/** The tier of level `no` (1-based): one step a level, then the last tier for good. */
export function tierOf(no: number): Tier {
  return TIERS[Math.max(0, Math.min(TIERS.length - 1, Math.floor(no) - 1))];
}
