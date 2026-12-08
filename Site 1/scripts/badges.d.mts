/** Types for badges.mjs, for the tests that import it (the script itself is plain JS run by CI). */

export interface Badge {
  schemaVersion: 1;
  label: string;
  message: string;
  color: string;
}

export interface BadgeNumbers {
  passed?: number;
  failed?: number;
  coverage?: number;
  vulnerabilities?: number;
  lighthouse?: Record<string, number>;
}

export function scoreColor(score: number): string;
export function coverageColor(pct: number): string;
export function badge(label: string, message: string | number, color: string): Badge;
export function summariseUnit(
  results: { numPassedTests: number; numFailedTests: number },
  coverageSummary: { total: { statements: { pct: number } } }
): { passed: number; failed: number; coverage: number };
export function countVulnerabilities(audit: unknown): number | undefined;
export function summariseLighthouse(manifest: { summary?: Record<string, unknown> }[]): Record<string, number>;
export function buildBadges(numbers: BadgeNumbers): Record<string, Badge>;
