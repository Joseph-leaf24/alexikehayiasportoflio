/** Numeric helpers shared by the engine core. */

/** Smallest power of two ≥ n, for n up to 2^30. */
export const nextPow2 = (n: number): number => (n <= 1 ? 1 : 2 ** (32 - Math.clz32(Math.ceil(n) - 1)));
