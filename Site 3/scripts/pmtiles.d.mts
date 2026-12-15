/** Types for pmtiles.mjs (a PMTiles v3 reader), for the tests. */
export function tileId(z: number, x: number, y: number): number;
export function parseDirectory(buf: Uint8Array): { id: number; offset: number; length: number; run: number }[];
export function openPmtiles(read: (offset: number, length: number) => Promise<Buffer>): Promise<{
  header: { minZoom: number; maxZoom: number; tileGzip: boolean };
  tile(z: number, x: number, y: number): Promise<Buffer | null>;
}>;
