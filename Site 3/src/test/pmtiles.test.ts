// @vitest-environment node
import { gzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { openPmtiles, tileId } from "../../scripts/pmtiles.mjs";

/** Unsigned varints, as PMTiles writes them. */
function varints(values: number[]) {
  const out: number[] = [];
  for (let v of values) {
    while (v >= 128) {
      out.push(v % 128 | 128);
      v = Math.floor(v / 128);
    }
    out.push(v);
  }
  return Buffer.from(out);
}

/** A directory: entries sorted by id; run 0 marks a leaf directory. */
function directory(entries: { id: number; offset: number; length: number; run: number }[]) {
  const ids = entries.map((e, i) => e.id - (i ? entries[i - 1].id : 0));
  return gzipSync(
    Buffer.concat([
      varints([entries.length]),
      varints(ids),
      varints(entries.map((e) => e.run)),
      varints(entries.map((e) => e.length)),
      varints(entries.map((e) => e.offset + 1)),
    ])
  );
}

/** A small archive: tiles in a leaf directory hung off the root, to read back. */
function archive(tiles: Map<number, Buffer>) {
  const ids = [...tiles.keys()].sort((a, b) => a - b);
  let offset = 0;
  const data: Buffer[] = [];
  const entries = ids.map((id) => {
    const t = tiles.get(id)!;
    data.push(t);
    const e = { id, offset, length: t.length, run: 1 };
    offset += t.length;
    return e;
  });
  const leaf = directory(entries);
  const root = directory([{ id: ids[0], offset: 0, length: leaf.length, run: 0 }]);
  const tileData = Buffer.concat(data);
  const h = Buffer.alloc(127);
  h.write("PMTiles", 0, "ascii");
  h[7] = 3;
  const rootOffset = 127;
  const leafOffset = rootOffset + root.length;
  const dataOffset = leafOffset + leaf.length;
  h.writeBigUInt64LE(BigInt(rootOffset), 8);
  h.writeBigUInt64LE(BigInt(root.length), 16);
  h.writeBigUInt64LE(BigInt(leafOffset), 40);
  h.writeBigUInt64LE(BigInt(leaf.length), 48);
  h.writeBigUInt64LE(BigInt(dataOffset), 56);
  h.writeBigUInt64LE(BigInt(tileData.length), 64);
  h[97] = 2;
  h[98] = 2;
  h[99] = 1;
  h[100] = 0;
  h[101] = 14;
  return { file: Buffer.concat([h, root, leaf, tileData]), leafOffset };
}

describe("PMTiles reader", () => {
  it("numbers tiles along the Hilbert curve, zoom by zoom", () => {
    expect(tileId(0, 0, 0)).toBe(0);
    expect([tileId(1, 0, 0), tileId(1, 0, 1), tileId(1, 1, 1), tileId(1, 1, 0)]).toEqual([1, 2, 3, 4]);
    expect(tileId(2, 0, 0)).toBe(5);
    // Every zoom-3 tile gets its own id, right after zooms 0 – 2
    const z3 = new Set<number>();
    for (let x = 0; x < 8; x++) for (let y = 0; y < 8; y++) z3.add(tileId(3, x, y));
    expect(Math.min(...z3)).toBe(21);
    expect(z3.size).toBe(64);
  });

  it("finds tiles through a leaf directory, and none where there is none", async () => {
    const tiles = new Map([
      [tileId(14, 8000, 5000), Buffer.from("first")],
      [tileId(14, 8001, 5000), Buffer.from("second tile")],
      [tileId(14, 9000, 6000), Buffer.from("third")],
    ]);
    const { file, leafOffset } = archive(tiles);
    const reads: number[] = [];
    const p = await openPmtiles(async (o, n) => {
      reads.push(o);
      return file.subarray(o, o + n);
    });
    expect(p.header.maxZoom).toBe(14);
    expect(String(await p.tile(14, 8001, 5000))).toBe("second tile");
    expect(String(await p.tile(14, 9000, 6000))).toBe("third");
    expect(await p.tile(14, 1, 1)).toBeNull();
    expect(await p.tile(15, 8000, 5000)).toBeNull();
    // The leaf directory is read once and kept
    expect(reads.filter((o) => o === leafOffset)).toHaveLength(1);
  });
});
