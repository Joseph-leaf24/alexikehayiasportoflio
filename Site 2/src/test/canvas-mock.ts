import { vi } from "vitest";

/** What the recording canvases drew, across all of them. */
export interface CanvasRecord {
  /** Every drawing call (fills, strokes, images, paths…). */
  calls: number;
  /** Calls by method name. */
  byName: Map<string, number>;
}

/** Methods that return something the painters read back. */
const RETURNS: Record<string, (...args: number[]) => unknown> = {
  getImageData: (_x, _y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w * h * 4)) }),
  createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w * h * 4)) }),
  measureText: () => ({ width: 8, actualBoundingBoxAscent: 6, actualBoundingBoxDescent: 2 }),
  createLinearGradient: () => ({ addColorStop() {} }),
  createRadialGradient: () => ({ addColorStop() {} }),
  createConicGradient: () => ({ addColorStop() {} }),
  createPattern: () => ({ setTransform() {} }),
  getTransform: () => ({ a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 }),
  getLineDash: () => [],
  isPointInPath: () => false,
  isPointInStroke: () => false,
};

/** A 2D context that accepts every call and records it, for jsdom, which has no canvas drawing. */
function recordingContext(canvas: HTMLCanvasElement, record: CanvasRecord): CanvasRenderingContext2D {
  const state: Record<string | symbol, unknown> = {
    canvas,
    globalAlpha: 1,
    globalCompositeOperation: "source-over",
    fillStyle: "#000000",
    strokeStyle: "#000000",
    lineWidth: 1,
    font: "10px sans-serif",
    textAlign: "start",
    textBaseline: "alphabetic",
    imageSmoothingEnabled: true,
    filter: "none",
    shadowBlur: 0,
    shadowColor: "transparent",
  };
  return new Proxy(state, {
    get(target, key) {
      if (key in target) return target[key];
      if (typeof key === "string" && key in RETURNS) return RETURNS[key];
      return (..._args: unknown[]) => {
        record.calls++;
        const name = String(key);
        record.byName.set(name, (record.byName.get(name) ?? 0) + 1);
      };
    },
    set(target, key, value) {
      target[key] = value;
      return true;
    },
  }) as unknown as CanvasRenderingContext2D;
}

/** Give every canvas a recording 2D context (and no WebGL, so renderers fall back to Canvas 2D). */
export function mockCanvas2d(): CanvasRecord {
  const record: CanvasRecord = { calls: 0, byName: new Map() };
  const contexts = new WeakMap<HTMLCanvasElement, CanvasRenderingContext2D>();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function (
    this: HTMLCanvasElement,
    type: string
  ) {
    if (type !== "2d") return null;
    let ctx = contexts.get(this);
    if (!ctx) contexts.set(this, (ctx = recordingContext(this, record)));
    return ctx;
  } as unknown as typeof HTMLCanvasElement.prototype.getContext);
  return record;
}
