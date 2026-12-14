import { useEffect, useRef } from "react";
import { fillFeature } from "../map/geometry";
import type { View } from "../map/mercator";
import type { MapData } from "../map/store";

interface Props {
  data: MapData;
  view: View;
  tilePx: number;
  /** Fly to a Mercator point (the minimap was clicked there). */
  onPick: (x: number, y: number) => void;
}

const W = 168;
const H = 132;

/**
 * A small overview of the world in the corner, the countries in pixel art, with a frame showing
 * what the big map is looking at; click it to go somewhere.
 */
export default function MiniMap({ data, view, tilePx, onPick }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const base = useRef<ImageData | null>(null);
  const box = data.meta.home ?? data.meta.bounds;
  // One Mercator unit in minimap pixels, fitting the home box
  const scale = Math.min(W / (box.x1 - box.x0), H / (box.y1 - box.y0));
  const ox = box.x0 - (W / scale - (box.x1 - box.x0)) / 2;
  const oy = box.y0 - (H / scale - (box.y1 - box.y0)) / 2;

  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    const layer = data.layer("countries", 0);
    if (!ctx || !layer) return;
    const land = new Uint8Array(W * H);
    const grid = { size: Math.max(W, H), scale, ox: ox * scale, oy: oy * scale };
    const buf = new Uint8Array(grid.size * grid.size);
    for (let f = 0; f < layer.attrs.length; f++) fillFeature(layer, f, grid, buf, 1);
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) land[j * W + i] = buf[j * grid.size + i];
    const img = ctx.createImageData(W, H);
    for (let p = 0; p < W * H; p++) {
      const coast = land[p] && (!land[p - 1] || !land[p + 1] || !land[p - W] || !land[p + W]);
      const c = land[p] ? (coast ? [72, 104, 58] : [98, 136, 72]) : [32, 58, 96];
      img.data.set([...c, 255], p * 4);
    }
    base.current = img;
  }, [data, scale, ox, oy]);

  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx || !base.current) return;
    ctx.putImageData(base.current, 0, 0);
    // The big map's view, as a frame
    const worldPx = tilePx * 2 ** view.zoom;
    const vw = (view.width / worldPx) * scale;
    const vh = (view.height / worldPx) * scale;
    const cx = (view.cx - ox) * scale;
    const cy = (view.cy - oy) * scale;
    const w = Math.max(3, vw);
    const h = Math.max(3, vh);
    ctx.strokeStyle = "#ffcc33";
    ctx.lineWidth = 1;
    ctx.strokeRect(Math.round(cx - w / 2) + 0.5, Math.round(cy - h / 2) + 0.5, Math.round(w), Math.round(h));
  });

  return (
    <canvas
      ref={ref}
      className="minimap"
      width={W}
      height={H}
      role="button"
      tabIndex={0}
      aria-label="Overview map: click to go there"
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onPick(
          ox + ((e.clientX - r.left) / r.width) * (W / scale),
          oy + ((e.clientY - r.top) / r.height) * (H / scale)
        );
      }}
    />
  );
}
