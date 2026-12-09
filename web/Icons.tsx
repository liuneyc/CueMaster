import { useLayoutEffect, useRef } from "react";
const paths = {
  aim: "M12 2v4 M12 18v4 M2 12h4 M18 12h4 M19 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  route: "M4 19l5-6 4 2 7-10 M14 5h6v6",
  play: "M7 4l13 8-13 8z",
  fast: "M3 5l9 7-9 7z M12 5l9 7-9 7z",
  reset: "M4 10a8 8 0 1 1 0 5 M4 4v6h6",
  adjust:
    "M3 7h8m5 0h5 M3 17h3m5 0h10 M15 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0 M11 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0",
  table: "M3 5h18v14H3z M6 8h12v8H6z",
  ledger: "M5 3h14v18H5z M8 8h8 M8 12h8 M8 16h4",
  chevron: "M8 10l4 4 4-4",
  arrow: "M4 12h16 M14 6l6 6-6 6",
  lamp: "M9 17c0-3-3-3-3-7a6 6 0 1 1 12 0c0 4-3 4-3 7z M9 20h6",
  pointer: "M4 3l14 9-7 1-3 7z",
  book: "M2 5c4-1 7 0 10 2 3-2 6-3 10-2v14c-4-1-7 0-10 2-3-2-6-3-10-2z M12 7v14",
  close: "M6 6l12 12 M18 6L6 18",
  check: "M4 12l5 5L20 6",
  layers: "M2 9l10-6 10 6-10 6z M3 14l9 5 9-5",
  flag: "M5 21V4l7-1 7 3v9l-7-3-7 1",
  stop: "M6 6h12v12H6z",
};
export function Icon({
  name,
  size = 18,
}: {
  name: keyof typeof paths;
  size?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const el = ref.current!,
      ctx = el.getContext("2d")!;
    el.width = el.height = size * 2;
    ctx.scale(size / 12, size / 12);
    ctx.strokeStyle = getComputedStyle(el).color;
    ctx.lineWidth = 1.6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke(new Path2D(paths[name]));
  });
  return (
    <canvas
      aria-hidden="true"
      ref={ref}
      style={{ width: size, height: size, flexShrink: 0 }}
    />
  );
}
