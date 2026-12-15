import { useEffect, useRef, useState } from "react";
import type { PhotoLayer } from "./tableSurface";
import type { PointerEvent } from "react";
import { ballColors, sample } from "./model";
import type { Ball, Playback, Point, Shot, Table } from "./model";
import { wrapAngle } from "./model";

import {
  W,
  H,
  X,
  Y,
  feltW,
  feltH,
  toCanvas,
  tableSurface,
  highlightPocket,
} from "./tableSurface";

function circle(c: CanvasRenderingContext2D, x: number, y: number, r: number) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
}
function polygon(c: CanvasRenderingContext2D, points: Point[], color: string) {
  c.beginPath();
  points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.closePath();
  c.fillStyle = color;
  c.fill();
}
function path(
  c: CanvasRenderingContext2D,
  p: Point[],
  color: string,
  width: number,
  dash: number[] = [],
) {
  if (p.length < 2) return;
  c.beginPath();
  p.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.strokeStyle = color;
  c.lineWidth = width;
  c.setLineDash(dash);
  c.stroke();
  c.setLineDash([]);
}
function roundBox(
  c: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
  fill: string | CanvasGradient,
) {
  c.beginPath();
  c.roundRect(x, y, w, h, r);
  c.fillStyle = fill;
  c.fill();
}
function paintBall(
  c: CanvasRenderingContext2D,
  n: number,
  x: number,
  y: number,
  r: number,
  showNumber = true,
) {
  c.save();
  c.shadowColor = "#041611b0";
  c.shadowBlur = 4;
  c.shadowOffsetY = 3;
  circle(c, x, y, r);
  c.fillStyle = ballColors[n];
  c.fill();
  c.restore();
  c.save();
  circle(c, x, y, r);
  c.clip();
  if (n === 9) {
    c.fillStyle = "#f6ead3";
    c.fillRect(x - r, y - r, r * 2, r * 2);
    c.fillStyle = ballColors[n];
    c.fillRect(x - r, y - r * 0.61, r * 2, 1.22 * r);
  }
  const g = c.createRadialGradient(
    x - 0.32 * r,
    y - 0.38 * r,
    0,
    x + 0.08 * r,
    y + 0.1 * r,
    r * 1.1,
  );
  g.addColorStop(0, "#ffffff90");
  g.addColorStop(0.38, "#ffffff0d");
  g.addColorStop(0.82, "#00000012");
  g.addColorStop(1, "#00000068");
  c.fillStyle = g;
  c.fillRect(x - r, y - r, r * 2, r * 2);
  if (n && showNumber) {
    circle(c, x, y, r * 0.54);
    c.fillStyle = "#fcf5dd";
    c.fill();
    c.fillStyle = "#232720";
    c.font = "bold " + r * 0.92 + "px Georgia";
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillText(String(n), x, y + 0.8);
  }
  c.restore();
}
function photoMarker(
  c: CanvasRenderingContext2D, x: number, y: number, r: number,
  label: string, active: boolean, showNumber: boolean, pixel: number,
) {
  c.save();
  const color = active ? "#74ffed" : label ? "#ffffff" : "#ffd044";
  if (!label) c.setLineDash([5, 3]);
  circle(c, x, y, r + (active ? 3 : 1));
  c.lineWidth = 4 * Math.min(pixel, 1.5);
  c.strokeStyle = "#06271fbb";
  c.stroke();
  c.lineWidth = (active ? 2.6 : 1.6) * Math.min(pixel, 1.5);
  c.strokeStyle = color;
  c.stroke();
  c.setLineDash([]);
  if (active) {
    path(c, [[x-4,y],[x+4,y]], color, 1.5);
    path(c, [[x,y-4],[x,y+4]], color, 1.5);
  }
  if (showNumber) {
    const scale = Math.min(1.9, Math.max(1, pixel));
    const offset = r + 11 * scale;
    const top = y - offset < Y ? y + offset : y - offset;
    circle(c, x, top, 8 * scale);
    c.fillStyle = "#092e28";
    c.fill();
    c.fillStyle = color;
    c.font = "bold " + 11 * scale + "px sans-serif";
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillText(label === "0" ? "白" : label || "?", x, top + 0.5);
  }
  c.restore();
}

function tag(c: CanvasRenderingContext2D, x: number, y: number, text: string) {
  c.font = "500 12px sans-serif";
  const w = c.measureText(text).width + 14;
  x = Math.max(X, Math.min(X + feltW - w, x));
  y = Math.max(Y + 10, Math.min(Y + feltH - 16, y));
  roundBox(c, x, y - 10, w, 20, 5, "#153f33e8");
  c.fillStyle = "#e9efdb";
  c.textBaseline = "middle";
  c.textAlign = "left";
  c.fillText(text, x + 7, y + 0.5);
}
function overlay(
  c: CanvasRenderingContext2D,
  t: Table,
  balls: Ball[],
  s: Shot,
  pixel: number,
) {
  const pos = (x: number, y: number) => toCanvas(t, x, y);
  const end = s.end.find((b) => b.id === 0),
    n = s.next;
  if (n && end) {
    const start = pos(end.x, end.y),
      ghost = pos(...n.ghost);
    path(c, [start, ghost], "#ebcf7b", 1.9, [6, 7]);
    const target = s.end.find((b) => b.id === n.target);
    if (target && n.first !== n.target) {
      const first = s.end.find((b) => b.id === n.first);
      if (first)
        path(
          c,
          [pos(first.x, first.y), pos(target.x, target.y)],
          "#ebcf7bab",
          1.7,
          [5, 7],
        );
    }
    if (n.targetPath)
      path(
        c,
        n.targetPath.map(([x, y]) => pos(x, y)),
        "#ebcf7bab",
        1.7,
        [5, 7],
      );
  }
  for (const id of new Set([0, s.first, s.target])) {
    const samples = s.tracks[id];
    if (!samples) continue;
    const pts: Point[] = samples
      .filter((v) => !v[3])
      .map((v) => pos(v[1], v[2]));
    const entry = s.pocketEntries?.[id];
    if (entry) pts.push(pos(...entry));
    path(
      c,
      pts,
      id === 0 ? "#e1f3deaa" : "#f1f3dfde",
      id === 0 ? 1.8 : 2.4,
      id === 0 ? [5, 5] : [],
    );
  }
  if (s.pocket !== null) {
    highlightPocket(c, t, s.pocket, pixel);
  } else {
    const stop = s.end.find((b) => b.id === s.first)!;
    const [x, y] = pos(stop.x, stop.y);
    circle(c, x, y, (t.radius / t.length) * feltW + 2);
    c.strokeStyle = "#f1f3dfde";
    c.stroke();
    tag(c, x + 17, y + 18, s.first + " 号停点");
  }
  if (end) {
    const [x, y] = pos(end.x, end.y);
    circle(c, x, y, (t.radius / t.length) * feltW + 2);
    c.setLineDash([4, 3]);
    c.strokeStyle = "#f1d78d";
    c.lineWidth = 2;
    c.stroke();
    c.setLineDash([]);
    tag(c, x + 17, y + 18, "母球停点");
  }
  const first = balls.find((b) => b.id === s.first);
  if (first) {
    const [x, y] = pos(first.x, first.y);
    tag(c, x + 19, y - 20, "先碰 " + s.first + " 号");
  }
}

function playerAim(
  c: CanvasRenderingContext2D,
  table: Table,
  balls: Ball[],
  angle: number,
) {
  const cue = balls.find((b) => b.id === 0);
  if (!cue) return;
  const [x, y] = toCanvas(table, cue.x, cue.y),
    r = (table.radius * feltW) / table.length;
  const theta = (angle * Math.PI) / 180,
    dx = Math.cos(theta),
    dy = Math.sin(theta);
  // Clip the sight line at the first ball contact or the edge of the cloth.
  let distance = Math.min(
    Math.abs(dx) < 1e-10 ? Infinity : (dx > 0 ? X + feltW - x : X - x) / dx,
    Math.abs(dy) < 1e-10 ? Infinity : (dy > 0 ? Y + feltH - y : Y - y) / dy,
  );
  for (const ball of balls) {
    if (ball.id === 0) continue;
    const [bx, by] = toCanvas(table, ball.x, ball.y);
    const along = (bx - x) * dx + (by - y) * dy,
      across = (by - y) * dx - (bx - x) * dy;
    if (along > 0 && Math.abs(across) < 2 * r)
      distance = Math.min(
        distance,
        along - Math.sqrt(4 * r * r - across * across),
      );
  }
  c.save();
  c.beginPath();
  c.roundRect(11, 8, W - 22, H - 20, 25);
  c.clip();
  c.translate(x, y);
  c.rotate(theta);
  if (distance > r) {
    path(
      c,
      [
        [r, 0],
        [distance, 0],
      ],
      "#ffe8a0",
      2.2,
    );
    circle(c, distance, 0, 5);
    c.fillStyle = "#36513c";
    c.fill();
    c.strokeStyle = "#ffe8a0";
    c.lineWidth = 2;
    c.stroke();
  }
  polygon(
    c,
    [
      [-r - 8, -2],
      [-r - 118, -4.6],
      [-r - 118, 4.6],
      [-r - 8, 2],
    ],
    "#d7ad6e",
  );
  path(
    c,
    [
      [-r - 115, -1.7],
      [-r - 12, -0.7],
    ],
    "#f1d9a6",
    1.5,
  );
  c.fillStyle = "#f5edd6";
  c.fillRect(-r - 15, -2, 7, 4);
  c.fillStyle = "#70b6bd";
  c.fillRect(-r - 9, -2, 2, 4);
  c.restore();
}

type Props = {
  table: Table;
  balls: Ball[];
  shot?: Shot;
  playback?: Playback | null;
  aimAngle?: number;
  onAim?: (angle: number) => void;
  onPlaceCue?: (point: Point) => void;
  time?: number | null;
  headString?: boolean;
  photo?: PhotoLayer;
  reviewLabels?: string[];
  showNumbers?: boolean;
  onMove?: (balls: Ball[], movedId: number) => void;
};
export function TableView({
  table,
  balls,
  shot,
  playback,
  aimAngle,
  onAim,
  onPlaceCue,
  time = null,
  headString = false,
  photo,
  reviewLabels,
  showNumbers = true,
  onMove,
}: Props) {
  const [moving, setMoving] = useState<number | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null),
    background = useRef<{
      image: HTMLCanvasElement;
      table: Table;
      cssWidth: number;
      photo?: PhotoLayer;
    } | null>(null),
    gesture = useRef<
      | { pointerId: number; kind: "aim" }
      | { pointerId: number; kind: "cue" }
      | { pointerId: number; kind: "place"; ballId: number; offset: Point }
      | null
    >(null);
  useEffect(() => {
    const el = canvas.current!;
    function draw() {
      // Size the backing store at its settled layout size during dialog animation.
      const cssWidth = el.clientWidth;
      const scale = (cssWidth / W) * (window.devicePixelRatio || 1);
      if (scale <= 0) return;
      const w = Math.round(W * scale),
        h = Math.round(H * scale);
      if (el.width !== w || el.height !== h) {
        el.width = w;
        el.height = h;
      }
      if (
        !background.current ||
        background.current.table !== table ||
        background.current.photo !== photo ||
        background.current.cssWidth !== cssWidth ||
        background.current.image.width !== w ||
        background.current.image.height !== h
      ) {
        const bg = document.createElement("canvas");
        bg.width = w;
        bg.height = h;
        const c = bg.getContext("2d")!;
        c.scale(w / W, h / H);
        tableSurface(c, table, W / cssWidth, photo);
        background.current = { image: bg, table, cssWidth, photo };
      }
      const c = el.getContext("2d")!;
      c.setTransform(1, 0, 0, 1, 0, 0);
      c.clearRect(0, 0, w, h);
      c.drawImage(background.current.image, 0, 0);
      c.scale(w / W, h / H);
      if (headString && time === null) {
        const x = X + feltW / 4;
        path(
          c,
          [
            [x, Y],
            [x, Y + feltH],
          ],
          "#f6efd97a",
          1.5,
          [6, 6],
        );
        tag(c, x + 5, Y + 18, "开球线");
      }
      if (shot && time === null) {
        c.save();
        if (aimAngle !== undefined) c.globalAlpha = 0.44;
        overlay(c, table, balls, shot, W / cssWidth);
        c.restore();
      }
      if (aimAngle !== undefined && time === null)
        playerAim(c, table, balls, aimAngle);
      for (const b of balls) {
        const xy =
          playback && time !== null
            ? sample(playback.tracks[b.id], time)
            : [b.x, b.y];
        if (xy) {
          const [x, y] = toCanvas(table, xy[0], xy[1]);
          const r = (table.radius / table.length) * feltW;
          const label = reviewLabels?.[b.id] ?? String(b.id);
          if (photo || !label) {
            photoMarker(c, x, y, r, label, moving === b.id, showNumbers, W / cssWidth);
          } else {
            paintBall(c, Number(label), x, y, r, showNumbers);
          }
        }
      }
    }
    draw();
    const resize = new ResizeObserver(draw);
    resize.observe(el);
    return () => resize.disconnect();
  }, [table, balls, shot, playback, aimAngle, time, headString, photo, reviewLabels, showNumbers, moving]);
  function point(e: PointerEvent<HTMLCanvasElement>): Point {
    const box = e.currentTarget.getBoundingClientRect();
    return [
      ((((e.clientX - box.left) / box.width) * W - X) / feltW) * table.length,
      ((((e.clientY - box.top) / box.height) * H - Y) / feltH) * table.width,
    ];
  }
  function aimAt([x, y]: Point) {
    const cue = balls.find((b) => b.id === 0);
    if (cue && Math.hypot(y - cue.y, x - cue.x) > table.radius * 0.5)
      onAim?.(wrapAngle((Math.atan2(y - cue.y, x - cue.x) * 180) / Math.PI));
  }
  function down(e: PointerEvent<HTMLCanvasElement>) {
    if (gesture.current || !e.isPrimary || e.button !== 0) return;
    const pos = point(e);
    if (onPlaceCue) {
      gesture.current = { kind: "cue", pointerId: e.pointerId };
      onPlaceCue(pos);
    } else if (onAim) {
      gesture.current = { kind: "aim", pointerId: e.pointerId };
      aimAt(pos);
    } else {
      if (!onMove) return;
      const distance = (b: Ball) => Math.hypot(b.x - pos[0], b.y - pos[1]);
      const b = balls.reduce<Ball | undefined>(
        (near, ball) =>
          !near || distance(ball) < distance(near) ? ball : near,
        undefined,
      );
      const touchRadius =
        (20 * W * table.length) /
        (e.currentTarget.getBoundingClientRect().width * feltW);
      const hitRadius =
        e.pointerType === "touch"
          ? Math.max(touchRadius, table.radius * 1.55)
          : table.radius * 1.55;
      if (!b || distance(b) > hitRadius) return;
      setMoving(b.id);
      gesture.current = {
        kind: "place",
        pointerId: e.pointerId,
        ballId: b.id,
        offset: [b.x - pos[0], b.y - pos[1]],
      };
    }
    e.currentTarget.setPointerCapture(e.pointerId);
  }
  function move(e: PointerEvent<HTMLCanvasElement>) {
    const drag = gesture.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const pos = point(e);
    if (drag.kind === "cue") {
      onPlaceCue?.(pos);
      return;
    }
    if (drag.kind === "aim") {
      aimAt(pos);
      return;
    }
    if (!onMove) return;
    const [px, py] = pos,
      r = table.radius;
    const x = Math.min(table.length - r, Math.max(r, px + drag.offset[0])),
      y = Math.min(table.width - r, Math.max(r, py + drag.offset[1]));
    const current = balls.find((b) => b.id === drag.ballId);
    if (!current || Math.hypot(current.x - x, current.y - y) < 1e-8) return;
    if (
      balls.some(
        (b) =>
          b.id !== drag.ballId && Math.hypot(b.x - x, b.y - y) < 2 * r + 0.001,
      )
    )
      return;
    onMove(
      balls.map((b) => (b.id === drag.ballId ? { ...b, x, y } : b)),
      drag.ballId,
    );
  }
  function up(e: PointerEvent<HTMLCanvasElement>) {
    const drag = gesture.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    gesture.current = null;
    setMoving(null);
  }
  return (
    <canvas
      aria-label={
        onPlaceCue
          ? "俯视球桌，可点按或拖动摆放自由球"
          : onAim
            ? "俯视球桌，可点按或拖动瞄准线"
            : onMove
              ? "俯视球桌，可拖动母球和目标球"
              : "俯视球桌"
      }
      ref={canvas}
      className={
        "table-canvas " +
        (onAim ? "aimable" : onMove || onPlaceCue ? "editable" : "")
      }
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
      onLostPointerCapture={up}
    />
  );
}
