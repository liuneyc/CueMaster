import type { Cushion, CushionJaw, Point, Table } from "./model";

// The viewport leaves room outside the playing area for the deep side pockets.
export const W = 1040,
  H = 600,
  X = 60,
  Y = 70,
  feltW = 920,
  feltH = 460;
export const toCanvas = (t: Table, x: number, y: number): Point => [
  X + (x * feltW) / t.length,
  Y + (y * feltH) / t.width,
];

type Context = CanvasRenderingContext2D;

function stroke(
  c: Context,
  shape: Path2D,
  color: string | CanvasGradient,
  width: number,
) {
  c.strokeStyle = color;
  c.lineWidth = width;
  c.stroke(shape);
}

function frame(c: Context, pixel: number) {
  const body = new Path2D();
  body.roundRect(10, 4, W - 20, H - 8, 36);
  const wood = c.createLinearGradient(0, 0, 80, H);
  wood.addColorStop(0, "#86654a");
  wood.addColorStop(0.1, "#5c4331");
  wood.addColorStop(0.7, "#493528");
  wood.addColorStop(0.95, "#73533b");
  wood.addColorStop(1, "#4e392b");
  c.fillStyle = wood;
  c.fill(body);
  stroke(c, body, "#1c241d", Math.max(4, pixel * 1.5));
  c.save();
  c.clip(body);
  for (let i = 0; i < 80; i++) {
    const y = 9 + i * 7.7;
    c.beginPath();
    c.moveTo(10, y);
    c.bezierCurveTo(340, y + Math.sin(i) * 4, 710, y - 3, W - 10, y + 1);
    c.strokeStyle = i % 2 ? "#e9c79610" : "#1d110e16";
    c.lineWidth = 1;
    c.stroke();
  }
  // Brushed brass follows the deck at the six mouths. The cloth and rails
  // overlap the inboard edge of each casting.
  for (const bottom of [false, true]) {
    c.save();
    if (bottom) {
      c.translate(0, H);
      c.scale(1, -1);
    }
    for (const [left, width, height] of [
      [4, 86, 100],
      [W / 2 - 42, 84, 52],
      [W - 90, 86, 100],
    ]) {
      const cap = new Path2D();
      cap.roundRect(left, -10, width, height + 10, 7);
      const brass = c.createLinearGradient(
        left,
        bottom ? height : 0,
        left + width,
        bottom ? 0 : height,
      );
      brass.addColorStop(0, "#e2d5b1");
      brass.addColorStop(0.23, "#b3a17b");
      brass.addColorStop(0.52, "#cbb991");
      brass.addColorStop(1, "#847659");
      stroke(c, cap, "#362e25", 3);
      c.fillStyle = brass;
      c.fill(cap);
    }
    c.restore();
  }
  stroke(c, body, "#dfc99d8a", Math.max(3, 1.8 * pixel));
  c.restore();
}

function cloth(c: Context, t: Table) {
  // The six backs outline the slate under the cloth, including its corner cuts.
  const bed = new Path2D();
  t.cushions.forEach(({ start, end }, i) => {
    const a = toCanvas(t, ...start.back);
    if (i === 0) bed.moveTo(...a);
    else bed.lineTo(...a);
    bed.lineTo(...toCanvas(t, ...end.back));
  });
  bed.closePath();
  const felt = c.createRadialGradient(420, 190, 4, 510, 305, 575);
  felt.addColorStop(0, "#308568");
  felt.addColorStop(0.62, "#25735b");
  felt.addColorStop(1, "#1e6048");
  c.fillStyle = felt;
  c.fill(bed);
  c.save();
  c.clip(bed);
  let seed = 8129;
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < 29000; i++) {
    c.fillStyle = i % 2 ? "#e8eadc0b" : "#05291d13";
    c.fillRect(
      X - 24 + rand() * (feltW + 48),
      Y - 24 + rand() * (feltH + 48),
      1.3,
      1,
    );
  }
  c.restore();
}

function pocketJaws(t: Table, id: string): [CushionJaw, CushionJaw] {
  const i = t.cushions.findIndex((rail) => rail.startPocket === id);
  const previous = t.cushions[(i + t.cushions.length - 1) % t.cushions.length];
  return [previous.end, t.cushions[i].start];
}

function pocketRim(t: Table, id: string, inset: number) {
  const [x, y] = toCanvas(t, ...t.pockets[id]);
  const [first, last] = pocketJaws(t, id);
  const bearing = (p: Point) => {
    const [px, py] = toCanvas(t, ...p);
    return Math.atan2(py - y, px - x);
  };
  // The arc between consecutive jaw backs runs around the rear of the well.
  const rim = new Path2D();
  rim.arc(
    x,
    y,
    (t.pocketRadii[id] * feltW) / t.length - inset,
    bearing(first.back),
    bearing(last.back),
  );
  return rim;
}

export function highlightPocket(
  c: Context,
  t: Table,
  id: string,
  pixel: number,
) {
  c.save();
  c.lineCap = "round";
  stroke(c, pocketRim(t, id, 2.5), "#ffdc84", Math.max(3, 1.65 * pixel));
  c.restore();
}

function pocket(c: Context, t: Table, id: string, pixel: number) {
  const [x, y] = toCanvas(t, ...t.pockets[id]);
  const r = (t.pocketRadii[id] * feltW) / t.length;
  const [a, b] = pocketJaws(t, id);
  const [mx, my] = toCanvas(
    t,
    (a.nose[0] + b.nose[0]) / 2,
    (a.nose[1] + b.nose[1]) / 2,
  );
  const length = Math.hypot(mx - x, my - y);
  const nx = (mx - x) / length,
    ny = (my - y) / length;
  // The cloth shelf slopes into the well between the two real jaw faces.
  const shelf = c.createLinearGradient(x, y, mx, my);
  shelf.addColorStop(0.45, "#0b241fee");
  shelf.addColorStop(1, "#0b241f00");
  c.beginPath();
  c.moveTo(...toCanvas(t, ...a.nose));
  for (const p of [a.tip, a.back, t.pockets[id], b.back, b.tip, b.nose])
    c.lineTo(...toCanvas(t, ...p));
  c.closePath();
  c.fillStyle = shelf;
  c.fill();

  c.save();
  c.beginPath();
  c.arc(x, y, r, 0, 2 * Math.PI);
  c.clip();
  const leather = c.createLinearGradient(
    x - nx * r,
    y - ny * r,
    x + nx * r,
    y + ny * r,
  );
  leather.addColorStop(0, "#584c3d");
  leather.addColorStop(0.25, "#37332b");
  leather.addColorStop(1, "#1c2821");
  c.fillStyle = leather;
  c.fill();
  const deepX = x + nx * r * 0.22,
    deepY = y + ny * r * 0.22;
  const well = c.createRadialGradient(
    deepX,
    deepY,
    r * 0.2,
    deepX,
    deepY,
    r * 0.96,
  );
  well.addColorStop(0, "#090f0e");
  well.addColorStop(0.73, "#101917");
  well.addColorStop(0.9, "#18211e");
  well.addColorStop(1, "#252b24");
  c.beginPath();
  c.arc(deepX, deepY, r * 0.96, 0, 2 * Math.PI);
  c.fillStyle = well;
  c.fill();
  c.restore();
  const liner = c.createLinearGradient(x - r, y - r, x + r, y + r);
  liner.addColorStop(0, "#453b2e");
  liner.addColorStop(0.55, "#625340");
  liner.addColorStop(1, "#796851");
  stroke(c, pocketRim(t, id, 1), liner, Math.max(5, 1.6 * pixel));
  stroke(c, pocketRim(t, id, 2.5), "#291f18", Math.max(1.7, pixel));
}

function jawArc(
  path: Path2D,
  t: Table,
  jaw: CushionJaw,
  from: Point,
  to: Point,
) {
  const [cx, cy] = jaw.center;
  const ax = from[0] - cx,
    ay = from[1] - cy,
    bx = to[0] - cx,
    by = to[1] - cy;
  path.arc(
    ...toCanvas(t, cx, cy),
    (jaw.radius * feltW) / t.length,
    Math.atan2(ay, ax),
    Math.atan2(by, bx),
    ax * by - ay * bx < 0,
  );
}

function cushion(c: Context, t: Table, { start, end }: Cushion, pixel: number) {
  const face = new Path2D();
  face.moveTo(...toCanvas(t, ...start.back));
  face.lineTo(...toCanvas(t, ...start.tip));
  jawArc(face, t, start, start.tip, start.nose);
  face.lineTo(...toCanvas(t, ...end.nose));
  jawArc(face, t, end, end.nose, end.tip);
  face.lineTo(...toCanvas(t, ...end.back));

  const nose = toCanvas(t, ...start.nose),
    back = toCanvas(t, ...start.back);
  const dx = end.nose[0] - start.nose[0],
    dy = end.nose[1] - start.nose[1];
  const length = Math.hypot(dx, dy),
    nx = -dy / length,
    ny = dx / length;
  const depth = (nose[0] - back[0]) * nx + (nose[1] - back[1]) * ny;
  const light = (1 - 0.55 * nx - 0.83 * ny) / 2; // overhead light from the upper left
  const bevel = c.createLinearGradient(
    nose[0] - depth * nx,
    nose[1] - depth * ny,
    ...nose,
  );
  bevel.addColorStop(0, "hsl(154 38% " + (36 + 8 * light) + "%)");
  bevel.addColorStop(0.1, "hsl(155 41% " + (29 + 7 * light) + "%)");
  bevel.addColorStop(0.67, "hsl(156 45% " + (26 + 8 * light) + "%)");
  bevel.addColorStop(1, "hsl(155 48% " + (18 + 7 * light) + "%)");
  // Only the open contact face casts a shadow. Closing this stroke would
  // also draw a line along the back of the cushion.
  stroke(c, face, "#103e32ab", Math.max(6, 2.5 * pixel));
  c.fillStyle = bevel;
  c.fill(face);
  stroke(c, face, "#9aceaa", Math.max(1.55, pixel));
  const seam = new Path2D();
  seam.moveTo(...back);
  seam.lineTo(...toCanvas(t, ...end.back));
  stroke(c, seam, "#38372ad9", Math.max(2, pixel));
}

function sights(c: Context) {
  const mark = (x: number, y: number, rx: number, ry: number) => {
    c.beginPath();
    c.moveTo(x, y - ry);
    c.lineTo(x + rx, y);
    c.lineTo(x, y + ry);
    c.lineTo(x - rx, y);
    c.closePath();
    c.fill();
  };
  c.fillStyle = "#d8ceb1";
  for (const i of [1, 2, 3, 5, 6, 7])
    for (const y of [26, H - 26]) mark(X + (feltW * i) / 8, y, 2.6, 3.8);
  for (const i of [1, 2, 3])
    for (const x of [24, W - 24]) mark(x, Y + (feltH * i) / 4, 3.6, 2.5);
}

export type PhotoLayer = {
  image: HTMLImageElement;
  opacity: number;
  turns: number;
};

export function tableSurface(c: Context, t: Table, pixel: number, photo?: PhotoLayer) {
  c.save();
  c.lineJoin = "round";
  frame(c, pixel);
  cloth(c, t);
  if (photo) {
    // Rotate in unit-square coordinates, matching rotatePosition even on a 2:1 table.
    c.save();
    c.globalAlpha = photo.opacity;
    c.translate(X + feltW / 2, Y + feltH / 2);
    c.scale(feltW, feltH);
    c.rotate(-photo.turns * Math.PI / 2);
    c.drawImage(photo.image, -0.5, -0.5, 1, 1);
    c.restore();
  }
  for (const id of Object.keys(t.pockets)) pocket(c, t, id, pixel);
  for (const rail of t.cushions) cushion(c, t, rail, pixel);
  sights(c);
  c.restore();
}
