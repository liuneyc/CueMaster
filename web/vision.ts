import type { Ball, Table } from "./model";

export type PhotoCorner = { x: number; y: number };

export type VisionDetection = {
  bbox?: [number, number, number, number];
  pending?: boolean;
  label: string;
  xNorm: number;
  yNorm: number;
  detectionConfidence: number;
  classificationConfidence: number;
};

export type VisionResponse = {
  rectifiedImage?: string;
  corners?: PhotoCorner[];
  rotation?: number;
  balls: Ball[];
  detections: VisionDetection[];
  warnings: string[];
  elapsedMs: number;
};

// A detection keeps its array index throughout review, even when its number
// is pending, duplicated, changed or temporarily excluded. Positions are
// normalized to the initial rectified photo, with the origin at top left.
export type PhotoReview = {
  result: VisionResponse;
  labels: string[];
  positions: PhotoCorner[];
  turns: number;
};

export function initialReview(result: VisionResponse): PhotoReview {
  return {
    result,
    labels: result.detections.map(d => d.pending ? "" : d.label === "cue" ? "0" : d.label),
    positions: result.detections.map(d => ({x: d.xNorm, y: 1 - d.yNorm})),
    turns: 0,
  };
}

export function rotatePosition({x, y}: PhotoCorner, turns: number): PhotoCorner {
  for (let i = 0; i < turns % 4; i++) [x, y] = [y, 1 - x];
  return {x, y};
}

export function reviewBalls(review: PhotoReview, table: Table): Ball[] {
  const inside = (v: number, length: number) =>
    Math.max(table.radius, Math.min(length - table.radius, v * length));
  return review.positions.flatMap((pos, id) => {
    if (review.labels[id] === "skip") return [];
    const {x, y} = rotatePosition(pos, review.turns);
    return [{id, x: inside(x, table.length), y: inside(y, table.width)}];
  });
}

export function moveReviewBall(review: PhotoReview, ball: Ball, table: Table): PhotoReview {
  const pos = rotatePosition({x: ball.x / table.length, y: ball.y / table.width}, 4 - review.turns);
  return {...review, positions: review.positions.map((p, id) => id === ball.id ? pos : p)};
}

export function confirmedBalls(review: PhotoReview, table: Table): Ball[] {
  return reviewBalls(review, table).map(b => ({...b, id: Number(review.labels[b.id])}));
}

export function reviewEdited(review: PhotoReview) {
  const initial = initialReview(review.result);
  return review.turns !== 0 || review.positions.some((p, i) =>
    p.x !== initial.positions[i].x || p.y !== initial.positions[i].y || review.labels[i] !== initial.labels[i]);
}

function hasRoom(candidate: Ball, balls: Ball[], radius: number) {
  return balls.every(
    (ball) =>
      ball.id === candidate.id ||
      Math.hypot(ball.x - candidate.x, ball.y - candidate.y) >=
        2 * radius - 1e-6,
  );
}

function freeSpot(id: number, balls: Ball[], table: Table): Ball | null {
  for (const y of [0.34, 0.65, 0.48, 0.18, 0.82]) {
    for (const x of [0.24, 0.76, 0.38, 0.62, 0.5, 0.13, 0.87]) {
      const candidate = { id, x: x * table.length, y: y * table.width };
      if (hasRoom(candidate, balls, 1.25 * table.radius)) return candidate;
    }
  }
  return null;
}

export function mergeRecognizedBalls(
  current: Ball[],
  recognized: Ball[],
  table: Table,
) {
  const imported = new Map(
    recognized
      .filter((ball) => Number.isInteger(ball.id) && ball.id >= 0 && ball.id <= 9)
      .map((ball) => [ball.id, { ...ball }]),
  );
  const preserved: number[] = [];
  const relocated: number[] = [];
  for (const required of [0, 9]) {
    if (imported.has(required)) continue;
    const existing = current.find((ball) => ball.id === required);
    const occupied = [...imported.values()];
    if (existing && hasRoom(existing, occupied, table.radius)) {
      imported.set(required, { ...existing });
      preserved.push(required);
      continue;
    }
    const replacement = freeSpot(required, occupied, table);
    if (replacement) {
      imported.set(required, replacement);
      relocated.push(required);
    }
  }
  return {
    balls: [...imported.values()].sort((a, b) => a.id - b.id),
    preserved,
    relocated,
  };
}
