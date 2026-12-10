import type { Ball, Table } from "./model";

export type PhotoCorner = { x: number; y: number };

export type VisionDetection = {
  label: string;
  xNorm: number;
  yNorm: number;
  detectionConfidence: number;
  classificationConfidence: number;
};

export type VisionResponse = {
  balls: Ball[];
  detections: VisionDetection[];
  warnings: string[];
  elapsedMs: number;
};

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
