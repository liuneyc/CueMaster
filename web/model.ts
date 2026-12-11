export type Ball = { id: number; x: number; y: number };
export type PresetId = "break" | "lesson";
export type Setup = { source: PresetId | "custom"; balls: Ball[] };
export type Point = [number, number];
export type CushionJaw = {
  nose: Point;
  tip: Point;
  back: Point;
  center: Point;
  radius: number;
};
export type Cushion = {
  start: CushionJaw;
  end: CushionJaw;
  startPocket: string;
};
export type Table = {
  length: number;
  width: number;
  radius: number;
  strokeSpeedRange: { min: number; max: number };
  pockets: Record<string, Point>;
  pocketRadii: Record<string, number>;
  cushions: Cushion[];
  defaultPreset: PresetId;
  presets: Record<PresetId, { name: string; balls: Ball[] }>;
  offsets: number[];
  engine: string;
  aiCoachEnabled?: boolean;
  aiCoachRevision?: string | null;
  llmSettingsAvailable?: boolean;
};
export const strategyLabels = {
  auto: "自动攻守",
  greedy: "当前进球优先",
  position: "兼顾下一杆",
  safety: "防守",
  combination: "传球",
  bank: "翻袋",
  ai: "AI 选杆",
} as const;
export const strategies = ["auto", "greedy", "position", "safety", "combination", "bank"] as const;
export type RuleStrategy = (typeof strategies)[number];
export type Strategy = keyof typeof strategyLabels;
type RouteType = "direct" | "combination" | "bank";
export type Next = {
  first: number;
  target: number;
  pocket: string;
  ghost: Point;
  targetPath?: Point[];
  cut: number;
  hits: number;
  routeType?: RouteType;
};
export type Frame = [number, number, number, number];
export type Playback = {
  first: number | null;
  pockets: Record<string, string>;
  pocketEntries?: Record<string, Point>;
  tracks: Record<string, Frame[]>;
  end: Ball[];
  duration: number;
  outcome: "continue" | "miss" | "foul" | "early" | "clear";
  reason: string;
  potted: number[];
  ballInHand?: Ball[];
};
type Plan = Playback & {
  first: number;
  target: number;
  angle: number;
  speed: number;
  spin: number;
  hits: number;
};
export type AttackShot = Plan & {
  pocket: string;
  cut: number;
  next: Next | null;
  routeType?: RouteType;
};
export type SafetyShot = Plan & {
  pocket: null;
  next: null;
  opponentHits: number;
  cueRailsBefore: number;
};
export type Shot = AttackShot | SafetyShot;
export function safetyText(s: SafetyShot) {
  const approach = s.cueRailsBefore ? "母球先走一库，再碰" : "母球直接碰";
  const reply = s.opponentHits
    ? "对手最稳的进攻路线在三次试打中进球 " + s.opponentHits + " 次。"
    : "从实际停点试打，未找到对手能打进的路线。";
  return (
    approach +
    s.first +
    " 号，三次偏差试打中有 " +
    s.hits +
    " 次合法交杆。" +
    reply
  );
}
export type Stroke = {
  angle: number;
  speed: number;
  tipX: number;
  tipY: number;
};
export function wrapAngle(value: number) {
  const n = value % 360;
  return n < 0 ? (n + 360) % 360 : n;
}
export function angleLabel(angle: number) {
  return (Number(angle.toFixed(1)) % 360).toFixed(1) + "°";
}
export function recommendedStroke(balls: Ball[], shot?: Shot): Stroke {
  if (shot)
    return { angle: shot.angle, speed: shot.speed, tipX: 0, tipY: shot.spin };
  const cue = balls.find((b) => b.id === 0);
  const low = balls.filter((b) => b.id !== 0).sort((a, b) => a.id - b.id)[0];
  const angle =
    cue && low ? (Math.atan2(low.y - cue.y, low.x - cue.x) * 180) / Math.PI : 0;
  return { angle: wrapAngle(angle), speed: 1.55, tipX: 0, tipY: 0 };
}
export function tipName({ tipX, tipY }: Stroke) {
  const side = Math.abs(tipX) < 0.01 ? "" : tipX > 0 ? "右" : "左";
  if (Math.abs(tipY) < 0.01) return side ? side + "塞" : "中杆";
  return side + (tipY > 0 ? "高杆" : "低杆");
}
export type Analysis = {
  breakStroke?: Stroke;
  choices: Partial<Record<"position" | "greedy", AttackShot>>;
  safety: SafetyShot | null;
  recommended: "greedy" | "position" | "safety" | "steadyAttack" | null;
  steadyAttack?: AttackShot;
  combination?: AttackShot;
  bank?: AttackShot;
  same: boolean;
  candidates: number;
};
export function selectedShot(
  a: Analysis | null,
  kind: RuleStrategy,
): Shot | undefined {
  const choice = kind === "auto" ? a?.recommended : kind;
  if (!a || !choice) return undefined;
  if (choice === "steadyAttack" || choice === "combination" || choice === "bank")
    return a[choice];
  return choice === "safety" ? (a.safety ?? undefined) : a.choices[choice];
}
export const pocketName: Record<string, string> = {
  lb: "左上角袋",
  lc: "上方中袋",
  lt: "右上角袋",
  rb: "左下角袋",
  rc: "下方中袋",
  rt: "右下角袋",
};
export const spinName = (n: number) =>
  n > 0 ? "高杆" : n < 0 ? "低杆" : "中杆";
export const ballColors = [
  "#fff8de",
  "#eeae32",
  "#3776ac",
  "#ab4344",
  "#875482",
  "#d5813c",
  "#377a66",
  "#764139",
  "#1f2827",
  "#edb13c",
];
export function sample(frames: Frame[], t: number): Point | null {
  // Pooltool adds a final, possibly shorter interval after the regular samples.
  let lo = 0,
    hi = frames.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (frames[mid][0] <= t) lo = mid;
    else hi = mid - 1;
  }
  const a = frames[lo],
    b = frames[Math.min(lo + 1, frames.length - 1)];
  if (a[3]) return null;
  const f =
    b[0] > a[0] && !b[3]
      ? Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0])))
      : 0;
  return [a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
