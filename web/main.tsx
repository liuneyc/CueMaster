import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { BallMark } from "./BallMark";
import { RulesDialog } from "./RulesDialog";
import { ModelSettingsDialog } from "./ModelSettings";
import type { ModelStatus } from "./ModelSettings";
import { SetupDialog } from "./SetupDialog";
import { Icon } from "./Icons";
import { TableView } from "./TableView";
import { PlayerPanel } from "./PlayerPanel";
import { GameLog, useDesktopWorkspace, WorkspaceTabs } from "./Workspace";
import type { WorkspaceTab } from "./Workspace";
import { CoachActions, CoachConversation, useCoach } from "./Coach";
import type { Coach } from "./Coach";
import { request } from "./api";
import {
  angleLabel,
  pocketName,
  recommendedStroke,
  spinName,
  tipName,
  strategies,
  strategyLabels as labels,
  selectedShot,
  safetyText,
} from "./model";
import type {
  Setup,
  Analysis,
  Ball,
  Playback,
  Shot,
  Strategy,
  Stroke,
  Table,
  Point,
} from "./model";
import "./style.css";

function Explanation({
  shot: s,
  alternate,
  kind,
}: {
  shot: Shot;
  alternate?: Shot;
  kind: Strategy;
}) {
  if (s.pocket === null) return <>{safetyText(s)}</>;
  const pocket = pocketName[s.pocket];
  const route = s.routeType === "bank"
    ? `将 ${s.target} 号碰库翻入${pocket}`
    : s.first !== s.target
      ? `先碰 ${s.first} 号，将 ${s.target} 号传入${pocket}`
      : `将 ${s.target} 号送入${pocket}`;
  if (s.outcome === "early" || s.outcome === "clear")
    return <>{route}，{s.outcome === "early" ? "提前获胜" : "完成清台"}。</>;
  const action = spinName(s.spin) + route + "。";
  if (!s.next)
    return <>{action}从母球停点试打，未找到可接续的进球线路。</>;
  const next = s.next.routeType === "bank"
    ? `翻袋 ${s.next.target} 号`
    : s.next.first !== s.next.target
      ? `用 ${s.next.first} 号传 ${s.next.target} 号`
      : `接打 ${s.next.first} 号`;
  const compare = alternate?.next?.cut;
  if (kind === "position" && compare !== undefined && compare > s.next.cut + 1)
    return (
      <>
        {action}{next}的切角从 <b>{compare}°</b> 降至{" "}
        <b>{s.next.cut}°</b>，母球更接近下一杆的进球线。
      </>
    );
  return (
    <>
      {action}母球停稳后，{next}的切角为 <b>{s.next.cut}°</b>
      ，三次偏差试打中有 <b>{s.next.hits}</b> 次进球。
    </>
  );
}
function Advice({
  a,
  kind,
  onKind,
  busy,
  loading,
  ended,
  offsets,
  shot: s,
  aiEnabled,
  coach,
  onOpenCoach,
  docked,
}: {
  a: Analysis | null;
  kind: Strategy;
  onKind: (s: Strategy) => void;
  busy: boolean;
  loading: boolean;
  ended: string;
  offsets: number[];
  shot?: Shot;
  aiEnabled: boolean;
  coach?: Coach;
  onOpenCoach: () => void;
  docked: boolean;
}) {
  const resolved = kind === "auto" ? a?.recommended : kind;
  const alternate = a?.choices[resolved === "greedy" ? "position" : "greedy"];
  const thread = coach?.thread;
  const strategyOptions: Strategy[] = strategies.filter(
    (strategy) => strategy !== "combination" && strategy !== "bank" || kind === strategy || !!a?.[strategy],
  );
  if (aiEnabled) strategyOptions.push("ai");
  return (
    <aside className="advice panel">
      <div className="section-title">
        <span className="icon-tile">
          <Icon name="route" />
        </span>
        <h2>击球策略</h2>
      </div>
      <div className="strategy-switch" role="group" aria-label="策略选择">
        {strategyOptions.map((k) => (
          <button
            key={k}
            className={(kind === k ? "selected " : "") + (k === "ai" ? "coach-strategy" : "")}
            aria-pressed={kind === k}
            disabled={busy}
            onClick={() => onKind(k)}
          >
            {labels[k]}
          </button>
        ))}
      </div>
      {kind === "ai" && thread?.selection?.fallback && (
        <div className="coach-source">
          <span>{thread.selection.shot ? "采用本地试打方案 · " : ""}{thread.selection.fallback}</span>
          <button className="text-button" disabled={busy || !!thread.pending} onClick={coach?.retrySelection}>
            重试选杆
          </button>
        </div>
      )}
      {kind === "ai" && thread?.error && !thread.selection && (
        <div className="coach-source">
          <span>{thread.error}</span>
          <button className="text-button" disabled={busy} onClick={coach?.retrySelection}>重试选杆</button>
        </div>
      )}
      {s ? (
        <>
          <div className="aim-row">
            <div>
              <label>{s.pocket === null ? "首碰目标" : "本杆目标"}</label>
              <strong>
                <BallMark id={s.target} />
                {s.target} 号球
              </strong>
            </div>
            <span className="aim-arrow">
              <Icon name="arrow" />
            </span>
            <div>
              <label>{s.pocket === null ? "防守线路" : "目标袋口"}</label>
              <strong>
                {s.pocket === null
                  ? s.cueRailsBefore
                    ? "一库解球"
                    : "直接防守"
                  : pocketName[s.pocket]}
              </strong>
            </div>
          </div>
          <div className="instrument">
            <div className="spin-diagram" aria-hidden="true">
              <i style={{ top: 50 - s.spin * 44 + "%" }} />
            </div>
            <div>
              <label>击点杆法</label>
              <strong>{spinName(s.spin)}</strong>
            </div>
            <div className="speed">
              <label>出杆速度</label>
              <strong>
                {s.speed.toFixed(2)} <small>m/s</small>
              </strong>
              <div className="meter" aria-hidden="true">
                {Array.from({ length: 9 }, (_, i) => (
                  <i
                    key={i}
                    className={i < Math.round((s.speed / 2.1) * 9) ? "on" : ""}
                  />
                ))}
              </div>
            </div>
          </div>
          <div className="stability">
            <span>本杆偏差试打</span>
            <strong>
              {s.hits}{" "}
              <em>
                / {offsets.length} 次{s.pocket === null ? "合法交杆" : "进球"}
              </em>
            </strong>
          </div>
          {kind === "ai" && s.next && (
            <div className="stability">
              <span>下一杆偏差试打</span>
              <strong>{s.next.hits} <em>/ {offsets.length} 次进球</em></strong>
            </div>
          )}
          <div className="explanation">
            <h3>
              <Icon name="lamp" size={17} />
              {coach ? "为什么选这杆" : s.pocket === null ? "防守解读" : "走位解读"}
            </h3>
            <p>
              {(!docked && thread?.explanation?.reply) || (
                <Explanation
                  shot={s}
                  alternate={alternate}
                  kind={resolved === "steadyAttack" ? "auto" : (resolved ?? kind)}
                />
              )}
            </p>
            {coach && (
              <>
                {thread?.pending === "reply" && !thread.explanation && (
                  <small className="coach-status" role="status">正在生成教练解读…</small>
                )}
                <div className="coach-desktop-entry">
                  <CoachActions coach={coach} shot={s} onOpen={onOpenCoach} />
                </div>
              </>
            )}
          </div>
          {kind !== "ai" && s.pocket !== null && a?.same && (
            <small className="same">两种进攻策略选中了同一杆。</small>
          )}
          {kind !== "ai" && a &&
            !a.same &&
            s.next &&
            a.choices.greedy?.next &&
            a.choices.position?.next && (
              <section
                className="next-trials"
                aria-label="两种策略的下一杆试打结果"
              >
                <h3>下一杆偏差试打</h3>
                {(["greedy", "position"] as const).map((strategy) => {
                  const next = a.choices[strategy]!.next!;
                  return (
                    <div key={strategy}>
                      <span>{labels[strategy]}</span>
                      <span className="trial-cells" aria-hidden="true">
                        {offsets.map((offset, i) => (
                          <i
                            key={offset}
                            className={i < next.hits ? "hit" : ""}
                          />
                        ))}
                      </span>
                      <b>
                        {next.hits} / {offsets.length}
                      </b>
                    </div>
                  );
                })}
              </section>
            )}
        </>
      ) : (
        <div className="empty-advice">
          <Icon name={ended ? "flag" : "aim"} size={32} />
          <h3>
            {ended ||
              (thread?.pending === "selection" ? "正在试打候选并请 AI 选杆…" :
                loading ? "正在计算走位…" : a ? "暂无可行方案" : "等待球形分析")}
          </h3>
          <p>
            {ended
              ? "回到上一步可重打这一杆。"
              : a
                ? "当前策略未找到可用方案，可切换策略或自己击球。"
                : loading
                  ? "正在模拟候选打法及下一杆。"
                  : "摆好球后，球桌会显示新的击球建议。"}
          </p>
        </div>
      )}
    </aside>
  );
}

type Entry = { turn: number; detail: string; reason: string; before: Attempt };
type Attempt = {
  balls: Ball[];
  stroke: Stroke;
  manual: boolean;
  kind: Strategy;
  practiceBreak: boolean;
  handoff: boolean;
};
function playerDetail(stroke: Stroke, result: Playback) {
  const first =
    result.first === null ? "未碰球" : "先碰 " + result.first + " 号";
  const pots = result.potted.map(
    (id) =>
      (id === 0 ? "母球" : id + " 号") + "入" + pocketName[result.pockets[id]],
  );
  return [
    "自己击球",
    tipName(stroke),
    angleLabel(stroke.angle),
    stroke.speed.toFixed(2) + " m/s",
    first,
    ...pots,
  ].join(" · ");
}
function App() {
  const [table, setTable] = useState<Table | null>(null),
    [balls, setBalls] = useState<Ball[]>([]),
    [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [kind, setKind] = useState<Strategy>("auto"),
    [loading, setLoading] = useState(true),
    [busy, setBusy] = useState(false),
    [time, setTime] = useState<number | null>(null);
  const [editor, setEditor] = useState(false),
    [rules, setRules] = useState(false),
    [error, setError] = useState(""),
    [ended, setEnded] = useState("");
  const [history, setHistory] = useState<Entry[]>([]);
  const [manual, setManual] = useState(true),
    [draft, setDraft] = useState<Stroke | null>(null),
    [showReference, setShowReference] = useState(true),
    [freeBoard, setFreeBoard] = useState<Ball[] | null>(null),
    [placing, setPlacing] = useState(false),
    [placementError, setPlacementError] = useState(""),
    [handoff, setHandoff] = useState(false),
    [playback, setPlayback] = useState<Playback | null>(null);
  const [coachOpen, setCoachOpen] = useState(false);
  const [modelSettingsOpen, setModelSettingsOpen] = useState(false);
  const [modelStatus, setModelStatus] = useState<ModelStatus>({
    aiCoachEnabled: false,
    aiCoachRevision: null,
  });
  const settingsButton = useRef<HTMLButtonElement>(null);
  const desktop = useDesktopWorkspace();
  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>("strategy");
  const [preview, setPreview] = useState<{ key: string; replay: Playback; time: number } | null>(null);
  const previewFrame = useRef(0);
  const stageRef = useRef<HTMLDivElement>(null);
  const inFlight = useRef(false);
  const rulesButton = useRef<HTMLButtonElement>(null);
  const initial = useRef<Setup>({ source: "break", balls: [] }),
    revision = useRef(0),
    pending = useRef<AbortController | null>(null),
    raf = useRef(0),
    finishAnimation = useRef<(() => void) | null>(null);
  const aiEnabled = modelStatus.aiCoachEnabled && !analysis?.breakStroke;
  const ruleShot = selectedShot(analysis, kind === "ai" ? "auto" : kind);
  const coachKey = aiEnabled && analysis && !busy && !placing && !ended && (ruleShot || kind === "ai")
    ? revision.current + ":" + kind + ":" + (modelStatus.aiCoachRevision ?? "")
    : null;
  const coachLabel = "第 " + (history.length + 1) + " 杆 · " + labels[kind];
  const coach = useCoach(coachKey, balls, kind, coachLabel);
  const shot = kind === "ai" && !analysis?.breakStroke
    ? coach.thread?.selection?.shot ?? undefined
    : ruleShot;
  const stroke = draft ?? analysis?.breakStroke ?? recommendedStroke(balls, shot);
  const visiblePreview = !editor && preview && preview.key === coachKey ? preview : null;
  const coachAvailable = !!coachKey && !!shot;
  useEffect(() => {
    if (desktop && workspaceTab === "coach" && coachAvailable) coach.prepare();
  }, [desktop, workspaceTab, coachKey, coachAvailable]);

  function updateModelStatus(status: ModelStatus) {
    const { aiCoachEnabled, aiCoachRevision } = status;
    setModelStatus({ aiCoachEnabled, aiCoachRevision });
    if (!aiCoachEnabled) setKind((current) => current === "ai" ? "auto" : current);
  }

  function openCoach() {
    if (desktop) {
      setWorkspaceTab("coach");
      requestAnimationFrame(() =>
        document.getElementById("workspace-tab-coach")?.focus({ preventScroll: true }),
      );
    } else {
      setCoachOpen(true);
    }
  }

  useEffect(() => {
    setPreview(null);
    return () => cancelAnimationFrame(previewFrame.current);
  }, [coachKey, editor]);

  function previewShot(replay: Playback) {
    if (!coachKey) return;
    if (window.matchMedia("(max-width: 740px)").matches) {
      setCoachOpen(false);
      stageRef.current?.scrollIntoView({ block: "center" });
    }
    cancelAnimationFrame(previewFrame.current);
    const start = performance.now();
    const key = coachKey;
    setPreview({ key, replay, time: 0 });
    function frame(now: number) {
      const elapsed = Math.min(replay.duration, (now - start) / 1000);
      setPreview({ key, replay, time: elapsed });
      if (elapsed < replay.duration) previewFrame.current = requestAnimationFrame(frame);
    }
    previewFrame.current = requestAnimationFrame(frame);
  }
  function cancel() {
    revision.current++;
    pending.current?.abort();
    cancelAnimationFrame(raf.current);
    finishAnimation.current?.();
    finishAnimation.current = null;
  }
  function clean() {
    cancel();
    inFlight.current = false;
    setDraft(null);
    setFreeBoard(null);
    setPlacing(false);
    setPlacementError("");
    setHandoff(false);
    setPlayback(null);
    setTime(null);
    setBusy(false);
    setError("");
    setEnded("");
    setAnalysis(null);
    setLoading(false);
  }
  async function analyze(b: Ball[], v: number, practiceBreak = false) {
    const controller = new AbortController();
    pending.current = controller;
    setLoading(true);
    setAnalysis(null);
    try {
      const a = await request<Analysis>("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ balls: b, practiceBreak }),
        signal: controller.signal,
      });
      if (v === revision.current) {
        setAnalysis(a);
        return a;
      }
    } catch (e) {
      if (v === revision.current)
        setError(e instanceof Error ? e.message : "分析失败");
    } finally {
      if (v === revision.current) setLoading(false);
    }
    return null;
  }
  async function boot() {
    clean();
    setLoading(true);
    const v = revision.current;
    try {
      const t = await request<Table>("/api/table");
      if (v !== revision.current) return;
      setTable(t);
      updateModelStatus({
        aiCoachEnabled: !!t.aiCoachEnabled,
        aiCoachRevision: t.aiCoachRevision ?? null,
      });
      beginSetup(
        { source: t.defaultPreset, balls: t.presets[t.defaultPreset].balls },
        t.defaultPreset === "break",
      );
    } catch {
      if (v === revision.current) {
        setError("无法连接本地仿真服务。请确认服务已启动。");
        setLoading(false);
      }
    }
  }
  useEffect(() => {
    void boot();
    return cancel;
  }, []);
  function beginSetup(setup: Setup, player: boolean) {
    clean();
    initial.current = setup;
    setBalls(setup.balls);
    setManual(player);
    if (setup.source === "break") setKind((previous) => previous === "ai" ? "auto" : previous);
    setHistory([]);
    setEditor(false);
    void analyze(setup.balls, revision.current, setup.source === "break");
  }
  function reset() {
    beginSetup(initial.current, initial.current.source === "break" || manual);
  }
  function animate(s: Playback, v: number) {
    return new Promise<void>((resolve) => {
      const start = performance.now();
      finishAnimation.current = resolve;
      function frame(now: number) {
        if (v !== revision.current) {
          resolve();
          return;
        }
        const t = Math.min(s.duration, (now - start) / 1000);
        setTime(t);
        if (t < s.duration) raf.current = requestAnimationFrame(frame);
        else {
          finishAnimation.current = null;
          resolve();
        }
      }
      raf.current = requestAnimationFrame(frame);
    });
  }
  async function play(continuous: boolean) {
    if (
      inFlight.current ||
      loading ||
      ended ||
      !analysis ||
      (manual ? editor : !shot)
    )
      return;
    inFlight.current = true;
    const v = ++revision.current;
    setError("");
    setEditor(false);
    setBusy(true);
    let board = balls;
    let current: Analysis | null = analysis;
    let pausedBefore = handoff;
    const selectedCoachSource = coach.thread?.selection?.source ?? "rule";
    setHandoff(false);
    try {
      do {
        const coach = kind === "ai" ? shot : selectedShot(current, kind);
        const params = manual ? stroke : recommendedStroke(board, coach);
        const before: Attempt = {
          balls: board,
          stroke: params,
          manual,
          kind,
          practiceBreak: !!current.breakStroke,
          handoff: pausedBefore,
        };
        let played: Playback, detail: string;
        if (manual) {
          const controller = new AbortController();
          pending.current = controller;
          played = await request<Playback>("/api/shoot", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              balls: board,
              ...params,
              practiceBreak: before.practiceBreak,
            }),
            signal: controller.signal,
          });
          if (v !== revision.current) return;
          detail = playerDetail(params, played);
        } else {
          if (!coach) break;
          played = coach;
          const selected = kind === "auto" ? current.recommended! : kind;
          detail = [
            "教练演示",
            kind === "ai" && selectedCoachSource === "rule"
              ? "本地试打方案"
              : selected === "steadyAttack" ? "稳定进攻" : labels[selected],
            spinName(coach.spin),
            coach.pocket === null
              ? coach.cueRailsBefore
                ? "一库解球"
                : "直接防守"
              : pocketName[coach.pocket],
          ].join(" · ");
        }
        setPlayback(played);
        setTime(0);
        await animate(played, v);
        if (v !== revision.current) return;
        const reason =
          played.outcome === "foul" ? "犯规 · " + played.reason : played.reason;
        setHistory((h) => [
          ...h,
          { turn: h.length + 1, detail, reason, before },
        ]);
        board = played.end;
        setBalls(board);
        setTime(null);
        setPlayback(null);
        setAnalysis(null);
        setDraft(null);
        if (
          played.outcome === "foul" ||
          played.outcome === "early" ||
          played.outcome === "clear"
        ) {
          setEnded(reason);
          setFreeBoard(played.ballInHand ?? null);
          break;
        }
        const pauseForStudent = !manual && coach?.pocket === null;
        if (pauseForStudent) {
          setHandoff(true);
          setKind("auto");
        }
        current = await analyze(board, v);
        if (revision.current !== v || pauseForStudent) return;
        pausedBefore = false;
      } while (continuous && !manual && kind !== "ai" && current);
    } catch (e) {
      if (v === revision.current)
        setError(e instanceof Error ? e.message : "出杆失败，请重试。");
    } finally {
      if (v === revision.current) {
        inFlight.current = false;
        setBusy(false);
      }
    }
  }
  function undoShot() {
    const before = history[history.length - 1]?.before;
    if (!before) return;
    clean();
    setHistory((h) => h.slice(0, -1));
    setBalls(before.balls);
    setManual(before.manual);
    setKind(before.kind);
    setDraft(before.stroke);
    setHandoff(before.handoff);
    void analyze(before.balls, revision.current, before.practiceBreak);
  }
  function placeCue([x, y]: Point) {
    if (!table || !placing) return;
    const r = table.radius;
    if (
      x < r ||
      x > table.length - r ||
      y < r ||
      y > table.width - r ||
      balls.some((b) => b.id !== 0 && Math.hypot(b.x - x, b.y - y) < 2 * r)
    ) {
      setPlacementError("请选择台内、与目标球不重叠的位置。");
      return;
    }
    setPlacementError("");
    setBalls((previous) =>
      previous.map((b) => (b.id === 0 ? { id: 0, x, y } : b)),
    );
  }
  function confirmPlacement() {
    if (!placing || placementError) return;
    clean();
    void analyze(balls, revision.current);
  }
  function changeMode(player: boolean) {
    if (player === manual) return;
    setManual(player);
    setWorkspaceTab("strategy");
    setHandoff(false);
    setEditor(false);
    setDraft(null);
  }
  const live = time !== null,
    turn = history.length + 1;
  const opening = initial.current.source === "break" && !history.length;
  const active = balls.filter((b) => b.id);
  const readyToAim = manual && !editor && !ended && !loading && !!analysis;
  function stageStatus() {
    if (error) return "请求失败";
    if (placing) return "摆放自由球";
    if (ended) return ended;
    if (handoff && !loading) return "防守完成，等待接手";
    if (live) return "击球回放";
    if (visiblePreview) return "对比试打预览";
    if (loading) return "正在分析";
    if (busy) return "正在推演";
    if (readyToAim) return opening ? "练习开球" : "拖动瞄准线";
    if (manual && editor) return "正在摆球";
    if (shot) return "等待击球";
    return analysis ? "暂无可行方案" : "正在摆球";
  }
  const startNumbers = initial.current.balls
    .filter((b) => b.id)
    .sort((a, b) => a.id - b.id);
  return (
    <>
      <header className="mast">
        <div className="wrap mast-inner">
          <div className="mast-identity">
            <div className="brand">
              <span className="brand-icon" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              <span>
                Cue<span className="brand-light">Master</span>
              </span>
            </div>
            <div className="mast-page">
              <h1>九球训练台</h1>
              <p>
                {manual
                  ? "拖动瞄准线调整方向，选好击点与力度后出杆。"
                  : "比较进攻与防守，观察母球停点给下一杆留下的机会。"}
              </p>
            </div>
          </div>
          <div className="mast-actions">
            <div
              className="mode-switch strategy-switch"
              role="group"
              aria-label="训练模式"
            >
              <button
                disabled={busy || opening || !!freeBoard}
                title={opening ? "开球后可切换教练演示" : undefined}
                className={!manual ? "selected" : ""}
                aria-pressed={!manual}
                onClick={() => changeMode(false)}
              >
                <Icon name="book" size={16} />
                教练演示
              </button>
              <button
                disabled={busy || !!freeBoard}
                className={manual ? "selected" : ""}
                aria-pressed={manual}
                onClick={() => changeMode(true)}
              >
                <Icon name="aim" size={16} />
                自己击球
              </button>
            </div>
            <button
              ref={rulesButton}
              className="rules-button"
              onClick={() => setRules(true)}
              aria-haspopup="dialog"
            >
              <Icon name="book" size={16} />
              九球规则
            </button>
            {table?.llmSettingsAvailable && (
              <button
                ref={settingsButton}
                className="rules-button model-settings-button"
                disabled={busy}
                onClick={() => setModelSettingsOpen(true)}
                aria-haspopup="dialog"
                aria-label="设置"
              >
                <Icon name="adjust" size={16} />
                设置
              </button>
            )}
          </div>
        </div>
      </header>
      {rules && (
        <RulesDialog
          onClose={() => {
            setRules(false);
            rulesButton.current?.focus();
          }}
        />
      )}
      {modelSettingsOpen && (
        <ModelSettingsDialog
          onChange={updateModelStatus}
          onClose={() => {
            setModelSettingsOpen(false);
            settingsButton.current?.focus({ preventScroll: true });
          }}
        />
      )}
      <main className="wrap training-layout">
        {error && (
          <div className="error" role="alert">
            {error}
            <button
              onClick={() =>
                manual && analysis && !ended
                  ? void play(false)
                  : table
                    ? (setError(""),
                      void analyze(balls, revision.current, opening))
                    : void boot()
              }
            >
              重试
            </button>
          </div>
        )}
        <div className="workspace">
          <section className="board panel">
            <div className="board-head">
              <div className="board-title">
                <span className="icon-tile">
                  <Icon name="table" />
                </span>
                <div>
                  <h2>
                    {initial.current.source === "custom"
                      ? "自定义练习"
                      : initial.current.source === "break" && history.length
                        ? "九球练习"
                        : table?.presets[initial.current.source].name}
                  </h2>
                  <small>九球规则 · 默认仿真球桌</small>
                </div>
              </div>
              <button
                className={"edit-button " + (editor ? "active" : "")}
                aria-expanded={editor}
                aria-haspopup="dialog"
                disabled={!table || busy || loading || placing}
                onClick={() => setEditor(!editor)}
              >
                <Icon name="adjust" size={15} />
                摆球设置
              </button>
            </div>
            {editor && table && (
              <SetupDialog
                table={table}
                current={{
                  balls,
                  source: history.length ? "custom" : initial.current.source,
                }}
                onCancel={() => setEditor(false)}
                onApply={(setup) =>
                  beginSetup(
                    setup,
                    setup.source === "custom"
                      ? manual
                      : setup.source === "break",
                  )
                }
              />
            )}
            <div className="stage" ref={stageRef}>
              <div className="stage-head">
                <span>
                  <i className={"status-dot " + (live ? "pulse" : "")} />
                  {stageStatus()}
                </span>
                <span>
                  第{" "}
                  {String(ended && !placing ? history.length : turn).padStart(
                    2,
                    "0",
                  )}{" "}
                  杆
                </span>
              </div>
              <div className="table-frame">
                {table ? (
                  <TableView
                    table={table}
                    balls={balls}
                    shot={manual && !showReference ? undefined : shot}
                    playback={playback ?? visiblePreview?.replay}
                    aimAngle={readyToAim && !visiblePreview ? stroke.angle : undefined}
                    onAim={
                      readyToAim && !busy && !visiblePreview
                        ? (angle) => setDraft({ ...stroke, angle })
                        : undefined
                    }
                    onPlaceCue={placing ? placeCue : undefined}
                    time={time ?? visiblePreview?.time}
                    headString={opening}
                  />
                ) : (
                  <div className="table-loading">正在连接球桌…</div>
                )}
              </div>
              <div className="legend" aria-live="polite">
                {placing ? (
                  placementError || "点按台面或拖动母球，选好位置后确认。"
                ) : manual ? (
                  <>
                    <span className="player-line">
                      <i />
                      我的瞄准线
                    </span>
                    {showReference && shot && (
                      <span>
                        <i />
                        教练参考轨迹
                      </span>
                    )}
                  </>
                ) : (
                  <>
                    <span>
                      <i />
                      目标球路线
                    </span>
                    <span>
                      <i />
                      母球轨迹
                    </span>
                    {shot?.next && (
                      <span>
                        <i />
                        下一杆瞄准线
                      </span>
                    )}
                  </>
                )}
              </div>
            </div>
            {visiblePreview && (
              <div className="coach-preview-bar">
                <span>对比试打 · {visiblePreview.replay.reason}</span>
                <button className="text-button" onClick={() => {
                  cancelAnimationFrame(previewFrame.current);
                  setPreview(null);
                }}>结束预览</button>
              </div>
            )}
            <div className="controls">
              {placing ? (
                <button
                  className="primary"
                  disabled={!!placementError}
                  onClick={confirmPlacement}
                >
                  确认母球位置
                </button>
              ) : freeBoard ? (
                <button
                  className="primary"
                  onClick={() => {
                    setBalls(freeBoard);
                    setPlacing(true);
                  }}
                >
                  摆自由球继续
                </button>
              ) : handoff ? (
                <>
                  <button className="primary" onClick={() => changeMode(true)}>
                    我来解球
                  </button>
                  <button
                    className="secondary"
                    disabled={busy || loading || !shot}
                    onClick={() => void play(false)}
                  >
                    教练示范下一杆
                  </button>
                </>
              ) : (
                <>
                  <button
                    className="primary"
                    disabled={
                      busy ||
                      loading ||
                      !!ended ||
                      (manual ? !analysis || editor : !shot)
                    }
                    onClick={() => void play(false)}
                  >
                    <Icon name="play" size={16} />
                    {manual ? "出杆" : "击这一杆"}
                  </button>
                  {!manual && kind !== "ai" && (
                    <button
                      className="secondary"
                      disabled={!shot || busy || loading}
                      onClick={() => void play(true)}
                    >
                      <Icon name="fast" size={16} />
                      连续演示
                    </button>
                  )}
                </>
              )}
              {!!history.length && (
                <button className="secondary" onClick={undoShot}>
                  <Icon name="reset" size={15} />
                  回到上一步
                </button>
              )}
              <button
                className="restore"
                disabled={!table}
                onClick={() => reset()}
              >
                <Icon name="reset" size={15} />
                回到初始球形
              </button>
            </div>
            {coachKey && shot && (
              <div className="coach-mobile-entry">
                <CoachActions coach={coach} shot={shot} onOpen={openCoach} />
              </div>
            )}
            {!desktop && modelStatus.aiCoachEnabled && !coachKey && coach.archive.length > 0 && !coachOpen && (
              <div className="coach-history-entry">
                <button className="text-button" onClick={openCoach}>查看教练对话</button>
              </div>
            )}
          </section>
          <div className="strategy-column">
            {desktop && <WorkspaceTabs active={workspaceTab} onChange={setWorkspaceTab} />}
            <section
              className="workspace-pane strategy-pane"
              role={desktop ? "tabpanel" : undefined}
              aria-labelledby={desktop ? "workspace-tab-strategy" : undefined}
              id="workspace-pane-strategy"
              hidden={desktop && workspaceTab !== "strategy"}
            >
              {manual && table && (
                <PlayerPanel
                  stroke={stroke}
                  speedRange={table.strokeSpeedRange}
                  onChange={setDraft}
                  disabled={busy || loading || editor || !analysis}
                  ended={ended}
                  strategy={kind}
                  onStrategy={(k) => {
                    setDraft(stroke);
                    setKind(k);
                  }}
                  opening={!!analysis?.breakStroke}
                  aiEnabled={aiEnabled}
                  coachControls={coachKey && (shot || kind === "ai") ? (
                    <>
                      {!desktop && coach.thread?.explanation && <p className="coach-reply">{coach.thread.explanation.reply}</p>}
                      {coach.thread?.selection?.fallback && <small className="coach-status">{coach.thread.selection.fallback}</small>}
                      {!shot && coach.thread?.pending === "selection" && (
                        <small className="coach-status" role="status">正在试打候选并请 AI 选杆…</small>
                      )}
                      {!shot && coach.thread?.error && (
                        <div className="coach-source">
                          <small className="coach-status">{coach.thread.error}</small>
                          <button className="text-button" disabled={busy} onClick={coach.retrySelection}>重试选杆</button>
                        </div>
                      )}
                      {shot && (
                        <div className="coach-desktop-entry">
                          <CoachActions coach={coach} shot={shot} onOpen={openCoach} />
                        </div>
                      )}
                    </>
                  ) : undefined}
                  reference={shot}
                  visible={showReference}
                  onVisible={setShowReference}
                  onAdopt={() =>
                    setDraft(
                      analysis?.breakStroke ?? recommendedStroke(balls, shot),
                    )
                  }
                  loading={loading}
                />
              )}
              {!manual && (
                <Advice
                  a={analysis}
                  shot={shot}
                  aiEnabled={aiEnabled}
                  coach={coachKey ? coach : undefined}
                  onOpenCoach={openCoach}
                  docked={desktop}
                  kind={kind}
                  onKind={setKind}
                  busy={busy}
                  loading={loading}
                  ended={ended}
                  offsets={table?.offsets || [-0.65, 0, 0.65]}
                />
              )}
            </section>
            <section
              className="workspace-pane coach-pane"
              role={desktop ? "tabpanel" : undefined}
              aria-labelledby={desktop ? "workspace-tab-coach" : undefined}
              id="workspace-pane-coach"
              hidden={desktop ? workspaceTab !== "coach" : !coachOpen || !modelStatus.aiCoachEnabled}
            >
              {(desktop ? workspaceTab === "coach" : coachOpen) && (
                table && modelStatus.aiCoachEnabled ? (
                  <CoachConversation
                    coach={coach}
                    label={coachLabel}
                    contextKey={coachKey}
                    available={coachAvailable}
                    onClose={() => setCoachOpen(false)}
                    onPreview={previewShot}
                    docked={desktop}
                    shot={shot}
                  />
                ) : (
                  <div className="workspace-empty">
                    <span className="icon-tile"><Icon name="lamp" /></span>
                    <h2>AI 教练尚未配置</h2>
                    <p>连接模型服务后，可查看选杆理由并就当前打法追问。</p>
                    {table?.llmSettingsAvailable && (
                      <button className="secondary" onClick={() => setModelSettingsOpen(true)}>
                        打开模型设置
                      </button>
                    )}
                  </div>
                )
              )}
            </section>
            <section
              className="workspace-pane record-pane"
              role={desktop ? "tabpanel" : undefined}
              aria-labelledby={desktop ? "workspace-tab-record" : undefined}
              id="workspace-pane-record"
              hidden={desktop && workspaceTab !== "record"}
            >
              <GameLog history={history} startNumbers={startNumbers} desktop={desktop} />
            </section>
          </div>
        </div>
        <footer>
          <span className="footer-dot" />
          仿真引擎 Pooltool
          <span className="footer-right">{active.length} 颗目标球在台</span>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
