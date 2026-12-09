import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { BallMark } from "./BallMark";
import { SetupDialog } from "./SetupDialog";
import { Icon } from "./Icons";
import { TableView } from "./TableView";
import { PlayerPanel } from "./PlayerPanel";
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

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw Error(
      typeof detail.detail === "string"
        ? detail.detail
        : "仿真请求失败，请重试。",
    );
  }
  return res.json();
}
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
  if (s.outcome === "early")
    return (
      <>
        先碰 {s.first} 号，通过组合球将 9 号送入{pocketName[s.pocket]}
        ，这一杆即可获胜。
      </>
    );
  if (s.outcome === "clear")
    return (
      <>
        先碰 {s.first} 号，将 9 号送入{pocketName[s.pocket]}后完成清台。
      </>
    );
  const action =
    spinName(s.spin) +
    "将 " +
    s.target +
    " 号送入" +
    pocketName[s.pocket] +
    "。";
  if (!s.next)
    return <>{action}从母球停点向前试打，未找到可接续的直攻或组合球。</>;
  const compare = alternate?.next?.cut;
  if (kind === "position" && compare !== undefined && compare > s.next.cut + 1)
    return (
      <>
        {action}接打 {s.next.first} 号的切角从 <b>{compare}°</b> 降至{" "}
        <b>{s.next.cut}°</b>，母球更接近下一杆的进球线。
      </>
    );
  return (
    <>
      {action}母球停稳后，接打 {s.next.first} 号的切角为 <b>{s.next.cut}°</b>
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
}: {
  a: Analysis | null;
  kind: Strategy;
  onKind: (s: Strategy) => void;
  busy: boolean;
  loading: boolean;
  ended: string;
  offsets: number[];
}) {
  const resolved = kind === "auto" ? a?.recommended : kind;
  const s = selectedShot(a, kind),
    alternate = a?.choices[resolved === "greedy" ? "position" : "greedy"];
  return (
    <aside className="advice panel">
      <div className="section-title">
        <span className="icon-tile">
          <Icon name="route" />
        </span>
        <h2>击球策略</h2>
      </div>
      <div className="strategy-switch" role="group" aria-label="策略选择">
        {strategies.map((k) => (
          <button
            key={k}
            className={kind === k ? "selected" : ""}
            aria-pressed={kind === k}
            disabled={busy}
            onClick={() => onKind(k)}
          >
            {labels[k]}
          </button>
        ))}
      </div>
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
          <div className="explanation">
            <h3>
              <Icon name="lamp" size={17} />
              {s.pocket === null ? "防守解读" : "走位解读"}
            </h3>
            <p>
              <Explanation
                shot={s}
                alternate={alternate}
                kind={resolved === "steadyAttack" ? "auto" : (resolved ?? kind)}
              />
            </p>
          </div>
          {s.pocket !== null && a?.same && (
            <small className="same">两种进攻策略选中了同一杆。</small>
          )}
          {a &&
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
              (loading ? "正在计算走位…" : a ? "暂无可行方案" : "等待球形分析")}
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
  const inFlight = useRef(false);
  const shot = selectedShot(analysis, kind);
  const stroke =
    draft ?? analysis?.breakStroke ?? recommendedStroke(balls, shot);
  const initial = useRef<Setup>({ source: "break", balls: [] }),
    revision = useRef(0),
    pending = useRef<AbortController | null>(null),
    raf = useRef(0),
    finishAnimation = useRef<(() => void) | null>(null);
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
    setHandoff(false);
    try {
      do {
        const coach = selectedShot(current, kind);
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
            selected === "steadyAttack" ? "稳定进攻" : labels[selected],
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
      } while (continuous && !manual && current);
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
          <div className="brand">
            <span className="brand-icon">
              <i />
              <i />
              <i />
            </span>
            <span>
              Cue<span className="brand-light">Master</span>
            </span>
          </div>
          <span className="mast-sep" />
          <span className="mast-sub">九球战术实验室</span>
          <button
            className="rules-button"
            onClick={() => setRules(!rules)}
            aria-expanded={rules}
          >
            <Icon name="book" size={16} />
            九球规则
          </button>
        </div>
      </header>
      <main className="wrap">
        <section className="heading">
          <div>
            <h1>
              九球训练台<span className="title-dot">.</span>
            </h1>
            <p>
              {manual
                ? "拖动瞄准线调整方向，选好击点与力度后出杆。"
                : "比较进攻与防守，观察母球停点给下一杆留下的机会。"}
            </p>
          </div>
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
        </section>
        {rules && (
          <section className="rules panel">
            <div>
              <strong>九球规则 · 默认仿真球桌</strong>
              <p>
                先碰台面最低号球。合法进 9
                即胜，可用组合球提前获胜。母球落袋、先碰错球，或碰球后无球落袋也无球碰库，均为犯规。练习中合法未进可接着打，犯规后可摆自由球继续。
              </p>
            </div>
            <button
              className="icon-button"
              aria-label="收起规则"
              onClick={() => setRules(false)}
            >
              <Icon name="close" />
            </button>
          </section>
        )}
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
            <div className="stage">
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
              {table ? (
                <TableView
                  table={table}
                  balls={balls}
                  shot={manual && !showReference ? undefined : shot}
                  playback={playback}
                  aimAngle={readyToAim ? stroke.angle : undefined}
                  onAim={
                    readyToAim && !busy
                      ? (angle) => setDraft({ ...stroke, angle })
                      : undefined
                  }
                  onPlaceCue={placing ? placeCue : undefined}
                  time={time}
                  headString={opening}
                />
              ) : (
                <div className="table-loading">正在连接球桌…</div>
              )}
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
                  {!manual && (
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
          </section>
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
              kind={kind}
              onKind={setKind}
              busy={busy}
              loading={loading}
              ended={ended}
              offsets={table?.offsets || [-0.65, 0, 0.65]}
            />
          )}
        </div>
        <section className="log panel">
          <div className="log-head">
            <div className="section-title">
              <span className="icon-tile">
                <Icon name="ledger" />
              </span>
              <h2>球局记录</h2>
            </div>
            <span>{history.length} 杆已完成</span>
          </div>
          <div className="log-body">
            <div className="initial-row">
              <span className="timeline-dot" />
              <b>初始球形</b>
              <span className="ball-list">
                {startNumbers.map((b) => (
                  <BallMark key={b.id} id={b.id} />
                ))}
              </span>
              <span className="log-description">
                {history.length ? "本次练习起点" : "通过摆球设置调整球形"}
              </span>
            </div>
            {history.map((h) => (
              <div key={h.turn} className="log-row">
                <span className="timeline-dot done" />
                <b>第 {h.turn} 杆</b>
                <span>{h.detail}</span>
                <strong>{h.reason}</strong>
              </div>
            ))}
          </div>
        </section>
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
