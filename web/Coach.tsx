import { useEffect, useRef, useState } from "react";
import { request, RequestError } from "./api";
import { Icon } from "./Icons";
import { BallMark } from "./BallMark";
import { pocketName, spinName } from "./model";
import type { Ball, Playback, Shot, Strategy } from "./model";

type Change = { tipY: number } | { speed: number };
type Comparison = {
  replay: Playback;
  speed: number;
  tipY: number;
  hits: number;
  reason: string;
  next: { first: number; hits: number } | null;
};
type Reply = {
  reply: string;
  source: "ai" | "rule";
  comparison: Comparison | null;
};
type Selection = {
  contextId: string | null;
  shot: Shot | null;
  source: "ai" | "rule";
  strategy: string | null;
  fallback: string | null;
};
type Prompt = { message: string; change?: Change };
type Exchange = { prompt: Prompt; answer: Reply };
type Thread = {
  label: string;
  selection?: Selection;
  explanation?: Reply;
  exchanges: Exchange[];
  pending?: "selection" | "reply";
  error?: string;
  expired?: boolean;
  retry?: Prompt;
};

function post<T>(path: string, body: object, signal: AbortSignal) {
  return request<T>("/api/coach/" + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export function useCoach(
  key: string | null,
  balls: Ball[],
  strategy: Strategy,
  label: string,
) {
  const [threads, setThreads] = useState<Record<string, Thread>>({});
  const active = useRef<{ key: string; controller: AbortController } | null>(null);
  const thread = key ? threads[key] : undefined;

  function update(id: string, values: Partial<Thread>) {
    setThreads((previous) => ({
      ...previous,
      [id]: { ...(previous[id] ?? { label, exchanges: [] }), ...values },
    }));
  }

  async function send(prompt: Prompt = { message: "" }, restart = false) {
    if (!key || active.current?.key === key) return;
    const controller = new AbortController();
    const { signal } = controller;
    active.current = { key, controller };
    const previous = thread;
    if (restart && previous) {
      setThreads((all) => ({
        ...all,
        [key + ":archive:" + Date.now()]: { ...previous, pending: undefined },
      }));
      update(key, { selection: undefined, explanation: undefined, exchanges: [] });
    }
    let selection = restart ? undefined : previous?.selection;
    const exchanges = restart ? [] : previous?.exchanges ?? [];
    update(key, {
      pending: selection ? "reply" : "selection",
      error: undefined,
      expired: false,
      retry: undefined,
    });
    try {
      if (!selection || !selection.contextId) {
        selection = await post<Selection>("shot", { balls, strategy }, signal);
        if (signal.aborted) return;
        update(key, { selection, pending: "reply" });
      }
      if (!selection.contextId) return;
      // A quick retry replaces the previous fallback reply for the same question.
      const last = exchanges.at(-1);
      const revising = last?.prompt === prompt && last.answer.source === "rule";
      const history = revising ? exchanges.slice(0, -1) : exchanges;
      const payload = [
        ...(!restart && previous?.explanation
          ? [{ role: "assistant", content: previous.explanation.reply }]
          : []),
        ...history.flatMap(({ prompt, answer }) => [
          { role: "user", content: prompt.message },
          { role: "assistant", content: answer.reply },
        ]),
      ].slice(-12);
      const answer = await post<Reply>("chat", {
        contextId: selection.contextId, ...prompt, history: payload,
      }, signal);
      if (signal.aborted) return;
      if (prompt.message) update(key, { exchanges: [...history, { prompt, answer }] });
      else update(key, { explanation: answer });
      if (answer.source === "rule") update(key, { retry: prompt });
    } catch (error) {
      if (!signal.aborted) update(key, {
        error: error instanceof Error ? error.message : "教练响应失败，请重试。",
        expired: error instanceof RequestError && error.status === 410,
        retry: prompt,
      });
    } finally {
      if (active.current?.controller === controller) {
        active.current = null;
        update(key, { pending: undefined });
      }
    }
  }

  useEffect(() => {
    if (key && strategy === "ai" && !thread?.explanation && !thread?.selection?.fallback && !thread?.error)
      void send();
    return () => {
      if (key && active.current?.key === key) {
        active.current.controller.abort();
        active.current = null;
        update(key, { pending: undefined });
      }
    };
  }, [key]);

  return {
    thread,
    archive: Object.entries(threads)
      .filter(([id, item]) => id !== key && (item.explanation || item.exchanges.length))
      .reverse(),
    prepare() {
      if (!thread?.explanation && !thread?.error && !thread?.retry) void send();
    },
    ask(message: string) { void send({ message }); },
    trySpin(spin: number) {
      const alternative = spin > 0 ? -0.55 : 0.5;
      void send({ message: "保持角度和力度，换" + spinName(alternative) + "试试。", change: { tipY: alternative } });
    },
    retry() {
      if (thread?.expired) {
        void send({ message: "" }, true);
      } else {
        void send(thread?.retry);
      }
    },
    retrySelection() { void send({ message: "" }, true); },
  };
}

export type Coach = ReturnType<typeof useCoach>;

export function CoachActions({
  coach, shot, onOpen, showCompare = true,
}: {
  coach: Coach;
  shot?: Shot;
  onOpen: () => void;
  showCompare?: boolean;
}) {
  return (
    <div className="coach-actions">
      <button type="button" className="secondary" onClick={() => {
        onOpen();
        coach.prepare();
      }}>追问这杆</button>
      {showCompare && shot && (
        <button type="button" className="text-button" disabled={!!coach.thread?.pending} onClick={() => {
          onOpen();
          coach.trySpin(shot.spin);
        }}>换杆法试试</button>
      )}
    </div>
  );
}

function CoachReplies({ thread, onPreview }: { thread: Thread; onPreview?: (replay: Playback) => void }) {
  return (
    <>
      {thread.explanation && <p className="coach-reply">{thread.explanation.reply}</p>}
      {thread.exchanges.map(({ prompt, answer }, index) => (
        <div className="coach-turn" key={index}>
          <p className="coach-question">{prompt.message}</p>
          <p className="coach-reply">{answer.reply}</p>
          {answer.comparison && (
            <div className="coach-comparison">
              <span>{spinName(answer.comparison.tipY)} · {answer.comparison.speed.toFixed(2)} m/s · {answer.comparison.reason}</span>
              {onPreview && (
                <button type="button" className="text-button" onClick={() => onPreview(answer.comparison!.replay)}>
                  <Icon name="play" size={13} /> 回放对比
                </button>
              )}
            </div>
          )}
        </div>
      ))}
    </>
  );
}

export function CoachConversation({
  coach, label, contextKey, available, onClose, onPreview, docked = false, shot, trialCount = 3,
}: {
  coach: Coach;
  label: string;
  contextKey: string | null;
  available: boolean;
  onClose: () => void;
  onPreview: (replay: Playback) => void;
  docked?: boolean;
  shot?: Shot;
  trialCount?: number;
}) {
  const { thread, archive } = coach;
  const [question, setQuestion] = useState("");
  const close = useRef<HTMLButtonElement>(null);
  const messages = useRef<HTMLDivElement>(null);
  useEffect(() => { if (!docked) close.current?.focus({ preventScroll: true }); }, [docked]);
  useEffect(() => {
    if (messages.current) messages.current.scrollTop = messages.current.scrollHeight;
  }, [thread?.explanation, thread?.exchanges, thread?.pending]);
  useEffect(() => setQuestion(""), [contextKey]);
  const disabled = !available || !!thread?.pending || !!thread?.expired;
  return (
    <section className={"coach-conversation panel" + (docked ? " docked" : "")} aria-label="AI 教练对话" onKeyDown={(event) => {
      if (!docked && event.key === "Escape") {
        event.stopPropagation();
        onClose();
      }
    }}>
      {docked ? (
        <header className="coach-dock-head">
          <p>{available ? label : "等待下一杆建议"}</p>
          {shot && (
            <div className="coach-shot">
              <div className="coach-shot-route">
                <BallMark id={shot.target} /> <strong>{shot.target} 号球</strong>
                <Icon name="arrow" size={15} />
                <strong>{shot.pocket !== null ? pocketName[shot.pocket] : shot.cueRailsBefore ? "一库解球" : "直接防守"}</strong>
              </div>
              <dl className="coach-shot-stats">
                <div><dt>击点杆法</dt><dd>{spinName(shot.spin)}</dd></div>
                <div><dt>出杆速度</dt><dd>{shot.speed.toFixed(2)} <small>m/s</small></dd></div>
                <div><dt>{shot.pocket ? "本杆试打" : "合法交杆"}</dt><dd>{shot.hits} / {trialCount}</dd></div>
                {shot.next && <div><dt>下一杆试打</dt><dd>{shot.next.hits} / {trialCount}</dd></div>}
              </dl>
              {thread?.selection?.fallback && <p className="coach-status">采用现有策略 · {thread.selection.fallback}</p>}
            </div>
          )}
        </header>
      ) : (
        <header className="coach-heading">
          <span className="icon-tile"><Icon name="lamp" size={17} /></span>
          <div><h2>AI 教练</h2><p>{available ? label : "等待下一杆建议"}</p></div>
          <button ref={close} type="button" className="text-button" onClick={onClose}>收起对话</button>
        </header>
      )}
      <div className="coach-messages" ref={messages} aria-live="polite">
        {docked && thread?.explanation && <h3 className="coach-reason-title">为什么选这杆</h3>}
        {thread && <CoachReplies thread={thread} onPreview={available ? onPreview : undefined} />}
        {docked && shot && available && (
          <button type="button" className="text-button coach-dock-compare" disabled={disabled} onClick={() => coach.trySpin(shot.spin)}>
            换杆法试试
          </button>
        )}
        {thread?.pending && <p className="coach-status" role="status">
          {thread.pending === "selection" ? "正在选杆和试打…" : "正在整理试打结果…"}
        </p>}
        {thread?.selection?.contextId === null && <p className="coach-status">当前球形暂无可讲解的打法。</p>}
        {thread?.error && <p className="coach-status">{thread.error}</p>}
        {thread?.retry && !thread.pending && available && (
          <button type="button" className="text-button" onClick={coach.retry}>
            {thread.expired ? "重新打开本杆" : "重试 AI 回复"}
          </button>
        )}
        {available && !thread?.explanation && !thread?.exchanges.length && !thread?.pending && !thread?.error && (
          <button type="button" className="text-button" onClick={() => coach.ask("为什么推荐这一杆？")}>为什么推荐这一杆？</button>
        )}
        {archive.length > 0 && (
          <details className="coach-archive">
            <summary>过去的对话</summary>
            <div className="coach-archive-list">
              {archive.map(([id, archived]) => (
                <details key={id}>
                  <summary>{archived.label}</summary>
                  <CoachReplies thread={archived} />
                </details>
              ))}
            </div>
          </details>
        )}
      </div>
      <form className="coach-form" onSubmit={(event) => {
        event.preventDefault();
        if (question.trim() && !disabled) {
          coach.ask(question.trim());
          setQuestion("");
        }
      }}>
        <input aria-label="向 AI 教练提问" placeholder="追问这杆…"
          maxLength={500} value={question} disabled={disabled} onChange={(event) => setQuestion(event.target.value)} />
        <button type="submit" className="secondary" disabled={disabled || !question.trim()}>发送</button>
      </form>
    </section>
  );
}
