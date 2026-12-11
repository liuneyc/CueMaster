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
  cueRailLabel?: string | null;
  next: { first: number; hits: number } | null;
};
type Reply = {
  reply: string;
  source: "ai" | "rule";
  notice?: string;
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
  pendingQuestion?: string;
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
        [key + ":archive:" + Date.now()]: { ...previous, pending: undefined, pendingQuestion: undefined },
      }));
      update(key, { selection: undefined, explanation: undefined, exchanges: [] });
    }
    let selection = restart ? undefined : previous?.selection;
    const exchanges = restart ? [] : previous?.exchanges ?? [];
    update(key, {
      pending: selection ? "reply" : "selection",
      pendingQuestion: prompt.message || undefined,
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
        ...(!restart && previous?.explanation?.reply
          ? [{ role: "assistant", content: previous.explanation.reply }]
          : []),
        ...history.flatMap(({ prompt, answer }) => answer.reply ? [
          { role: "user", content: prompt.message },
          { role: "assistant", content: answer.reply },
        ] : []),
      ].slice(-12);
      const answer = await post<Reply>("chat", {
        contextId: selection.contextId, ...prompt, history: payload,
      }, signal);
      if (signal.aborted) return;
      if (prompt.message) update(key, { exchanges: [...history, { prompt, answer }] });
      else update(key, { explanation: answer });
      if (answer.notice) update(key, { retry: prompt });
    } catch (error) {
      if (!signal.aborted) update(key, {
        error: error instanceof Error ? error.message : "教练响应失败，请重试。",
        expired: error instanceof RequestError && error.status === 410,
        retry: prompt,
      });
    } finally {
      if (active.current?.controller === controller) {
        active.current = null;
        update(key, { pending: undefined, pendingQuestion: undefined });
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
        update(key, { pending: undefined, pendingQuestion: undefined });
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
      void send({ message: "保持角度和力度，用" + spinName(spin) + "试试。", change: { tipY: spin } });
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

const strokeSpins = [0.5, 0, -0.55];

function SpinChoices({ onSpin, disabled }: {
  onSpin: (spin: number) => void;
  disabled: boolean;
}) {
  return (
    <details className="coach-spins">
      <summary className="text-button">换杆法试试</summary>
      <div role="group" aria-label="对比杆法">
        {strokeSpins.map((spin) => (
          <button key={spin} type="button" className="secondary" disabled={disabled} onClick={(event) => {
            event.currentTarget.closest("details")?.removeAttribute("open");
            onSpin(spin);
          }}>{spinName(spin)}</button>
        ))}
      </div>
    </details>
  );
}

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
        <SpinChoices disabled={!!coach.thread?.pending || !!coach.thread?.expired} onSpin={(spin) => {
          onOpen();
          coach.trySpin(spin);
        }} />
      )}
    </div>
  );
}

function CoachReplies({ thread, onPreview }: { thread: Thread; onPreview?: (replay: Playback) => void }) {
  return (
    <>
      {thread.explanation?.reply && <p className="coach-reply">{thread.explanation.reply}</p>}
      {thread.explanation?.notice && <p className="coach-status">{thread.explanation.notice}</p>}
      {thread.exchanges.map(({ prompt, answer }, index) => (
        <div className="coach-turn" key={index}>
          <p className="coach-question">{prompt.message}</p>
          {answer.reply && <p className="coach-reply">{answer.reply}</p>}
          {answer.notice && <p className="coach-status">{answer.notice}</p>}
          {answer.comparison && (
            <div className="coach-comparison">
              <span>{[answer.comparison.cueRailLabel, spinName(answer.comparison.tipY), answer.comparison.reason]
                .filter(Boolean).join(" · ")}</span>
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
  coach, label, contextKey, available, onClose, onPreview, docked = false, shot,
}: {
  coach: Coach;
  label: string;
  contextKey: string | null;
  available: boolean;
  onClose: () => void;
  onPreview: (replay: Playback) => void;
  docked?: boolean;
  shot?: Shot;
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
              <p className="coach-shot-cue">
                {shot.pocket === null
                  ? "练习看看怎样让对手下一杆更难打"
                  : shot.next ? <>用{spinName(shot.spin)}，留意母球能不能顺势接打 {shot.next.first} 号</>
                    : <>用{spinName(shot.spin)}，出杆后留意母球停在哪里</>}
              </p>
              {thread?.selection?.fallback && <p className="coach-status">本杆为规则推荐</p>}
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
        {docked && thread?.explanation?.reply && <h3 className="coach-reason-title">这一杆怎么打</h3>}
        {thread && <CoachReplies thread={thread} onPreview={available ? onPreview : undefined} />}
        {thread?.pendingQuestion && (
          <div className="coach-turn"><p className="coach-question">{thread.pendingQuestion}</p></div>
        )}
        {available && shot?.pocket === null && !thread?.pending && !thread?.exchanges.length && (
          <button type="button" className="text-button coach-dock-compare" onClick={() => coach.ask("这局有进攻的办法吗？")}>
            有进攻的办法吗？
          </button>
        )}
        {shot && available && <SpinChoices disabled={disabled} onSpin={coach.trySpin} />}
        {thread?.pending && <p className="coach-status" role="status">
          {thread.pending === "selection" ? "教练正在看球形…" : "教练正在想这杆…"}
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
        <input aria-label="向 AI 教练提问" placeholder="例如：母球想留在哪儿？"
          maxLength={500} value={question} disabled={disabled} onChange={(event) => setQuestion(event.target.value)} />
        <button type="submit" className="secondary" disabled={disabled || !question.trim()}>发送</button>
      </form>
    </section>
  );
}
