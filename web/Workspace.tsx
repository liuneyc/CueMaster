import { useEffect, useRef, useState } from "react";
import { BallMark } from "./BallMark";
import { Icon } from "./Icons";
import type { Ball } from "./model";

const tabs = [
  { id: "strategy", label: "击球策略", icon: "route" },
  { id: "coach", label: "AI 教练", icon: "lamp" },
  { id: "record", label: "球局记录", icon: "ledger" },
] as const;
export type WorkspaceTab = (typeof tabs)[number]["id"];
const desktopQuery = "(min-width: 741px)";

export function useDesktopWorkspace() {
  const [desktop, setDesktop] = useState(() => window.matchMedia(desktopQuery).matches);
  useEffect(() => {
    const query = window.matchMedia(desktopQuery);
    function update() { setDesktop(query.matches); }
    query.addEventListener("change", update);
    update();
    return () => query.removeEventListener("change", update);
  }, []);
  return desktop;
}

export function WorkspaceTabs({ active, onChange }: {
  active: WorkspaceTab;
  onChange: (tab: WorkspaceTab) => void;
}) {
  return (
    <div className="workspace-tabs" role="tablist" aria-label="球桌侧栏">
      {tabs.map(({ id, label, icon }, index) => (
        <button
          type="button"
          key={id}
          id={`workspace-tab-${id}`}
          role="tab"
          aria-controls={`workspace-pane-${id}`}
          aria-selected={active === id}
          tabIndex={active === id ? 0 : -1}
          onClick={() => onChange(id)}
          onKeyDown={(event) => {
            const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
            const next = step ? tabs[(index + step + tabs.length) % tabs.length]
              : event.key === "Home" ? tabs[0] : event.key === "End" ? tabs[tabs.length - 1] : undefined;
            if (next) {
              event.preventDefault();
              onChange(next.id);
              document.getElementById(`workspace-tab-${next.id}`)?.focus();
            }
          }}
        >
          <Icon name={icon} size={17} />
          {label}
        </button>
      ))}
    </div>
  );
}

type RecordEntry = { turn: number; detail: string; reason: string };
const RECORD_ROW_HEIGHT = 54;

export function GameLog({ history, startNumbers, desktop }: {
  history: RecordEntry[];
  startNumbers: Ball[];
  desktop: boolean;
}) {
  const rows = useRef<HTMLDivElement>(null);
  const [pageSize, setPageSize] = useState(4);
  const [page, setPage] = useState(0);

  useEffect(() => {
    if (!desktop || !rows.current) return;
    const target = rows.current;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.height > 0)
        setPageSize(Math.max(1, Math.floor(entry.contentRect.height / RECORD_ROW_HEIGHT)));
    });
    observer.observe(target);
    return () => observer.disconnect();
  }, [desktop]);
  useEffect(() => setPage(0), [history.length]);

  const pages = Math.max(1, Math.ceil(history.length / pageSize));
  const current = Math.min(page, pages - 1);
  const end = history.length - current * pageSize;
  const start = Math.max(0, end - pageSize);
  return (
    <section className="log panel">
      <div className="log-head">
        <div className="section-title">
          <span className="icon-tile"><Icon name="ledger" /></span>
          <h2>{desktop ? "本局" : "球局记录"}</h2>
        </div>
        <span>{history.length} 杆已完成</span>
      </div>
      <div className="log-body">
        <div className="initial-row">
          <span className="timeline-dot" />
          <b>初始球形</b>
          <span className="ball-list">
            {startNumbers.map((ball) => <BallMark key={ball.id} id={ball.id} />)}
          </span>
          <span className="log-description">
            {history.length ? "本次练习起点" : "通过摆球设置调整球形"}
          </span>
        </div>
        <div className="log-rows" ref={rows}>
          {history.map((entry, index) => (
            <div key={entry.turn} className="log-row" hidden={desktop && (index < start || index >= end)}>
              <span className="timeline-dot done" />
              <b>第 {entry.turn} 杆</b>
              <span title={desktop ? entry.detail : undefined}>{entry.detail}</span>
              <strong title={desktop ? entry.reason : undefined}>{entry.reason}</strong>
            </div>
          ))}
        </div>
        {desktop && (
          <nav className="log-pages" aria-label="球局记录分页" hidden={pages === 1}>
            <button className="text-button" disabled={current === pages - 1} onClick={() => setPage(current + 1)}>较早</button>
            <span>第 {pages - current} / {pages} 页</span>
            <button className="text-button" disabled={current === 0} onClick={() => setPage(current - 1)}>较新</button>
          </nav>
        )}
      </div>
    </section>
  );
}
