import type { KeyboardEvent, PointerEvent, ReactNode } from "react";
import { Icon } from "./Icons";
import {
  angleLabel,
  pocketName,
  tipName,
  wrapAngle,
  strategies,
  strategyLabels,
  safetyText,
} from "./model";
import type { Shot, Strategy, Stroke, Table } from "./model";

type Props = {
  stroke: Stroke;
  speedRange: Table["strokeSpeedRange"];
  onChange: (s: Stroke) => void;
  disabled: boolean;
  ended: string;
  strategy: Strategy;
  onStrategy: (kind: Strategy) => void;
  opening: boolean;
  aiEnabled: boolean;
  coachControls?: ReactNode;
  reference?: Shot;
  visible: boolean;
  onVisible: (v: boolean) => void;
  onAdopt: () => void;
  loading: boolean;
};
export function PlayerPanel({
  stroke,
  speedRange,
  onChange,
  disabled,
  ended,
  strategy,
  onStrategy,
  opening,
  aiEnabled,
  coachControls,
  reference,
  visible,
  onVisible,
  onAdopt,
  loading,
}: Props) {
  function selectTip(x: number, y: number) {
    const scale = 0.75 / Math.max(0.75, Math.hypot(x, y));
    onChange({ ...stroke, tipX: x * scale, tipY: y * scale });
  }
  function pick(e: PointerEvent<HTMLButtonElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    selectTip(
      (2 * (e.clientX - rect.left)) / rect.width - 1,
      1 - (2 * (e.clientY - rect.top)) / rect.height,
    );
  }
  function key(e: KeyboardEvent<HTMLButtonElement>) {
    const delta: Record<string, [number, number]> = {
      ArrowUp: [0, 0.05],
      ArrowDown: [0, -0.05],
      ArrowLeft: [-0.05, 0],
      ArrowRight: [0.05, 0],
    };
    if (delta[e.key]) {
      e.preventDefault();
      selectTip(stroke.tipX + delta[e.key][0], stroke.tipY + delta[e.key][1]);
    }
  }
  return (
    <aside className="advice panel player-panel">
      <div className="section-title">
        <span className="icon-tile">
          <Icon name="aim" />
        </span>
        <h2>出杆设置</h2>
      </div>
      {ended ? (
        <div className="empty-advice" role="status">
          <Icon name="flag" size={32} />
          <h3>{ended}</h3>
        </div>
      ) : (
        <>
          <fieldset disabled={disabled} className="stroke-controls">
            <div className="control-line">
              <h3>瞄准角度</h3>
              <div className="angle-adjust">
                <button
                  aria-label="减小 0.1 度"
                  onClick={() =>
                    onChange({
                      ...stroke,
                      angle: wrapAngle(stroke.angle - 0.1),
                    })
                  }
                >
                  −0.1°
                </button>
                <output aria-label="当前角度">
                  {angleLabel(stroke.angle)}
                </output>
                <button
                  aria-label="增加 0.1 度"
                  onClick={() =>
                    onChange({
                      ...stroke,
                      angle: wrapAngle(stroke.angle + 0.1),
                    })
                  }
                >
                  +0.1°
                </button>
              </div>
            </div>
            <div className="tip-control">
              <button
                type="button"
                className="tip-ball"
                aria-label="选择母球击点，可用方向键微调"
                onKeyDown={key}
                onPointerDown={(e) => {
                  if (!e.isPrimary || e.button !== 0) return;
                  e.currentTarget.setPointerCapture(e.pointerId);
                  pick(e);
                }}
                onPointerMove={(e) => {
                  if (e.currentTarget.hasPointerCapture(e.pointerId)) pick(e);
                }}
              >
                <span className="tip-limit" />
                <span
                  className="tip-cross"
                  style={{
                    left: 50 + stroke.tipX * 50 + "%",
                    top: 50 - stroke.tipY * 50 + "%",
                  }}
                />
              </button>
              <div>
                <h3>母球击点</h3>
                <strong className="tip-name">{tipName(stroke)}</strong>
                <small>上高下低，左右加塞</small>
                <button className="text-button" onClick={() => selectTip(0, 0)}>
                  击点回中
                </button>
              </div>
            </div>
            <label className="power-label" htmlFor="player-power">
              出杆速度{" "}
              <strong>
                {stroke.speed.toFixed(2)} <small>m/s</small>
              </strong>
            </label>
            <input
              id="player-power"
              type="range"
              min={speedRange.min}
              max={speedRange.max}
              step="0.05"
              value={stroke.speed}
              onChange={(e) =>
                onChange({ ...stroke, speed: Number(e.target.value) })
              }
            />
            <div className="power-limits">
              <span>轻 · {speedRange.min.toFixed(2)}</span>
              <span>重 · {speedRange.max.toFixed(2)}</span>
            </div>
          </fieldset>
          {opening ? (
            <section className="reference">
              <div className="control-line">
                <h3>练习开球</h3>
                <button
                  className="text-button"
                  disabled={disabled}
                  onClick={onAdopt}
                >
                  恢复开球参数
                </button>
              </div>
              <p>先碰 1 号。合法开球后，可从散开的球形继续练习。</p>
            </section>
          ) : (
            <section className="reference">
              <div className="control-line">
                <h3>教练参考</h3>
                <label>
                  <input
                    type="checkbox"
                    checked={visible}
                    disabled={disabled}
                    onChange={(e) => onVisible(e.target.checked)}
                  />
                  显示轨迹
                </label>
              </div>
              <div className="ref-actions">
                <select
                  aria-label="参考策略"
                  disabled={disabled}
                  value={strategy}
                  onChange={(e) => onStrategy(e.target.value as Strategy)}
                >
                  {(aiEnabled ? [...strategies, "ai"] as const : strategies).map((k) => (
                    <option key={k} value={k}>
                      {strategyLabels[k]}
                    </option>
                  ))}
                </select>
                <button
                  className="text-button"
                  disabled={!reference || disabled}
                  onClick={onAdopt}
                >
                  采用教练参数
                </button>
              </div>
              <p>
                {loading
                  ? "正在分析球形…"
                  : reference?.pocket === null
                    ? safetyText(reference)
                    : reference
                      ? "先碰 " +
                        reference.first +
                        " 号，目标为" +
                        pocketName[reference.pocket] +
                        "。"
                      : "当前没有推荐路线，可自行瞄准出杆。"}
              </p>
              {coachControls}
            </section>
          )}
        </>
      )}
    </aside>
  );
}
