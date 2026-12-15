import { useEffect, useMemo, useRef, useState } from "react";
import { BallMark } from "./BallMark";
import { Icon } from "./Icons";
import { TableView } from "./TableView";
import { VisionImport } from "./VisionImport";
import type { Ball, PresetId, Setup, Table } from "./model";
import { confirmedBalls, initialReview, mergeRecognizedBalls, moveReviewBall, reviewBalls } from "./vision";
import type { PhotoReview, VisionResponse } from "./vision";

type ImportedPhoto = { src?: string; turns: number; original: Ball[] };

function useTablePhoto(src: string | undefined, turns: number, opacity: number) {
  const [loaded, setLoaded] = useState<{src: string; image?: HTMLImageElement}>();
  useEffect(() => {
    setLoaded(undefined);
    if (!src) return;
    const image = new Image();
    image.onload = () => setLoaded({src, image});
    image.onerror = () => setLoaded({src});
    image.src = src;
    return () => { image.onload = image.onerror = null; };
  }, [src]);
  const image = loaded?.src === src ? loaded?.image : undefined;
  const layer = useMemo(() => image && opacity > 0
    ? {image, turns, opacity: opacity / 100} : undefined, [image, turns, opacity]);
  return {layer, failed: !!src && loaded?.src === src && !image};
}

// Grid points are more than four ball radii apart. With at most nine other
// balls, there is always room for the missing ball on this six-pocket table.
function addBall(balls: Ball[], id: number, table: Table): Ball[] {
  for (const y of [0.34, 0.65, 0.48, 0.18, 0.82]) {
    for (const x of [0.24, 0.76, 0.38, 0.62, 0.5, 0.13, 0.87]) {
      const spot = { id, x: x * table.length, y: y * table.width };
      if (
        balls.every(
          (b) => Math.hypot(b.x - spot.x, b.y - spot.y) > 2.5 * table.radius,
        )
      )
        return [...balls, spot];
    }
  }
  return balls;
}

export function SetupDialog({
  table,
  current,
  onApply,
  onCancel,
}: {
  table: Table;
  current: Setup;
  onApply: (setup: Setup) => void;
  onCancel: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [visionOpen, setVisionOpen] = useState(false);
  const stage = useRef<HTMLDivElement>(null);
  const [review, setReview] = useState<PhotoReview | null>(null);
  const [imported, setImported] = useState<ImportedPhoto | null>(null);
  const [visible, setVisible] = useState(true);
  const [opacity, setOpacity] = useState(75);
  const [showNumbers, setShowNumbers] = useState(true);
  const sourceImage = visionOpen ? review?.result.rectifiedImage : imported?.src;
  const turns = review?.turns ?? imported?.turns ?? 0;
  const hasPhoto = visionOpen ? !!review : !!imported;
  const {layer, failed} = useTablePhoto(sourceImage, turns, visible ? opacity : 0);
  useEffect(() => {
    if (hasPhoto) stage.current?.scrollIntoView({block: "nearest"});
  }, [review?.result, hasPhoto]);
  const [visionMessage, setVisionMessage] = useState<string | null>(null);
  const [draft, setDraft] = useState<Setup>(() => {
    let balls = current.balls.map((b) => ({ ...b }));
    // A scratch or a finished rack may have removed one of the two required balls.
    for (const id of [0, 9])
      if (!balls.some((b) => b.id === id)) balls = addBall(balls, id, table);
    return { source: current.source, balls };
  });
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  function preset(id: PresetId) {
    setVisionOpen(false);
    setReview(null);
    setImported(null);
    setVisionMessage(null);
    setDraft({
      source: id,
      balls: table.presets[id].balls.map((b) => ({ ...b })),
    });
  }
  function toggle(id: number) {
    setVisionMessage(null);
    setDraft(({ balls }) => ({
      source: "custom",
      balls: balls.some((b) => b.id === id)
        ? balls.filter((b) => b.id !== id)
        : addBall(balls, id, table),
    }));
  }
  function move(balls: Ball[], movedId: number) {
    if (review) {
      const moved = balls.find(b => b.id === movedId);
      if (moved) setReview(moveReviewBall(review, moved, table));
      return;
    }
    setVisionMessage(null);
    setDraft((previous) => {
      const keepRack = previous.source === "break" && movedId === 0;
      return { source: keepRack ? "break" : "custom", balls };
    });
  }
  function importRecognition(result: VisionResponse) {
    const merged = mergeRecognizedBalls(draft.balls, result.balls, table);
    if (review) {
      const original = confirmedBalls({...review, positions: initialReview(result).positions}, table);
      setImported({src: result.rectifiedImage, turns: review.turns, original});
    } else setImported(null);
    setReview(null);
    setDraft({ source: "custom", balls: merged.balls });
    const summary = `已从照片导入 ${result.balls.length} 颗可辨认球（${Math.round(result.elapsedMs)} ms）。`;
    const ballNames = (ids: number[]) =>
      ids.map((id) => (id === 0 ? "母球" : `${id} 号球`)).join("、");
    const preservedText = merged.preserved.length
      ? ` 未识别到${ballNames(merged.preserved)}，已保留原位置。`
      : "";
    const relocatedText = merged.relocated.length
      ? ` 未识别到${ballNames(merged.relocated)}，因与识别球重叠，已移到空位。`
      : "";
    const extraWarnings = result.warnings.filter(
      (warning) =>
        !warning.startsWith("未识别到母球") &&
        !warning.startsWith("未识别到 9 号球"),
    );
    const warningText = extraWarnings.length
      ? ` ${extraWarnings.join("；")}`
      : "";
    setVisionMessage(summary + preservedText + relocatedText + warningText);
    setVisionOpen(false);
  }
  function resetPositions() {
    if (review) {
      setReview({...review, positions: initialReview(review.result).positions});
    } else if (imported) {
      setDraft({...draft, balls: draft.balls.map(b => imported.original.find(o => o.id === b.id) ?? b)});
      setVisionMessage("已恢复识别球的位置，手动添加的球保持原位。");
    }
  }
  const shownBalls = review ? reviewBalls(review, table) : draft.balls;
  const cue = draft.balls.find((b) => b.id === 0)!;
  const source =
    draft.source === "break" && cue.x > table.length / 4
      ? "custom"
      : draft.source;
  const restored =
    current.balls.filter((b) => b.id === 0 || b.id === 9).length < 2;
  const ballsOverlap = shownBalls.some((ball, index) =>
    shownBalls.slice(0, index).some((other) =>
      Math.hypot(ball.x - other.x, ball.y - other.y) < 2 * table.radius - 1e-6,
    ),
  );
  const manualHint = restored
    ? "已在草稿中补回落袋的母球或 9 号球。"
    : source === "break"
      ? "母球放在开球线后可练习开球。移动目标球会切换为自定义练习。"
      : "拖动球调整位置，点下方球号增减目标球。";
  return (
    <dialog
      ref={dialog}
      className="setup-dialog"
      aria-labelledby="setup-title"
      onCancel={(e) => {
        e.preventDefault();
        onCancel();
      }}
    >
      <header className="setup-head">
        <div className="section-title">
          <span className="icon-tile">
            <Icon name="adjust" />
          </span>
          <h2 id="setup-title">摆球设置</h2>
        </div>
        <button
          type="button"
          className="icon-button"
          onClick={onCancel}
          aria-label="关闭摆球设置"
        >
          <Icon name="close" />
        </button>
      </header>
      <div className="setup-content">
        <div className="setup-presets" role="group" aria-label="球形预设">
          {(["break", "lesson"] as const).map((id) => (
            <button
              type="button"
              key={id}
              aria-pressed={!visionOpen && source === id}
              onClick={() => preset(id)}
            >
              {table.presets[id].name}
            </button>
          ))}
          <button
            type="button"
            className="recognition"
            aria-pressed={visionOpen}
            onClick={() => {setReview(null); setVisionOpen(open => !open);}}
          >
            图像识别
          </button>
        </div>
        {visionOpen && <VisionImport table={table} review={review} onReview={setReview} onRecognized={importRecognition} />}
        <div className="setup-stage" ref={stage}>
          {hasPhoto && <div className="photo-controls" role="group" aria-label="实拍底图设置">
            {sourceImage && !failed ? <>
              <label><input type="checkbox" checked={visible} onChange={e => setVisible(e.target.checked)}/>显示实拍底图</label>
              <label className="photo-opacity">底图透明度
                <input type="range" min="0" max="100" step="1" value={opacity} disabled={!visible}
                  aria-label="底图透明度" onChange={e => setOpacity(Number(e.target.value))}/>
                <span>{opacity}%</span>
              </label>
            </> : <span>实拍底图不可用，可继续调球。</span>}
            <label><input type="checkbox" checked={showNumbers} onChange={e => setShowNumbers(e.target.checked)}/>显示球号</label>
            <button type="button" onClick={resetPositions}>重置球位</button>
          </div>}
          <TableView
            table={table}
            balls={shownBalls}
            onMove={visionOpen && !review ? undefined : move}
            headString={!review && draft.source === "break"}
            photo={layer}
            reviewLabels={review?.labels}
            showNumbers={!hasPhoto || showNumbers}
          />
        </div>
        <p className="setup-hint" role="status">
          {ballsOverlap
            ? "球位重叠，请拖开后再应用球形。"
            : review ? "拖动标记对齐照片中的球心。核对上方球号后确认导入草稿。" : visionMessage ?? manualHint}
        </p>
        <div className="setup-count">
          <h3>{review ? "预览球数" : "场上目标球"}</h3>
          <span>{review ? shownBalls.length : (draft.balls.length - 1) + " / 9"} 颗</span>
        </div>
        <div className="editor-balls" role="group" aria-label="选择目标球">
          {Array.from({ length: 9 }, (_, i) => i + 1).map((id) => (
            <button
              key={id}
              type="button"
              aria-label={id + " 号球"}
              aria-pressed={review ? review.labels.includes(String(id)) : draft.balls.some((b) => b.id === id)}
              disabled={visionOpen || id === 9}
              title={id === 9 ? "9 号球固定保留" : undefined}
              onClick={() => toggle(id)}
            >
              <BallMark id={id} />
            </button>
          ))}
        </div>
      </div>
      <div className="setup-actions">
        <button className="secondary" onClick={onCancel}>
          取消
        </button>
        <button
          className="primary"
          disabled={ballsOverlap || visionOpen}
          title={visionOpen ? "请先确认导入草稿，或再次点击图像识别退出。" : undefined}
          onClick={() => onApply({ source, balls: draft.balls })}
        >
          <Icon name="check" size={16} />
          应用球形
        </button>
      </div>
    </dialog>
  );
}
