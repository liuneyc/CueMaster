import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, MouseEvent, PointerEvent } from "react";
import type { Table } from "./model";
import { confirmedBalls, initialReview, reviewEdited } from "./vision";
import type { PhotoCorner, PhotoReview, VisionResponse } from "./vision";

const cornerNames = ["左上", "右上", "右下", "左下"];
const numbers = Array.from({length: 10}, (_, i) => String(i));

export function VisionImport({ table, review, onReview, onRecognized }: {
  table: Table;
  review: PhotoReview | null;
  onReview: (review: PhotoReview | null) => void;
  onRecognized: (result: VisionResponse) => void;
}) {
  const imageRef = useRef<HTMLImageElement>(null);
  const readerRef = useRef<FileReader | null>(null);
  const requestRef = useRef<AbortController | null>(null);
  const [image, setImage] = useState<string | null>(null);
  const [size, setSize] = useState([1, 1]);
  const [corners, setCorners] = useState<PhotoCorner[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const result = review?.result;
  const labels = review?.labels ?? [];
  useEffect(() => () => {
    readerRef.current?.abort();
    requestRef.current?.abort();
  }, []);

  function allowReset() {
    return !review || !reviewEdited(review) || window.confirm("重新识别会重置已调整的球位和球号，是否继续？");
  }

  function reset() {
    requestRef.current?.abort();
    setCorners([]);
    setError(null);
    setBusy(false);
    onReview(null);
  }

  function chooseImage(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !allowReset()) return;
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) return setError("请选择 PNG、JPEG 或 WebP 照片。");
    if (file.size > 12 * 1024 * 1024) return setError("照片不能超过 12 MB。");
    readerRef.current?.abort();
    reset();
    setImage(null);
    const reader = new FileReader();
    readerRef.current = reader;
    reader.onerror = () => setError("照片读取失败，请重新选择。");
    reader.onload = () => {
      if (readerRef.current !== reader || typeof reader.result !== "string") return;
      setImage(reader.result);
      void recognize(reader.result, []);
    };
    reader.readAsDataURL(file);
  }

  function position(e: MouseEvent | PointerEvent) {
    const rect = imageRef.current!.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min((e.clientX - rect.left) / rect.width * size[0], size[0] - 1)),
      y: Math.max(0, Math.min((e.clientY - rect.top) / rect.height * size[1], size[1] - 1)),
    };
  }
  function mark(e: MouseEvent<HTMLImageElement>) {
    if (corners.length === 4) return;
    const pt = position(e);
    reset();
    setCorners([...corners, pt]);
  }
  function drag(e: PointerEvent<HTMLButtonElement>, index: number) {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const pt = position(e);
    if (!allowReset()) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      return;
    }
    setCorners(old => old.map((c, i) => index === i ? pt : c));
    if (review) onReview(null);
  }

  async function recognize(src: string, points: PhotoCorner[], rotation?: number) {
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch("/api/vision/recognize", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: src, corners: points.length ? points : undefined, rotation }),
        signal: controller.signal,
      });
      const data = await response.json() as VisionResponse & {detail?: string};
      if (controller.signal.aborted) return;
      if (!response.ok) throw new Error(data.detail || "识别失败，请重新选择照片。");
      if (!data.corners) { onRecognized(data); return; }
      setCorners(data.corners);
      onReview(data.corners.length ? initialReview(data) : null);
      if (!data.corners.length) setError(data.warnings.join("；"));
      else if (!data.detections.length) setError("没有找到台球，请调整四角或换一张照片。");
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "识别失败，请重试。");
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }
  const included = labels.filter(t => numbers.includes(t));
  const duplicates = new Set(included).size !== included.length;
  const ready = result && included.length > 0 && !labels.includes("") && !duplicates;
  function confirm() {
    if (!ready || !review || !result) return;
    onRecognized({...result, balls: confirmedBalls(review, table)});
  }
  return <section className="vision-import" role="region" aria-label="实物球形识别">
    <div className="vision-import-head">
      <div><h3>识别整桌照片</h3><p>上传后自动识别。可拖动角点重新标定，或依次点击左上、右上、右下、左下。</p></div>
      <span>{corners.length} / 4 个角点</span>
    </div>
    <label className="vision-file-label">选择台球照片
      <input className="vision-file" type="file" accept="image/png,image/jpeg,image/webp" aria-label="选择台球照片" onChange={chooseImage}/>
    </label>
    {image && <div className="vision-photo">
      <img ref={imageRef} src={image} alt="等待标定的台球桌照片" draggable={false} onClick={mark}
        onLoad={e => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])}
        onError={() => {reset(); setImage(null); setError("照片内容无效，请重新选择。");}}/>
      <svg className="vision-outline" viewBox={"0 0 " + size.join(" ")} aria-hidden="true">
        {corners.length === 4 && <polygon points={corners.map(p => [p.x,p.y].join(",")).join(" ")} />}
        {result?.detections.map(({bbox: b},i) => {
          if (!b || labels[i] === "skip") return null;
          const x = (b[0]+b[2])/2, y = (b[1]+b[3])/2;
          const r = .7*Math.max(b[2]-b[0],b[3]-b[1]);
          const color = labels[i] ? "white" : "#ffbc37";
          return <g key={i}>
            <circle cx={x} cy={y} r={r} stroke={color}/>
            <text x={x} y={y-r-size[0]*.004} fontSize={Math.max(...size)*.03} textAnchor="middle" fontWeight="bold" fill={color} stroke="#16281f" paintOrder="stroke">{labels[i] === "0" ? "白" : labels[i] || "?"}</text>
          </g>;
        })}
      </svg>
      {corners.map((p,i) => <button key={i} type="button" className="vision-corner" aria-label={cornerNames[i]+"角点"} disabled={busy}
        style={{left: 100*p.x/size[0]+"%",top: 100*p.y/size[1]+"%"}}
        onPointerDown={e => e.currentTarget.setPointerCapture(e.pointerId)} onPointerMove={e => drag(e,i)}>{i+1}</button>)}
    </div>}
    {busy && <p role="status">正在识别，首次加载模型需要稍等…</p>}
    {result && review && <><p>识别到 {labels.length} 颗球 · {Math.round(result.elapsedMs)} ms。可直接在下方球桌拖动圆环，确认球号后导入草稿。</p>
      <div className="vision-review">{result.detections.map((d,i) => {
        const b=d.bbox;
        const side=b ? Math.max(b[2]-b[0],b[3]-b[1])*1.42 : 1;
        return <label key={i} className={labels[i] ? "" : "pending"}>
          {b && <svg viewBox={[(b[0]+b[2]-side)/2,(b[1]+b[3]-side)/2,side,side].join(" ")}>
            <image href={image!} width={size[0]} height={size[1]}/>
          </svg>}
          <select aria-label={"第 " + (i+1) + " 颗球号"} value={labels[i]} onChange={e => onReview({...review, labels: labels.map((s,j) => j===i?e.target.value:s)})}>
            <option value="">待确认</option>{numbers.map(n => <option key={n} value={n}>{n==="0" ? "母球" : n+" 号"}</option>)}<option value="skip">排除</option>
          </select>
          <small>{Math.round(d.classificationConfidence*100)}%</small>
        </label>;
      })}</div>
      {labels.includes("") && <p role="status">黄色标记表示球号重复或置信度较低。请根据局部图选定球号，或选择排除。</p>}
      {duplicates && <p role="alert">球号重复，请改号或排除多余的球。</p>}
    </>}
    {error && <p className="vision-error" role="alert">{error}</p>}
    <div className="vision-actions">
      <button type="button" className="secondary" disabled={!image} onClick={() => {if (allowReset()) reset();}}>重选角点</button>
      {review && <button type="button" className="secondary" disabled={busy} onClick={() => onReview({...review, turns: (review.turns+1)%4})}>切换长边</button>}
      {result ? <button type="button" className="primary" disabled={busy || !ready} onClick={confirm}>确认导入草稿</button> :
        <button type="button" className="primary" disabled={busy || corners.length!==4} onClick={() => recognize(image!,corners)}>识别并导入</button>}
    </div>
  </section>;
}
