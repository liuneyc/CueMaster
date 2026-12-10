import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, MouseEvent } from "react";
import type { PhotoCorner, VisionResponse } from "./vision";

const cornerNames = ["左上", "右上", "右下", "左下"];
const maxImageBytes = 12 * 1024 * 1024;

export function VisionImport({
  onRecognized,
}: {
  onRecognized: (result: VisionResponse) => void;
}) {
  const imageRef = useRef<HTMLImageElement>(null);
  const readerRef = useRef<FileReader | null>(null);
  const requestRef = useRef<AbortController | null>(null);
  const [image, setImage] = useState<string | null>(null);
  const [corners, setCorners] = useState<PhotoCorner[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(
    () => () => {
      readerRef.current?.abort();
      requestRef.current?.abort();
      requestRef.current = null;
    },
    [],
  );

  function chooseImage(event: ChangeEvent<HTMLInputElement>) {
    readerRef.current?.abort();
    requestRef.current?.abort();
    requestRef.current = null;
    setBusy(false);
    const file = event.target.files?.[0];
    setError(null);
    setCorners([]);
    setImage(null);
    if (!file) return;
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
      setError("请选择 PNG、JPEG 或 WebP 照片。");
      return;
    }
    if (file.size > maxImageBytes) {
      setError("照片不能超过 12 MB。");
      return;
    }
    const reader = new FileReader();
    readerRef.current = reader;
    reader.onerror = () => setError("照片读取失败，请重新选择。");
    reader.onload = () => {
      if (readerRef.current !== reader) return;
      if (typeof reader.result === "string") setImage(reader.result);
    };
    reader.readAsDataURL(file);
  }

  function markCorner(event: MouseEvent<HTMLImageElement>) {
    const element = imageRef.current;
    if (
      !element ||
      !element.naturalWidth ||
      !element.naturalHeight ||
      corners.length >= 4
    )
      return;
    const rect = element.getBoundingClientRect();
    const x = Math.min(
      ((event.clientX - rect.left) / rect.width) * element.naturalWidth,
      element.naturalWidth - 1,
    );
    const y = Math.min(
      ((event.clientY - rect.top) / rect.height) * element.naturalHeight,
      element.naturalHeight - 1,
    );
    setCorners((previous) => [...previous, { x, y }]);
    setError(null);
  }

  async function recognize() {
    if (!image || corners.length !== 4) return;
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch("/api/vision/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image, corners }),
        signal: controller.signal,
      });
      const payload = (await response.json()) as VisionResponse & {
        detail?: string;
      };
      if (!response.ok)
        throw new Error(payload.detail || `识别请求失败（${response.status}）`);
      if (controller.signal.aborted) return;
      onRecognized(payload);
    } catch (reason) {
      if (controller.signal.aborted) return;
      setError(reason instanceof Error ? reason.message : "照片识别失败，请重试。");
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
        setBusy(false);
      }
    }
  }

  return (
    <section className="vision-import" role="region" aria-label="实物球形识别">
      <div className="vision-import-head">
        <div>
          <h3>从俯拍照片导入</h3>
          <p>依次点击台呢内沿的左上、右上、右下、左下四角。</p>
        </div>
        <span>{corners.length} / 4 个角点</span>
      </div>
      <label className="vision-file-label">
        <span>选择台球照片</span>
        <input
          className="vision-file"
          type="file"
          accept="image/png,image/jpeg,image/webp"
          aria-label="选择台球照片"
          onChange={chooseImage}
        />
      </label>
      {image && (
        <div className="vision-photo">
          <img
            ref={imageRef}
            src={image}
            alt="等待标定的台球桌照片"
            onClick={markCorner}
            onError={() => {
              setImage(null);
              setCorners([]);
              setError("照片内容无效，请重新选择。");
            }}
          />
          {corners.map((corner, index) => {
            const element = imageRef.current;
            const left = element ? (corner.x / element.naturalWidth) * 100 : 0;
            const top = element ? (corner.y / element.naturalHeight) * 100 : 0;
            return (
              <span
                key={`${corner.x}-${corner.y}`}
                className="vision-corner"
                style={{ left: `${left}%`, top: `${top}%` }}
              >
                {index + 1}
              </span>
            );
          })}
        </div>
      )}
      <div className="vision-corner-order" aria-label="角点点击顺序">
        {cornerNames.map((name, index) => (
          <span key={name} className={index < corners.length ? "done" : ""}>
            {index + 1}. {name}
          </span>
        ))}
      </div>
      {error && (
        <p className="vision-error" role="alert">
          {error}
        </p>
      )}
      <div className="vision-actions">
        <button
          type="button"
          className="secondary"
          disabled={!corners.length || busy}
          onClick={() => {
            setCorners([]);
            setError(null);
          }}
        >
          重选角点
        </button>
        <button
          type="button"
          className="primary"
          disabled={!image || corners.length !== 4 || busy}
          onClick={recognize}
        >
          {busy ? "正在识别…" : "识别并导入"}
        </button>
      </div>
    </section>
  );
}
