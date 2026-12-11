import { useEffect, useRef, useState } from "react";
import { request } from "./api";
import { Icon } from "./Icons";

const endpoint = "/api/settings/llm";

export type ModelStatus = {
  aiCoachEnabled: boolean;
  aiCoachRevision: string | null;
};

type Settings = ModelStatus & {
  source: "web" | "environment" | "none";
  baseUrl: string;
  model: string;
  hasApiKey: boolean;
};

type ConnectionResult = { status: string; message: string; elapsedMs?: number };

const sourceLabel = {
  web: "使用网页保存的配置",
  environment: "使用环境变量配置",
  none: "尚未配置模型",
};

export function ModelSettingsDialog({ onClose, onChange }: {
  onClose: () => void;
  onChange: (status: ModelStatus) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const title = useRef<HTMLHeadingElement>(null);
  const active = useRef<AbortController | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [operation, setOperation] = useState<"load" | "test" | "save" | "clear" | null>("load");
  const [notice, setNotice] = useState<{ text: string; ok: boolean } | null>(null);

  function apply(next: Settings) {
    setSettings(next);
    setBaseUrl(next.baseUrl);
    setModel(next.model);
    setApiKey("");
  }

  async function run(action: NonNullable<typeof operation>) {
    if (active.current) return;
    const controller = new AbortController();
    const { signal } = controller;
    active.current = controller;
    setOperation(action);
    setNotice(null);
    const draft = {
      baseUrl: baseUrl.trim(),
      model: model.trim(),
      ...(apiKey.trim() ? { apiKey } : {}),
    };
    try {
      if (action === "load") {
        const next = await request<Settings>(endpoint, { signal, cache: "no-store" });
        if (!signal.aborted) apply(next);
      } else if (action === "test") {
        const result = await request<ConnectionResult>(endpoint + "/test", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(draft), signal,
        });
        if (!signal.aborted) setNotice({
          ok: result.status === "ok",
          text: result.elapsedMs !== undefined ? result.message + " " + result.elapsedMs + " ms" : result.message,
        });
      } else {
        const next = await request<Settings>(endpoint, action === "save" ? {
          method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(draft), signal,
        } : { method: "DELETE", signal });
        if (signal.aborted) return;
        apply(next);
        onChange(next);
        setNotice({
          ok: true,
          text: action === "save" ? "已保存，AI 教练现在使用这套配置。"
            : next.source === "environment" ? "已清除网页配置，现已恢复环境变量配置。"
              : "已清除网页配置。",
        });
      }
    } catch (error) {
      if (!signal.aborted) setNotice({
        ok: false,
        text: error instanceof Error ? error.message : "设置请求失败，请重试。",
      });
    } finally {
      if (active.current === controller) {
        active.current = null;
        if (!signal.aborted) setOperation(null);
      }
    }
  }

  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    title.current?.focus({ preventScroll: true });
    void run("load");
    return () => {
      active.current?.abort();
      active.current = null;
      element.close();
    };
  }, []);

  const canSubmit = !!settings && !operation && !!baseUrl.trim() && !!model.trim();
  const retainedKey = settings?.hasApiKey && baseUrl.trim().replace(/\/+$/, "") === settings.baseUrl;
  const busy = operation === "save" || operation === "clear";

  return (
    <dialog
      ref={dialog}
      className="rules-dialog model-settings"
      aria-labelledby="model-settings-title"
      onClose={onClose}
      onCancel={(event) => { if (busy) event.preventDefault(); }}
    >
      <header className="rules-head">
        <div className="section-title">
          <span className="icon-tile"><Icon name="adjust" /></span>
          <h2 id="model-settings-title" ref={title} tabIndex={-1}>模型 API 设置</h2>
        </div>
        <button
          className="icon-button"
          type="button"
          aria-label="关闭模型设置"
          disabled={busy}
          onClick={() => dialog.current?.close()}
        ><Icon name="close" /></button>
      </header>
      <form
        className="model-settings-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (canSubmit) void run("save");
        }}
      >
        <div className="model-settings-body">
          {settings && (
            <>
              <p className="model-settings-source">
                <i aria-hidden="true" className={settings.aiCoachEnabled ? "connected" : undefined} />
                {sourceLabel[settings.source]}
              </p>
              <fieldset disabled={!!operation} className="model-settings-fields">
                <label htmlFor="llm-url">API 地址</label>
                <input
                  id="llm-url" type="url" spellCheck={false} required maxLength={2048}
                  value={baseUrl} placeholder="https://api.example.com/v1"
                  aria-describedby="llm-url-hint"
                  onChange={(event) => {
                    setBaseUrl(event.target.value);
                    setApiKey("");
                    setNotice(null);
                  }}
                />
                <p id="llm-url-hint">输入兼容 Chat Completions 的基地址或完整接口地址。</p>
                <label htmlFor="llm-model">模型名</label>
                <input
                  id="llm-model" autoComplete="off" spellCheck={false} required maxLength={256}
                  value={model} placeholder="填写服务商提供的模型名"
                  onChange={(event) => { setModel(event.target.value); setNotice(null); }}
                />
                <label htmlFor="llm-key">API 密钥</label>
                <input
                  id="llm-key" type="password" autoComplete="new-password" maxLength={4096}
                  value={apiKey} placeholder={retainedKey ? "已配置，留空沿用" : "免密服务可留空"}
                  aria-describedby="llm-key-hint"
                  onChange={(event) => { setApiKey(event.target.value); setNotice(null); }}
                />
                <p id="llm-key-hint">密钥由演示机保存和调用。同一地址留空时可沿用已配置的密钥。</p>
              </fieldset>
            </>
          )}
          {operation === "load" && <p role="status">正在读取模型配置…</p>}
          {!settings && !operation && (
            <button type="button" className="secondary" onClick={() => void run("load")}>重新读取</button>
          )}
          {notice && (
            <p
              className={"model-settings-notice" + (notice.ok ? " is-success" : "")}
              role={notice.ok ? "status" : "alert"}
            >{notice.text}</p>
          )}
        </div>
        {settings && (
          <div className="model-settings-actions">
            <button type="button" className="text-button" disabled={!!operation || settings.source !== "web"}
              onClick={() => void run("clear")}>
              {operation === "clear" ? "正在清除…" : "清除网页配置"}
            </button>
            <button type="button" className="secondary" disabled={!canSubmit}
              onClick={() => {
                if (dialog.current?.querySelector("form")?.reportValidity()) void run("test");
              }}>
              {operation === "test" ? "正在测试…" : "测试连接"}
            </button>
            <button type="submit" className="primary" disabled={!canSubmit}>
              {operation === "save" ? "正在保存…" : "保存"}
            </button>
          </div>
        )}
      </form>
    </dialog>
  );
}
