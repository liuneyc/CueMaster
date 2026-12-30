#!/usr/bin/env python3
"""用 OpenAI 兼容的 Chat Completions 接口测试模型。仅需 Python 3.9+。"""

# ===== 在这里填入你的配置，然后点击 VS Code 的「运行 Python 文件」 =====
LLM_BASE_URL = "http://127.0.0.1:8002/v1"               # 换成你的 API 基地址或完整接口地址
LLM_MODEL = "cuemaster-qwen-grpo"                       # 换成服务提供的模型名
LLM_API_KEY = ""                          # 免密时留空。请勿将真实密钥提交到 Git

SYSTEM_PROMPT = ""   # 例如 "你是一名数学老师"
PROMPT = ""          # 留空进入多轮聊天，填入问题则回答一次后退出
STREAM = False       # 改成 True 开启流式输出
TEMPERATURE = None   # 例如 0.7，None 表示沿用服务默认值
MAX_TOKENS = None    # 例如 2048，None 表示沿用服务默认值
TIMEOUT = 120        # 连接和读取超时秒数
# ===== 配置结束 =====

import argparse
import json
import math
import os
import socket
import sys
from http.client import HTTPException
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


COMMANDS = "/clear 清空对话（保留系统提示词）  /help 显示帮助  /exit 退出"
ENDPOINT = "/chat/completions"
EXAMPLES = """示例
  python3 llm_chat.py
  python3 llm_chat.py -p "介绍一下你自己"
  python3 llm_chat.py --stream --system "你是一名数学老师"
  python3 llm_chat.py --model qwen3 --temperature 0.7 --max-tokens 2048

配置优先级从高到低为命令行参数、环境变量、文件开头的配置。
本机可将接口地址保存在脚本目录下的 .cache/llm_chat_base_url，优先于文件开头的地址。
密钥可通过 LLM_API_KEY 环境变量设置。切换接口地址时不会沿用文件中的密钥。
历史仅保留在本次会话中。单次提问时，标准输出只包含回答，统计和错误写入标准错误。
"""


class ChatError(Exception):
    """可直接显示给用户的请求错误。"""


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    local_url = Path(__file__).resolve().parent / ".cache" / "llm_chat_base_url"
    default_url = local_url.read_text(encoding="utf-8").strip() if local_url.is_file() else LLM_BASE_URL
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", default_url),
                        help="API 基地址或完整接口地址（LLM_BASE_URL）")
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", LLM_MODEL), help="模型名（LLM_MODEL）")
    parser.add_argument("-p", "--prompt", default=PROMPT or None, help="单次提问")
    parser.add_argument("--system", default=os.getenv("LLM_SYSTEM", SYSTEM_PROMPT), help="系统提示词（LLM_SYSTEM）")
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=STREAM,
                        help="逐段输出并测量首字耗时")
    parser.add_argument("--temperature", type=float, default=os.getenv("LLM_TEMPERATURE", TEMPERATURE),
                        help="采样温度（LLM_TEMPERATURE）")
    parser.add_argument("--max-tokens", type=int, default=os.getenv("LLM_MAX_TOKENS", MAX_TOKENS),
                        help="最大生成 token 数（LLM_MAX_TOKENS）")
    parser.add_argument("--timeout", type=float, default=os.getenv("LLM_TIMEOUT", TIMEOUT),
                        help=f"连接和读取超时秒数（LLM_TIMEOUT，默认 {TIMEOUT}）")
    args = parser.parse_args()
    args.base_url = args.base_url.strip().rstrip("/")
    args.model = args.model.strip()
    if not args.base_url or not args.model:
        parser.error("请填写文件开头的 LLM_BASE_URL 和 LLM_MODEL。")
    try:
        url = urlsplit(args.base_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.port == 0
                or url.username is not None or url.query or url.fragment
                or any(c.isspace() or c in "\\?#" for c in args.base_url)):
            raise ValueError
    except ValueError:
        parser.error("请使用不含凭据、查询参数和片段的 HTTP 或 HTTPS 接口地址。")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("提问不能为空。")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("超时时间必须为正数。")
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        parser.error("采样温度必须在 0 到 2 之间。")
    if args.max_tokens is not None and args.max_tokens <= 0:
        parser.error("最大生成 token 数必须为正整数。")
    same_url = args.base_url.removesuffix(ENDPOINT) == LLM_BASE_URL.strip().rstrip("/").removesuffix(ENDPOINT)
    args.api_key = os.getenv("LLM_API_KEY", LLM_API_KEY if same_url else "").strip()
    if args.api_key and not all(33 <= ord(c) <= 126 for c in args.api_key):
        parser.error("LLM_API_KEY 包含无效字符。")
    return args


def make_request(args, messages):
    url = args.base_url
    if not url.endswith(ENDPOINT):
        url += ENDPOINT
    body = {"model": args.model, "messages": messages}
    if args.stream:
        body.update(stream=True, stream_options={"include_usage": True})
    if args.temperature is not None:
        body["temperature"] = args.temperature
    if args.max_tokens is not None:
        body["max_tokens"] = args.max_tokens
    request = Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    if args.api_key:
        request.add_unredirected_header("Authorization", "Bearer " + args.api_key)
    return request


def sse_events(response):
    """按空行分隔 SSE 事件，忽略注释和心跳。"""
    lines = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
        elif not line and lines:
            yield "\n".join(lines)
            lines.clear()
    if lines:
        yield "\n".join(lines)


def read_stream(response, usage):
    finished = False
    for event in sse_events(response):
        if event.strip() == "[DONE]":
            return
        chunk = json.loads(event)
        if chunk.get("error"):
            raise ChatError("模型服务返回错误，流式回复中断。")
        if chunk.get("usage"):
            usage.update(chunk["usage"])
        if not chunk.get("choices"):
            continue  # 最后一条用量事件可以没有回复内容。
        choice = chunk["choices"][0]
        if choice.get("finish_reason"):
            finished = True
        content = (choice.get("delta") or {}).get("content")
        if content:
            if not isinstance(content, str):
                raise ChatError("流式回复中的内容不是文本。")
            yield content
    if not finished:
        raise ChatError("流式回复中断，未收到结束标记。")


def show_stats(elapsed, first, usage):
    fields = [f"首字 {first:.2f}s"] if first is not None else []
    fields.append(f"总耗时 {elapsed:.2f}s")
    for label, key in (("输入", "prompt_tokens"), ("输出", "completion_tokens")):
        count = usage.get(key)
        value = f"{count} tokens" if type(count) is int and count >= 0 else "未知"
        fields.append(f"{label} {value}")
    print("[" + " | ".join(fields) + "]", file=sys.stderr)


def complete(args, messages):
    request = make_request(args, messages)
    usage = {}
    first = None
    prefix = "AI > " if args.prompt is None else ""
    start = perf_counter()
    try:
        with urlopen(request, timeout=args.timeout) as response:
            if args.stream:
                parts = []
                for part in read_stream(response, usage):
                    if not parts:
                        first = perf_counter() - start
                        print(prefix, end="")
                    print(part, end="", flush=True)
                    parts.append(part)
                answer = "".join(parts)
            else:
                result = json.load(response)
                answer = result["choices"][0]["message"]["content"]
                usage = result.get("usage") or {}
            if not isinstance(answer, str) or not answer.strip() or not isinstance(usage, dict):
                raise ChatError("未收到有效的文本回复或用量信息格式异常。")
            elapsed = perf_counter() - start
    except HTTPError as error:
        error.close()
        reason = {
            400: "请检查模型和请求参数。",
            401: "认证失败，请检查 LLM_API_KEY。",
            403: "访问被拒绝，请检查密钥和模型权限。",
            404: "未找到接口或模型，请检查地址和模型名。",
            429: "请求受限，请检查额度或稍后再试。",
        }.get(error.code, "模型服务请求失败。")
        raise ChatError(f"HTTP {error.code}，{reason}") from None
    except (OSError, HTTPException) as error:
        cause = error.reason if isinstance(error, URLError) else error
        if isinstance(cause, (socket.timeout, TimeoutError)):
            raise ChatError("请求超时，可增大 --timeout 后重试。") from None
        raise ChatError("连接失败或中断，请检查接口地址和网络。") from None
    except (ValueError, KeyError, IndexError, AttributeError, TypeError):
        raise ChatError("响应格式异常，请确认服务支持 Chat Completions 和所选输出模式。") from None
    finally:
        if first is not None:
            print(flush=True)
    if not args.stream:
        print(prefix + answer, flush=True)
    show_stats(elapsed, first, usage)
    return answer


def main():
    args = parse_args()
    initial = [{"role": "system", "content": args.system}] if args.system else []
    history = initial.copy()
    interactive = args.prompt is None
    if interactive:
        print(f"模型  {args.model}\n地址  {args.base_url}\n模式  {'流式输出' if args.stream else '完整输出'}")
        print(COMMANDS)
    while True:
        prompt = args.prompt
        if interactive:
            try:
                prompt = input("\n你 > ").strip()
            except EOFError:
                print()
                return 0
            if prompt == "/exit":
                return 0
            if prompt == "/clear":
                history = initial.copy()
                print("对话已清空。")
                continue
            if prompt == "/help":
                print(COMMANDS)
                continue
            if not prompt:
                continue
        user = {"role": "user", "content": prompt}
        try:
            answer = complete(args, history + [user])
        except ChatError as error:
            print(f"错误：{error}", file=sys.stderr)
            if not interactive:
                return 1
            continue
        if not interactive:
            return 0
        history.extend([user, {"role": "assistant", "content": answer}])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print(file=sys.stderr)
        sys.exit(130)
