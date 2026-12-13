"""Shared prompt construction and strict JSON action parsing for all Qwen models.

Used identically by:
- 苏果 (SFT dataset formatting & inference)
- 吴博 (GRPO prompt formatting & reward parsing)
- 许迈 (BaseQwen / SFT / GRPO unified evaluation)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Collection, Literal, Mapping, Sequence

from .physics_adapter import table_metadata
from .protocol import LEAKAGE_FIELDS, normalize_balls, normalize_candidate

PromptStyle = Literal["v1", "v2"]

SYSTEM_PROMPT = (
    "你是九球台球教练与击球策略模型。"
    "坐标单位为米，x沿长边向右、y沿短边向下，角度从+x方向顺时针递增（度）。"
    "0号是母球，必须先合法接触台面上号码最小的目标球；合法将所有目标球清台获胜，提前合法进9号也可获胜。"
    "请综合考虑本杆进球稳定性、母球走位与后续连续清台收益，从给定候选动作中选择最佳的一杆。"
    '严格只输出一个JSON对象，格式为 {"action_id":"候选编号"}，不要输出任何额外解释或Markdown标记。'
)

# Exact system prompt used to train Su Guo's SFT and Wu Bo's GRPO adapters on cuemaster-data-v2.
SYSTEM_PROMPT_V2 = (
    "你是九球策略选择助手。坐标以米为单位，x向右、y向下，角度以向右为0度、顺时针增加。"
    "0号为母球，必须先碰最小号目标球；合法进9获胜，母球落袋或先碰错球犯规。"
    '比较候选动作，兼顾本杆稳定性和后续连续进球。只输出JSON：{"candidate_id":"候选编号"}。'
)

# Explicit allowlist of candidate fields exposed to the LLM (no outcome/label fields ever).
PROMPT_CANDIDATE_KEYS = (
    "action_id",
    "first",
    "target",
    "pocket",
    "angle",
    "speed",
    "tipX",
    "tipY",
    "cut",
    "travel",
    "route_type",
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def sanitize_balls_for_prompt(balls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return clean rounded ball coordinates with strict allowlisted keys."""
    return [
        {
            "id": b["id"],
            "x": round(float(b["x"]), 4),
            "y": round(float(b["y"]), 4),
        }
        for b in normalize_balls(balls)
    ]


def sanitize_candidates_for_prompt(
    candidates: Sequence[Mapping[str, Any]],
    *,
    prompt_style: PromptStyle = "v1",
) -> list[dict[str, Any]]:
    """Return clean candidate actions with strict allowlist (guarantees zero label leakage)."""
    sanitized: list[dict[str, Any]] = []
    for raw in candidates:
        norm = normalize_candidate(raw)
        if prompt_style == "v2":
            clean: dict[str, Any] = {
                "kind": str(raw.get("kind", "attack")),
                "first": norm["first"],
                "target": norm["target"],
                "pocket": norm["pocket"] or None,
                "angle": norm["angle"],
                "speed": norm["speed"],
                "tipX": norm["tipX"],
                "tipY": norm["tipY"],
                "cut": norm.get("cut"),
                "travel": norm.get("travel"),
                "candidate_id": norm["action_id"],
            }
        else:
            clean = {k: norm[k] for k in PROMPT_CANDIDATE_KEYS if k in norm}
        # Double-check invariant against accidental leakage.
        assert not LEAKAGE_FIELDS.intersection(clean.keys())
        sanitized.append(clean)
    return sanitized


def build_user_payload(
    balls: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    *,
    include_table_info: bool = True,
    prompt_style: PromptStyle = "v1",
) -> dict[str, Any]:
    """Construct the structured JSON payload placed in the user message."""
    if prompt_style == "v2":
        meta = table_metadata()
        return {
            "schema": "cuemaster-data-v2",
            "rules": "nine_ball",
            "objective": "continue_potting_then_win",
            "table": {
                "length": meta["length"],
                "width": meta["width"],
                "radius": meta["radius"],
                "pockets": meta["pockets"],
            },
            "balls": sanitize_balls_for_prompt(balls),
            "candidates": sanitize_candidates_for_prompt(candidates, prompt_style="v2"),
        }

    clean_balls = sanitize_balls_for_prompt(balls)
    lowest_ball = min((b["id"] for b in clean_balls if b["id"] != 0), default=None)
    payload: dict[str, Any] = {
        "rules": "nine_ball",
        "lowest_ball": lowest_ball,
        "remaining_object_balls": sum(1 for b in clean_balls if b["id"] != 0),
        "balls": clean_balls,
        "candidates": sanitize_candidates_for_prompt(candidates, prompt_style="v1"),
    }
    if include_table_info:
        meta = table_metadata()
        payload["table"] = {
            "length": round(meta["length"], 4),
            "width": round(meta["width"], 4),
            "radius": round(meta["radius"], 6),
            "pockets": meta["pockets"],
        }
    return payload


def build_messages(
    balls: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    *,
    include_table_info: bool = True,
    system_prompt: str | None = None,
    prompt_style: PromptStyle = "v1",
) -> list[dict[str, str]]:
    """Build standard Qwen / TRL chat messages: [system, user]."""
    sys_text = system_prompt or (SYSTEM_PROMPT_V2 if prompt_style == "v2" else SYSTEM_PROMPT)
    payload = build_user_payload(
        balls,
        candidates,
        include_table_info=include_table_info,
        prompt_style=prompt_style,
    )
    user_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_text},
    ]


def format_action_json(action_id: str) -> str:
    """Canonical assistant target string: '{"action_id":"..."}'."""
    return json.dumps({"action_id": str(action_id)}, ensure_ascii=False, separators=(",", ":"))


def build_sft_example(
    balls: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    best_action_id: str,
    *,
    include_table_info: bool = True,
) -> dict[str, Any]:
    """Build a TRL prompt-completion SFT example with zero leakage."""
    return {
        "prompt": build_messages(balls, candidates, include_table_info=include_table_info),
        "completion": [{"role": "assistant", "content": format_action_json(best_action_id)}],
    }


@dataclass(frozen=True)
class ParseResult:
    """Result of parsing and validating an LLM's JSON action output."""

    action_id: str | None
    is_valid: bool
    strict_json: bool
    error: str | None = None
    parsed_key: str | None = None
    raw_text: str = ""


def _extract_json_dict(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Return (parsed_dict, was_strict_json)."""
    stripped = text.strip()
    if not stripped:
        return None, False

    # 1. Strict raw JSON object
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence ```json ... ```
    fence = _FENCE_RE.search(stripped)
    if fence:
        try:
            obj = json.loads(fence.group(1).strip())
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            pass

    # 3. Embedded {...} object inside prose
    for match in _JSON_OBJ_RE.finditer(stripped):
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and ("action_id" in obj or "candidate_id" in obj):
                return obj, False
        except json.JSONDecodeError:
            continue

    return None, False


def parse_action_response(
    raw_text: str,
    valid_action_ids: Collection[str],
    *,
    require_strict_json: bool = False,
) -> ParseResult:
    """Parse model output into a validated action_id.

    Canonical key is `action_id`; `candidate_id` is accepted as a compatible alias
    for interoperability with `backend/coach.py`.
    Never silently invents or falls back to a default candidate on invalid output.
    """
    if not isinstance(raw_text, str):
        return ParseResult(
            action_id=None,
            is_valid=False,
            strict_json=False,
            error="non_string_output",
            raw_text=str(raw_text),
        )

    parsed, strict = _extract_json_dict(raw_text)
    if parsed is None:
        return ParseResult(
            action_id=None,
            is_valid=False,
            strict_json=False,
            error="invalid_json",
            raw_text=raw_text,
        )

    if require_strict_json and not strict:
        return ParseResult(
            action_id=None,
            is_valid=False,
            strict_json=False,
            error="non_strict_json",
            raw_text=raw_text,
        )

    parsed_key: str | None = None
    value: Any = None
    if "action_id" in parsed:
        parsed_key = "action_id"
        value = parsed["action_id"]
    elif "candidate_id" in parsed:
        parsed_key = "candidate_id"
        value = parsed["candidate_id"]
    else:
        return ParseResult(
            action_id=None,
            is_valid=False,
            strict_json=strict,
            error="missing_action_id_key",
            raw_text=raw_text,
        )

    if not isinstance(value, str) or not value.strip():
        return ParseResult(
            action_id=None,
            is_valid=False,
            strict_json=strict,
            error="invalid_action_id_type",
            parsed_key=parsed_key,
            raw_text=raw_text,
        )

    action_id = value.strip()
    if action_id not in valid_action_ids:
        return ParseResult(
            action_id=action_id,
            is_valid=False,
            strict_json=strict,
            error="unknown_action_id",
            parsed_key=parsed_key,
            raw_text=raw_text,
        )

    return ParseResult(
        action_id=action_id,
        is_valid=True,
        strict_json=strict,
        error=None,
        parsed_key=parsed_key,
        raw_text=raw_text,
    )
