"""Small integration wrapper implementing select_action(balls, candidates)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .infer import generate_action, load_model
from .protocol import compact_json, normalize_candidates


SYSTEM_PROMPT = (
    "你是九球击球策略助手。坐标单位为米，x沿长边向右、y沿短边向下；"
    "角度以向右为0度，顺时针增加。0号是母球，必须先碰最小号目标球，合法进9获胜。"
    "从候选动作中选择兼顾本杆进球稳定性和下一杆机会的打法。"
    "仅输出JSON：{\"candidate_id\":\"候选编号\"}。"
)
DEFAULT_TABLE = {
    "length": 1.9812,
    "width": 0.9906,
    "radius": 0.028575,
    "pockets": {
        "lb": [-0.029486352775479032, -0.029486352775479032],
        "lc": [0.9906, -0.0685],
        "lt": [2.0106863527754792, -0.029486352775479032],
        "rb": [-0.029486352775479032, 1.020086352775479],
        "rc": [0.9906, 1.0591],
        "rt": [2.0106863527754792, 1.020086352775479],
    },
}


class SFTAgent:
    """Load once, then implement the team-wide action-selection interface."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter_path: str | Path | None = None,
        revision: str | None = None,
        cpu_dtype: str = "bfloat16",
        max_new_tokens: int = 20,
    ) -> None:
        self.model, self.tokenizer, self.device, self.revision = load_model(
            model_name,
            Path(adapter_path) if adapter_path else None,
            revision,
            cpu_dtype=cpu_dtype,
        )
        self.max_new_tokens = max_new_tokens

    def select_action_details(
        self,
        balls: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        table: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized = normalize_candidates(candidates)
        payload = {
            "rules": "nine_ball",
            "table": table or DEFAULT_TABLE,
            "balls": balls,
            "candidates": normalized,
        }
        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": compact_json(payload)},
        ]
        result = generate_action(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            prompt=prompt,
            candidates=normalized,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=0.0,
        )
        return result

    def select_action(
        self,
        balls: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        table: dict[str, Any] | None = None,
    ) -> str:
        result = self.select_action_details(balls, candidates, table)
        if not result["valid_output"]:
            raise ValueError(
                f"invalid SFT output: {result['parse_error']}; "
                f"raw={result['raw_output']!r}"
            )
        return result["candidate_id"]


def payload_to_prompt(
    payload: dict[str, Any],
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": compact_json(payload)},
    ]


def load_payload(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("scene file must contain one JSON object")
    return value

