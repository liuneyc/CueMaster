"""Shared data, prompt, answer-parsing, and leakage checks for SFT."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


FORBIDDEN_PROMPT_KEYS = {
    "action_outcomes",
    "best_action_id",
    "best_candidate_id",
    "correct_action_id",
    "expected_action_id",
    "label",
    "labels",
    "reward",
    "ranking_key",
    "next_hits",
    "two_shot_surrogate",
    "evidence",
    "simulation_ok",
    "success",
    "outcome",
    "fouls",
    "total_potted",
    "clear",
    "selected",
}
SOURCE_METADATA_FIELDS = {"state_id", "episode_id", "step"}


class DataValidationError(ValueError):
    """Raised when a dataset row does not satisfy the shared protocol."""


def compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def pretty_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise DataValidationError(
                    f"{path}:{line_number}: invalid JSON: {error}"
                ) from error
            if not isinstance(row, dict):
                raise DataValidationError(
                    f"{path}:{line_number}: each row must be a JSON object"
                )
            rows.append(row)
    if not rows:
        raise DataValidationError(f"{path}: no data rows")
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(compact_json(dict(row)) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _walk_keys(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def find_forbidden_prompt_keys(value: Any) -> set[str]:
    return set(_walk_keys(value)).intersection(FORBIDDEN_PROMPT_KEYS)


def _validate_message(message: Any, location: str) -> dict[str, str]:
    if not isinstance(message, dict):
        raise DataValidationError(f"{location} must be an object")
    if set(message) != {"role", "content"}:
        raise DataValidationError(
            f"{location} must contain exactly role and content"
        )
    if message["role"] not in {"system", "user", "assistant"}:
        raise DataValidationError(f"{location} has unsupported role")
    if not isinstance(message["content"], str) or not message["content"].strip():
        raise DataValidationError(f"{location}.content must be non-empty text")
    return {"role": message["role"], "content": message["content"]}


def validate_payload(payload: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(payload, dict):
        raise DataValidationError("user content must decode to an object")
    forbidden = find_forbidden_prompt_keys(payload)
    if forbidden:
        raise DataValidationError(
            f"user prompt contains forbidden future/label fields: {sorted(forbidden)}"
        )
    if payload.get("rules") != "nine_ball":
        raise DataValidationError("only nine_ball scenes are supported")
    balls = payload.get("balls")
    candidates = payload.get("candidates")
    if not isinstance(balls, list) or len(balls) < 2:
        raise DataValidationError("balls must contain at least a cue ball and one object ball")
    if not isinstance(candidates, list) or not candidates:
        raise DataValidationError("candidates must be a non-empty list")

    ball_ids: set[int] = set()
    for index, ball in enumerate(balls):
        if not isinstance(ball, dict) or set(ball) != {"id", "x", "y"}:
            raise DataValidationError(f"balls[{index}] must contain id, x, y")
        if not isinstance(ball["id"], int) or not 0 <= ball["id"] <= 9:
            raise DataValidationError(f"balls[{index}].id is invalid")
        if ball["id"] in ball_ids:
            raise DataValidationError(f"duplicate ball id {ball['id']}")
        ball_ids.add(ball["id"])
        if not all(isinstance(ball[key], (int, float)) for key in ("x", "y")):
            raise DataValidationError(f"balls[{index}] coordinates must be numeric")
    if 0 not in ball_ids or 9 not in ball_ids:
        raise DataValidationError("balls must include cue ball 0 and object ball 9")

    candidate_ids: set[str] = set()
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise DataValidationError(f"candidates[{index}] must be an object")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise DataValidationError(
                f"candidates[{index}].candidate_id must be non-empty text"
            )
        if candidate_id in candidate_ids:
            raise DataValidationError(f"duplicate candidate id {candidate_id}")
        candidate_ids.add(candidate_id)
        if "label" in candidate or "reward" in candidate or "outcome" in candidate:
            raise DataValidationError(
                f"candidate {candidate_id} contains a result or reward field"
            )
    return balls, candidates


def normalize_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    normalized = []
    seen: set[str] = set()
    for candidate in candidates:
        candidate_copy = dict(candidate)
        candidate_id = candidate_copy.get("candidate_id") or candidate_copy.get(
            "action_id"
        )
        if not isinstance(candidate_id, str) or not candidate_id:
            raise DataValidationError(
                "each candidate needs candidate_id or action_id"
            )
        if candidate_id in seen:
            raise DataValidationError(f"duplicate candidate id {candidate_id}")
        seen.add(candidate_id)
        candidate_copy["candidate_id"] = candidate_id
        normalized.append(candidate_copy)
    return normalized


def decode_answer(content: str) -> tuple[str, str]:
    try:
        answer = json.loads(content)
    except json.JSONDecodeError as error:
        raise DataValidationError(f"assistant answer is not JSON: {error}") from error
    if not isinstance(answer, dict) or len(answer) != 1:
        raise DataValidationError("assistant answer must contain exactly one field")
    field, candidate_id = next(iter(answer.items()))
    if field not in {"candidate_id", "action_id"}:
        raise DataValidationError("assistant answer field must be candidate_id or action_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise DataValidationError("assistant candidate id must be non-empty text")
    return field, candidate_id


def prepare_row(row: Mapping[str, Any], location: str = "row") -> dict[str, Any]:
    allowed_fields = {"messages", *SOURCE_METADATA_FIELDS}
    if set(row) - allowed_fields:
        extra = sorted(set(row) - allowed_fields)
        raise DataValidationError(f"{location} has unsupported top-level fields: {extra}")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise DataValidationError(f"{location}.messages must contain system,user,assistant")
    clean = [
        _validate_message(message, f"{location}.messages[{index}]")
        for index, message in enumerate(messages)
    ]
    if [message["role"] for message in clean] != ["system", "user", "assistant"]:
        raise DataValidationError(
            f"{location}.messages roles must be system,user,assistant"
        )
    try:
        payload = json.loads(clean[1]["content"])
    except json.JSONDecodeError as error:
        raise DataValidationError(f"{location}: user content is not JSON: {error}") from error
    _, candidates = validate_payload(payload)
    _, candidate_id = decode_answer(clean[2]["content"])
    if candidate_id not in {candidate["candidate_id"] for candidate in candidates}:
        raise DataValidationError(
            f"{location}: answer {candidate_id} is absent from the candidate list"
        )
    return {
        "prompt": clean[:2],
        "completion": [clean[2]],
    }


def source_metadata(
    row: Mapping[str, Any],
    location: str = "row",
) -> dict[str, Any]:
    """Return state/episode metadata without adding it to the model prompt."""
    metadata: dict[str, Any] = {}
    for field in ("state_id", "episode_id"):
        if field in row:
            value = row[field]
            if not isinstance(value, str) or not value:
                raise DataValidationError(f"{location}.{field} must be non-empty text")
            metadata[field] = value
    if "step" in row:
        value = row["step"]
        if not isinstance(value, int) or value < 0:
            raise DataValidationError(f"{location}.step must be a non-negative integer")
        metadata["step"] = value
    return metadata


def scene_fingerprint(payload: Mapping[str, Any]) -> str:
    layout = sorted(
        (ball["id"], round(float(ball["x"]), 6), round(float(ball["y"]), 6))
        for ball in payload["balls"]
    )
    encoded = compact_json(layout).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def prompt_completion_from_item(
    item: Mapping[str, Any],
) -> tuple[list[dict[str, str]], str | None]:
    if "prompt" in item or "completion" in item:
        if set(item) != {"prompt", "completion"}:
            raise DataValidationError(
                "prepared rows must contain exactly prompt and completion"
            )
        prompt = [_validate_message(message, "prompt") for message in item["prompt"]]
        completion = [
            _validate_message(message, "completion") for message in item["completion"]
        ]
        if [message["role"] for message in prompt] != ["system", "user"]:
            raise DataValidationError("prompt roles must be system,user")
        if [message["role"] for message in completion] != ["assistant"]:
            raise DataValidationError("completion role must be assistant")
        payload = json.loads(prompt[1]["content"])
        validate_payload(payload)
        _, candidate_id = decode_answer(completion[0]["content"])
        if candidate_id not in {
            candidate["candidate_id"] for candidate in payload["candidates"]
        }:
            raise DataValidationError("completion candidate is absent from candidates")
        return prompt, candidate_id

    prepared = prepare_row(item)
    prompt = prepared["prompt"]
    _, candidate_id = decode_answer(prepared["completion"][0]["content"])
    return prompt, candidate_id


def parse_model_output(
    output: str, candidates: Iterable[Mapping[str, Any]]
) -> tuple[str | None, str | None]:
    """Strictly parse one JSON object and validate it against the candidate list."""
    candidate_ids = {candidate["candidate_id"] for candidate in candidates}
    text = output.strip()
    if not text:
        return None, "empty_output"
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        return None, f"invalid_json: {error.msg} at char {error.pos}"
    if not isinstance(value, dict):
        return None, "output_is_not_object"
    if set(value) not in ({"candidate_id"}, {"action_id"}):
        return None, "output_must_have_exactly_one_candidate_or_action_field"
    candidate_id = next(iter(value.values()))
    if not isinstance(candidate_id, str):
        return None, "candidate_id_not_string"
    if candidate_id not in candidate_ids:
        return None, "unknown_candidate_id"
    return candidate_id, None

