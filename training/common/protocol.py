"""Unified Group 2 data protocol, validation, reward calculation, and JSONL I/O."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from math import dist, isfinite
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from backend.physics import LENGTH, MAX_STROKE_SPEED, MIN_STROKE_SPEED, RADIUS, WIDTH

PROTOCOL_VERSION = "1.0.0"

# Fields that MUST NEVER appear in any LLM prompt to prevent label/outcome leakage.
LEAKAGE_FIELDS = frozenset(
    {
        "best_action_id",
        "action_outcomes",
        "tied_best_action_ids",
        "reward",
        "total_potted",
        "clear",
        "early_win",
        "win",
        "fouls",
        "termination_reason",
        "search_budget",
    }
)


@dataclass(frozen=True)
class RewardWeights:
    """Shared reward weights aligned between dataset construction (薛文琦) and GRPO (吴博).

    Default formula from Group 2 handbook Section 6 Step 2:
        R = pot_weight * total_potted + clear_bonus * int(clear)
            + early_win_bonus * int(early_win) - foul_penalty * fouls
    Invalid model outputs receive `invalid_output_penalty` directly.
    """

    pot_weight: float = 1.0
    clear_bonus: float = 5.0
    early_win_bonus: float = 0.0
    foul_penalty: float = 3.0
    invalid_output_penalty: float = -5.0


def compute_reward(
    outcome: Mapping[str, Any],
    weights: RewardWeights | None = None,
) -> float:
    """Compute scalar reward from a candidate action outcome dict."""
    w = weights or RewardWeights()
    total_potted = int(outcome.get("total_potted", 0))
    clear = bool(outcome.get("clear", False))
    early_win = bool(outcome.get("early_win", False))
    fouls = int(outcome.get("fouls", 0))
    return (
        w.pot_weight * total_potted
        + w.clear_bonus * int(clear)
        + w.early_win_bonus * int(early_win)
        - w.foul_penalty * fouls
    )


def normalize_ball(ball: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a ball mapping into canonical {'id': int, 'x': float, 'y': float}."""
    ball_id = int(ball["id"])
    x = float(ball["x"])
    y = float(ball["y"])
    return {"id": ball_id, "x": x, "y": y}


def normalize_balls(balls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize and sort balls by id ascending (0=cue ball, 1..9=object balls)."""
    return sorted((normalize_ball(b) for b in balls), key=lambda b: b["id"])


def normalize_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a candidate action into canonical Group 2 schema.

    Canonical ID key is `action_id`; `candidate_id` is accepted as a compatible alias.
    Canonical target key is `target`; `target_ball` is accepted as a compatible alias.
    """
    action_id = candidate.get("action_id")
    if action_id is None:
        action_id = candidate.get("candidate_id")
    if not isinstance(action_id, str) or not action_id.strip():
        raise ValueError("Candidate must include a non-empty string 'action_id' (or 'candidate_id').")

    target = candidate.get("target")
    if target is None:
        target = candidate.get("target_ball")
    if target is None:
        raise ValueError(f"Candidate {action_id!r} missing 'target' (or 'target_ball').")

    first = candidate.get("first", target)
    normalized: dict[str, Any] = {
        "action_id": action_id.strip(),
        "first": int(first),
        "target": int(target),
        "pocket": str(candidate.get("pocket", "")),
        "angle": round(float(candidate["angle"]) % 360.0, 6) % 360.0,
        "speed": round(float(candidate["speed"]), 4),
        "tipX": round(float(candidate.get("tipX", 0.0)), 4),
        "tipY": round(float(candidate.get("tipY", candidate.get("spin", 0.0))), 4),
    }
    if "cut" in candidate and candidate["cut"] is not None:
        normalized["cut"] = round(float(candidate["cut"]), 4)
    if "travel" in candidate and candidate["travel"] is not None:
        normalized["travel"] = round(float(candidate["travel"]), 6)
    if "route_type" in candidate and candidate["route_type"] is not None:
        normalized["route_type"] = str(candidate["route_type"])
    elif "routeType" in candidate and candidate["routeType"] is not None:
        normalized["route_type"] = str(candidate["routeType"])
    else:
        normalized["route_type"] = "direct"
    return normalized


def validate_balls(
    balls: Sequence[Mapping[str, Any]],
    *,
    min_object_balls: int = 1,
    max_object_balls: int = 9,
) -> list[str]:
    """Validate nine-ball table layout against backend/app.py & backend/physics.py rules."""
    errors: list[str] = []
    if not balls:
        return ["balls must not be empty"]

    seen_ids: set[int] = set()
    coords: list[tuple[int, float, float]] = []
    for idx, raw in enumerate(balls):
        try:
            ball = normalize_ball(raw)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"balls[{idx}] invalid: {exc}")
            continue
        bid, x, y = ball["id"], ball["x"], ball["y"]
        if not (0 <= bid <= 9):
            errors.append(f"balls[{idx}] id={bid} out of range [0, 9]")
        if bid in seen_ids:
            errors.append(f"duplicate ball id={bid}")
        seen_ids.add(bid)
        if not (isfinite(x) and isfinite(y)):
            errors.append(f"ball {bid} has non-finite coordinate ({x}, {y})")
        elif not (-RADIUS <= x <= LENGTH + RADIUS and -RADIUS <= y <= WIDTH + RADIUS):
            errors.append(
                f"ball {bid} coordinate ({x:.4f}, {y:.4f}) outside table bounds "
                f"([{-RADIUS:.4f}, {LENGTH + RADIUS:.4f}] x [{-RADIUS:.4f}, {WIDTH + RADIUS:.4f}])"
            )
        coords.append((bid, x, y))

    if 0 not in seen_ids:
        errors.append("missing cue ball (id=0)")
    if 9 not in seen_ids:
        errors.append("missing nine ball (id=9)")

    object_count = len(seen_ids - {0})
    if not (min_object_balls <= object_count <= max_object_balls):
        errors.append(
            f"object ball count {object_count} outside [{min_object_balls}, {max_object_balls}]"
        )

    for i, (bid_a, ax, ay) in enumerate(coords):
        for bid_b, bx, by in coords[:i]:
            if isfinite(ax) and isfinite(ay) and isfinite(bx) and isfinite(by):
                if dist((ax, ay), (bx, by)) < 2 * RADIUS - 1e-6:
                    errors.append(
                        f"balls {bid_b} and {bid_a} overlap (dist={dist((ax, ay), (bx, by)):.6f} < {2 * RADIUS:.6f})"
                    )
    return errors


def validate_candidates(candidates: Sequence[Mapping[str, Any]]) -> list[str]:
    """Validate candidate action list and ensure no leakage fields are embedded."""
    errors: list[str] = []
    if not candidates:
        return ["candidates must not be empty"]

    seen_ids: set[str] = set()
    for idx, cand in enumerate(candidates):
        leaked = LEAKAGE_FIELDS.intersection(cand.keys())
        if leaked:
            errors.append(f"candidates[{idx}] contains forbidden leakage fields: {sorted(leaked)}")
        try:
            norm = normalize_candidate(cand)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"candidates[{idx}] invalid: {exc}")
            continue
        aid = norm["action_id"]
        if aid in seen_ids:
            errors.append(f"duplicate candidate action_id={aid!r}")
        seen_ids.add(aid)
        if not (MIN_STROKE_SPEED <= norm["speed"] <= MAX_STROKE_SPEED):
            errors.append(
                f"candidate {aid} speed={norm['speed']} outside [{MIN_STROKE_SPEED}, {MAX_STROKE_SPEED}]"
            )
        if not (-0.75 <= norm["tipX"] <= 0.75 and -0.75 <= norm["tipY"] <= 0.75):
            errors.append(f"candidate {aid} tip offset ({norm['tipX']}, {norm['tipY']}) outside [-0.75, 0.75]")
    return errors


def validate_dataset_record(
    record: Mapping[str, Any],
    *,
    require_labels: bool = True,
) -> list[str]:
    """Validate a unified Group 2 JSONL record."""
    errors: list[str] = []
    for req in ("state_id", "episode_id", "balls", "candidates"):
        if req not in record:
            errors.append(f"missing required field '{req}'")
    if "balls" in record:
        errors.extend(validate_balls(record["balls"]))
    if "candidates" in record:
        errors.extend(validate_candidates(record["candidates"]))

    cand_ids = set()
    for c in record.get("candidates", []):
        aid = c.get("action_id") or c.get("candidate_id")
        if isinstance(aid, str):
            cand_ids.add(aid)

    if require_labels:
        best_id = record.get("best_action_id")
        if not isinstance(best_id, str) or best_id not in cand_ids:
            errors.append(f"best_action_id={best_id!r} not found in candidate action_ids")
        outcomes = record.get("action_outcomes")
        if not isinstance(outcomes, Mapping):
            errors.append("missing or invalid 'action_outcomes' mapping")
        else:
            missing = cand_ids - set(outcomes.keys())
            if missing:
                errors.append(f"action_outcomes missing candidate keys: {sorted(missing)}")
            for aid, out in outcomes.items():
                if not isinstance(out, Mapping):
                    errors.append(f"action_outcomes[{aid!r}] must be an object")
                    continue
                for key in ("total_potted", "clear", "fouls"):
                    if key not in out:
                        errors.append(f"action_outcomes[{aid!r}] missing '{key}'")
    return errors


@dataclass
class EpisodeSpec:
    """Initial table layout specification for independent evaluation episodes."""

    episode_id: str
    balls: list[dict[str, Any]]
    num_object_balls: int = 0
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.balls = normalize_balls(self.balls)
        if self.num_object_balls <= 0:
            self.num_object_balls = sum(1 for b in self.balls if b["id"] != 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts, skipping blank lines."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object per line")
            records.append(obj)
    return records


def save_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]], *, append: bool = False) -> None:
    """Write dicts as UTF-8 JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with target.open(mode, encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _extract_balls_from_record(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract ball coordinates from v1 records or cuemaster-data-v2 chat records."""
    if "balls" in rec:
        return normalize_balls(rec["balls"])
    for key in ("messages", "prompt"):
        msgs = rec.get(key)
        if isinstance(msgs, list):
            for msg in msgs:
                if isinstance(msg, Mapping) and msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        payload = json.loads(content)
                        if isinstance(payload, Mapping) and "balls" in payload:
                            return normalize_balls(payload["balls"])
    raise ValueError("Record missing 'balls' (and no user JSON payload with 'balls' found).")


def load_test_episodes(path: str | Path) -> list[EpisodeSpec]:
    """Load unique initial test episodes from v1 test.jsonl, cuemaster-data-v2 test.jsonl, or EpisodeSpec JSONL.

    If a test.jsonl contains multiple states per episode_id (e.g., expanded rollout states),
    only the first state (smallest step_index/step, or first appearance in file) per episode_id
    is kept as the initial board state.
    """
    raw_records = load_jsonl(path)
    by_episode: dict[str, tuple[int, int, dict[str, Any]]] = {}
    for order, rec in enumerate(raw_records):
        ep_id = str(rec.get("episode_id") or rec.get("state_id") or f"ep_{order:06d}")
        step_idx = int(rec.get("step_index", rec.get("step", 0)))
        prev = by_episode.get(ep_id)
        if prev is None or (step_idx, order) < (prev[0], prev[1]):
            by_episode[ep_id] = (step_idx, order, rec)

    episodes: list[EpisodeSpec] = []
    for ep_id, (_, _, rec) in sorted(by_episode.items(), key=lambda kv: kv[1][1]):
        balls = _extract_balls_from_record(rec)
        errs = validate_balls(balls)
        if errs:
            raise ValueError(f"Invalid test episode {ep_id!r}: {'; '.join(errs)}")
        meta = dict(rec.get("metadata", {}))
        if "state_id" in rec:
            meta.setdefault("initial_state_id", rec["state_id"])
        episodes.append(
            EpisodeSpec(
                episode_id=ep_id,
                balls=balls,
                num_object_balls=int(rec.get("num_object_balls", len(balls) - 1)),
                seed=rec.get("seed"),
                metadata=meta,
            )
        )
    return episodes
