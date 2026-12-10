"""Scene-level confidence, identity, and manual-correction rules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, Sequence

from .types import BallPrediction, LayoutPrediction


@dataclass(frozen=True)
class BallCorrection:
    action: Literal["add", "replace", "delete"]
    index: int | None = None
    ball: BallPrediction | None = None

    def __post_init__(self) -> None:
        if self.action not in {"add", "replace", "delete"}:
            raise ValueError("correction action must be add, replace, or delete")
        if self.action == "add" and (self.ball is None or self.index is not None):
            raise ValueError("add correction requires a ball and no index")
        if self.action == "replace" and (self.ball is None or self.index is None):
            raise ValueError("replace correction requires both index and ball")
        if self.action == "delete" and (self.index is None or self.ball is not None):
            raise ValueError("delete correction requires an index and no ball")


def resolve_scene(
    predictions: Sequence[BallPrediction],
    min_detection_confidence: float,
    min_classification_confidence: float,
) -> LayoutPrediction:
    """Apply confidence thresholds and the one-instance-per-identity rule."""

    kept: list[BallPrediction] = []
    original_indices: list[int] = []
    warnings: list[str] = []
    for index, prediction in enumerate(predictions):
        if prediction.detection_confidence < min_detection_confidence:
            warnings.append(f"low_detection_confidence:{index}")
            continue
        if prediction.classification_confidence < min_classification_confidence:
            prediction = replace(prediction, id="unknown")
            warnings.append(f"low_classification_confidence:{index}")
        kept.append(prediction)
        original_indices.append(index)

    groups: dict[str, list[int]] = {}
    for kept_index, prediction in enumerate(kept):
        if prediction.id != "unknown":
            groups.setdefault(prediction.id, []).append(kept_index)
    for label, indices in groups.items():
        if len(indices) < 2:
            continue
        winner = max(indices, key=lambda idx: kept[idx].classification_confidence)
        for kept_index in indices:
            if kept_index == winner:
                continue
            kept[kept_index] = replace(kept[kept_index], id="unknown")
            warnings.append(
                f"duplicate_identity:{label}:{original_indices[kept_index]}"
            )

    if not kept:
        warnings.append("empty_detection")
    return LayoutPrediction(balls=tuple(kept), warnings=tuple(warnings))


def apply_corrections(
    raw: LayoutPrediction, corrections: Sequence[BallCorrection]
) -> LayoutPrediction:
    """Return a corrected copy while preserving the raw layout object."""

    balls = list(raw.balls)
    for correction in corrections:
        if correction.action == "add":
            assert correction.ball is not None
            balls.append(correction.ball)
            continue
        assert correction.index is not None
        if correction.index < 0 or correction.index >= len(balls):
            raise IndexError(f"correction index {correction.index} is out of range")
        if correction.action == "replace":
            assert correction.ball is not None
            balls[correction.index] = correction.ball
        else:
            del balls[correction.index]
    warnings = list(raw.warnings)
    if corrections and "manually_corrected" not in warnings:
        warnings.append("manually_corrected")
    return LayoutPrediction(balls=tuple(balls), warnings=tuple(warnings))
