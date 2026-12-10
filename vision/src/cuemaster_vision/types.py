"""Stable data contracts shared by recognition, review, and integration code."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


CLASS_NAMES = (
    "cue",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "unknown",
)


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_confidence(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} confidence must be within [0, 1]")


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def __post_init__(self) -> None:
        _require_finite("point.x", self.x)
        _require_finite("point.y", self.y)

    def to_dict(self) -> dict[str, float]:
        return {"x": float(self.x), "y": float(self.y)}


@dataclass(frozen=True)
class TableCorners:
    top_left: Point
    top_right: Point
    bottom_right: Point
    bottom_left: Point

    def as_tuple(self) -> tuple[Point, Point, Point, Point]:
        return (self.top_left, self.top_right, self.bottom_right, self.bottom_left)

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {
            "top_left": self.top_left.to_dict(),
            "top_right": self.top_right.to_dict(),
            "bottom_right": self.bottom_right.to_dict(),
            "bottom_left": self.bottom_left.to_dict(),
        }


@dataclass(frozen=True)
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        for name, value in (
            ("x_min", self.x_min),
            ("y_min", self.y_min),
            ("x_max", self.x_max),
            ("y_max", self.y_max),
        ):
            _require_finite(name, value)
        if self.x_min < 0 or self.y_min < 0:
            raise ValueError("bounding box coordinates must be non-negative")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("bounding box must have positive width and height")

    @property
    def center(self) -> Point:
        return Point((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    def to_dict(self) -> dict[str, float]:
        return {
            "x_min": float(self.x_min),
            "y_min": float(self.y_min),
            "x_max": float(self.x_max),
            "y_max": float(self.y_max),
        }


@dataclass(frozen=True)
class BallDetection:
    bbox: BoundingBox
    confidence: float

    def __post_init__(self) -> None:
        _require_confidence("detection", self.confidence)


@dataclass(frozen=True)
class BallClassification:
    label: str
    confidence: float
    probabilities: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.label not in CLASS_NAMES:
            raise ValueError(f"classification label must be one of {CLASS_NAMES}")
        _require_confidence("classification", self.confidence)
        if self.probabilities:
            if len(self.probabilities) != len(CLASS_NAMES):
                raise ValueError("classification probabilities must match CLASS_NAMES")
            for value in self.probabilities:
                _require_confidence("class probability", value)


@dataclass(frozen=True)
class BallPrediction:
    id: str
    x: float
    y: float
    detection_confidence: float
    classification_confidence: float
    bbox: BoundingBox

    def __post_init__(self) -> None:
        if self.id not in CLASS_NAMES:
            raise ValueError(f"ball label must be one of {CLASS_NAMES}")
        if not math.isfinite(self.x) or not math.isfinite(self.y):
            raise ValueError("normalized coordinates must be finite")
        if not 0.0 <= self.x <= 1.0 or not 0.0 <= self.y <= 1.0:
            raise ValueError("normalized coordinates must lie within [0, 1]")
        _require_confidence("detection", self.detection_confidence)
        _require_confidence("classification", self.classification_confidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "x": float(self.x),
            "y": float(self.y),
            "detection_confidence": float(self.detection_confidence),
            "classification_confidence": float(self.classification_confidence),
            "bbox": self.bbox.to_dict(),
        }


@dataclass(frozen=True)
class LayoutPrediction:
    balls: tuple[BallPrediction, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "balls": [ball.to_dict() for ball in self.balls],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class RecognitionResult:
    image_width: int
    image_height: int
    table_corners: TableCorners
    raw_prediction: LayoutPrediction
    corrected_layout: LayoutPrediction | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image dimensions must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "coordinate_system": "normalized_bottom_left",
            "image_size": {
                "width": int(self.image_width),
                "height": int(self.image_height),
            },
            "table_corners": self.table_corners.to_dict(),
            "raw_prediction": self.raw_prediction.to_dict(),
            "corrected_layout": (
                self.corrected_layout.to_dict()
                if self.corrected_layout is not None
                else None
            ),
            "metadata": dict(self.metadata),
        }

    def to_json(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
