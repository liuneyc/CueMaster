"""End-to-end photo recognition orchestration."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from .calibration import rectified_pixel_to_normalized, rectify_table
from .interfaces import BallClassifier, Detector
from .postprocess import resolve_scene
from .types import (
    BallPrediction,
    BoundingBox,
    Point,
    RecognitionResult,
    TableCorners,
)


def _rectified_size(config: Mapping[str, Any]) -> tuple[int, int]:
    value = config.get("rectified_size", (1280, 640))
    if isinstance(value, Mapping):
        return int(value["width"]), int(value["height"])
    return int(value[0]), int(value[1])


def _threshold(config: Mapping[str, Any], name: str, default: float) -> float:
    if name in config:
        return float(config[name])
    thresholds = config.get("thresholds", {})
    if isinstance(thresholds, Mapping):
        short_name = name.removeprefix("min_")
        return float(thresholds.get(short_name, default))
    return default


def _clip_and_expand_box(
    bbox: BoundingBox, image_width: int, image_height: int, expansion: float
) -> BoundingBox:
    pad_x = bbox.width * expansion
    pad_y = bbox.height * expansion
    x_min = max(0, math.floor(bbox.x_min - pad_x))
    y_min = max(0, math.floor(bbox.y_min - pad_y))
    x_max = min(image_width, math.ceil(bbox.x_max + pad_x))
    y_max = min(image_height, math.ceil(bbox.y_max + pad_y))
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("detector returned a box outside the rectified image")
    return BoundingBox(float(x_min), float(y_min), float(x_max), float(y_max))


def recognize_layout(
    image_bgr: np.ndarray,
    corners: TableCorners,
    detector: Detector,
    classifier: BallClassifier,
    config: Mapping[str, Any],
) -> RecognitionResult:
    """Recognize a calibrated static table photo using injected models."""

    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be a non-empty HxWx3 array")
    started = time.perf_counter()
    output_size = _rectified_size(config)
    rectified, matrix = rectify_table(image_bgr, corners, output_size)
    detections = list(detector.detect(rectified))

    if not detections:
        layout = resolve_scene(
            [],
            _threshold(config, "min_detection_confidence", 0.25),
            _threshold(config, "min_classification_confidence", 0.60),
        )
        return RecognitionResult(
            image_width=int(image_bgr.shape[1]),
            image_height=int(image_bgr.shape[0]),
            table_corners=corners,
            raw_prediction=layout,
            corrected_layout=None,
            metadata={
                "rectified_size": {"width": output_size[0], "height": output_size[1]},
                "homography": matrix.tolist(),
                "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            },
        )

    expansion = float(config.get("crop_expansion", 0.15))
    expanded_boxes: list[BoundingBox] = []
    crops_rgb: list[np.ndarray] = []
    for detection in detections:
        expanded = _clip_and_expand_box(
            detection.bbox, rectified.shape[1], rectified.shape[0], expansion
        )
        expanded_boxes.append(expanded)
        x_min, y_min = int(expanded.x_min), int(expanded.y_min)
        x_max, y_max = int(expanded.x_max), int(expanded.y_max)
        crops_rgb.append(cv2.cvtColor(rectified[y_min:y_max, x_min:x_max], cv2.COLOR_BGR2RGB))

    classifications = list(classifier.classify(crops_rgb))
    if len(classifications) != len(detections):
        raise ValueError("classifier must return one classification per detection")

    predictions: list[BallPrediction] = []
    for detection, classification in zip(detections, classifications, strict=True):
        center = detection.bbox.center
        if not 0 <= center.x <= output_size[0] - 1 or not 0 <= center.y <= output_size[1] - 1:
            raise ValueError("detector returned a center outside the rectified image")
        normalized = rectified_pixel_to_normalized(center, output_size)
        predictions.append(
            BallPrediction(
                id=classification.label,
                x=normalized.x,
                y=normalized.y,
                detection_confidence=detection.confidence,
                classification_confidence=classification.confidence,
                bbox=detection.bbox,
            )
        )

    layout = resolve_scene(
        predictions,
        _threshold(config, "min_detection_confidence", 0.25),
        _threshold(config, "min_classification_confidence", 0.60),
    )
    return RecognitionResult(
        image_width=int(image_bgr.shape[1]),
        image_height=int(image_bgr.shape[0]),
        table_corners=corners,
        raw_prediction=layout,
        corrected_layout=None,
        metadata={
            "rectified_size": {"width": output_size[0], "height": output_size[1]},
            "homography": matrix.tolist(),
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        },
    )
