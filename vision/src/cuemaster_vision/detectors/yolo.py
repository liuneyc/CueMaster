"""Lazy Ultralytics adapter for a local single-class ball detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..types import BallDetection, BoundingBox


def detection_confidence_from_config(config: Mapping[str, Any]) -> float:
    if "min_detection_confidence" in config:
        value = float(config["min_detection_confidence"])
    else:
        thresholds = config.get("thresholds", {})
        value = float(
            thresholds.get("detection_confidence", 0.25)
            if isinstance(thresholds, Mapping)
            else 0.25
        )
    if not 0.0 <= value <= 1.0:
        raise ValueError("detection confidence must lie within [0, 1]")
    return value


def resolve_torch_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ModuleNotFoundError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


class YoloBallDetector:
    def __init__(
        self,
        weights: str | Path,
        device: str = "auto",
        confidence: float = 0.25,
    ) -> None:
        weights_path = Path(weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"YOLO weights file not found: {weights_path}")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("YOLO confidence must lie within [0, 1]")
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Ultralytics is required for YOLO inference; run "
                "pip install -e '.[ml]'"
            ) from error
        self.model: Any = YOLO(str(weights_path))
        self.device = resolve_torch_device(device)
        self.confidence = confidence

    def detect(self, image_bgr: np.ndarray) -> list[BallDetection]:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("image_bgr must be an HxWx3 array")
        results = self.model.predict(
            source=image_bgr,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []
        coordinates = np.asarray(results[0].boxes.xyxy.cpu().numpy(), dtype=float)
        confidences = np.asarray(results[0].boxes.conf.cpu().numpy(), dtype=float)
        height, width = image_bgr.shape[:2]
        detections: list[BallDetection] = []
        for coordinate, confidence in zip(coordinates, confidences, strict=True):
            x_min, y_min, x_max, y_max = coordinate.tolist()
            x_min = float(np.clip(x_min, 0, width))
            x_max = float(np.clip(x_max, 0, width))
            y_min = float(np.clip(y_min, 0, height))
            y_max = float(np.clip(y_max, 0, height))
            if x_max <= x_min or y_max <= y_min:
                continue
            detections.append(
                BallDetection(
                    BoundingBox(x_min, y_min, x_max, y_max), float(confidence)
                )
            )
        return detections
