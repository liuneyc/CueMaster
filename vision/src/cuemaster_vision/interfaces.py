"""Dependency-injection ports for ball detection and classification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from .types import BallClassification, BallDetection


@runtime_checkable
class Detector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[BallDetection]: ...


@runtime_checkable
class BallClassifier(Protocol):
    def classify(self, crops_rgb: Sequence[np.ndarray]) -> list[BallClassification]: ...
