"""Classical circle detector used as an explainable baseline."""

from __future__ import annotations

import cv2
import numpy as np

from ..types import BallDetection, BoundingBox


class HoughCircleDetector:
    def __init__(
        self,
        min_radius_ratio: float = 0.012,
        max_radius_ratio: float = 0.04,
        hough_param1: float = 90.0,
        hough_param2: float = 18.0,
    ) -> None:
        if not 0 < min_radius_ratio < max_radius_ratio:
            raise ValueError("radius ratios must satisfy 0 < min < max")
        self.min_radius_ratio = min_radius_ratio
        self.max_radius_ratio = max_radius_ratio
        self.hough_param1 = hough_param1
        self.hough_param2 = hough_param2

    @staticmethod
    def _non_maximum_suppression(
        circles: list[tuple[float, float, float]],
    ) -> list[tuple[float, float, float]]:
        kept: list[tuple[float, float, float]] = []
        for circle in sorted(circles, key=lambda item: item[2], reverse=True):
            x, y, radius = circle
            if all(
                (x - other_x) ** 2 + (y - other_y) ** 2
                > (0.75 * min(radius, other_radius)) ** 2
                for other_x, other_y, other_radius in kept
            ):
                kept.append(circle)
        return sorted(kept, key=lambda item: (item[0], item[1]))

    def detect(self, image_bgr: np.ndarray) -> list[BallDetection]:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("image_bgr must be an HxWx3 array")
        width = image_bgr.shape[1]
        min_radius = max(3, int(round(width * self.min_radius_ratio)))
        max_radius = max(min_radius + 1, int(round(width * self.max_radius_ratio)))
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 1.1)
        detected = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=max(2 * min_radius, 8),
            param1=self.hough_param1,
            param2=self.hough_param2,
            minRadius=min_radius,
            maxRadius=max_radius,
        )
        if detected is None:
            return []
        circles = self._non_maximum_suppression(
            [(float(x), float(y), float(radius)) for x, y, radius in detected[0]]
        )
        height = image_bgr.shape[0]
        results: list[BallDetection] = []
        for x, y, radius in circles:
            x_min = max(0.0, x - radius)
            y_min = max(0.0, y - radius)
            x_max = min(float(width), x + radius)
            y_max = min(float(height), y + radius)
            if x_max <= x_min or y_max <= y_min:
                continue
            results.append(
                BallDetection(
                    bbox=BoundingBox(x_min, y_min, x_max, y_max),
                    confidence=0.5,
                )
            )
        return results
