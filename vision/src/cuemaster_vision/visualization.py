"""Deterministic overlays for rectified recognition results."""

from __future__ import annotations

import cv2
import numpy as np

from .types import CLASS_NAMES, LayoutPrediction


_COLORS = (
    (235, 235, 235),
    (30, 205, 245),
    (205, 105, 35),
    (55, 55, 205),
    (170, 80, 125),
    (35, 130, 230),
    (70, 150, 65),
    (75, 60, 145),
    (25, 25, 25),
    (40, 190, 240),
    (150, 150, 150),
)
_LABEL_COLORS = dict(zip(CLASS_NAMES, _COLORS, strict=True))


def _label_origin(
    text: str,
    *,
    x_min: int,
    y_min: int,
    width: int,
    height: int,
) -> tuple[int, int]:
    """Choose a text baseline that stays inside the annotated image."""

    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
    )
    text_x = max(0, min(x_min, width - text_width - 1))
    if y_min - text_height - baseline - 4 >= 0:
        text_y = y_min - baseline - 3
    else:
        text_y = y_min + text_height + 3
    text_y = max(text_height + 1, min(text_y, height - baseline - 1))
    return text_x, text_y


def draw_layout(image_bgr: np.ndarray, layout: LayoutPrediction) -> np.ndarray:
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be an HxWx3 array")
    annotated = image_bgr.copy()
    height, width = annotated.shape[:2]
    for ball in layout.balls:
        color = _LABEL_COLORS[ball.id]
        x_min = int(np.clip(round(ball.bbox.x_min), 0, width - 1))
        y_min = int(np.clip(round(ball.bbox.y_min), 0, height - 1))
        x_max = int(np.clip(round(ball.bbox.x_max), 0, width - 1))
        y_max = int(np.clip(round(ball.bbox.y_max), 0, height - 1))
        cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), color, 2)
        center = (int(round(ball.bbox.center.x)), int(round(ball.bbox.center.y)))
        cv2.circle(annotated, center, 3, color, thickness=-1, lineType=cv2.LINE_AA)
        text = (
            f"{ball.id} d={ball.detection_confidence:.2f} "
            f"c={ball.classification_confidence:.2f}"
        )
        text_origin = _label_origin(
            text,
            x_min=x_min,
            y_min=y_min,
            width=width,
            height=height,
        )
        cv2.putText(
            annotated,
            text,
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated
