"""Convert original-photo annotations into canonical evaluation layouts."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

from .calibration import compute_homography, rectified_pixel_to_normalized, validate_corners
from .types import (
    CLASS_NAMES,
    BallPrediction,
    BoundingBox,
    LayoutPrediction,
    Point,
    TableCorners,
)


def _point(payload: Mapping[str, Any], name: str) -> Point:
    try:
        point = Point(float(payload["x"]), float(payload["y"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain finite numeric x/y") from error
    return point


def _corners(payload: Mapping[str, Any]) -> TableCorners:
    names = ("top_left", "top_right", "bottom_right", "bottom_left")
    try:
        points = [_point(payload[name], name) for name in names]
    except (KeyError, TypeError) as error:
        raise ValueError("table_corners must contain top_left/top_right/bottom_right/bottom_left") from error
    return TableCorners(*points)


def _transform_points(points: list[Point], matrix: np.ndarray) -> np.ndarray:
    source = np.asarray([[[point.x, point.y] for point in points]], dtype=np.float32)
    return cv2.perspectiveTransform(source, matrix)[0]


def convert_annotation_payload(
    payload: Mapping[str, Any],
    *,
    output_size: tuple[int, int] = (1280, 640),
) -> dict[str, Any]:
    """Convert source-image pixels to normalized centers and rectified boxes."""

    try:
        image_width = int(payload["image_size"]["width"])
        image_height = int(payload["image_size"]["height"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("image_size must contain positive integer width/height") from error
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_size must contain positive integer width/height")
    width, height = int(output_size[0]), int(output_size[1])
    if width < 2 or height < 2:
        raise ValueError("output size must be at least 2x2 pixels")
    table_corners = _corners(payload.get("table_corners", {}))
    validate_corners(table_corners, (image_height, image_width, 3))
    matrix = compute_homography(table_corners, (width, height))
    balls_payload = payload.get("balls")
    if not isinstance(balls_payload, list):
        raise ValueError("annotation must contain a balls list")
    predictions: list[BallPrediction] = []
    for index, ball_payload in enumerate(balls_payload):
        if not isinstance(ball_payload, Mapping):
            raise ValueError(f"ball {index} must be an object")
        label = str(ball_payload.get("id", ""))
        if label not in CLASS_NAMES:
            raise ValueError(f"unsupported ball id: {label!r}")
        center_payload = ball_payload.get("center")
        bbox_payload = ball_payload.get("bbox")
        if not isinstance(center_payload, Mapping) or not isinstance(bbox_payload, Mapping):
            raise ValueError(f"ball {index} must contain center and bbox objects")
        center = _point(center_payload, f"ball {index} center")
        try:
            x_min = float(bbox_payload["x_min"])
            y_min = float(bbox_payload["y_min"])
            x_max = float(bbox_payload["x_max"])
            y_max = float(bbox_payload["y_max"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"ball {index} bbox must contain numeric extents") from error
        source_box = BoundingBox(x_min, y_min, x_max, y_max)
        transformed_center = _transform_points([center], matrix)[0]
        center_x = float(np.clip(transformed_center[0], 0.0, width - 1.0))
        center_y = float(np.clip(transformed_center[1], 0.0, height - 1.0))
        normalized = rectified_pixel_to_normalized(
            Point(center_x, center_y), (width, height)
        )
        transformed_box = _transform_points(
            [
                Point(source_box.x_min, source_box.y_min),
                Point(source_box.x_max, source_box.y_min),
                Point(source_box.x_max, source_box.y_max),
                Point(source_box.x_min, source_box.y_max),
            ],
            matrix,
        )
        rectified_box = BoundingBox(
            float(np.clip(np.min(transformed_box[:, 0]), 0.0, width - 1.0)),
            float(np.clip(np.min(transformed_box[:, 1]), 0.0, height - 1.0)),
            float(np.clip(np.max(transformed_box[:, 0]), 0.0, width - 1.0)),
            float(np.clip(np.max(transformed_box[:, 1]), 0.0, height - 1.0)),
        )
        predictions.append(
            BallPrediction(
                id=label,
                x=normalized.x,
                y=normalized.y,
                detection_confidence=1.0,
                classification_confidence=1.0,
                bbox=rectified_box,
            )
        )
    layout = LayoutPrediction(tuple(predictions))
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "coordinate_system": "normalized_bottom_left",
        "bbox_coordinate_system": "rectified_pixels",
        "source_coordinate_system": "original_image_pixels",
        "rectified_size": {"width": width, "height": height},
        "scene_id": str(payload.get("scene_id", "")),
        "group_id": str(payload.get("group_id", "")),
        **layout.to_dict(),
    }
    return result
