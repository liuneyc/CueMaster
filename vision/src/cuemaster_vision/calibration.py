"""Perspective calibration for mapping a photographed table to a rectangle."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .types import Point, TableCorners


def _points_array(corners: TableCorners) -> np.ndarray:
    return np.asarray(
        [[point.x, point.y] for point in corners.as_tuple()], dtype=np.float32
    )


def _validate_output_size(output_size: tuple[int, int]) -> tuple[int, int]:
    width, height = output_size
    if width < 2 or height < 2:
        raise ValueError("output size must be at least 2x2 pixels")
    return int(width), int(height)


def _validate_geometry(points: np.ndarray, area_threshold: float) -> None:
    unique = {tuple(float(value) for value in point) for point in points}
    if len(unique) != 4:
        raise ValueError("table corners must be four distinct points")
    contour = points.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour):
        raise ValueError("table corners must form a convex TL/TR/BR/BL quadrilateral")
    area = abs(float(cv2.contourArea(contour)))
    if area <= area_threshold:
        raise ValueError("table corner polygon area is too small")
    top_y = float((points[0, 1] + points[1, 1]) / 2.0)
    bottom_y = float((points[2, 1] + points[3, 1]) / 2.0)
    left_x = float((points[0, 0] + points[3, 0]) / 2.0)
    right_x = float((points[1, 0] + points[2, 0]) / 2.0)
    signed_area = float(cv2.contourArea(contour, oriented=True))
    ordered = (
        signed_area > 0
        and top_y < bottom_y
        and left_x < right_x
        and points[0, 0] < points[1, 0]
        and points[3, 0] < points[2, 0]
        and points[0, 1] < points[3, 1]
        and points[1, 1] < points[2, 1]
    )
    if not ordered:
        raise ValueError("table corners must follow semantic TL/TR/BR/BL order")


def validate_corners(corners: TableCorners, image_shape: Sequence[int]) -> None:
    """Validate ordered playable-surface corners against a source image."""

    if len(image_shape) < 2:
        raise ValueError("image shape must contain height and width")
    height, width = int(image_shape[0]), int(image_shape[1])
    if width < 2 or height < 2:
        raise ValueError("image must be at least 2x2 pixels")
    points = _points_array(corners)
    _validate_geometry(points, max(1.0, width * height * 1e-6))
    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 0] > width - 1)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 1] > height - 1)
    ):
        raise ValueError("table corners must lie inside the source image")


def compute_homography(
    corners: TableCorners, output_size: tuple[int, int]
) -> np.ndarray:
    """Return a source-to-rectified 3x3 homography matrix."""

    width, height = _validate_output_size(output_size)
    source = _points_array(corners)
    _validate_geometry(source, 1e-6)
    destination = np.asarray(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("could not compute a finite homography")
    return matrix


def rectify_table(
    image: np.ndarray,
    corners: TableCorners,
    output_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Warp an image to a top-down playable-surface rectangle."""

    if image is None or image.ndim not in (2, 3):
        raise ValueError("image must be a non-empty grayscale or color array")
    validate_corners(corners, image.shape)
    width, height = _validate_output_size(output_size)
    matrix = compute_homography(corners, output_size)
    rectified = cv2.warpPerspective(image, matrix, (width, height))
    return rectified, matrix


def rectified_pixel_to_normalized(
    point: Point, output_size: tuple[int, int]
) -> Point:
    """Convert rectified pixels to bottom-left normalized table coordinates."""

    width, height = _validate_output_size(output_size)
    if not 0.0 <= point.x <= width - 1 or not 0.0 <= point.y <= height - 1:
        raise ValueError("rectified pixel lies outside the output image")
    return Point(point.x / (width - 1), 1.0 - point.y / (height - 1))


def normalized_to_rectified_pixel(
    point: Point, output_size: tuple[int, int]
) -> Point:
    """Convert bottom-left normalized table coordinates to rectified pixels."""

    width, height = _validate_output_size(output_size)
    if not 0.0 <= point.x <= 1.0 or not 0.0 <= point.y <= 1.0:
        raise ValueError("normalized coordinate lies outside [0, 1]")
    return Point(point.x * (width - 1), (1.0 - point.y) * (height - 1))
