import cv2
import numpy as np
import pytest

from cuemaster_vision.calibration import (
    compute_homography,
    normalized_to_rectified_pixel,
    rectified_pixel_to_normalized,
    rectify_table,
    validate_corners,
)
from cuemaster_vision.types import Point, TableCorners


def _valid_corners() -> TableCorners:
    return TableCorners(
        top_left=Point(10.0, 20.0),
        top_right=Point(190.0, 15.0),
        bottom_right=Point(180.0, 110.0),
        bottom_left=Point(20.0, 100.0),
    )


def test_homography_maps_source_corners_to_rectified_pixel_extents():
    corners = _valid_corners()
    matrix = compute_homography(corners, (200, 100))
    source = np.array(
        [[[point.x, point.y] for point in corners.as_tuple()]], dtype=np.float32
    )

    mapped = cv2.perspectiveTransform(source, matrix)[0]

    expected = np.array(
        [[0.0, 0.0], [199.0, 0.0], [199.0, 99.0], [0.0, 99.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(mapped, expected, atol=1e-4)


def test_pixel_normalized_round_trip_and_bottom_left_y_axis():
    output_size = (1280, 640)
    source = Point(320.25, 111.75)

    normalized = rectified_pixel_to_normalized(source, output_size)
    restored = normalized_to_rectified_pixel(normalized, output_size)

    assert restored.x == pytest.approx(source.x, abs=1e-6)
    assert restored.y == pytest.approx(source.y, abs=1e-6)
    assert rectified_pixel_to_normalized(Point(0.0, 0.0), output_size) == Point(
        0.0, 1.0
    )
    assert rectified_pixel_to_normalized(
        Point(1279.0, 639.0), output_size
    ) == Point(1.0, 0.0)


@pytest.mark.parametrize(
    "corners,error",
    [
        (
            TableCorners(
                Point(10, 10), Point(10, 10), Point(90, 90), Point(10, 90)
            ),
            "distinct",
        ),
        (
            TableCorners(
                Point(10, 10), Point(90, 90), Point(90, 10), Point(10, 90)
            ),
            "convex",
        ),
        (
            TableCorners(
                Point(-1, 10), Point(90, 10), Point(90, 90), Point(10, 90)
            ),
            "inside",
        ),
        (
            TableCorners(
                Point(10, 10), Point(90, 10), Point(91, 10.00001), Point(9, 10.00001)
            ),
            "area",
        ),
    ],
)
def test_corner_validation_rejects_invalid_quadrilaterals(corners, error):
    with pytest.raises(ValueError, match=error):
        validate_corners(corners, (100, 100, 3))


@pytest.mark.parametrize(
    "corners",
    [
        TableCorners(Point(10, 90), Point(90, 90), Point(90, 10), Point(10, 10)),
        TableCorners(Point(90, 90), Point(10, 90), Point(10, 10), Point(90, 10)),
        TableCorners(Point(90, 10), Point(90, 90), Point(10, 90), Point(10, 10)),
    ],
)
def test_corner_validation_rejects_reversed_or_cyclic_order(corners):
    with pytest.raises(ValueError, match="TL/TR/BR/BL order"):
        validate_corners(corners, (100, 100, 3))


def test_rectify_table_returns_requested_size_and_homography():
    image = np.zeros((120, 200, 3), dtype=np.uint8)
    image[20:101, 10:191] = (20, 130, 70)

    rectified, matrix = rectify_table(image, _valid_corners(), (320, 160))

    assert rectified.shape == (160, 320, 3)
    assert matrix.shape == (3, 3)
