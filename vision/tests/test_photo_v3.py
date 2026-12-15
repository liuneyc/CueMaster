import cv2 as cv
import numpy as np
from cuemaster_vision.photo_v3 import (
    UNIT,
    axis,
    calibrate,
    fuse,
    order,
    project,
    rectified_jpeg,
    table_matrix,
    valid,
)


def test_portrait_and_landscape_long_axis():
    image = np.zeros((600, 800, 3), np.uint8)
    for rotation, dim in [(0, [680, 340]), (1, [200, 400])]:
        points = np.float32(UNIT * dim + 60)
        assert axis(image, points) == rotation
        assert valid(points, 800, 600)
        assert not valid(points[::-1], 800, 600)
        assert np.allclose(order(points[::-1]), points)
        assert np.allclose(
            project(np.roll(points, -rotation, axis=0), table_matrix(points, rotation)),
            UNIT,
        )


def test_rectified_image_follows_ball_centers_in_all_orientations():
    image = np.zeros((540, 720, 3), np.uint8)
    corners = np.float32([[200, 40], [585, 110], [690, 450], [20, 500]])
    center = (250, 190)
    cv.circle(image, center, 8, (255, 255, 255), -1)
    for rotation in range(4):
        jpg = rectified_jpeg(image, corners, rotation)
        result = cv.imdecode(np.frombuffer(jpg, np.uint8), cv.IMREAD_GRAYSCALE)
        assert result.shape == (920, 1840)
        xy = project([center], table_matrix(corners, rotation))[0] * [1839, 919]
        y, x = np.where(result > 128)
        assert np.allclose([x.mean(), y.mean()], xy, atol=1)


def test_partial_table_cannot_be_imported_by_pose_guess():
    image = np.zeros((600, 800, 3), np.uint8)
    cv.rectangle(image, (0, 70), (680, 570), (40, 177, 84), -1)
    assert calibrate(image, np.float32(UNIT * 100 + 90)) is None
    assert calibrate(np.zeros_like(image)) is None


def test_multiscale_fusion_preserves_touching_balls():
    boxes = np.float32(
        [
            [10, 10, 30, 30, 0.94, 0],
            [11, 11, 29, 29, 0.6, 0],
            [30, 10, 50, 30, 0.8, 0],
            [100, 100, 125, 125, 0.2, 0],
        ]
    )
    assert np.array_equal(fuse(boxes), boxes[[0, 2]])
    assert fuse([]).shape == (0, 6)
