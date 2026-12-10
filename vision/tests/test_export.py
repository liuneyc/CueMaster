from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest
import cv2

from cuemaster_vision.export import (
    apply_to_pooltool_system,
    select_layout,
    to_pooltool_positions,
)
from cuemaster_vision.types import (
    BallPrediction,
    BoundingBox,
    LayoutPrediction,
    Point,
    RecognitionResult,
    TableCorners,
)
from cuemaster_vision.visualization import _label_origin, draw_layout


def _ball(label="cue", x=0.25, y=0.75):
    return BallPrediction(
        id=label,
        x=x,
        y=y,
        detection_confidence=0.9,
        classification_confidence=0.8,
        bbox=BoundingBox(10, 10, 30, 30),
    )


def _layout(*balls):
    return LayoutPrediction(balls=tuple(balls), warnings=())


def _result(raw, corrected=None):
    return RecognitionResult(
        image_width=100,
        image_height=50,
        table_corners=TableCorners(
            Point(0, 0), Point(99, 0), Point(99, 49), Point(0, 49)
        ),
        raw_prediction=raw,
        corrected_layout=corrected,
    )


def test_pooltool_mapping_swaps_photo_axes_and_preserves_cue_id():
    positions = to_pooltool_positions(
        _layout(_ball("cue", x=0.25, y=0.75), _ball("2", x=0.8, y=0.1)),
        table_width_m=1.27,
        table_length_m=2.54,
    )

    assert positions["cue"] == pytest.approx((0.75 * 1.27, 0.25 * 2.54))
    assert positions["2"] == pytest.approx((0.1 * 1.27, 0.8 * 2.54))


@pytest.mark.parametrize("width,length", [(0, 2.54), (-1, 2.54), (1.27, 0)])
def test_pooltool_mapping_rejects_illegal_dimensions(width, length):
    with pytest.raises(ValueError, match="positive"):
        to_pooltool_positions(_layout(_ball()), width, length)


def test_visualization_returns_same_shape_and_draws_without_mutating_input():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    original = image.copy()

    annotated = draw_layout(image, _layout(_ball("3")))

    assert annotated.shape == image.shape
    assert np.array_equal(image, original)
    assert not np.array_equal(annotated, original)


def test_label_origin_keeps_text_inside_top_and_right_image_edges():
    origin = _label_origin("cue", x_min=98, y_min=1, width=100, height=50)

    assert origin[0] >= 0
    assert origin[1] >= 13
    assert origin[0] < 98


def test_layout_selection_requires_explicit_corrected_preference_and_keeps_raw():
    raw = _layout(_ball("2", x=0.2))
    corrected = _layout(_ball("4", x=0.3))
    result = _result(raw, corrected)

    assert select_layout(result, prefer_corrected=False) is raw
    assert select_layout(result, prefer_corrected=True) is corrected
    assert result.raw_prediction.balls[0].id == "2"


def test_pooltool_system_adapter_updates_stationary_positions():
    cue_state = SimpleNamespace(rvw=np.ones((3, 3), dtype=float))
    two_state = SimpleNamespace(rvw=np.ones((3, 3), dtype=float))
    system = SimpleNamespace(
        balls={
            "cue": SimpleNamespace(state=cue_state),
            "2": SimpleNamespace(state=two_state),
        }
    )
    layout = _layout(_ball("cue", 0.25, 0.75), _ball("2", 0.8, 0.1))

    apply_to_pooltool_system(system, layout, table_width_m=1.27, table_length_m=2.54)

    np.testing.assert_allclose(cue_state.rvw[0, :2], [0.9525, 0.635])
    np.testing.assert_allclose(two_state.rvw[0, :2], [0.127, 2.032])
    np.testing.assert_allclose(cue_state.rvw[1:, :], 0.0)
    np.testing.assert_allclose(two_state.rvw[1:, :], 0.0)


def test_pooltool_system_adapter_rejects_unreconciled_extra_balls():
    system = SimpleNamespace(
        balls={
            "cue": SimpleNamespace(state=SimpleNamespace(rvw=np.zeros((3, 3)))),
            "2": SimpleNamespace(state=SimpleNamespace(rvw=np.zeros((3, 3)))),
            "9": SimpleNamespace(state=SimpleNamespace(rvw=np.zeros((3, 3)))),
        }
    )

    with pytest.raises(ValueError, match="extra balls.*9"):
        apply_to_pooltool_system(
            system,
            _layout(_ball("cue"), _ball("2")),
            table_width_m=1.27,
            table_length_m=2.54,
        )


def test_predict_cli_reports_malformed_corner_array_without_traceback(tmp_path):
    image_path = tmp_path / "table.png"
    cv2.imwrite(str(image_path), np.zeros((50, 100, 3), dtype=np.uint8))

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/predict_photo.py",
            "--image",
            str(image_path),
            "--corners",
            "[1, 2, 3, 4]",
            "--classifier-checkpoint",
            str(tmp_path / "unused.pt"),
            "--output",
            str(tmp_path / "output"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "error:" in completed.stderr.lower()
    assert "corners" in completed.stderr.lower()
    assert "traceback" not in completed.stderr.lower()
