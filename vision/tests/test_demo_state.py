import json
import warnings

import numpy as np
import pytest

from cuemaster_vision.demo.app import (
    DemoState,
    add_corner_click,
    apply_demo_edits,
    reset_calibration,
)
from cuemaster_vision.types import (
    BallPrediction,
    BoundingBox,
    LayoutPrediction,
    Point,
    RecognitionResult,
    TableCorners,
)


def _ball(label, x, y):
    return BallPrediction(
        id=label,
        x=x,
        y=y,
        detection_confidence=0.9,
        classification_confidence=0.8,
        bbox=BoundingBox(10, 10, 30, 30),
    )


def _result():
    return RecognitionResult(
        image_width=100,
        image_height=50,
        table_corners=TableCorners(
            Point(0, 0), Point(99, 0), Point(99, 49), Point(0, 49)
        ),
        raw_prediction=LayoutPrediction(
            balls=(_ball("2", 0.2, 0.3), _ball("3", 0.6, 0.7)), warnings=()
        ),
        corrected_layout=None,
        metadata={"rectified_size": {"width": 100, "height": 50}},
    )


def test_corner_clicks_follow_tl_tr_br_bl_order_and_build_table_corners():
    state = DemoState(image_bgr=np.zeros((50, 100, 3), dtype=np.uint8))
    for x, y in [(1, 2), (98, 3), (97, 48), (2, 47)]:
        state = add_corner_click(state, x, y)

    assert state.corner_labels == ("TL", "TR", "BR", "BL")
    assert state.table_corners == TableCorners(
        Point(1, 2), Point(98, 3), Point(97, 48), Point(2, 47)
    )


def test_fifth_corner_click_is_rejected_and_reset_keeps_image():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    state = DemoState(image_bgr=image)
    for x, y in [(1, 2), (98, 3), (97, 48), (2, 47)]:
        state = add_corner_click(state, x, y)

    with pytest.raises(ValueError, match="four corners"):
        add_corner_click(state, 50, 25)

    reset = reset_calibration(state)
    assert reset.image_bgr is image
    assert reset.corner_points == ()
    assert reset.table_corners is None
    assert reset.result is None


def test_demo_edits_add_delete_move_and_relabel_without_changing_raw():
    result = _result()

    edited = apply_demo_edits(
        result,
        [
            {"action": "replace", "index": 0, "id": "4", "x": 0.25, "y": 0.35},
            {"action": "delete", "index": 1},
            {"action": "add", "id": "5", "x": 0.8, "y": 0.2},
        ],
    )

    assert [ball.id for ball in result.raw_prediction.balls] == ["2", "3"]
    assert edited.raw_prediction is result.raw_prediction
    assert edited.corrected_layout is not None
    assert [ball.id for ball in edited.corrected_layout.balls] == ["4", "5"]
    assert edited.corrected_layout.balls[0].x == 0.25
    assert edited.corrected_layout.balls[0].y == 0.35


def test_corrected_result_json_contains_raw_and_corrected_layouts(tmp_path):
    edited = apply_demo_edits(
        _result(),
        [{"action": "replace", "index": 0, "id": "4", "x": 0.2, "y": 0.3}],
    )
    output = tmp_path / "reviewed.json"

    edited.to_json(output)
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["raw_prediction"]["balls"][0]["id"] == "2"
    assert payload["corrected_layout"]["balls"][0]["id"] == "4"


def test_gradio_demo_builds_without_deprecated_or_event_signature_warnings():
    pytest.importorskip("gradio")

    class EmptyDetector:
        def detect(self, image_bgr):
            return []

    class EmptyClassifier:
        def classify(self, crops_rgb):
            return []

    from cuemaster_vision.demo.app import build_demo

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        app = build_demo(EmptyDetector(), EmptyClassifier())

    assert app is not None
    messages = [str(item.message) for item in caught]
    assert not [message for message in messages if "deprecated" in message]
    assert not [message for message in messages if "Expected" in message and "on_click" in message]
