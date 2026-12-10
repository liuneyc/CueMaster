import json
import math

import pytest

from cuemaster_vision.types import (
    CLASS_NAMES,
    BallClassification,
    BallDetection,
    BallPrediction,
    BoundingBox,
    LayoutPrediction,
    Point,
    RecognitionResult,
    TableCorners,
)


def _corners() -> TableCorners:
    return TableCorners(
        top_left=Point(10.0, 20.0),
        top_right=Point(190.0, 20.0),
        bottom_right=Point(190.0, 100.0),
        bottom_left=Point(10.0, 100.0),
    )


def _ball(label: str = "2", x: float = 0.25, y: float = 0.75) -> BallPrediction:
    return BallPrediction(
        id=label,
        x=x,
        y=y,
        detection_confidence=0.96,
        classification_confidence=0.91,
        bbox=BoundingBox(30.0, 40.0, 50.0, 60.0),
    )


def test_class_names_have_the_exact_stable_order():
    assert CLASS_NAMES == (
        "cue",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "unknown",
    )


@pytest.mark.parametrize("x,y", [(-0.01, 0.5), (1.01, 0.5), (0.5, -0.01), (0.5, 1.01)])
def test_ball_prediction_rejects_coordinates_outside_normalized_table(x, y):
    with pytest.raises(ValueError, match="normalized"):
        _ball(x=x, y=y)


@pytest.mark.parametrize("confidence", [-0.1, 1.1, math.nan, math.inf])
def test_detection_rejects_non_probability_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        BallDetection(BoundingBox(1.0, 2.0, 3.0, 4.0), confidence)


@pytest.mark.parametrize("label", ["0", "10", "white", ""])
def test_classification_rejects_labels_outside_schema(label):
    with pytest.raises(ValueError, match="label"):
        BallClassification(label=label, confidence=0.8)


def test_recognition_result_serializes_raw_and_corrected_layouts_separately(tmp_path):
    raw = LayoutPrediction(balls=(_ball(),), warnings=("low_light",))
    corrected = LayoutPrediction(balls=(_ball(x=0.3),), warnings=())
    result = RecognitionResult(
        image_width=200,
        image_height=120,
        table_corners=_corners(),
        raw_prediction=raw,
        corrected_layout=corrected,
        metadata={"elapsed_ms": 12.5},
    )

    payload = result.to_dict()
    assert payload["schema_version"] == "1.0"
    assert payload["coordinate_system"] == "normalized_bottom_left"
    assert payload["raw_prediction"]["balls"][0]["x"] == 0.25
    assert payload["corrected_layout"]["balls"][0]["x"] == 0.3

    output = tmp_path / "layout.json"
    result.to_json(output)
    assert json.loads(output.read_text(encoding="utf-8")) == payload


def test_recognition_result_allows_no_corrected_layout():
    result = RecognitionResult(
        image_width=200,
        image_height=120,
        table_corners=_corners(),
        raw_prediction=LayoutPrediction(balls=(), warnings=("empty_detection",)),
        corrected_layout=None,
    )

    assert result.to_dict()["corrected_layout"] is None
