import numpy as np
import pytest

from cuemaster_vision.pipeline import recognize_layout
from cuemaster_vision.types import (
    BallClassification,
    BallDetection,
    BoundingBox,
    Point,
    TableCorners,
)


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image_bgr):
        self.seen_shape = image_bgr.shape
        return list(self.detections)


class RecordingClassifier:
    def __init__(self, classifications):
        self.classifications = classifications
        self.seen_crops = None

    def classify(self, crops_rgb):
        self.seen_crops = crops_rgb
        return list(self.classifications)


def _identity_corners(width=100, height=50):
    return TableCorners(
        Point(0, 0),
        Point(width - 1, 0),
        Point(width - 1, height - 1),
        Point(0, height - 1),
    )


def _config():
    return {
        "rectified_size": (100, 50),
        "crop_expansion": 0.15,
        "min_detection_confidence": 0.25,
        "min_classification_confidence": 0.60,
    }


def test_pipeline_expands_and_clips_crop_then_converts_bgr_to_rgb():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)
    detector = FakeDetector([BallDetection(BoundingBox(0, 0, 10, 10), 0.9)])
    classifier = RecordingClassifier([BallClassification("cue", 0.95)])

    result = recognize_layout(
        image, _identity_corners(), detector, classifier, _config()
    )

    assert detector.seen_shape == (50, 100, 3)
    assert len(classifier.seen_crops) == 1
    assert classifier.seen_crops[0].shape == (12, 12, 3)
    assert classifier.seen_crops[0][0, 0].tolist() == [30, 20, 10]
    ball = result.raw_prediction.balls[0]
    assert ball.id == "cue"
    assert ball.x == pytest.approx(5 / 99)
    assert ball.y == pytest.approx(1 - 5 / 49)
    assert result.corrected_layout is None


def test_pipeline_rejects_detector_classifier_length_mismatch():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    detector = FakeDetector([BallDetection(BoundingBox(10, 10, 20, 20), 0.9)])
    classifier = RecordingClassifier([])

    with pytest.raises(ValueError, match="one classification per detection"):
        recognize_layout(image, _identity_corners(), detector, classifier, _config())


def test_pipeline_does_not_call_classifier_for_empty_detection():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    detector = FakeDetector([])

    class FailingClassifier:
        def classify(self, crops_rgb):
            raise AssertionError("empty scenes must not call the classifier")

    result = recognize_layout(
        image, _identity_corners(), detector, FailingClassifier(), _config()
    )

    assert result.raw_prediction.balls == ()
    assert result.raw_prediction.warnings == ("empty_detection",)
    assert result.metadata["rectified_size"] == {"width": 100, "height": 50}


def test_pipeline_output_order_follows_detector_order():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    detector = FakeDetector(
        [
            BallDetection(BoundingBox(70, 10, 80, 20), 0.9),
            BallDetection(BoundingBox(10, 10, 20, 20), 0.9),
        ]
    )
    classifier = RecordingClassifier(
        [BallClassification("7", 0.9), BallClassification("1", 0.9)]
    )

    result = recognize_layout(
        image, _identity_corners(), detector, classifier, _config()
    )

    assert [ball.id for ball in result.raw_prediction.balls] == ["7", "1"]
    assert result.raw_prediction.balls[0].x > result.raw_prediction.balls[1].x
