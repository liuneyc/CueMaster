from cuemaster_vision.postprocess import BallCorrection, apply_corrections, resolve_scene
from cuemaster_vision.types import BallPrediction, BoundingBox, LayoutPrediction


def _prediction(label, class_confidence, x=0.5, detection_confidence=0.95):
    return BallPrediction(
        id=label,
        x=x,
        y=0.5,
        detection_confidence=detection_confidence,
        classification_confidence=class_confidence,
        bbox=BoundingBox(10 + 100 * x, 10, 20 + 100 * x, 20),
    )


def test_empty_scene_returns_valid_warning():
    layout = resolve_scene([], 0.25, 0.60)

    assert layout.balls == ()
    assert layout.warnings == ("empty_detection",)


def test_low_classification_confidence_is_demoted_to_unknown():
    layout = resolve_scene([_prediction("3", 0.59)], 0.25, 0.60)

    assert layout.balls[0].id == "unknown"
    assert layout.warnings == ("low_classification_confidence:0",)


def test_low_detection_confidence_is_removed_with_warning():
    layout = resolve_scene(
        [_prediction("3", 0.95, detection_confidence=0.24)], 0.25, 0.60
    )

    assert layout.balls == ()
    assert layout.warnings == ("low_detection_confidence:0", "empty_detection")


def test_duplicate_identity_keeps_highest_confidence_and_preserves_order():
    layout = resolve_scene(
        [
            _prediction("2", 0.72, x=0.2),
            _prediction("cue", 0.93, x=0.4),
            _prediction("2", 0.91, x=0.8),
        ],
        0.25,
        0.60,
    )

    assert [ball.id for ball in layout.balls] == ["unknown", "cue", "2"]
    assert [ball.x for ball in layout.balls] == [0.2, 0.4, 0.8]
    assert layout.warnings == ("duplicate_identity:2:0",)


def test_corrections_create_new_layout_without_mutating_raw_prediction():
    raw = LayoutPrediction(
        balls=(_prediction("2", 0.8, x=0.2), _prediction("3", 0.8, x=0.6)),
        warnings=("low_light",),
    )
    replacement = _prediction("4", 1.0, x=0.3)
    addition = _prediction("5", 1.0, x=0.9)

    corrected = apply_corrections(
        raw,
        [
            BallCorrection(action="replace", index=0, ball=replacement),
            BallCorrection(action="delete", index=1),
            BallCorrection(action="add", ball=addition),
        ],
    )

    assert [ball.id for ball in raw.balls] == ["2", "3"]
    assert [ball.id for ball in corrected.balls] == ["4", "5"]
    assert corrected.warnings == ("low_light", "manually_corrected")
