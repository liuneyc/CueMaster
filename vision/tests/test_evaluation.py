import json
from pathlib import Path
import subprocess
import sys

import pytest

from cuemaster_vision.evaluation.metrics import (
    classification_metrics,
    detection_metrics,
    ground_truth_layout_from_payload,
    layout_from_payload,
    localization_metrics,
    match_layouts,
    raw_prediction_from_payload,
    scene_metrics,
)
from cuemaster_vision.evaluation.report import write_evaluation_report
from cuemaster_vision.types import BallPrediction, BoundingBox, LayoutPrediction


def ball(label: str, x: float, y: float) -> BallPrediction:
    return BallPrediction(
        id=label,
        x=x,
        y=y,
        detection_confidence=1.0,
        classification_confidence=1.0,
        bbox=BoundingBox(1.0, 1.0, 3.0, 3.0),
    )


def boxed_ball(
    label: str,
    x: float,
    y: float,
    box: tuple[float, float, float, float],
    confidence: float = 1.0,
) -> BallPrediction:
    return BallPrediction(
        id=label,
        x=x,
        y=y,
        detection_confidence=confidence,
        classification_confidence=1.0,
        bbox=BoundingBox(*box),
    )


def layout(*balls: BallPrediction) -> LayoutPrediction:
    return LayoutPrediction(tuple(balls))


def recognition_payload(
    raw: LayoutPrediction, corrected: LayoutPrediction | None = None
) -> dict:
    return {
        "schema_version": "1.0",
        "coordinate_system": "normalized_bottom_left",
        "image_size": {"width": 100, "height": 50},
        "table_corners": {
            "top_left": {"x": 0, "y": 0},
            "top_right": {"x": 99, "y": 0},
            "bottom_right": {"x": 99, "y": 49},
            "bottom_left": {"x": 0, "y": 49},
        },
        "raw_prediction": raw.to_dict(),
        "corrected_layout": corrected.to_dict() if corrected else None,
        "metadata": {},
    }


def test_classification_metrics_use_readable_truth_and_report_unknown_rate():
    truth = layout(ball("cue", 0.1, 0.1), ball("1", 0.3, 0.1), ball("2", 0.5, 0.1))
    predicted = layout(
        ball("cue", 0.1, 0.1),
        ball("unknown", 0.3, 0.1),
        ball("1", 0.5, 0.1),
    )

    metrics = classification_metrics(truth, predicted, match_radius=0.05)

    # Fixed readable-class macro: cue=1 and the other nine readable classes=0.
    assert metrics["macro_f1"] == pytest.approx(0.1)
    assert metrics["macro_f1_class_count"] == 10
    assert metrics["readable_classes_with_truth_count"] == 3
    assert metrics["top1_accuracy"] == pytest.approx(1.0 / 3.0)
    assert metrics["top1_correct_count"] == 1
    assert metrics["readable_truth_count"] == 3
    assert metrics["unknown_rate"] == pytest.approx(1.0 / 3.0)
    assert metrics["unknown_prediction_count"] == 1


def test_unknown_ground_truth_is_excluded_from_readable_classification():
    truth = layout(ball("cue", 0.1, 0.1), ball("unknown", 0.3, 0.1))
    predicted = layout(ball("cue", 0.1, 0.1), ball("9", 0.3, 0.1))

    metrics = classification_metrics(truth, predicted, match_radius=0.05)

    assert metrics["macro_f1"] == pytest.approx(0.1)
    assert metrics["readable_truth_count"] == 1
    assert metrics["excluded_unknown_truth_count"] == 1


def test_unknown_rate_uses_retained_detections_while_misses_are_separate():
    truth = layout(ball("cue", 0.1, 0.1), ball("1", 0.3, 0.1))
    predicted = layout(ball("cue", 0.1, 0.1), ball("unknown", 0.9, 0.9))

    metrics = classification_metrics(truth, predicted, match_radius=0.05)

    assert metrics["unknown_rate"] == pytest.approx(0.5)
    assert metrics["unknown_prediction_count"] == 1
    assert metrics["predicted_ball_count"] == 2
    assert metrics["missed_readable_truth_count"] == 1
    assert metrics["abstained_or_missed_count"] == 1


def test_matching_uses_geometry_without_leaking_predicted_identity():
    truth = layout(ball("1", 0.10, 0.10), ball("2", 0.50, 0.50))
    predicted = layout(ball("1", 0.12, 0.10), ball("3", 0.51, 0.50))

    matching = match_layouts(truth, predicted, match_radius=0.04)

    assert [(pair.truth.id, pair.prediction.id) for pair in matching.matches] == [
        ("1", "1"),
        ("2", "3"),
    ]
    assert matching.unmatched_truth_indices == ()
    assert matching.unmatched_prediction_indices == ()


def test_swapped_nearby_identities_are_scored_as_classification_errors():
    truth = layout(ball("1", 0.10, 0.10), ball("2", 0.13, 0.10))
    predicted = layout(ball("1", 0.13, 0.10), ball("2", 0.10, 0.10))

    classification = classification_metrics(truth, predicted, match_radius=0.04)
    scene = scene_metrics(truth, predicted, match_radius=0.04)

    assert classification["top1_accuracy"] == pytest.approx(0.0)
    assert classification["macro_f1"] == pytest.approx(0.0)
    assert scene["exact_scene_success"] == 0


def test_geometry_matching_maximizes_cardinality_before_minimizing_distance():
    truth = layout(ball("unknown", 0.00, 0.20), ball("unknown", 0.05, 0.20))
    predicted = layout(ball("unknown", 0.04, 0.20), ball("unknown", 0.10, 0.20))

    matching = match_layouts(truth, predicted, match_radius=0.06)

    # A greedy nearest-pair algorithm takes truth[1] -> prediction[0] and
    # strands truth[0]. The global assignment matches both balls.
    assert [(pair.truth_index, pair.prediction_index) for pair in matching.matches] == [
        (0, 0),
        (1, 1),
    ]
    assert matching.unmatched_truth_indices == ()
    assert matching.unmatched_prediction_indices == ()


def test_localization_reports_normalized_and_ball_radius_error():
    truth = layout(ball("1", 0.20, 0.20), ball("2", 0.60, 0.60))
    predicted = layout(ball("1", 0.22, 0.20), ball("2", 0.60, 0.64))

    metrics = localization_metrics(
        truth,
        predicted,
        match_radius=0.10,
        ball_radius_normalized=0.04,
    )

    # x is normalized by table length, y by table width. With a 2:1 table,
    # dx=.02 and dy=.04 are the same physical displacement (.02 table length).
    assert metrics["mean_center_error_normalized"] == pytest.approx(0.02)
    assert metrics["center_error_sum_normalized"] == pytest.approx(0.04)
    assert metrics["mean_center_error_ball_radii"] == pytest.approx(0.5)
    assert metrics["table_length_to_width_ratio"] == pytest.approx(2.0)
    assert metrics["matched_ball_count"] == 2
    assert metrics["truth_ball_count"] == 2
    assert metrics["missed_ball_count"] == 0
    assert metrics["false_positive_ball_count"] == 0


def test_scene_policy_uses_only_balls_present_in_ground_truth():
    # A pocketed/absent 9-ball is not part of ground truth and is not expected.
    truth = layout(ball("cue", 0.1, 0.1), ball("1", 0.3, 0.1))
    exact = layout(ball("cue", 0.1, 0.1), ball("1", 0.3, 0.1))
    missed = layout(ball("cue", 0.1, 0.1))
    hallucinated = layout(
        ball("cue", 0.1, 0.1), ball("1", 0.3, 0.1), ball("9", 0.7, 0.1)
    )

    assert scene_metrics(truth, exact, match_radius=0.05)["exact_scene_success"] == 1
    assert scene_metrics(truth, missed, match_radius=0.05)["exact_scene_success"] == 0
    hallucinated_metrics = scene_metrics(truth, hallucinated, match_radius=0.05)
    assert hallucinated_metrics["exact_scene_success"] == 0
    assert hallucinated_metrics["false_positive_ball_count"] == 1
    assert hallucinated_metrics["scene_count"] == 1
    assert hallucinated_metrics["ball_count_exact_success"] == 0
    assert hallucinated_metrics["identity_set_exact_success"] == 0


def test_detection_metrics_report_precision_recall_and_ap50_with_counts():
    truth = layout(
        boxed_ball("1", 0.2, 0.2, (10, 10, 30, 30)),
        boxed_ball("2", 0.7, 0.7, (70, 70, 90, 90)),
    )
    predicted = layout(
        boxed_ball("1", 0.2, 0.2, (10, 10, 30, 30), confidence=0.9),
        boxed_ball("3", 0.5, 0.5, (40, 40, 55, 55), confidence=0.8),
    )

    metrics = detection_metrics([(truth, predicted)], iou_threshold=0.5)

    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["ap50"] == pytest.approx(0.5)
    assert metrics["true_positive_count"] == 1
    assert metrics["false_positive_count"] == 1
    assert metrics["ground_truth_box_count"] == 2
    assert metrics["prediction_box_count"] == 2


def test_evaluation_refuses_to_score_corrected_layout_as_raw():
    raw = layout(ball("cue", 0.1, 0.1))
    corrected = layout(ball("1", 0.1, 0.1))
    payload = recognition_payload(raw, corrected)

    parsed = raw_prediction_from_payload(payload)
    assert parsed.balls[0].id == "cue"
    with pytest.raises(ValueError, match="corrected.*not permitted"):
        layout_from_payload(payload, prediction_source="corrected_layout")


def test_prediction_loader_rejects_bare_layout_but_truth_loader_accepts_it():
    bare_layout = layout(ball("cue", 0.1, 0.1)).to_dict()

    assert ground_truth_layout_from_payload(bare_layout).balls[0].id == "cue"
    with pytest.raises(ValueError, match="full recognition envelope"):
        raw_prediction_from_payload(bare_layout)


def test_report_writer_persists_denominators_and_three_artifacts(tmp_path: Path):
    scenes = [
        (
            "scene-a",
            layout(ball("cue", 0.1, 0.1), ball("1", 0.3, 0.1)),
            layout(ball("cue", 0.1, 0.1), ball("unknown", 0.3, 0.1)),
        ),
        (
            "scene-b",
            layout(ball("2", 0.5, 0.5)),
            layout(ball("2", 0.51, 0.5)),
        ),
    ]

    paths = write_evaluation_report(
        scenes,
        tmp_path,
        match_radius=0.05,
        ball_radius_normalized=0.02,
        metadata_by_scene={
            "scene-a": {"elapsed_ms": 20.0},
            "scene-b": {"elapsed_ms": 40.0},
        },
    )

    assert paths.evaluation_json.exists()
    assert paths.per_scene_csv.exists()
    assert paths.confusion_matrix_png.exists()
    report = json.loads(paths.evaluation_json.read_text(encoding="utf-8"))
    assert report["prediction_source"] == "raw_prediction"
    assert report["classification"]["readable_truth_count"] == 3
    assert report["localization"]["matched_ball_count"] == 3
    assert report["scene"]["scene_count"] == 2
    assert report["scene"]["exact_scene_success_count"] == 1
    assert report["detection"]["ground_truth_box_count"] == 3
    assert report["scene"]["ball_count_exact_success_count"] == 2
    assert report["system"]["mean_inference_ms"] == pytest.approx(30.0)
    assert report["system"]["timed_scene_count"] == 2


def test_metric_parameters_must_be_positive():
    with pytest.raises(ValueError, match="match_radius"):
        match_layouts(layout(), layout(), match_radius=0.0)
    with pytest.raises(ValueError, match="ball_radius_normalized"):
        localization_metrics(
            layout(), layout(), match_radius=0.1, ball_radius_normalized=0.0
        )
    with pytest.raises(ValueError, match="table_length_to_width_ratio"):
        localization_metrics(
            layout(),
            layout(),
            match_radius=0.1,
            ball_radius_normalized=0.02,
            table_length_to_width_ratio=0.0,
        )


def test_evaluation_cli_matches_json_files_and_writes_report(tmp_path: Path):
    ground_truth_dir = tmp_path / "ground-truth"
    predictions_dir = tmp_path / "predictions"
    report_dir = tmp_path / "report"
    ground_truth_dir.mkdir()
    predictions_dir.mkdir()
    truth = layout(ball("cue", 0.2, 0.2), ball("1", 0.6, 0.4))
    predicted = layout(ball("cue", 0.2, 0.2), ball("1", 0.61, 0.4))
    (ground_truth_dir / "scene-01.json").write_text(
        json.dumps(truth.to_dict()), encoding="utf-8"
    )
    (predictions_dir / "scene-01.json").write_text(
        json.dumps(
            recognition_payload(predicted, layout(ball("9", 0.2, 0.2)))
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--ground-truth",
            str(ground_truth_dir),
            "--predictions",
            str(predictions_dir),
            "--output",
            str(report_dir),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Evaluated 1 scene" in completed.stdout
    assert (report_dir / "evaluation.json").exists()
    report = json.loads((report_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert report["classification"]["top1_accuracy"] == pytest.approx(1.0)


def test_evaluation_cli_rejects_missing_prediction_file(tmp_path: Path):
    ground_truth_dir = tmp_path / "ground-truth"
    predictions_dir = tmp_path / "predictions"
    ground_truth_dir.mkdir()
    predictions_dir.mkdir()
    (ground_truth_dir / "scene-01.json").write_text(
        json.dumps(layout(ball("cue", 0.2, 0.2)).to_dict()), encoding="utf-8"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--ground-truth",
            str(ground_truth_dir),
            "--predictions",
            str(predictions_dir),
            "--output",
            str(tmp_path / "report"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "missing prediction" in completed.stderr.lower()


def test_evaluation_cli_rejects_bare_layout_as_prediction(tmp_path: Path):
    ground_truth_dir = tmp_path / "ground-truth"
    predictions_dir = tmp_path / "predictions"
    ground_truth_dir.mkdir()
    predictions_dir.mkdir()
    bare = layout(ball("cue", 0.2, 0.2)).to_dict()
    (ground_truth_dir / "scene-01.json").write_text(
        json.dumps(bare), encoding="utf-8"
    )
    (predictions_dir / "scene-01.json").write_text(
        json.dumps(bare), encoding="utf-8"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--ground-truth",
            str(ground_truth_dir),
            "--predictions",
            str(predictions_dir),
            "--output",
            str(tmp_path / "report"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "full recognition envelope" in completed.stderr.lower()
    assert "traceback" not in completed.stderr.lower()
