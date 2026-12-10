"""Write inspectable JSON, CSV, and confusion-matrix evaluation artifacts."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..types import CLASS_NAMES, LayoutPrediction
from .metrics import (
    READABLE_LABELS,
    _classification_labels,
    _classification_metrics_from_labels,
    detection_metrics,
    localization_metrics,
    scene_metrics,
)


@dataclass(frozen=True)
class EvaluationReportPaths:
    evaluation_json: Path
    per_scene_csv: Path
    confusion_matrix_png: Path


def _configure_matplotlib() -> None:
    cache = Path(
        os.environ.get(
            "MPLCONFIGDIR",
            str(Path(tempfile.gettempdir()) / "cuemaster-matplotlib"),
        )
    )
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)


def _write_confusion_matrix(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    output_path: Path,
) -> None:
    _configure_matplotlib()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(CLASS_NAMES)
    indexes = {label: index for index, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for truth_label, predicted_label in zip(true_labels, predicted_labels):
        matrix[indexes[truth_label], indexes[predicted_label]] += 1

    figure, axis = plt.subplots(figsize=(8.5, 7.5), dpi=140)
    image = axis.imshow(matrix, cmap="YlGn", vmin=0)
    axis.set_xticks(range(len(labels)), labels=labels)
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Ground-truth label")
    axis.set_title("CueMaster readable-ball confusion matrix")
    maximum = max(1, int(matrix.max()))
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = int(matrix[row, column])
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > maximum / 2 else "#173f35",
                fontsize=7,
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def write_evaluation_report(
    scenes: Sequence[tuple[str, LayoutPrediction, LayoutPrediction]],
    output_dir: str | Path,
    *,
    match_radius: float = 0.08,
    ball_radius_normalized: float = 0.02,
    table_length_to_width_ratio: float = 2.0,
    metadata_by_scene: Mapping[str, Mapping[str, Any]] | None = None,
) -> EvaluationReportPaths:
    """Evaluate named scenes; predictions must already be raw layouts."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    per_scene_rows: list[dict[str, object]] = []
    all_true_labels: list[str] = []
    all_predicted_labels: list[str] = []
    excluded_unknown_count = 0
    detected_unknown_count = 0
    missed_readable_count = 0
    error_sum = 0.0
    matched_count = 0
    truth_count = 0
    predicted_count = 0
    missed_count = 0
    false_positive_count = 0
    exact_count = 0
    ball_count_exact_count = 0
    identity_set_exact_count = 0
    elapsed_sum_ms = 0.0
    timed_scene_count = 0
    low_confidence_scene_count = 0

    for scene_id, truth, prediction in scenes:
        classification = _classification_labels(
            truth,
            prediction,
            match_radius=match_radius,
            table_length_to_width_ratio=table_length_to_width_ratio,
        )
        true_labels, predicted_labels, excluded, missed_readable = classification
        all_true_labels.extend(true_labels)
        all_predicted_labels.extend(predicted_labels)
        excluded_unknown_count += excluded
        detected_unknown_count += sum(ball.id == "unknown" for ball in prediction.balls)
        missed_readable_count += missed_readable
        localization = localization_metrics(
            truth,
            prediction,
            match_radius=match_radius,
            ball_radius_normalized=ball_radius_normalized,
            table_length_to_width_ratio=table_length_to_width_ratio,
        )
        scene = scene_metrics(
            truth,
            prediction,
            match_radius=match_radius,
            table_length_to_width_ratio=table_length_to_width_ratio,
        )
        error_sum += float(localization["center_error_sum_normalized"])
        matched_count += int(localization["matched_ball_count"])
        truth_count += int(localization["truth_ball_count"])
        predicted_count += int(localization["predicted_ball_count"])
        missed_count += int(localization["missed_ball_count"])
        false_positive_count += int(localization["false_positive_ball_count"])
        exact_count += int(scene["exact_scene_success_count"])
        ball_count_exact_count += int(scene["ball_count_exact_success_count"])
        identity_set_exact_count += int(scene["identity_set_exact_success_count"])
        if any(warning.startswith("low_") for warning in prediction.warnings):
            low_confidence_scene_count += 1
        metadata = (metadata_by_scene or {}).get(scene_id, {})
        elapsed_ms = metadata.get("elapsed_ms")
        if isinstance(elapsed_ms, (int, float)) and np.isfinite(elapsed_ms) and elapsed_ms >= 0:
            elapsed_sum_ms += float(elapsed_ms)
            timed_scene_count += 1
        per_scene_rows.append(
            {
                "scene_id": scene_id,
                "truth_ball_count": localization["truth_ball_count"],
                "predicted_ball_count": localization["predicted_ball_count"],
                "matched_ball_count": localization["matched_ball_count"],
                "missed_ball_count": localization["missed_ball_count"],
                "false_positive_ball_count": localization[
                    "false_positive_ball_count"
                ],
                "mean_center_error_ball_radii": localization[
                    "mean_center_error_ball_radii"
                ],
                "exact_scene_success": scene["exact_scene_success"],
            }
        )

    classification_summary = _classification_metrics_from_labels(
        all_true_labels,
        all_predicted_labels,
        excluded_unknown_truth_count=excluded_unknown_count,
        detected_unknown_count=detected_unknown_count,
        detected_ball_count=predicted_count,
        missed_readable_truth_count=missed_readable_count,
    )
    mean_error = error_sum / matched_count if matched_count else None
    localization_summary = {
        "mean_center_error_normalized": mean_error,
        "center_error_sum_normalized": error_sum,
        "mean_center_error_ball_radii": (
            mean_error / ball_radius_normalized if mean_error is not None else None
        ),
        "ball_radius_normalized": ball_radius_normalized,
        "table_length_to_width_ratio": table_length_to_width_ratio,
        "matched_ball_count": matched_count,
        "truth_ball_count": truth_count,
        "predicted_ball_count": predicted_count,
        "missed_ball_count": missed_count,
        "false_positive_ball_count": false_positive_count,
    }
    scene_count = len(scenes)
    scene_summary = {
        "exact_scene_rate": exact_count / scene_count if scene_count else None,
        "exact_scene_success_count": exact_count,
        "ball_count_exact_rate": (
            ball_count_exact_count / scene_count if scene_count else None
        ),
        "ball_count_exact_success_count": ball_count_exact_count,
        "identity_set_exact_rate": (
            identity_set_exact_count / scene_count if scene_count else None
        ),
        "identity_set_exact_success_count": identity_set_exact_count,
        "scene_count": scene_count,
    }
    system_summary = {
        "mean_inference_ms": (
            elapsed_sum_ms / timed_scene_count if timed_scene_count else None
        ),
        "inference_time_sum_ms": elapsed_sum_ms,
        "timed_scene_count": timed_scene_count,
        "low_confidence_warning_rate": (
            low_confidence_scene_count / scene_count if scene_count else None
        ),
        "low_confidence_scene_count": low_confidence_scene_count,
        "scene_count": scene_count,
    }
    detection_summary = detection_metrics(
        [(truth, prediction) for _, truth, prediction in scenes],
        iou_threshold=0.5,
    )
    report = {
        "schema_version": "1.0",
        "prediction_source": "raw_prediction",
        "matching": {
            "match_radius_normalized": match_radius,
            "distance_unit": "fraction_of_table_length",
            "table_length_to_width_ratio": table_length_to_width_ratio,
            "policy": "maximum-cardinality minimum-distance geometry only",
        },
        "classification": classification_summary,
        "detection": detection_summary,
        "localization": localization_summary,
        "scene": scene_summary,
        "system": system_summary,
    }

    evaluation_json = output_path / "evaluation.json"
    per_scene_csv = output_path / "per_scene.csv"
    confusion_matrix_png = output_path / "confusion_matrix.png"
    evaluation_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    fieldnames = [
        "scene_id",
        "truth_ball_count",
        "predicted_ball_count",
        "matched_ball_count",
        "missed_ball_count",
        "false_positive_ball_count",
        "mean_center_error_ball_radii",
        "exact_scene_success",
    ]
    with per_scene_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_scene_rows)
    _write_confusion_matrix(
        all_true_labels, all_predicted_labels, confusion_matrix_png
    )
    return EvaluationReportPaths(
        evaluation_json=evaluation_json,
        per_scene_csv=per_scene_csv,
        confusion_matrix_png=confusion_matrix_png,
    )
