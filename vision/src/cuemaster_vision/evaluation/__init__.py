"""Evaluation helpers for raw CueMaster photo-recognition predictions."""

from .metrics import (
    classification_metrics,
    detection_metrics,
    ground_truth_layout_from_payload,
    layout_from_payload,
    localization_metrics,
    match_layouts,
    raw_prediction_from_payload,
    scene_metrics,
)
from .report import EvaluationReportPaths, write_evaluation_report

__all__ = [
    "EvaluationReportPaths",
    "classification_metrics",
    "detection_metrics",
    "ground_truth_layout_from_payload",
    "layout_from_payload",
    "localization_metrics",
    "match_layouts",
    "raw_prediction_from_payload",
    "scene_metrics",
    "write_evaluation_report",
]
