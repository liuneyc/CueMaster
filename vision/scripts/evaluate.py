#!/usr/bin/env python3
"""Evaluate saved raw predictions against scene ground truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cuemaster_vision.evaluation import (
    ground_truth_layout_from_payload,
    raw_prediction_from_payload,
    write_evaluation_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CueMaster raw photo-recognition JSON files."
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        required=True,
        help="Directory containing ground-truth scene JSON files.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Directory containing matching raw-prediction JSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for evaluation.json, per_scene.csv, and confusion_matrix.png.",
    )
    parser.add_argument("--match-radius", type=float, default=0.08)
    parser.add_argument("--ball-radius", type=float, default=0.02)
    parser.add_argument("--table-aspect-ratio", type=float, default=2.0)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read JSON {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def main() -> None:
    args = parse_args()
    try:
        ground_truth_files = sorted(args.ground_truth.glob("*.json"))
        if not ground_truth_files:
            raise ValueError(
                f"no ground-truth JSON files found in {args.ground_truth}"
            )
        scenes = []
        metadata_by_scene = {}
        for truth_path in ground_truth_files:
            prediction_path = args.predictions / truth_path.name
            if not prediction_path.is_file():
                raise ValueError(f"missing prediction JSON: {prediction_path}")
            truth = ground_truth_layout_from_payload(_read_json(truth_path))
            prediction_payload = _read_json(prediction_path)
            prediction = raw_prediction_from_payload(prediction_payload)
            scenes.append((truth_path.stem, truth, prediction))
            metadata = prediction_payload.get("metadata", {})
            if isinstance(metadata, dict):
                metadata_by_scene[truth_path.stem] = metadata

        paths = write_evaluation_report(
            scenes,
            args.output,
            match_radius=args.match_radius,
            ball_radius_normalized=args.ball_radius,
            table_length_to_width_ratio=args.table_aspect_ratio,
            metadata_by_scene=metadata_by_scene,
        )
    except (OSError, TypeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    suffix = "" if len(scenes) == 1 else "s"
    print(f"Evaluated {len(scenes)} scene{suffix} using raw_prediction only.")
    print(f"JSON: {paths.evaluation_json}")
    print(f"CSV: {paths.per_scene_csv}")
    print(f"Confusion matrix: {paths.confusion_matrix_png}")


if __name__ == "__main__":
    main()
