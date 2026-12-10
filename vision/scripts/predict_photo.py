#!/usr/bin/env python3
"""Recognize one calibrated table photo and export CueMaster artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import yaml

from cuemaster_vision.calibration import rectify_table
from cuemaster_vision.classification import TorchBallClassifier
from cuemaster_vision.detectors import HoughCircleDetector, YoloBallDetector
from cuemaster_vision.detectors.yolo import detection_confidence_from_config
from cuemaster_vision.pipeline import recognize_layout
from cuemaster_vision.types import Point, TableCorners
from cuemaster_vision.visualization import draw_layout


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--corners",
        required=True,
        help="JSON text or JSON file with TL/TR/BR/BL playable-surface corners",
    )
    parser.add_argument("--detector", choices=("hough", "yolo"), default="hough")
    parser.add_argument("--detector-weights", type=Path)
    parser.add_argument("--classifier-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parents[1] / "configs" / "default.yaml",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _load_json_argument(value: str):
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def _parse_corners(value: str) -> TableCorners:
    payload = _load_json_argument(value)
    if isinstance(payload, list):
        if len(payload) != 4 or any(
            not isinstance(item, (list, tuple)) or len(item) != 2
            for item in payload
        ):
            raise ValueError("corners array must be four [x, y] pairs in TL/TR/BR/BL order")
        try:
            points = [Point(float(item[0]), float(item[1])) for item in payload]
        except (TypeError, ValueError) as error:
            raise ValueError("corner array coordinates must be finite numbers") from error
        return TableCorners(*points)
    if not isinstance(payload, dict):
        raise ValueError(
            "corners must be a four-pair array or a TL/TR/BR/BL object"
        )
    names = ("top_left", "top_right", "bottom_right", "bottom_left")
    try:
        points = [Point(float(payload[name]["x"]), float(payload[name]["y"])) for name in names]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("corners must contain top_left/top_right/bottom_right/bottom_left") from error
    return TableCorners(*points)


def main() -> None:
    args = build_parser().parse_args()
    try:
        image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"could not read image: {args.image}")
        corners = _parse_corners(args.corners)
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if args.detector == "yolo":
            if args.detector_weights is None:
                raise ValueError("--detector-weights is required for YOLO")
            detector = YoloBallDetector(
                args.detector_weights,
                device=args.device,
                confidence=detection_confidence_from_config(config),
            )
        else:
            detector = HoughCircleDetector()
        classifier = TorchBallClassifier(
            args.classifier_checkpoint, device=args.device
        )
        result = recognize_layout(image, corners, detector, classifier, config)
        rectified_size = config["rectified_size"]
        output_size = (int(rectified_size["width"]), int(rectified_size["height"]))
        rectified, _ = rectify_table(image, corners, output_size)
        annotated = draw_layout(rectified, result.raw_prediction)
        args.output.mkdir(parents=True, exist_ok=True)
        stem = args.image.stem
        result.to_json(args.output / f"{stem}.json")
        if not cv2.imwrite(str(args.output / f"{stem}_rectified.png"), rectified):
            raise ValueError("failed to write rectified image")
        if not cv2.imwrite(str(args.output / f"{stem}_annotated.png"), annotated):
            raise ValueError("failed to write annotated image")
    except (
        OSError,
        ValueError,
        FileNotFoundError,
        RuntimeError,
        TypeError,
        IndexError,
        json.JSONDecodeError,
    ) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
