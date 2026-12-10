#!/usr/bin/env python3
"""Launch the CueMaster photo calibration and recognition demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from cuemaster_vision.classification import TorchBallClassifier
from cuemaster_vision.demo import build_demo
from cuemaster_vision.detectors import HoughCircleDetector, YoloBallDetector
from cuemaster_vision.detectors.yolo import detection_confidence_from_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier-checkpoint", type=Path, required=True)
    parser.add_argument("--detector", choices=("hough", "yolo"), default="hough")
    parser.add_argument("--detector-weights", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parents[1] / "configs" / "default.yaml",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.detector == "yolo":
        if args.detector_weights is None:
            raise SystemExit("error: --detector-weights is required for YOLO")
        detector = YoloBallDetector(
            args.detector_weights,
            device=args.device,
            confidence=detection_confidence_from_config(config),
        )
    else:
        detector = HoughCircleDetector()
    classifier = TorchBallClassifier(args.classifier_checkpoint, device=args.device)
    try:
        app = build_demo(detector, classifier, config)
    except RuntimeError as error:
        raise SystemExit(f"error: {error}") from error
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
