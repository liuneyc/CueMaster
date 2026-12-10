#!/usr/bin/env python3
"""Generate deterministic synthetic classifier and YOLO datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from cuemaster_vision.synthetic import (
    generate_classifier_dataset,
    generate_yolo_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2400015811)
    parser.add_argument("--classifier-per-class", type=int, default=50)
    parser.add_argument("--train-scenes", type=int, default=200)
    parser.add_argument("--val-scenes", type=int, default=40)
    parser.add_argument("--test-scenes", type=int, default=40)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=640)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generate_classifier_dataset(
        args.output / "classifier",
        {
            "train": args.classifier_per_class,
            "val": max(1, args.classifier_per_class // 5),
            "test": max(1, args.classifier_per_class // 5),
        },
        seed=args.seed,
    )
    generate_yolo_dataset(
        args.output / "detector",
        {
            "train": args.train_scenes,
            "val": args.val_scenes,
            "test": args.test_scenes,
        },
        seed=args.seed,
        canvas_size=(args.width, args.height),
    )


if __name__ == "__main__":
    main()
