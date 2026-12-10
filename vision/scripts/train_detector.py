#!/usr/bin/env python3
"""Train the single-class YOLO ball detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cuemaster_vision.detectors.yolo import resolve_torch_device
from cuemaster_vision.reproducibility import (
    dependency_versions,
    hash_weights,
    summarize_group_manifest,
    summarize_yolo_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2400015811)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--group-manifest",
        type=Path,
        help="Optional JSON lists of train/val/test group IDs; overlaps are rejected.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.data.is_file():
        raise SystemExit(f"dataset YAML not found: {args.data}")
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as error:
        raise SystemExit("install ML dependencies with: pip install -e '.[ml]'") from error

    device = resolve_torch_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "device": device,
        "dependencies": dependency_versions(
            ("numpy", "torch", "torchvision", "ultralytics", "PyYAML")
        ),
        "dataset": summarize_yolo_dataset(args.data),
        "group_split": (
            summarize_group_manifest(args.group_manifest)
            if args.group_manifest is not None
            else None
        ),
        "seed": args.seed,
        "augmentation": "Ultralytics defaults; exact resolved trainer args are saved by Ultralytics",
        "weight_sha256": {},
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    model = YOLO(args.base_weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.image_size,
        device=device,
        seed=args.seed,
        project=str(args.output),
        name="detector",
    )
    manifest["weight_sha256"] = hash_weights(args.output)
    (args.output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
