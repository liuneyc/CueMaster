"""Dataset writers built on the synthetic renderer."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..types import CLASS_NAMES, BoundingBox
from .render import render_ball, render_scene


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def generate_classifier_dataset(
    output_dir: str | Path,
    counts: Mapping[str, int],
    seed: int = 2400015811,
    image_size: int = 96,
) -> dict[str, Any]:
    """Write ImageFolder-style train/val/test ball crops."""

    root = Path(output_dir)
    rng = np.random.default_rng(seed)
    split_totals: dict[str, int] = {}
    for split, per_class_count in counts.items():
        if per_class_count < 0:
            raise ValueError("classifier counts must be non-negative")
        split_totals[split] = int(per_class_count) * len(CLASS_NAMES)
        for label in CLASS_NAMES:
            class_dir = root / split / label
            class_dir.mkdir(parents=True, exist_ok=True)
            for index in range(int(per_class_count)):
                image = render_ball(label, image_size, rng)
                image.save(class_dir / f"{label}_{index:05d}.png")
    summary = {
        "seed": int(seed),
        "image_size": int(image_size),
        "class_names": list(CLASS_NAMES),
        "splits": split_totals,
    }
    _write_json(root / "manifest.json", summary)
    return summary


def _yolo_line(box: BoundingBox, canvas_size: tuple[int, int]) -> str:
    width, height = canvas_size
    center_x = (box.x_min + box.x_max) / 2.0 / width
    center_y = (box.y_min + box.y_max) / 2.0 / height
    box_width = box.width / width
    box_height = box.height / height
    return f"0 {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}"


def generate_yolo_dataset(
    output_dir: str | Path,
    scene_counts: Mapping[str, int],
    seed: int = 2400015811,
    canvas_size: tuple[int, int] = (1280, 640),
    min_balls: int = 2,
    max_balls: int = 10,
) -> dict[str, Any]:
    """Write a single-class YOLO detection dataset and scene metadata."""

    if min_balls < 1 or max_balls > 10 or min_balls > max_balls:
        raise ValueError("ball count range must satisfy 1 <= min <= max <= 10")
    root = Path(output_dir)
    rng = np.random.default_rng(seed)
    available_labels = np.asarray(CLASS_NAMES[:-1], dtype=object)
    split_totals: dict[str, int] = {}
    for split, scene_count in scene_counts.items():
        if scene_count < 0:
            raise ValueError("scene counts must be non-negative")
        split_totals[split] = int(scene_count)
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        metadata_dir = root / "metadata" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        for scene_index in range(int(scene_count)):
            ball_count = int(rng.integers(min_balls, max_balls + 1))
            labels = rng.choice(available_labels, size=ball_count, replace=False).tolist()
            image, boxes = render_scene(labels, canvas_size, rng)
            stem = f"scene_{scene_index:05d}"
            image.save(image_dir / f"{stem}.png")
            (label_dir / f"{stem}.txt").write_text(
                "\n".join(_yolo_line(box, canvas_size) for box in boxes) + "\n",
                encoding="utf-8",
            )
            _write_json(
                metadata_dir / f"{stem}.json",
                {
                    "scene_id": f"{split}:{stem}",
                    "labels": labels,
                    "boxes": [box.to_dict() for box in boxes],
                    "canvas_size": {"width": canvas_size[0], "height": canvas_size[1]},
                },
            )
    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "ball"},
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )
    summary = {
        "seed": int(seed),
        "canvas_size": {"width": canvas_size[0], "height": canvas_size[1]},
        "ball_count_range": {"min": min_balls, "max": max_balls},
        "splits": split_totals,
    }
    _write_json(root / "manifest.json", summary)
    return summary
