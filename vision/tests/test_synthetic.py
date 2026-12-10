import hashlib
import json

import numpy as np
from PIL import Image

from cuemaster_vision.synthetic.generate import (
    generate_classifier_dataset,
    generate_yolo_dataset,
)
from cuemaster_vision.synthetic.render import render_ball, render_scene
from cuemaster_vision.types import CLASS_NAMES, BoundingBox


def _digest(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def _iou(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(0.0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min))
    intersection_height = max(0.0, min(left.y_max, right.y_max) - max(left.y_min, right.y_min))
    intersection = intersection_width * intersection_height
    union = left.width * left.height + right.width * right.height - intersection
    return intersection / union


def test_ball_renderer_is_seed_deterministic_and_seed_sensitive():
    first = render_ball("3", 96, np.random.default_rng(2400015811))
    repeated = render_ball("3", 96, np.random.default_rng(2400015811))
    changed = render_ball("3", 96, np.random.default_rng(7))

    assert _digest(first) == _digest(repeated)
    assert _digest(first) != _digest(changed)


def test_every_schema_class_renders_a_nonempty_rgb_crop():
    for index, label in enumerate(CLASS_NAMES):
        image = render_ball(label, 80, np.random.default_rng(index))
        pixels = np.asarray(image)

        assert image.mode == "RGB"
        assert image.size == (80, 80)
        assert pixels.std() > 5.0


def test_scene_boxes_stay_in_bounds_and_do_not_overlap_materially():
    image, boxes = render_scene(
        ["cue", "1", "2", "9"], (400, 200), np.random.default_rng(12)
    )

    assert image.size == (400, 200)
    assert len(boxes) == 4
    for box in boxes:
        assert 0 <= box.x_min < box.x_max <= 400
        assert 0 <= box.y_min < box.y_max <= 200
    for index, left in enumerate(boxes):
        for right in boxes[index + 1 :]:
            assert _iou(left, right) <= 0.05


def test_classifier_dataset_has_each_class_and_reproducible_manifest(tmp_path):
    output = tmp_path / "classifier"
    summary = generate_classifier_dataset(
        output, {"train": 1, "val": 1, "test": 1}, seed=123
    )

    assert summary["class_names"] == list(CLASS_NAMES)
    assert summary["splits"] == {"train": 11, "val": 11, "test": 11}
    for split in ("train", "val", "test"):
        for label in CLASS_NAMES:
            files = list((output / split / label).glob("*.png"))
            assert len(files) == 1
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == summary


def test_yolo_dataset_writes_normalized_single_class_labels(tmp_path):
    output = tmp_path / "detector"
    summary = generate_yolo_dataset(
        output,
        {"train": 2, "val": 1, "test": 1},
        seed=456,
        canvas_size=(320, 160),
        min_balls=2,
        max_balls=4,
    )

    assert summary["splits"] == {"train": 2, "val": 1, "test": 1}
    assert (output / "data.yaml").exists()
    assert (output / "metadata" / "train" / "scene_00000.json").exists()
    for label_file in (output / "labels").glob("*/*.txt"):
        for line in label_file.read_text(encoding="utf-8").splitlines():
            class_id, cx, cy, width, height = line.split()
            assert class_id == "0"
            values = [float(cx), float(cy), float(width), float(height)]
            assert all(0.0 <= value <= 1.0 for value in values)
            assert values[2] > 0.0
            assert values[3] > 0.0
