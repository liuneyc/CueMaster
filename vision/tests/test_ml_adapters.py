import importlib
import os
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from cuemaster_vision.classification.dataset import BallCropDataset
from cuemaster_vision.classification.model import build_classifier
from cuemaster_vision.classification.torch_classifier import TorchBallClassifier
from cuemaster_vision.detectors.hough import HoughCircleDetector
from cuemaster_vision.detectors.yolo import (
    YoloBallDetector,
    detection_confidence_from_config,
    resolve_torch_device,
)
from cuemaster_vision.synthetic.generate import generate_classifier_dataset
from cuemaster_vision.types import CLASS_NAMES


def test_hough_detector_finds_known_circle_centers_within_tolerance():
    image = np.full((200, 400, 3), (42, 116, 76), dtype=np.uint8)
    expected_centers = [(80, 60), (210, 120), (330, 70)]
    colors = [(245, 245, 235), (20, 20, 20), (30, 180, 240)]
    for center, color in zip(expected_centers, colors, strict=True):
        cv2.circle(image, center, 13, color, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(image, center, 13, (245, 245, 245), thickness=2, lineType=cv2.LINE_AA)

    detections = HoughCircleDetector(
        min_radius_ratio=0.02,
        max_radius_ratio=0.05,
        hough_param2=14.0,
    ).detect(image)
    found_centers = [(item.bbox.center.x, item.bbox.center.y) for item in detections]

    for expected_x, expected_y in expected_centers:
        assert any(
            abs(found_x - expected_x) <= 3 and abs(found_y - expected_y) <= 3
            for found_x, found_y in found_centers
        )


def test_yolo_module_import_is_lazy_about_ultralytics(monkeypatch):
    monkeypatch.delitem(sys.modules, "ultralytics", raising=False)

    module = importlib.reload(importlib.import_module("cuemaster_vision.detectors.yolo"))

    assert module is not None
    assert "ultralytics" not in sys.modules


def test_yolo_adapter_reports_missing_ultralytics_actionably(tmp_path, monkeypatch):
    weights = tmp_path / "balls.pt"
    weights.write_bytes(b"placeholder")
    real_import = __import__

    def import_without_ultralytics(name, *args, **kwargs):
        if name == "ultralytics":
            raise ModuleNotFoundError("No module named 'ultralytics'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_ultralytics)

    with pytest.raises(RuntimeError, match=r"pip install -e '.\[ml\]'" ):
        YoloBallDetector(weights)


def test_yolo_adapter_rejects_missing_local_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="weights"):
        YoloBallDetector(tmp_path / "missing.pt")


class _ArrayLike:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def test_yolo_adapter_converts_real_result_shape_to_ball_detections(tmp_path, monkeypatch):
    weights = tmp_path / "balls.pt"
    weights.write_bytes(b"placeholder")

    class FakeYOLO:
        def __init__(self, path):
            self.path = path

        def predict(self, source, conf, device, verbose):
            assert source.shape == (40, 80, 3)
            assert conf == 0.3
            assert device == "cpu"
            assert verbose is False
            boxes = types.SimpleNamespace(
                xyxy=_ArrayLike([[10.0, 5.0, 22.0, 17.0]]),
                conf=_ArrayLike([0.88]),
            )
            return [types.SimpleNamespace(boxes=boxes)]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    detector = YoloBallDetector(weights, device="cpu", confidence=0.3)

    detections = detector.detect(np.zeros((40, 80, 3), dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].bbox.center.x == 16.0
    assert detections[0].bbox.center.y == 11.0
    assert detections[0].confidence == pytest.approx(0.88)


def test_device_auto_prefers_mps_then_cpu(monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_torch_device("auto") == "mps"

    fake_torch.backends.mps.is_available = lambda: False
    assert resolve_torch_device("auto") == "cpu"
    assert resolve_torch_device("cpu") == "cpu"


def test_detection_confidence_reads_nested_or_flat_pipeline_config():
    assert detection_confidence_from_config(
        {"thresholds": {"detection_confidence": 0.17}}
    ) == pytest.approx(0.17)
    assert detection_confidence_from_config(
        {"min_detection_confidence": 0.31}
    ) == pytest.approx(0.31)


def test_classifier_model_has_eleven_outputs_without_downloading_weights(monkeypatch):
    def fail_download(*args, **kwargs):
        raise AssertionError("pretrained=False must not download weights")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", fail_download)
    model = build_classifier(num_classes=11, pretrained=False)

    output = model(torch.zeros(2, 3, 96, 96))

    assert output.shape == (2, 11)


def test_ball_crop_dataset_uses_stable_class_order_and_normalized_rgb(tmp_path):
    root = tmp_path / "classifier"
    generate_classifier_dataset(
        root, {"train": 1, "val": 0, "test": 0}, seed=42, image_size=96
    )
    dataset = BallCropDataset(root, "train", image_size=96)

    tensor, target = dataset[0]

    assert dataset.class_names == CLASS_NAMES
    assert dataset.class_to_idx == {label: index for index, label in enumerate(CLASS_NAMES)}
    assert tensor.shape == (3, 96, 96)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    assert 0 <= target < 11


def test_ball_crop_dataset_reports_corrupt_image_path(tmp_path):
    root = tmp_path / "classifier"
    corrupt = root / "train" / "cue" / "broken.png"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"not an image")
    dataset = BallCropDataset(root, "train", image_size=96)

    with pytest.raises(RuntimeError, match="broken.png"):
        dataset[0]


def test_torch_classifier_rejects_checkpoint_class_order_mismatch(tmp_path):
    model = build_classifier(num_classes=11, pretrained=False)
    checkpoint = tmp_path / "wrong.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": list(reversed(CLASS_NAMES)),
            "image_size": 96,
        },
        checkpoint,
    )

    with pytest.raises(ValueError, match="class_names"):
        TorchBallClassifier(checkpoint, device="cpu")


def test_torch_classifier_returns_batched_probabilities_summing_to_one(tmp_path):
    torch.manual_seed(7)
    model = build_classifier(num_classes=11, pretrained=False)
    checkpoint = tmp_path / "classifier.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "image_size": 96,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "seed": 2400015811,
        },
        checkpoint,
    )
    classifier = TorchBallClassifier(checkpoint, device="cpu")
    crops = [
        np.zeros((40, 40, 3), dtype=np.uint8),
        np.full((55, 35, 3), 200, dtype=np.uint8),
    ]

    results = classifier.classify(crops)

    assert len(results) == 2
    assert all(result.label in CLASS_NAMES for result in results)
    assert all(len(result.probabilities) == 11 for result in results)
    assert all(sum(result.probabilities) == pytest.approx(1.0, abs=1e-6) for result in results)


def test_classifier_training_help_avoids_unwritable_matplotlib_home_warning(tmp_path):
    fake_home = tmp_path / "home-is-a-file"
    fake_home.write_text("not a directory", encoding="utf-8")
    environment = os.environ.copy()
    environment["MPLCONFIGDIR"] = str(fake_home)

    completed = subprocess.run(
        [sys.executable, "scripts/train_classifier.py", "--help"],
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "Matplotlib created a temporary cache directory" not in completed.stderr
