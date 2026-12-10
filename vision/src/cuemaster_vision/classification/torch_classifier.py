"""Checkpoint-backed batched CNN inference adapter."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..detectors.yolo import resolve_torch_device
from ..types import CLASS_NAMES, BallClassification
from .dataset import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform
from .model import build_classifier


class TorchBallClassifier:
    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "auto",
        image_size: int = 96,
    ) -> None:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"classifier checkpoint not found: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if tuple(payload.get("class_names", ())) != CLASS_NAMES:
            raise ValueError("checkpoint class_names do not match CueMaster schema")
        self.image_size = int(payload.get("image_size", image_size))
        mean = tuple(float(value) for value in payload.get("mean", IMAGENET_MEAN))
        std = tuple(float(value) for value in payload.get("std", IMAGENET_STD))
        self.transform = build_eval_transform(self.image_size, mean, std)
        self.device = resolve_torch_device(device)
        self.model = build_classifier(num_classes=len(CLASS_NAMES), pretrained=False)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

    def classify(self, crops_rgb: Sequence[np.ndarray]) -> list[BallClassification]:
        if not crops_rgb:
            return []
        tensors: list[torch.Tensor] = []
        for crop in crops_rgb:
            if crop is None or crop.ndim != 3 or crop.shape[2] != 3:
                raise ValueError("classifier crops must be RGB HxWx3 arrays")
            if crop.dtype != np.uint8:
                crop = np.clip(crop, 0, 255).astype(np.uint8)
            tensors.append(self.transform(Image.fromarray(crop, mode="RGB")))
        batch = torch.stack(tensors).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(batch), dim=1).cpu().numpy()
        results: list[BallClassification] = []
        for row in probabilities:
            index = int(np.argmax(row))
            results.append(
                BallClassification(
                    label=CLASS_NAMES[index],
                    confidence=float(row[index]),
                    probabilities=tuple(float(value) for value in row),
                )
            )
        return results
