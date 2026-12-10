"""Stable-class-order ImageFolder-style ball crop dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision import transforms

from ..types import CLASS_NAMES


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_train_transform(image_size: int = 96) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(180, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomPerspective(distortion_scale=0.25, p=0.45),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.35),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)),
        ]
    )


def build_eval_transform(
    image_size: int = 96,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


class BallCropDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        root: str | Path,
        split: str,
        transform: Callable | None = None,
        image_size: int = 96,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.class_names = CLASS_NAMES
        self.class_to_idx = {label: index for index, label in enumerate(CLASS_NAMES)}
        self.transform = transform or build_eval_transform(image_size)
        self.samples: list[tuple[Path, int]] = []
        split_root = self.root / split
        for label in CLASS_NAMES:
            class_root = split_root / label
            if not class_root.exists():
                continue
            for path in sorted(class_root.iterdir()):
                if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
                    self.samples.append((path, self.class_to_idx[label]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, target = self.samples[index]
        try:
            with Image.open(path) as opened:
                image = opened.convert("RGB")
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(f"could not read ball crop: {path}") from error
        tensor = self.transform(image)
        return tensor, target
