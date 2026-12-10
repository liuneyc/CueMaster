#!/usr/bin/env python3
"""Train the eleven-class CueMaster ball crop classifier."""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from pathlib import Path


def _configure_matplotlib_cache() -> None:
    requested = os.environ.get("MPLCONFIGDIR")
    candidate = (
        Path(requested)
        if requested
        else Path(tempfile.gettempdir()) / "cuemaster-matplotlib"
    )
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        if not candidate.is_dir() or not os.access(candidate, os.W_OK):
            raise OSError("cache path is not a writable directory")
    except OSError:
        candidate = Path(tempfile.gettempdir()) / "cuemaster-matplotlib"
        candidate.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(candidate)


_configure_matplotlib_cache()

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from cuemaster_vision.classification.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    BallCropDataset,
    build_eval_transform,
    build_train_transform,
)
from cuemaster_vision.classification.model import build_classifier
from cuemaster_vision.detectors.yolo import resolve_torch_device
from cuemaster_vision.reproducibility import (
    dependency_versions,
    hash_weights,
    summarize_group_manifest,
    summarize_imagefolder,
)
from cuemaster_vision.types import CLASS_NAMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2400015811)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument(
        "--group-manifest",
        type=Path,
        help="Optional JSON lists of train/val/test group IDs; overlaps are rejected.",
    )
    return parser


def _macro_f1(targets: list[int], predictions: list[int], classes: int) -> float:
    scores: list[float] = []
    for label in range(classes):
        true_positive = sum(t == label and p == label for t, p in zip(targets, predictions))
        false_positive = sum(t != label and p == label for t, p in zip(targets, predictions))
        false_negative = sum(t == label and p != label for t, p in zip(targets, predictions))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(scores))


def _evaluate(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    targets: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += float(criterion(logits, labels)) * len(labels)
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    count = max(1, len(targets))
    return total_loss / count, _macro_f1(targets, predictions, len(CLASS_NAMES)), targets, predictions


def _save_confusion_matrix(targets, predictions, path: Path) -> None:
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for target, prediction in zip(targets, predictions):
        matrix[target, prediction] += 1
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Greens")
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = build_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_torch_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_summary = summarize_imagefolder(args.data, CLASS_NAMES)
    group_summary = (
        summarize_group_manifest(args.group_manifest)
        if args.group_manifest is not None
        else None
    )

    train_dataset = BallCropDataset(
        args.data, "train", build_train_transform(args.image_size), args.image_size
    )
    val_dataset = BallCropDataset(
        args.data, "val", build_eval_transform(args.image_size), args.image_size
    )
    if not train_dataset or not val_dataset:
        raise SystemExit("training and validation splits must both contain images")
    counts = np.bincount(
        [target for _, target in train_dataset.samples], minlength=len(CLASS_NAMES)
    )
    sample_weights = [1.0 / max(1, counts[target]) for _, target in train_dataset.samples]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = build_classifier(len(CLASS_NAMES), pretrained=args.pretrained).to(device)
    if args.freeze_epochs > 0:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float | int]] = []
    best_f1 = -1.0
    stale_epochs = 0
    best_path = args.output / "classifier_best.pt"

    for epoch in range(args.epochs):
        if epoch == args.freeze_epochs:
            for parameter in model.features.parameters():
                parameter.requires_grad = True
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        val_loss, val_f1, targets, predictions = _evaluate(model, val_loader, device, criterion)
        history.append({"epoch": epoch + 1, "val_loss": val_loss, "val_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1 = val_f1
            stale_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": list(CLASS_NAMES),
                    "image_size": args.image_size,
                    "mean": list(IMAGENET_MEAN),
                    "std": list(IMAGENET_STD),
                    "seed": args.seed,
                    "validation_macro_f1": val_f1,
                },
                best_path,
            )
            _save_confusion_matrix(targets, predictions, args.output / "confusion_matrix.png")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    manifest = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "device": device,
        "seed": args.seed,
        "dependencies": dependency_versions(
            ("numpy", "torch", "torchvision", "Pillow", "matplotlib")
        ),
        "dataset": dataset_summary,
        "group_split": group_summary,
        "augmentation": {
            "train_transform": "build_train_transform",
            "eval_transform": "build_eval_transform",
            "image_size": args.image_size,
            "normalization_mean": list(IMAGENET_MEAN),
            "normalization_std": list(IMAGENET_STD),
            "class_balancing": "WeightedRandomSampler inverse class frequency",
        },
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "best_validation_macro_f1": best_f1,
        "weight_sha256": hash_weights(args.output),
        "history": history,
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
