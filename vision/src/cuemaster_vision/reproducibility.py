"""Small, dependency-light helpers for auditable training manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Sequence

import yaml


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dependency_versions(package_names: Sequence[str]) -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in package_names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def summarize_imagefolder(
    root: str | Path, class_names: Sequence[str]
) -> dict[str, object]:
    root_path = Path(root)
    splits: dict[str, object] = {}
    for split in ("train", "val", "test"):
        class_counts = {}
        for label in class_names:
            directory = root_path / split / label
            class_counts[label] = sum(
                path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
                for path in directory.glob("*")
            )
        splits[split] = {
            "total": sum(class_counts.values()),
            "classes": class_counts,
        }
    manifest = root_path / "manifest.json"
    return {
        "splits": splits,
        "source_manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
    }


def summarize_yolo_dataset(data_yaml: str | Path) -> dict[str, object]:
    yaml_path = Path(data_yaml)
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("YOLO data YAML root must be an object")
    declared_root = Path(str(payload.get("path", ".")))
    root = declared_root if declared_root.is_absolute() else yaml_path.parent / declared_root
    splits: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        relative = payload.get(split)
        if not isinstance(relative, str):
            splits[split] = {"images": 0, "instances": 0}
            continue
        image_dir = Path(relative)
        image_dir = image_dir if image_dir.is_absolute() else root / image_dir
        image_paths = sorted(
            path
            for path in image_dir.glob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
        label_dir = Path(*(part if part != "images" else "labels" for part in image_dir.parts))
        instances = 0
        for image_path in image_paths:
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.is_file():
                instances += sum(
                    bool(line.strip())
                    for line in label_path.read_text(encoding="utf-8").splitlines()
                )
        splits[split] = {"images": len(image_paths), "instances": instances}
    adjacent_manifest = yaml_path.parent / "manifest.json"
    return {
        "data_yaml_sha256": sha256_file(yaml_path),
        "source_manifest_sha256": (
            sha256_file(adjacent_manifest) if adjacent_manifest.is_file() else None
        ),
        "splits": splits,
    }


def summarize_group_manifest(path: str | Path) -> dict[str, object]:
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("group manifest root must be an object")
    groups_by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        groups = payload.get(split, [])
        if not isinstance(groups, list):
            raise ValueError(f"group manifest {split} must be a list")
        groups_by_split[split] = {str(group) for group in groups}
    overlap = (
        (groups_by_split["train"] & groups_by_split["val"])
        | (groups_by_split["train"] & groups_by_split["test"])
        | (groups_by_split["val"] & groups_by_split["test"])
    )
    if overlap:
        raise ValueError(
            "group manifest leaks groups across splits: " + ", ".join(sorted(overlap))
        )
    return {
        "sha256": sha256_file(manifest_path),
        "disjoint": True,
        "splits": {split: len(groups) for split, groups in groups_by_split.items()},
    }


def hash_weights(root: str | Path) -> dict[str, str]:
    root_path = Path(root)
    return {
        path.relative_to(root_path).as_posix(): sha256_file(path)
        for path in sorted(root_path.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".pt", ".pth", ".onnx"}
    }
