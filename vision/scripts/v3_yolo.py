"""Shared synthetic pretraining and leave-one-layout-group-out YOLO fine tuning."""

import argparse
import json
import os
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from v3_synth import ROOT, DATA, SEED

ART = ROOT / "artifacts/v3"
REAL = ROOT / "data/real/v3"


def sample(task, p, folder):
    record = json.loads(p.read_text(encoding="utf8"))
    if task == "pose" and not record["corners"]:
        return None
    target = folder / "images" / p.with_suffix(".jpg").name
    if not target.exists():
        try:
            os.link(p.with_suffix(".jpg"), target)
        except OSError:
            shutil.copyfile(p.with_suffix(".jpg"), target)
    size = np.array(record["size"])
    lines = []
    if task == "pose":
        pts = np.array(record["corners"] + record["mid"]) / size
        lo = np.maximum(pts.min(0) - 0.028, 0)
        hi = np.minimum(pts.max(0) + 0.028, 1)
        line = [0, *((hi + lo) / 2), *(hi - lo)]
        for pt in pts:
            line.extend([*pt, 2])
        lines.append(line)
    else:
        for _, x, y, r in record["balls"]:
            lo = np.maximum([x - r, y - r], np.zeros(2))
            hi = np.minimum([x + r, y + r], size)
            lines.append([0, *((lo + hi) / 2 / size), *((hi - lo) / size)])
    label = folder / "labels" / p.with_suffix(".txt").name
    label.write_text("".join(" ".join(map(str, line)) + chr(10) for line in lines))
    return str(target)


def dataset(task, fold):
    folder = DATA / task
    for d in ("images", "labels"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    base = fold == "base"
    # Synthetic validation is never drawn from the real evaluation group.
    scenes = sorted((DATA / "scenes").glob("*.json"))
    assert len(scenes) == 5000
    val = [sample(task, p, folder) for p in scenes[-40:]]
    if base:
        train = [sample(task, p, folder) for p in scenes[:-40]]
    else:
        items = [
            p
            for p in sorted(REAL.glob("*.json"))
            if json.loads(p.read_text())["group"] != fold
        ]
        real = [s for p in items if (s := sample(task, p, folder))]
        assert real
        train = real * (2 if task == "dense" else 1) + [
            sample(task, p, folder) for p in random.Random(SEED).sample(scenes[:-40], 8)
        ]
        val = val[:8]
    conf = {"path": str(folder), "names": ["table" if task == "pose" else "ball"]}
    if task == "pose":
        conf["kpt_shape"] = [6, 3]
    for key, paths in [("train", train), ("val", val)]:
        f = folder / f"{fold}-{key}.txt"
        f.write_text("\n".join(paths) + "\n")
        conf[key] = str(f)
    path = folder / f"{fold}.yaml"
    path.write_text(yaml.safe_dump(conf))
    return path


def train(task, fold):
    pose = task == "pose"
    base = fold == "base"
    name = f"{task}-{fold}"
    if (ART / name / "done").exists():
        return
    weights = (
        ART / "base" / ("yolo11s-pose.pt" if pose else "yolo11s.pt")
        if base
        else ART / f"{task}-base/weights/best.pt"
    )
    if task == "dense":
        weights = ART / f"ball-{fold}/weights/last.pt"
    assert weights.is_file(), weights
    data = dataset(task, fold)
    model = YOLO(str(weights))
    print("Training", name, torch.cuda.get_device_name(0), flush=True)
    model.train(
        data=str(data),
        device=0,
        project=str(ART),
        name=name,
        exist_ok=True,
        epochs=4 if base else (100 if pose else 120),
        patience=7,
        imgsz=(640 if pose else 768) if base else (1280 if pose else 1536),
        batch=(24 if pose else 16) if base else 4,
        workers=0,
        amp=True,
        optimizer="AdamW",
        lr0=0.001 if base else 0.00018 if task == "dense" else 0.00035,
        warmup_epochs=0 if task == "dense" else 0.25 if base else 1,
        warmup_bias_lr=0.00035 if not base and not pose else 0.1,
        nbs=16 if base else 4,
        freeze=10 if not base else 0,
        mosaic=0,
        mixup=0,
        fliplr=0 if pose else 0.5,
        scale=0.08 if pose else 0.22,
        translate=0.02 if pose else 0.07,
        degrees=3 if pose else 12,
        hsv_h=0.01,
        hsv_s=0.22,
        cache=False,
        plots=True,
        seed=SEED % 1000000,
        verbose=False,
        save=True,
    )
    (ART / name / "done").write_text("finished")
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    os.chdir(ART / "base")  # local yolo11n.pt for Ultralytics AMP self-check
    parser = argparse.ArgumentParser()
    parser.add_argument("folds", nargs="+", choices=["base", "A", "B", "C", "all"])
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["pose", "ball", "dense"],
        default=["pose", "ball"],
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if "base" in args.folds and "dense" in args.tasks:
        parser.error("dense requires a fine-tuned ball fold")
    for fold in args.folds:
        for task in args.tasks:
            train(task, fold)
