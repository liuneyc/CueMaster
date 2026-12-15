"""Transfer learning with GPU augmentation and group-disjoint real evaluations."""

import csv
import json
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small
from cuemaster_vision.types import CLASS_NAMES
from cuemaster_vision.classification.dataset import IMAGENET_MEAN, IMAGENET_STD
from v3_synth import SEED, ROOT, DATA

ART = ROOT / "artifacts/v3"
REAL = ROOT / "data/real/v3"


def inputs():
    records = []
    for p in sorted(REAL.glob("*.json")):
        info = json.loads(p.read_text())
        image = cv.imread(str(p.with_suffix(".jpg")))
        for label, x, y, r in info["balls"]:
            patch = cv.getRectSubPix(image, (round(2.6 * r),) * 2, (x, y))
            records.append((cv.resize(patch, (160, 160)), label, info["group"]))
    for p in sorted((DATA / "crops").glob("*.jpg")):
        label, i = map(int, p.stem.split("_"))
        records.append((cv.imread(str(p)), label, "val" if i < 330 else "synth"))
    x = (
        torch.from_numpy(np.stack([im[:, :, ::-1] for im, _, _ in records]))
        .to("cuda")
        .permute(0, 3, 1, 2)
    )
    y = torch.tensor([i for _, i, _ in records], device="cuda")
    groups = np.array([g for _, _, g in records])
    return x, y, groups


def augment(x):
    n = len(x)

    def noise(*shape):
        return torch.rand(n, *shape, device="cuda") * 2 - 1

    theta = noise() * 3.14159
    a, b = theta.cos(), theta.sin()
    affine = torch.stack([a, -b, noise() * 0.1, b, a, noise() * 0.1], 1).view(
        n, 2, 3
    ) * (1 + noise(1, 1) * 0.12)
    grid = F.affine_grid(affine, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    return (
        x * (1 + noise(1, 1, 1) * 0.16 + noise(3, 1, 1) * 0.055)
        + noise(1, 1, 1) * 0.035
    ).clamp(0, 1)


def run():
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    cv.setNumThreads(1)
    x, y, groups = inputs()
    mean, std = [
        torch.tensor(z, device="cuda")[None, :, None, None]
        for z in (IMAGENET_MEAN, IMAGENET_STD)
    ]
    ids = lambda mask: torch.as_tensor(np.where(mask)[0], device="cuda")
    synthetic = ids(groups == "synth")
    validation = ids(groups == "val")
    print("Samples", len(x), torch.cuda.get_device_name(0))
    for fold in ("base", "A", "B", "C", "all"):
        folder = ART / f"class-{fold}"
        folder.mkdir(exist_ok=True, parents=True)
        if (folder / "done").exists():
            continue
        torch.manual_seed(SEED)
        base = fold == "base"
        real = ids(~np.isin(groups, ["synth", "val", fold]))
        model = mobilenet_v3_small(weights=None)
        if base:
            model.load_state_dict(
                torch.load(
                    ART / "base/mobilenet_v3_small-047dcff4.pth",
                    map_location="cpu",
                    weights_only=True,
                )
            )
        model.classifier[-1] = torch.nn.Linear(1024, 11)
        if not base:
            model.load_state_dict(
                torch.load(
                    ART / "class-base/best.pt", map_location="cpu", weights_only=True
                )["state_dict"]
            )
        model = model.cuda().to(memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0007 if base else 0.00022
        )
        scaler = torch.amp.GradScaler("cuda")
        history = []
        best = float("inf")
        age = 0

        def forward(index, training=False):
            batch = x[index].float() / 255
            if training:
                batch = augment(batch)
            return model(
                ((batch - mean) / std).contiguous(memory_format=torch.channels_last)
            )

        for epoch in range(4 if base else 60):
            model.train()
            losses = []
            if base:
                order = synthetic[torch.randperm(len(synthetic), device="cuda")]
            else:
                order = torch.cat(
                    [
                        real.repeat(6),
                        synthetic[torch.randperm(len(synthetic), device="cuda")[:300]],
                    ]
                )
                order = order[torch.randperm(len(order), device="cuda")]
            for ix in order.split(96):
                if len(ix) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    loss = F.cross_entropy(
                        forward(ix, True), y[ix], label_smoothing=0.02
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(loss.detach())
            model.eval()
            with torch.inference_mode():
                score = torch.cat([forward(j) for j in validation.split(96)])
                vl = F.cross_entropy(score, y[validation]).item()
                acc = (score.argmax(1) == y[validation]).float().mean().item()
            history.append([epoch + 1, torch.stack(losses).mean().item(), vl, acc])
            print(fold, history[-1])
            if vl < best - 0.0001:
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        image_size=160,
                        class_names=CLASS_NAMES,
                        epoch=epoch + 1,
                    ),
                    folder / "best.pt",
                )
                age = 0
                best = vl
            else:
                age += 1
            if age >= 8:
                break
        with (folder / "results.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["epoch", "train_loss", "synthetic_val_loss", "synthetic_val_acc"]
            )
            w.writerows(history)
        (folder / "done").write_text("finished")


if __name__ == "__main__":
    run()
