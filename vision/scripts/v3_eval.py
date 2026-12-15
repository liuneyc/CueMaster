"""Score whole photo predictions out of fold and, separately, the local demonstration weights."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cuemaster_vision.photo_v3 import PhotoModels, table_matrix, project
from cuemaster_vision.detectors.hough import HoughCircleDetector
from cuemaster_vision.types import CLASS_NAMES
from v3_synth import ROOT

ART = ROOT / "artifacts/v3"
REAL = ROOT / "data/real/v3"


def pairs(truth, points, radius):
    if len(points) == 0:
        return []
    dist = np.linalg.norm(
        truth[:, None, :] - np.array(points)[None, :, :], axis=2
    ) / np.asarray(radius).reshape(-1, 1)
    a, b = linear_sum_assignment(np.where(dist <= 1, dist, 1e4))
    return [(int(i), int(j)) for i, j in zip(a, b) if dist[i, j] <= 1]


def measure(info, im, res, rotation, cm):
    truth = np.array(info["balls"])
    points = truth[:, 1:3]
    pred = res["detections"]
    centers = [np.mean(np.reshape(d["bbox"], (2, 2)), axis=0) for d in pred]
    matched = pairs(points, centers, truth[:, 3] * 1.5)
    correct = []
    for i, j in matched:
        actual = int(truth[i, 0])
        identified = CLASS_NAMES.index(pred[j]["label"])
        cm[actual, identified] += 1
        correct.append(actual == identified)
    row = dict(
        gt=len(points),
        pred=len(pred),
        tp=len(matched),
        correct=sum(correct),
        pending=sum(d["pending"] for d in pred),
        ms=res["elapsedMs"],
        auto=bool(res["corners"]),
    )
    if not info["corners"]:
        return row
    reference = np.float32(info["corners"])
    matrix = table_matrix(reference, rotation)
    truth_norm = project(points, matrix)
    # Hough has manual ground-truth corners. Map its centers back to the original image for identical matching.
    scale = np.diag([1279, 639, 1])
    canvas = cv.warpPerspective(im, scale @ matrix, (1280, 640))
    boxes = [d.bbox for d in HoughCircleDetector().detect(canvas)]
    hc = [[(b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2] for b in boxes]
    hpoints = project(hc, np.linalg.inv(scale @ matrix)) if hc else []
    row.update(
        hough=len(boxes),
        htp=len(pairs(points, hpoints, truth[:, 3] * 1.5)),
        corner=False,
        exact=False,
        errors=[],
    )
    if res["corners"]:
        corners = np.float32([[p["x"], p["y"]] for p in res["corners"]])
        delta = min(
            np.linalg.norm(np.roll(corners, k, axis=0) - reference, axis=1).max()
            for k in range(4)
        )
        errors = [
            np.linalg.norm(
                (truth_norm[i] - [pred[j]["xNorm"], 1 - pred[j]["yNorm"]]) * [2, 1]
            )
            / 0.045
            for i, j in matched
        ]
        row["cornerMaxPct"] = float(100 * delta / np.hypot(*info["size"]))
        row["corner"] = row["cornerMaxPct"] <= 2
        row["errors"] = list(map(float, errors))
        row["exact"] = bool(
            len(pred) == len(matched) == len(truth)
            and all(correct)
            and max(errors) <= 1
        )
    return row


def draw(im, res):
    pic = cv.resize(im, None, fx=1200 / im.shape[1], fy=1200 / im.shape[1])
    k = 1200 / im.shape[1]
    pts = np.int32([[p["x"] * k, p["y"] * k] for p in res["corners"]])
    if len(pts):
        cv.polylines(pic, [pts], True, (0, 215, 255), 2, cv.LINE_AA)
    for d in res["detections"]:
        a, b, c, e = np.int32(np.array(d["bbox"]) * k)
        color = (0, 170, 255) if d["pending"] else (255, 255, 255)
        cv.rectangle(pic, (a, b), (c, e), color, 2)
        text = d["label"] + ("?" if d["pending"] else "")
        for col, t in [((0, 0, 0), 4), (color, 1)]:
            cv.putText(pic, text, (a, b - 4), 0, 0.55, col, t, cv.LINE_AA)
    return pic


def plots(folder, cm, detector="ball"):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set(
        xticks=range(11),
        yticks=range(11),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted",
        ylabel="Actual",
    )
    for (i, j), n in np.ndenumerate(cm):
        if n:
            ax.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n > cm.max() * 0.55 else "black",
            )
    fig.tight_layout()
    fig.savefig(folder / "confusion.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, task, metric in zip(
        axes,
        ["pose", detector, "class"],
        ["train/pose_loss", "train/box_loss", "train_loss"],
    ):
        for path in ART.glob(task + "-*/results.csv"):
            with path.open() as f:
                rows = list(csv.DictReader(f))
            ax.plot(
                [int(r["epoch"]) for r in rows],
                [float(r[metric]) for r in rows],
                label=path.parent.name.split("-")[1],
            )
            ax.set_title(task + " " + metric)
            ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "training.png", dpi=140)
    plt.close(fig)


def main(archive, demo, baseline=False, detector="ball"):
    suffix = "demo" if demo else "crossval" if baseline else "tuned"
    folder = ART / (suffix if detector == "ball" else detector + "-" + suffix)
    folder.mkdir(exist_ok=True, parents=True)
    cm = np.zeros((11, 11), int)
    rows = {}
    manifest = {}
    with zipfile.ZipFile(archive) as z:
        names = {
            Path(n).stem.removeprefix("IMG_"): n
            for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg"))
        }
        for fold in ["all"] if demo else ["A", "B", "C"]:
            engine = PhotoModels(ART, fold, baseline, detector)
            warmed = False
            for key, name in sorted(names.items()):
                f = REAL / f"r{key}.json"
                info = json.loads(f.read_text())
                if not demo and info["group"] != fold:
                    continue
                image = cv.imdecode(
                    np.frombuffer(z.read(name), np.uint8), cv.IMREAD_COLOR
                )
                if not warmed:
                    engine.predict(image)
                    warmed = True
                result = engine.predict(image)
                row = measure(info, image, result, info.get("rotation", 0), cm)
                row["group"] = info["group"]
                rows[key] = row
                print(key, row, flush=True)
                # Never save the raw background, only the already sanitized image.
                cv.imwrite(
                    str(folder / (key + ".jpg")),
                    draw(cv.imread(str(f.with_suffix(".jpg"))), result),
                )
                (folder / (key + ".json")).write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
                )
            del engine
    allrows = list(rows.values())
    full = [r for r in allrows if "corner" in r]

    def summary(rs):
        total = lambda k: sum(r[k] for r in rs)
        return {k: total(k) for k in ("gt", "tp", "pred", "correct", "pending")} | dict(
            precision=total("tp") / max(1, total("pred")),
            recall=total("tp") / total("gt"),
            accuracy=total("correct") / max(1, total("tp")),
        )

    errors = [e for r in full for e in r["errors"]]
    totals = dict(
        all=summary(allrows),
        full=summary(full),
        tables=len(full),
        corners=sum(r["corner"] for r in full),
        exact=sum(r["exact"] for r in full),
        ready=sum(r["exact"] and not r["pending"] for r in full),
        houghTP=sum(r["htp"] for r in full),
        houghPred=sum(r["hough"] for r in full),
        partialAccepted=sum(r["auto"] for r in allrows if "corner" not in r),
        meanDiameter=float(np.mean(errors)) if errors else None,
        maxMs=max(r["ms"] for r in allrows),
        medianMs=float(np.median([r["ms"] for r in allrows])),
    )
    plots(folder, cm, detector)
    for f in ART.glob("**/best.pt"):
        manifest[str(f.relative_to(ART))] = hashlib.sha256(f.read_bytes()).hexdigest()
    (folder / "report.json").write_text(
        json.dumps(dict(metrics=totals, photos=rows, weights=manifest), indent=2),
        encoding="utf8",
    )
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--detector", choices=["ball", "dense"], default="ball")
    args = p.parse_args()
    cv.setNumThreads(2)
    main(args.archive, args.demo, args.baseline, args.detector)
