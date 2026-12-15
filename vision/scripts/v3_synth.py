"""Generate reproducible perspective pool tables and independently lit ball crops."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/generated/v3"
SEED = 2400015811
# BGR, including TV pink 4 and tan 7.
PALETTE = [
    (220, 235, 232),
    (14, 194, 255),
    (202, 65, 15),
    (30, 25, 226),
    (128, 124, 250),
    (24, 98, 242),
    (57, 96, 14),
    (55, 129, 190),
    (28, 20, 25),
    (30, 182, 250),
    (124, 124, 124),
]


def ball(rng, image, x, y, radius, label):
    r = radius
    h, w = image.shape[:2]
    cv.ellipse(
        image,
        (x + int(0.2 * r), y + int(0.74 * r)),
        (r, max(1, r // 2)),
        0,
        0,
        360,
        (28, 64, 20),
        -1,
        cv.LINE_AA,
    )
    a, b, c, d = max(0, x - r), max(0, y - r), min(w, x + r + 1), min(h, y + r + 1)
    yy, xx = np.mgrid[b:d, a:c].astype("float32")
    u, v = (xx - x) / r, (yy - y) / r
    z = np.sqrt(np.maximum(0, 1 - u * u - v * v))
    theta = rng.uniform(-3.14, 3.14)
    f = u * np.sin(theta) + v * np.cos(theta)
    rgb = np.full((*u.shape, 3), PALETTE[label], np.float32) + rng.uniform(-13, 13, 3)
    if label == 9:
        rgb[abs(f + z * rng.uniform(-0.55, 0.55)) > 0.52] = (213, 235, 243)
    if label == 10:
        rgb[:] = rng.uniform(18, 225, 3)
    if label not in (0, 10) and rng.random() < 0.7:
        px, py = rng.uniform(-0.7, 0.7, 2)
        rgb[(u - px) ** 2 + (v - py) ** 2 < 0.098] = (218, 236, 237)
        if r > 8:
            glyph = np.zeros_like(z, dtype="uint8")
            cv.putText(
                glyph,
                str(label),
                (round(x - a + px * r - 0.16 * r), round(y - b + py * r + 0.2 * r)),
                0,
                r * 0.018,
                255,
                max(1, r // 14),
                cv.LINE_AA,
            )
            rgb[glyph > 120] = 18
    if label == 0 and rng.random() < 0.6:
        rgb[(u - 0.42) ** 2 + (v + 0.3) ** 2 < 0.015] = (16, 20, 181)
    light = (0.52 + 0.46 * z - 0.28 * v + 0.09 * u) * rng.uniform(0.78, 1.14)
    rgb *= light[:, :, None]
    rgb[v > 0.68] += np.array([7, 27, 7])
    rgb[(u + 0.27) ** 2 + (v + 0.56) ** 2 < 0.018] = 245
    rgb[abs(u - 0.13) + abs(v + 0.57) < 0.12] = 252
    region = image[b:d, a:c]
    region[z > 0] = np.clip(rgb, 0, 255)[z > 0]


def render(index):
    cv.setNumThreads(1)
    rng = np.random.default_rng(SEED + index)
    vertical = rng.random() < 0.42
    w, h = (768, 1024) if vertical else (1024, 768)
    img = cv.resize(rng.integers(25, 145, (6, 8, 3), dtype=np.uint8), (w, h))
    for _ in range(16):
        x, y = rng.integers(0, [w, h])
        cv.rectangle(
            img,
            (x, y),
            (x + int(rng.integers(20, 300)), y + int(rng.integers(20, 300))),
            tuple(map(int, rng.integers(10, 164, 3))),
            -1,
        )
    far = rng.uniform(0.37, 0.89) if vertical else rng.uniform(0.63, 1.0)
    top = rng.uniform(0.1, 0.37)
    bot = 0.91 if vertical else rng.uniform(0.62, 0.87)
    skew = rng.uniform(-0.17, 0.17)
    shift = rng.uniform(-0.11, 0.11)
    corners = np.array(
        [
            [0.5 - 0.42 * far + shift, top - skew / 2],
            [0.5 + 0.42 * far + shift, top + skew / 2],
            [0.94 + shift * 0.25, bot + skew],
            [0.06 + shift * 0.25, bot - skew],
        ]
    )
    corners = np.clip(corners, 0.035, 0.965) * [w, h]
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    M = cv.getPerspectiveTransform(src, corners.astype("float32"))

    def project(p):
        return cv.perspectiveTransform(np.array([p], np.float32), M)[0]

    mid = project([[0, 0.5], [1, 0.5]] if vertical else [[0.5, 0], [0.5, 1]])
    cloth = np.array(
        [rng.uniform(30, 112), rng.uniform(125, 233), rng.uniform(26, 133)]
    )
    if rng.random() < 0.12:
        cloth = np.array([167, 119, 44])
    for factor, color in [
        (1.17, (21, 24, 23)),
        (1.13, (63, 94, 131)),
        (1.055, cloth * 0.5),
        (1.0, cloth),
    ]:
        cv.fillConvexPoly(
            img,
            project((src - 0.5) * factor + 0.5).astype("int32"),
            tuple(map(float, color)),
            cv.LINE_AA,
        )
    for x, y in np.vstack([corners, mid]):
        cv.ellipse(
            img,
            (round(x), round(y)),
            (int(rng.integers(13, 23)), int(rng.integers(6, 16))),
            0,
            0,
            360,
            (20, 34, 20),
            -1,
            cv.LINE_AA,
        )
    points = []
    boxes = []
    for k in rng.permutation(10)[: rng.integers(3, 11)]:
        for attempt in range(60):
            u, v = rng.uniform(0.045, 0.955, 2)
            if rng.random() < 0.2:
                u = rng.choice([0.035, 0.965])
            px, py = project([[u, v]])[0]
            r = round(
                rng.uniform(8, 14) * (far + (1 - far) * v) * (1.24 if vertical else 1)
            )
            x, y = int(px), int(py - 0.42 * r)
            if points and rng.random() < 0.1:
                ax, ay, ar = points[-1]
                x = ax + ar + r
                y = ay
            if (
                r < x < w - r
                and r < y < h - r
                and all(
                    np.hypot(x - a, y - b) > 0.95 * (r + b_r) for a, b, b_r in points
                )
            ):
                break
        else:
            continue
        points.append((x, y, r))
        ball(rng, img, x, y, r, int(k))
        boxes.append([int(k), x, y, r])
    if rng.random() < 0.17:
        cv.line(
            img,
            (0, int(h * 0.72)),
            (w // 2, int(h * 0.55)),
            (103, 182, 203),
            rng.integers(2, 7).item(),
        )
    if rng.random() < 0.55:
        img = cv.GaussianBlur(img, (5, 5), rng.uniform(0.4, 1.35))
    img = cv.convertScaleAbs(img, alpha=rng.uniform(0.82, 1.1), beta=rng.uniform(-6, 7))
    p = DATA / "scenes" / f"s{index:05d}"
    assert cv.imwrite(str(p.with_suffix(".jpg")), img, [cv.IMWRITE_JPEG_QUALITY, 88])
    p.with_suffix(".json").write_text(
        json.dumps(
            dict(size=[w, h], corners=corners.tolist(), mid=mid.tolist(), balls=boxes)
        ),
        encoding="utf8",
    )
    for j in range(index, 11000, 5000):
        label = j % 11
        crop = np.full((160, 160, 3), cloth, np.uint8)
        ball(
            rng,
            crop,
            int(rng.integers(69, 91)),
            int(rng.integers(69, 91)),
            int(rng.integers(48, 71)),
            label,
        )
        if label == 10:
            cv.rectangle(crop, (0, 40), (159, 115), tuple(map(float, cloth)), -1)
        side = int(rng.integers(14, 128))
        crop = cv.resize(
            cv.resize(crop, (side, side), interpolation=cv.INTER_AREA), (160, 160)
        )
        assert cv.imwrite(str(DATA / "crops" / f"{label}_{j}.jpg"), crop)


if __name__ == "__main__":
    for name in ["scenes", "crops"]:
        (DATA / name).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(render, range(5000), chunksize=20)):
            if i % 500 == 499:
                print(i + 1, flush=True)
