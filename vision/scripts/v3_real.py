"""Convert local visual review seeds to EXIF-corrected, de-identified labelled images."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile
import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

REAL = Path(__file__).resolve().parents[1] / "data/real/v3"


def refine(im, x, y, r):
    # Fit the visible circular boundary near each human-picked seed.
    h, w = im.shape[:2]
    a, b = max(0, round(x - 1.7 * r)), max(0, round(y - 1.7 * r))
    patch = im[b : round(y + 1.7 * r), a : round(x + 1.7 * r)]
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    edge = cv.Canny(cv.GaussianBlur(gray, (5, 5), 1.1), 26, 75)
    j, i = np.nonzero(edge)
    if len(j) < 8:
        return x, y, r
    cx, cy, rad = x - a, y - b, r
    for tol in [0.42, 0.27, 0.19, 0.14]:
        take = abs(np.hypot(i - cx, j - cy) - rad) < tol * r
        if take.sum() < 10:
            break
        ix, iy = i[take], j[take]
        nx, ny, d = np.linalg.lstsq(
            np.c_[2 * ix, 2 * iy, np.ones(len(ix))], ix**2 + iy**2, rcond=None
        )[0]
        nr = np.sqrt(max(0, d + nx**2 + ny**2))
        if np.hypot(nx + a - x, ny + b - y) > 0.48 * r or not 0.72 * r < nr < 1.27 * r:
            break
        cx, cy, rad = nx, ny, nr
    return cx + a, cy + b, rad


def main(archive, seeds, regions_path):
    REAL.mkdir(parents=True, exist_ok=True)
    labels = json.loads(seeds.read_text(encoding="utf8"))
    regions = json.loads(regions_path.read_text(encoding="utf8")) if regions_path.exists() else {}
    crops = []
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            key = Path(name).stem.removeprefix("IMG_")
            if key not in labels:
                continue
            group, corners, mid, balls = labels[key]
            image = ImageOps.exif_transpose(
                Image.open(io.BytesIO(z.read(name)))
            ).convert("RGB")
            im = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)
            w, h = image.size
            scale = np.array([w / 512, h / 384])
            k = min(scale)
            pts = lambda arr: (np.array(arr) * scale).tolist() if arr else []
            record = dict(
                group=group,
                size=[w, h],
                corners=pts(corners),
                mid=pts(mid),
                balls=[],
                rotation=int(regions.get(key, {}).get("rotation", 0)),
            )
            for label, x, y, r in balls:
                x, y, r = refine(im, x * scale[0], y * scale[1], r * k)
                record["balls"].append([label, round(x, 2), round(y, 2), round(r, 2)])
                rr = round(1.5 * r)
                crop = im[
                    max(0, round(y) - rr) : round(y) + rr,
                    max(0, round(x) - rr) : round(x) + rr,
                ]
                pic = cv.resize(crop, (92, 92))
                cv.putText(
                    pic,
                    key + " " + str(label),
                    (0, 12),
                    0,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv.LINE_AA,
                )
                crops.append(pic)
            # Mask people and private surroundings outside the shooting surface.
            outline = corners or regions.get(key, {}).get("outline")
            if not outline or len(outline) < 3:
                raise ValueError(f"Missing table outline for {key}")
            mask = np.zeros((h, w), np.uint8)
            cv.fillConvexPoly(mask, np.int32(pts(outline)), 255)
            mask = cv.dilate(mask, np.ones((int(34 * k), int(34 * k)), np.uint8))
            bg = cv.resize(cv.GaussianBlur(cv.resize(im, (24, 18)), (7, 7), 2), (w, h))
            im[mask == 0] = bg[mask == 0]
            assert cv.imwrite(
                str(REAL / f"r{key}.jpg"), im, [cv.IMWRITE_JPEG_QUALITY, 97]
            )
            (REAL / f"r{key}.json").write_text(json.dumps(record))
            print(key, group, len(balls), bool(corners))
    board = np.zeros((92 * ((len(crops) + 11) // 12), 1104, 3), np.uint8)
    for i, pic in enumerate(crops):
        board[i // 12 * 92 : i // 12 * 92 + 92, i % 12 * 92 : i % 12 * 92 + 92] = pic
    cv.imwrite(str(REAL.parent / "review.jpg"), board)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--seeds", type=Path, default=REAL.parent / "v3-seeds.json")
    p.add_argument("--regions", type=Path, default=REAL.parent / "v3-regions.json")
    args = p.parse_args()
    main(args.archive, args.seeds, args.regions)
