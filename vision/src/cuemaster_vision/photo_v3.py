"""V3 photo pipeline. All pixel coordinates refer to the EXIF-upright image."""

from pathlib import Path
import time
import cv2 as cv
import numpy as np

UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
MID = np.float32([[0.5, 0], [1, 0.5], [0.5, 1], [0, 0.5]])


def project(points, matrix):
    return cv.perspectiveTransform(np.float32([points]), matrix)[0]


def order(points):
    p = np.float32(points)
    q = p - p.mean(0)
    p = p[np.argsort(np.arctan2(q[:, 1], q[:, 0]))]
    # Start with the upper edge, then order clockwise.
    return np.roll(p, -int(np.argmin((p + np.roll(p, -1, 0))[:, 1])), 0)


def valid(p, w, h):
    return (
        p.shape == (4, 2)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and (p < [w, h]).all()
        and cv.isContourConvex(p)
        and cv.contourArea(p, oriented=True) > w * h * 0.025
    )


def refine_quad(contour, quad):
    lines = []
    for a, b in zip(quad, np.roll(quad, -1, 0)):
        t = b - a
        length = np.linalg.norm(t)
        t = t / max(length, 1)
        n = np.array([-t[1], t[0]])
        along = (contour - a) @ t
        distance = (contour - a) @ n
        use = contour[
            (along > 0.07 * length)
            & (along < 0.93 * length)
            & (abs(distance) < max(7, length * 0.045))
        ]
        if len(use) < 14:
            return quad
        vx, vy, x, y = cv.fitLine(np.float32(use), cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append([-vy, vx, vy * x - vx * y])
    pts = np.cross(np.roll(lines, 1, 0), lines)
    if (abs(pts[:, 2]) < 1e-6).any():
        return quad
    return np.float32(pts[:, :2] / pts[:, 2:])


def lower_plane(points, w, h, turn):
    """Approximate the vertical offset from cushion cloth to the playable inner edge."""
    uv = UNIT * np.float32([2, 1])
    M = cv.getPerspectiveTransform(uv, np.roll(points, -turn, 0))
    basis = M[:2, :2] - np.outer([w / 2, h / 2], M[2, :2])
    prod = M[2, 0] * M[2, 1]
    if abs(prod) < 1e-7:
        return points
    f2 = -(basis[:, 0] @ basis[:, 1]) / prod
    if not (0.28 * max(w, h)) ** 2 < f2 < (2 * max(w, h)) ** 2:
        return points
    K = np.array([[np.sqrt(f2), 0, w / 2], [0, np.sqrt(f2), h / 2], [0, 0, 1]])
    R = np.linalg.solve(K, M)
    normal = np.cross(R[:, 0], R[:, 1])
    normal /= np.sqrt(np.linalg.norm(normal))
    M[:, 2] += K @ normal * 0.015
    lowered = np.roll(project(uv, M), turn, 0)
    return lowered if valid(lowered, w, h) else points


def calibrate(image, pose=None, baseline=False):
    h, w = image.shape[:2]
    s = 1024 / max(w, h)
    small = cv.resize(image, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, (32, 60, 68), (91, 255, 255))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    cloth = max(contours, key=cv.contourArea, default=None)
    p = None
    if cloth is not None and cv.contourArea(cloth) > mask.size * 0.075:
        edge = cloth[:, 0, :]
        border = ((edge <= 1) | (edge >= [mask.shape[1] - 2, mask.shape[0] - 2])).any(1)
        if border.sum() > 12:
            return None
        hull = cv.convexHull(cloth)
        for ratio in (0.012, 0.018, 0.025, 0.035, 0.05):
            approx = cv.approxPolyDP(hull, ratio * cv.arcLength(hull, True), True)
            if len(approx) == 4:
                q = refine_quad(edge, order(approx[:, 0, :])) / s
                if (
                    valid(q, w, h)
                    and 0.8 < cv.contourArea(cloth) / (cv.contourArea(q) * s * s) < 1.2
                ):
                    p = q
                break
    if p is not None:
        # Green includes the cushion tops. Move inward by about one rail nose
        # width in the table plane, preserving perspective on the near rail.
        M = cv.getPerspectiveTransform(UNIT, p)
        turn = axis(image, p, pose)
        inset = np.array([0.019, 0.039])[:: (-1 if turn else 1)]
        p = project(inset + UNIT * (1 - 2 * inset), M)
    if pose is not None:
        guess = order(pose[:4])
        if p is None and valid(guess, w, h):
            p = guess
        elif p is not None:
            # Keep the rail intersections for oblique views, fuse agreeing keypoints.
            near = np.linalg.norm(p - guess, axis=1) < 0.015 * np.hypot(w, h)
            p[near] = 0.85 * p[near] + 0.15 * guess[near]
    if p is None:
        return None
    if not baseline and cloth is not None and cv.contourArea(cloth) > mask.size * 0.075:
        p = lower_plane(p, w, h, axis(image, p, pose))
    return p


def axis(image, corners, pose=None):
    # Mid-pockets are on the long rails. Compare their projected positions under both axes.
    mid = project(MID, cv.getPerspectiveTransform(UNIT, corners))
    edges = np.linalg.norm(corners - np.roll(corners, -1, 0), axis=1)
    # Orthogonal vanishing directions estimate focal length for oblique phone photos.
    h, w = image.shape[:2]
    M = cv.getPerspectiveTransform(UNIT, corners)
    basis = M[:2, :2] - np.outer([w / 2, h / 2], M[2, :2])
    prod = M[2, 0] * M[2, 1]
    f2 = -(basis[:, 0] @ basis[:, 1]) / prod if abs(prod) > 1e-7 else -1
    f = np.sqrt(f2) if f2 > 0 else 0.6 * max(w, h)
    lengths = np.linalg.norm(
        np.vstack((basis, M[2, :2] * np.clip(f, 0.30 * max(w, h), 2 * max(w, h)))),
        axis=0,
    )
    ratio = np.log(lengths[0] / lengths[1])
    if pose is not None:
        d = np.linalg.norm(mid[:, None, :] - pose[None, 4:, :], axis=2).min(1) / max(
            edges.mean(), 1
        )
        ratio += np.clip((d[1::2].mean() - d[::2].mean()) * 3, -0.35, 0.35)
    if ratio >= 0:
        return 0
    # Choose the left-to-right long edge on diagonal shots, top-to-bottom on portrait shots.
    dx, dy = ((corners[2] - corners[1]) + (corners[3] - corners[0])) * 0.5
    return 3 if dx < -abs(dy) else 1


def table_matrix(corners, rotation):
    return cv.getPerspectiveTransform(np.roll(np.float32(corners), -rotation, 0), UNIT)


def rectified_jpeg(image, corners, rotation):
    """Use the ball homography with the same top-left origin as the canvas."""
    width, height = 1840, 920
    scale = np.diag([width - 1, height - 1, 1])
    mat = scale @ table_matrix(corners, rotation)
    photo = cv.warpPerspective(image, mat, (width, height), flags=cv.INTER_LINEAR)
    ok, encoded = cv.imencode(".jpg", photo, [cv.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Unable to encode table preview")
    return encoded.tobytes()


def positions(boxes, matrix):
    if len(boxes) == 0:
        return np.empty((0, 2))
    return project([(np.array(b[:2]) + b[2:4]) * 0.5 for b in boxes], matrix)


def fuse(proposals):
    # Peak confidence plus agreement between image scales. Centres suppress
    # duplicates even when a pocket and a ball have very different box sizes.
    selected = []
    for box in sorted(proposals, key=lambda b: -b[4]):
        x, y, X, Y, conf, _ = box
        dx = (proposals[:, 0] + proposals[:, 2] - x - X) / 2
        dy = (proposals[:, 1] + proposals[:, 3] - y - Y) / 2
        if conf < 0.5 and (
            conf < 0.34 or (np.hypot(dx, dy) < 0.35 * (X - x)).sum() < 2
        ):
            continue
        if any(
            np.hypot(x + X - b[0] - b[2], y + Y - b[1] - b[3])
            < 1.05 * max(X - x, b[2] - b[0])
            for b in selected
        ):
            continue
        selected.append(box)
    return np.float32(selected).reshape(-1, 6)


class PhotoModels:
    def __init__(self, folder, fold="all", baseline=False, detector="ball"):
        import torch
        from ultralytics import YOLO
        from .classification.torch_classifier import TorchBallClassifier

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.baseline = baseline
        self.augment = detector == "dense" and not baseline
        path = Path(folder)
        self.pose = YOLO(str(path / f"pose-{fold}/weights/best.pt"))
        if detector not in ("ball", "dense"):
            raise ValueError("unknown detector")
        self.detector = YOLO(str(path / f"{detector}-{fold}/weights/best.pt"))
        self.classifier = TorchBallClassifier(
            path / f"class-{fold}/best.pt", self.device
        )

    def predict(self, image, manual=None, rotation=None):
        h, w = image.shape[:2]
        start = time.perf_counter()
        opt = dict(device=self.device, verbose=False, half=self.device != "cpu")
        pose = None
        if manual is not None:
            corners = np.float32(manual)
            if not valid(corners, w, h):
                raise ValueError("请按顺时针顺序标出台面内沿四角")
        else:
            result = self.pose.predict(image, imgsz=1280, conf=0.28, **opt)[0]
            if len(result.boxes):
                key = result.keypoints.data[0].cpu().numpy()
                if key.shape == (6, 3) and key[:, 2].min() > 0.45:
                    pose = key[:, :2]
            corners = calibrate(image, pose, self.baseline)
        turns = 0
        if corners is not None:
            turns = axis(image, corners, pose) if rotation is None else rotation

        def detect(size):
            result = self.detector.predict(
                image, imgsz=size, conf=0.18, iou=0.45, max_det=40, **opt
            )[0]
            return result.boxes.data.cpu().numpy()

        boxes = detect(1536)
        if not self.baseline:
            views = [boxes, detect(960), detect(1280)]
            if self.augment and corners is not None:
                mirror = cv.flip(image, 1)
                for size in (1024, 1536, 1920):
                    flipped = (
                        self.detector.predict(
                            mirror, imgsz=size, conf=0.18, iou=0.45, max_det=40, **opt
                        )[0]
                        .boxes.data.cpu()
                        .numpy()
                        .copy()
                    )
                    flipped[:, [0, 2]] = w - flipped[:, [2, 0]]
                    views.append(flipped)
            boxes = fuse(np.concatenate(views))
        if corners is not None:
            mat = table_matrix(corners, turns)
            coords = positions(boxes, mat)
            keep = ((coords >= -0.025) & (coords <= 1.025)).all(1)
            boxes = boxes[keep]
            coords = coords[keep].clip([0.012, 0.024], [0.988, 0.976])
        crops = []
        for x, y, X, Y, *_ in boxes:
            size = max(3, round(1.3 * max(X - x, Y - y)))
            crops.append(
                cv.cvtColor(
                    cv.getRectSubPix(
                        image, (size, size), (float((x + X) / 2), float((y + Y) / 2))
                    ),
                    cv.COLOR_BGR2RGB,
                )
            )
        if self.augment and crops:
            from .types import CLASS_NAMES, BallClassification

            # Ball markings can appear at any angle. Combine probabilities before thresholding.
            patches = [np.rot90(crop, k) for crop in crops for k in range(4)]
            scores = np.array(
                [p.probabilities for p in self.classifier.classify(patches)]
            )
            predictions = [
                BallClassification(
                    CLASS_NAMES[row.argmax()], float(row.max()), tuple(row)
                )
                for row in scores.reshape(len(crops), 4, -1).mean(1)
            ]
        else:
            predictions = self.classifier.classify(crops)
        detections = []
        for i, (box, pred) in enumerate(zip(boxes, predictions)):
            item = dict(
                label=pred.label,
                classificationConfidence=pred.confidence,
                detectionConfidence=float(box[4]),
                bbox=box[:4].tolist(),
                pending=bool(
                    pred.confidence < 0.8 or box[4] < 0.4 or pred.label == "unknown"
                ),
            )
            if corners is not None:
                item.update(xNorm=float(coords[i, 0]), yNorm=1 - float(coords[i, 1]))
            detections.append(item)
        for item in detections:
            if sum(x["label"] == item["label"] for x in detections) > 1:
                item["pending"] = True
        return dict(
            corners=(
                []
                if corners is None
                else [dict(x=float(a), y=float(b)) for a, b in corners]
            ),
            rotation=turns,
            detections=detections,
            elapsedMs=round(1000 * (time.perf_counter() - start), 1),
            warnings=(
                []
                if corners is not None
                else ["未找到完整台面，请补标四角或重新拍摄整桌。"]
            ),
        )
