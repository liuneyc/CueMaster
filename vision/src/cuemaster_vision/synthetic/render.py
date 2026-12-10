"""Deterministic synthetic ball and top-down scene renderer."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from ..types import CLASS_NAMES, BoundingBox


_BALL_COLORS: dict[str, tuple[int, int, int]] = {
    "1": (236, 190, 35),
    "2": (42, 92, 170),
    "3": (190, 53, 50),
    "4": (112, 67, 145),
    "5": (218, 121, 36),
    "6": (50, 126, 78),
    "7": (123, 42, 47),
    "8": (27, 29, 29),
    "9": (236, 190, 35),
    "cue": (240, 237, 218),
    "unknown": (115, 119, 118),
}


def _font(size: int) -> ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _cloth_color(rng: np.random.Generator) -> tuple[int, int, int]:
    base = np.array((28, 112, 76) if rng.random() < 0.8 else (31, 93, 122))
    jitter = rng.integers(-12, 13, size=3)
    return tuple(np.clip(base + jitter, 0, 255).astype(np.uint8).tolist())


def render_ball(label: str, size: int, rng: np.random.Generator) -> Image.Image:
    """Render one augmented RGB ball crop on synthetic cloth."""

    if label not in CLASS_NAMES:
        raise ValueError(f"unknown synthetic label: {label}")
    if size < 24:
        raise ValueError("ball crop size must be at least 24 pixels")

    background = Image.new("RGB", (size, size), _cloth_color(rng))
    background_array = np.asarray(background, dtype=np.int16)
    cloth_noise = rng.normal(0.0, 3.0, size=background_array.shape[:2] + (1,))
    background = Image.fromarray(
        np.clip(background_array + cloth_noise, 0, 255).astype(np.uint8), "RGB"
    )

    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    diameter = int(round(size * float(rng.uniform(0.68, 0.82))))
    left = (size - diameter) // 2 + int(rng.integers(-2, 3))
    top = (size - diameter) // 2 + int(rng.integers(-2, 3))
    right = left + diameter
    bottom = top + diameter

    shadow_offset = max(1, size // 25)
    draw.ellipse(
        (left + shadow_offset, top + shadow_offset, right + shadow_offset, bottom + shadow_offset),
        fill=(0, 0, 0, 75),
    )
    color = _BALL_COLORS[label]
    outline = tuple(max(0, channel - 45) for channel in color)
    draw.ellipse((left, top, right, bottom), fill=(*color, 255), outline=(*outline, 255), width=max(1, size // 48))

    if label == "9":
        stripe_top = top + int(diameter * 0.27)
        stripe_bottom = bottom - int(diameter * 0.27)
        draw.rectangle((left, stripe_top, right, stripe_bottom), fill=(*color, 255))
        draw.pieslice((left, top, right, bottom), 155, 385, fill=(238, 235, 218, 255))
        draw.rectangle((left, stripe_top, right, stripe_bottom), fill=(*color, 255))

    if label not in {"cue"}:
        patch_radius = max(5, int(diameter * 0.19))
        center_x = (left + right) // 2
        center_y = (top + bottom) // 2
        draw.ellipse(
            (
                center_x - patch_radius,
                center_y - patch_radius,
                center_x + patch_radius,
                center_y + patch_radius,
            ),
            fill=(241, 238, 221, 255),
            outline=(65, 65, 60, 255),
            width=max(1, size // 64),
        )
        text = "?" if label == "unknown" else label
        font = _font(max(10, int(patch_radius * 1.45)))
        text_box = draw.textbbox((0, 0), text, font=font)
        draw.text(
            (
                center_x - (text_box[2] - text_box[0]) / 2,
                center_y - (text_box[3] - text_box[1]) / 2 - text_box[1],
            ),
            text,
            font=font,
            fill=(25, 25, 23, 255),
        )

    highlight = max(3, diameter // 10)
    draw.ellipse(
        (
            left + int(diameter * 0.18),
            top + int(diameter * 0.14),
            left + int(diameter * 0.18) + highlight,
            top + int(diameter * 0.14) + highlight,
        ),
        fill=(255, 255, 255, int(rng.integers(105, 190))),
    )
    angle = float(rng.uniform(-180.0, 180.0))
    layer = layer.rotate(angle, resample=Image.Resampling.BICUBIC)
    composited = Image.alpha_composite(background.convert("RGBA"), layer).convert("RGB")
    composited = ImageEnhance.Brightness(composited).enhance(float(rng.uniform(0.82, 1.18)))
    composited = ImageEnhance.Contrast(composited).enhance(float(rng.uniform(0.88, 1.15)))
    if rng.random() < 0.45:
        composited = composited.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.15, 0.7))))
    return composited


def _box_iou(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(0.0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min))
    intersection_height = max(0.0, min(left.y_max, right.y_max) - max(left.y_min, right.y_min))
    intersection = intersection_width * intersection_height
    union = left.width * left.height + right.width * right.height - intersection
    return intersection / union if union else 0.0


def render_scene(
    labels: Sequence[str],
    canvas_size: tuple[int, int],
    rng: np.random.Generator,
) -> tuple[Image.Image, list[BoundingBox]]:
    """Render non-overlapping balls on a top-down synthetic cloth canvas."""

    width, height = int(canvas_size[0]), int(canvas_size[1])
    if width < 120 or height < 60:
        raise ValueError("synthetic canvas is too small")
    if any(label not in CLASS_NAMES for label in labels):
        raise ValueError("scene contains an unsupported label")

    cloth = np.empty((height, width, 3), dtype=np.int16)
    cloth[:] = _cloth_color(rng)
    cloth += rng.normal(0.0, 2.2, size=(height, width, 1)).astype(np.int16)
    canvas = Image.fromarray(np.clip(cloth, 0, 255).astype(np.uint8), "RGB")
    boxes: list[BoundingBox] = []
    ball_size = max(24, int(round(min(width, height) * 0.16)))
    ball_size = min(ball_size, min(width, height) // 3)

    for label in labels:
        placed_box: BoundingBox | None = None
        for _ in range(500):
            x_min = int(rng.integers(0, width - ball_size + 1))
            y_min = int(rng.integers(0, height - ball_size + 1))
            candidate = BoundingBox(
                float(x_min),
                float(y_min),
                float(x_min + ball_size),
                float(y_min + ball_size),
            )
            if all(_box_iou(candidate, existing) <= 0.05 for existing in boxes):
                placed_box = candidate
                break
        if placed_box is None:
            raise RuntimeError("could not place non-overlapping synthetic balls")
        crop = render_ball(label, ball_size, rng)
        mask = Image.new("L", (ball_size, ball_size), 0)
        ImageDraw.Draw(mask).ellipse((1, 1, ball_size - 2, ball_size - 2), fill=255)
        canvas.paste(crop, (int(placed_box.x_min), int(placed_box.y_min)), mask)
        boxes.append(placed_box)
    return canvas, boxes
