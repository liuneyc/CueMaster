"""Optional photo-recognition API for importing a real table layout."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import os
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore
from typing import Protocol

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .physics import LENGTH, WIDTH


MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_ENCODED_CHARS = 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 64
MAX_REQUEST_BYTES = MAX_ENCODED_CHARS + 4096
MAX_IMAGE_DIMENSION = 8192
MAX_IMAGE_PIXELS = 32_000_000
DATA_URL = re.compile(
    r"^data:image/(?P<type>png|jpeg|jpg|webp);base64,(?P<data>[A-Za-z0-9+/=\r\n]+)$",
    re.IGNORECASE,
)
ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)
inference_slot = BoundedSemaphore(1)


class VisionUnavailable(RuntimeError):
    """Raised when optional dependencies or model files are unavailable."""


class VisionInputError(ValueError):
    """Raised when the uploaded image or calibration is invalid."""


class ImageTooLarge(ValueError):
    """Raised when an uploaded image exceeds the configured byte limit."""


class VisionPoint(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    x: float = Field(ge=0)
    y: float = Field(ge=0)


class VisionRequest(BaseModel):
    image: str = Field(min_length=32, max_length=MAX_ENCODED_CHARS)
    corners: list[VisionPoint] | None = Field(default=None, min_length=4, max_length=4)
    rotation: int | None = Field(default=None, ge=0, le=3, strict=True)


class RequestBodyTooLarge(Exception):
    pass


class VisionBodyLimitMiddleware:
    """Reject oversized vision requests before JSON parsing allocates them."""

    def __init__(self, app, max_bytes: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/api/vision/recognize"
        ):
            await self.app(scope, receive, send)
            return
        content_length = next(
            (
                value
                for name, value in scope.get("headers", ())
                if name.lower() == b"content-length"
            ),
            None,
        )
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                response = JSONResponse(
                    {"detail": "Content-Length 无效"}, status_code=400
                )
                await response(scope, receive, send)
                return
            if declared < 0:
                response = JSONResponse(
                    {"detail": "Content-Length 无效"}, status_code=400
                )
                await response(scope, receive, send)
                return
            if declared > self.max_bytes:
                response = JSONResponse(
                    {"detail": "照片识别请求过大"}, status_code=413
                )
                await response(scope, receive, send)
                return

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise RequestBodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except RequestBodyTooLarge:
            response = JSONResponse(
                {"detail": "照片识别请求过大"}, status_code=413
            )
            await response(scope, receive, send)


@dataclass(frozen=True)
class VisionDetection:
    label: str
    x_norm: float
    y_norm: float
    detection_confidence: float
    classification_confidence: float

    def __post_init__(self) -> None:
        if not 0 <= self.x_norm <= 1 or not 0 <= self.y_norm <= 1:
            raise ValueError("识别坐标必须位于球桌范围内")
        if not 0 <= self.detection_confidence <= 1:
            raise ValueError("检测置信度必须位于 0 到 1")
        if not 0 <= self.classification_confidence <= 1:
            raise ValueError("分类置信度必须位于 0 到 1")

    @property
    def score(self) -> float:
        return self.detection_confidence * self.classification_confidence


@dataclass(frozen=True)
class VisionRecognition:
    detections: tuple[VisionDetection, ...]
    warnings: tuple[str, ...] = ()
    elapsed_ms: float = 0.0


class VisionRecognizer(Protocol):
    def recognize(
        self, image_bytes: bytes, corners: list[VisionPoint]
    ) -> VisionRecognition: ...


def decode_image_data_url(value: str, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    """Decode a supported image data URL without importing the vision stack."""

    match = DATA_URL.fullmatch(value.strip())
    if match is None:
        raise ValueError("照片须为 PNG、JPEG 或 WebP 格式的 Base64 图片")
    try:
        decoded = base64.b64decode(match.group("data"), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("照片的 Base64 数据无效") from exc
    if not decoded:
        raise ValueError("照片内容为空")
    if len(decoded) > max_bytes:
        raise ImageTooLarge(f"照片不能超过 {max_bytes // (1024 * 1024)} MB")
    return decoded


def inspect_image_dimensions(image_bytes: bytes) -> tuple[int, int]:
    """Read only image headers and reject decompression bombs before OpenCV."""

    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:  # Pooltool and the vision extra both include Pillow.
        raise VisionUnavailable("缺少 Pillow，无法安全检查照片") from exc
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size
                image_format = image.format
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise VisionInputError(f"照片像素不能超过 {MAX_IMAGE_PIXELS:,}") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise VisionInputError("无法读取照片，请重新选择有效图片") from exc
    # Phone JPEGs may include an MPF gain map. OpenCV decodes the primary frame.
    if image_format not in {"PNG", "JPEG", "MPO", "WEBP"}:
        raise VisionInputError("照片须为 PNG、JPEG 或 WebP 格式")
    if width <= 0 or height <= 0:
        raise VisionInputError("照片尺寸无效")
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise VisionInputError(f"照片边长不能超过 {MAX_IMAGE_DIMENSION} 像素")
    if width * height > MAX_IMAGE_PIXELS:
        raise VisionInputError(f"照片像素不能超过 {MAX_IMAGE_PIXELS:,}")
    return width, height


def validate_vision_config(value) -> dict:
    if not isinstance(value, Mapping):
        raise VisionUnavailable("视觉配置根节点必须是对象")
    config = dict(value)
    size = config.get("rectified_size")
    if not isinstance(size, Mapping):
        raise VisionUnavailable("视觉配置缺少 rectified_size")
    try:
        width = int(size["width"])
        height = int(size["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise VisionUnavailable("rectified_size 必须包含整数 width/height") from exc
    if not 2 <= width <= MAX_IMAGE_DIMENSION or not 2 <= height <= MAX_IMAGE_DIMENSION:
        raise VisionUnavailable("rectified_size 超出安全范围")
    thresholds = config.get("thresholds", {})
    if not isinstance(thresholds, Mapping):
        raise VisionUnavailable("thresholds 必须是对象")
    for name in ("detection_confidence", "classification_confidence"):
        try:
            threshold = float(thresholds.get(name, 0.25 if name.startswith("detection") else 0.6))
        except (TypeError, ValueError) as exc:
            raise VisionUnavailable(f"{name} 必须是数字") from exc
        if not 0 <= threshold <= 1:
            raise VisionUnavailable(f"{name} 必须位于 0 到 1")
    try:
        expansion = float(config.get("crop_expansion", 0.15))
    except (TypeError, ValueError) as exc:
        raise VisionUnavailable("crop_expansion 必须是数字") from exc
    if not 0 <= expansion <= 1:
        raise VisionUnavailable("crop_expansion 必须位于 0 到 1")
    return config


def detections_to_balls(
    detections: list[VisionDetection] | tuple[VisionDetection, ...],
    *,
    length: float = LENGTH,
    width: float = WIDTH,
) -> tuple[list[dict[str, int | float]], list[str]]:
    """Convert bottom-left normalized vision coordinates to CueMaster coordinates."""

    chosen: dict[int, VisionDetection] = {}
    warnings: list[str] = []
    unknown_count = 0
    for detection in detections:
        if detection.label == "cue":
            number = 0
        elif detection.label in {str(number) for number in range(1, 10)}:
            number = int(detection.label)
        else:
            unknown_count += 1
            continue
        previous = chosen.get(number)
        if previous is not None:
            warnings.append(f"重复识别到 {number} 号球，已保留置信度更高的位置")
        if previous is None or detection.score > previous.score:
            chosen[number] = detection
    if unknown_count:
        warnings.append(f"{unknown_count} 个球未能确定球号，未导入球局")
    if 0 not in chosen:
        warnings.append("未识别到母球，将保留当前母球位置")
    if 9 not in chosen:
        warnings.append("未识别到 9 号球，将保留当前 9 号球位置")
    balls = [
        {
            "id": number,
            "x": detection.x_norm * length,
            "y": (1.0 - detection.y_norm) * width,
        }
        for number, detection in sorted(chosen.items())
    ]
    return balls, warnings


class ModelVisionRecognizer:
    """Small adapter around the optional cuemaster_vision package."""

    def __init__(
        self,
        *,
        cv2_module,
        numpy_module,
        point_type,
        corners_type,
        validate_corners,
        recognize_layout,
        detector,
        classifier,
        config,
    ) -> None:
        self.cv2 = cv2_module
        self.np = numpy_module
        self.point_type = point_type
        self.corners_type = corners_type
        self.validate_corners = validate_corners
        self.recognize_layout = recognize_layout
        self.detector = detector
        self.classifier = classifier
        self.config = config

    def recognize(
        self, image_bytes: bytes, corners: list[VisionPoint]
    ) -> VisionRecognition:
        try:
            encoded = self.np.frombuffer(image_bytes, dtype=self.np.uint8)
            image = self.cv2.imdecode(encoded, self.cv2.IMREAD_COLOR)
        except (ValueError, self.cv2.error) as exc:
            raise VisionInputError("无法读取照片，请重新选择有效图片") from exc
        if image is None:
            raise VisionInputError("无法读取照片，请重新选择有效图片")
        table_corners = self.corners_type(
            *(self.point_type(point.x, point.y) for point in corners)
        )
        try:
            self.validate_corners(table_corners, image.shape)
        except ValueError as exc:
            raise VisionInputError(str(exc)) from exc
        result = self.recognize_layout(
            image,
            table_corners,
            self.detector,
            self.classifier,
            self.config,
        )
        layout = result.corrected_layout or result.raw_prediction
        detections = tuple(
            VisionDetection(
                ball.id,
                ball.x,
                ball.y,
                ball.detection_confidence,
                ball.classification_confidence,
            )
            for ball in layout.balls
        )
        return VisionRecognition(
            detections=detections,
            warnings=tuple(layout.warnings),
            elapsed_ms=float(result.metadata.get("elapsed_ms", 0.0)),
        )


@lru_cache(maxsize=1)
def load_vision_recognizer() -> VisionRecognizer:
    """Load optional dependencies and model files once, on first request."""

    classifier_value = os.getenv("CUEMASTER_VISION_CLASSIFIER", "").strip()
    classifier_path = (
        Path(classifier_value).expanduser()
        if classifier_value
        else ROOT / "vision" / "artifacts" / "classifier" / "classifier_best.pt"
    )
    if not classifier_path.is_file():
        raise VisionUnavailable(
            f"分类器权重不存在：{classifier_path}。"
            "请放置模型权重或设置 CUEMASTER_VISION_CLASSIFIER 指向有效文件。"
        )

    config_path = Path(
        os.getenv(
            "CUEMASTER_VISION_CONFIG", str(ROOT / "vision" / "configs" / "default.yaml")
        )
    ).expanduser()
    if not config_path.is_file():
        raise VisionUnavailable(f"视觉配置不存在：{config_path}")

    try:
        import cv2
        import numpy as np
        import yaml

        from cuemaster_vision.classification import TorchBallClassifier
        from cuemaster_vision.detectors import HoughCircleDetector, YoloBallDetector
        from cuemaster_vision.detectors.yolo import detection_confidence_from_config
        from cuemaster_vision.calibration import validate_corners
        from cuemaster_vision.pipeline import recognize_layout
        from cuemaster_vision.types import Point, TableCorners
    except (ImportError, ModuleNotFoundError) as exc:
        raise VisionUnavailable(
            "视觉依赖未安装，请执行 pip install -r requirements-vision.txt"
        ) from exc

    try:
        config = validate_vision_config(
            yaml.safe_load(config_path.read_text(encoding="utf-8"))
        )
        detector_value = os.getenv("CUEMASTER_VISION_DETECTOR", "").strip()
        if detector_value:
            detector_path = Path(detector_value).expanduser()
            if not detector_path.is_file():
                raise VisionUnavailable(f"检测器权重不存在：{detector_path}")
            detector = YoloBallDetector(
                detector_path,
                confidence=detection_confidence_from_config(config),
            )
        else:
            detector = HoughCircleDetector()
        classifier = TorchBallClassifier(classifier_path)
    except VisionUnavailable:
        raise
    except Exception as exc:
        raise VisionUnavailable(f"视觉模型加载失败：{exc}") from exc

    return ModelVisionRecognizer(
        cv2_module=cv2,
        numpy_module=np,
        point_type=Point,
        corners_type=TableCorners,
        validate_corners=validate_corners,
        recognize_layout=recognize_layout,
        detector=detector,
        classifier=classifier,
        config=config,
    )


def get_vision_recognizer() -> VisionRecognizer:
    try:
        return load_vision_recognizer()
    except VisionUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


def recognize_v3(request: VisionRequest):
    from .photo_worker import worker
    try:
        result = worker.request(ROOT, request.model_dump())
    except (OSError, TimeoutError, ValueError) as error:
        raise VisionUnavailable("视觉模型加载失败，请检查本地训练环境和权重。") from error
    if result.get('invalid'):
        raise VisionInputError(result['invalid'])
    if result.get('failed'):
        raise VisionUnavailable("图像识别失败，请重试。")
    result['balls'] = []
    if result['corners']:
        for item in result['detections']:
            if not item['pending']:
                result['balls'].append(dict(
                    id=0 if item['label']=='cue' else int(item['label']),
                    x=item['xNorm']*LENGTH, y=(1-item['yNorm'])*WIDTH,
                ))
    else:
        result['detections'] = []
    return result


def recognize_photo(
    request: VisionRequest,
    recognizer: VisionRecognizer | None = None,
):
    try:
        image_bytes = decode_image_data_url(request.image)
    except ImageTooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        inspect_image_dimensions(image_bytes)
    except VisionInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    except VisionUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc

    if not inference_slot.acquire(blocking=False):
        raise HTTPException(429, "识别服务正忙，请稍后重试", headers={"Retry-After": "1"})
    try:
        if recognizer is None:
            from .photo_worker import model_folder
            ready = model_folder(ROOT) / 'ready.json'
            legacy = os.getenv('CUEMASTER_VISION_CLASSIFIER') or os.getenv('CUEMASTER_VISION_DETECTOR')
            if ready.is_file() and not legacy:
                return recognize_v3(request)
            if request.corners is None:
                raise VisionUnavailable('自动标定模型暂不可用，请手动标定四角。')
            recognizer = get_vision_recognizer()
        if request.corners is None:
            raise VisionInputError('当前模型需要手动标定四角。')
        recognition = recognizer.recognize(image_bytes, request.corners)
    except HTTPException:
        raise
    except VisionInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    except VisionUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("photo recognition failed")
        raise HTTPException(500, "照片识别服务暂时不可用") from exc
    finally:
        inference_slot.release()

    balls, adapter_warnings = detections_to_balls(recognition.detections)
    if not balls:
        raise HTTPException(400, "照片中没有识别到可导入的母球或 1—9 号球")
    detections = [
        {
            "label": detection.label,
            "xNorm": detection.x_norm,
            "yNorm": detection.y_norm,
            "detectionConfidence": detection.detection_confidence,
            "classificationConfidence": detection.classification_confidence,
        }
        for detection in recognition.detections
    ]
    return {
        "balls": balls,
        "detections": detections,
        "warnings": list(recognition.warnings) + adapter_warnings,
        "elapsedMs": recognition.elapsed_ms,
    }


router = APIRouter(prefix="/api/vision", tags=["vision"])


@router.post("/recognize")
def recognize_photo_route(request: VisionRequest):
    return recognize_photo(request)
