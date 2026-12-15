import base64
import asyncio
import io
import json
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException


SMALL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class PublishedModelTests(unittest.TestCase):
    def test_bundle_and_local_override(self):
        from backend.photo_worker import model_folder, verify_weights

        bundle = Path(__file__).resolve().parents[1] / "vision/models/v3"
        self.assertEqual(verify_weights(bundle), "dense")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(model_folder(root), root / "vision/models/v3")
            local = root / "vision/artifacts/v3"
            local.mkdir(parents=True)
            (local / "ready.json").write_text("{}")
            self.assertEqual(model_folder(root), local)
            with self.assertRaises(ValueError):
                verify_weights(local)

    def test_corrupt_weight_stops_worker_startup(self):
        from backend.photo_worker import Worker, model_folder

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = model_folder(root)
            names = ["pose-all/weights/best.pt", "dense-all/weights/best.pt", "class-all/best.pt"]
            for name in names:
                (folder / name).parent.mkdir(parents=True)
                (folder / name).write_bytes(b"corrupt")
            (folder / "ready.json").write_text(json.dumps({
                "detector": "dense", "sha256": dict.fromkeys(names, "0" * 64),
            }))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                Worker().request(root, {})


def _png_header(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        payload = kind + data
        return (
            struct.pack(">I", len(data))
            + payload
            + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IEND", b"")


def _post_asgi(body: bytes, *, content_length: int | None = None):
    from backend.app import app

    async def request():
        messages = []
        delivered = False

        async def receive():
            nonlocal delivered
            if delivered:
                return {"type": "http.disconnect"}
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            messages.append(message)

        headers = [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (
                b"content-length",
                str(content_length if content_length is not None else len(body)).encode(),
            ),
        ]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/vision/recognize",
            "raw_path": b"/api/vision/recognize",
            "query_string": b"",
            "root_path": "",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        status = next(item["status"] for item in messages if item["type"] == "http.response.start")
        response_body = b"".join(
            item.get("body", b"")
            for item in messages
            if item["type"] == "http.response.body"
        )
        return status, json.loads(response_body)

    return asyncio.run(request())


class VisionApiTests(unittest.TestCase):
    def test_phone_jpeg_with_mpf_auxiliary_frame(self):
        from PIL import Image
        from backend.vision_api import inspect_image_dimensions

        output = io.BytesIO()
        Image.new("RGB", (160, 120)).save(
            output, format="MPO", save_all=True,
            append_images=[Image.new("RGB", (40, 30))],
        )
        self.assertEqual(inspect_image_dimensions(output.getvalue()), (160, 120))

    def test_auto_corners_keep_uncertain_balls_for_review(self):
        from backend.vision_api import LENGTH, WIDTH, VisionRequest, recognize_v3

        request = VisionRequest(image="x" * 40)
        self.assertIsNone(request.corners)
        prediction = {
            "corners": [{"x": 5, "y": 10}] * 4,
            "rectifiedImage": "data:image/jpeg;base64,Zm9v",
            "detections": [
                dict(label="cue", pending=False, xNorm=.2, yNorm=.75),
                dict(label="unknown", pending=True, xNorm=.1, yNorm=.5),
            ],
        }
        with patch("backend.photo_worker.worker.request", return_value=prediction):
            result = recognize_v3(request)
        self.assertEqual(len(result["detections"]), 2)
        self.assertEqual(result["rectifiedImage"], "data:image/jpeg;base64,Zm9v")
        self.assertEqual(result["balls"], [dict(id=0, x=.2 * LENGTH, y=.25 * WIDTH)])

    def test_partial_table_requires_manual_calibration(self):
        from backend.vision_api import VisionRequest, recognize_v3

        prediction = dict(corners=[], detections=[dict(label="cue")], warnings=["请重新拍摄"])
        with patch("backend.photo_worker.worker.request", return_value=prediction):
            result = recognize_v3(VisionRequest(image="x" * 40))
        self.assertEqual(result["balls"], [])
        self.assertEqual(result["detections"], [])
        self.assertTrue(result["warnings"])

    def test_actual_route_validates_payload_before_loading_models(self):
        from backend.vision_api import load_vision_recognizer

        load_vision_recognizer.cache_clear()
        corners = [
            {"x": 1, "y": 1},
            {"x": 100, "y": 1},
            {"x": 100, "y": 50},
            {"x": 1, "y": 50},
        ]
        clean_environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("CUEMASTER_VISION_")
        }
        with patch.dict(os.environ, clean_environment, clear=True):
            status, response = _post_asgi(
                json.dumps({"image": "x" * 40, "corners": corners}).encode()
            )
            schema_status, schema_response = _post_asgi(
                json.dumps({"image": "x" * 40, "corners": []}).encode()
            )

        self.assertEqual(status, 400)
        self.assertIn("PNG、JPEG 或 WebP", response["detail"])
        self.assertEqual(schema_status, 400)
        self.assertIn("格式", schema_response["detail"])

    def test_actual_route_rejects_oversized_body_before_parsing(self):
        from backend.vision_api import MAX_REQUEST_BYTES

        status, response = _post_asgi(b"{}", content_length=MAX_REQUEST_BYTES + 1)

        self.assertEqual(status, 413)
        self.assertIn("请求", response["detail"])

    def test_streamed_body_limit_cannot_be_bypassed_without_content_length(self):
        from backend.vision_api import VisionBodyLimitMiddleware

        async def exercise():
            messages = []
            delivered = False

            async def inner(scope, receive, send):
                await receive()

            async def receive():
                nonlocal delivered
                if delivered:
                    return {"type": "http.disconnect"}
                delivered = True
                return {
                    "type": "http.request",
                    "body": b"12345",
                    "more_body": False,
                }

            async def send(message):
                messages.append(message)

            middleware = VisionBodyLimitMiddleware(inner, max_bytes=4)
            await middleware(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/api/vision/recognize",
                    "headers": [],
                },
                receive,
                send,
            )
            return messages

        messages = asyncio.run(exercise())
        status = next(
            item["status"]
            for item in messages
            if item["type"] == "http.response.start"
        )
        self.assertEqual(status, 413)

    def test_compressed_image_with_excessive_pixel_count_is_rejected(self):
        from backend.vision_api import VisionInputError, inspect_image_dimensions

        with self.assertRaisesRegex(VisionInputError, "像素"):
            inspect_image_dimensions(_png_header(10_000, 10_000))

    def test_vision_config_schema_is_validated_before_model_loading(self):
        from backend.vision_api import VisionUnavailable, validate_vision_config

        with self.assertRaisesRegex(VisionUnavailable, "根节点"):
            validate_vision_config(None)
        with self.assertRaisesRegex(VisionUnavailable, "0 到 1"):
            validate_vision_config(
                {
                    "rectified_size": {"width": 1280, "height": 640},
                    "thresholds": {"detection_confidence": 2},
                }
            )
        config = validate_vision_config(
            {
                "rectified_size": {"width": 1280, "height": 640},
                "thresholds": {"classification_confidence": 0.6},
            }
        )
        self.assertEqual(config["rectified_size"]["width"], 1280)

    def test_normalized_bottom_left_coordinates_map_to_main_table(self):
        from backend.vision_api import VisionDetection, detections_to_balls

        detections = [
            VisionDetection("cue", 0.25, 0.75, 0.9, 0.8),
            VisionDetection("9", 0.8, 0.1, 0.95, 0.92),
            VisionDetection("unknown", 0.4, 0.5, 0.99, 0.2),
        ]

        balls, warnings = detections_to_balls(detections, length=2.0, width=1.0)

        self.assertEqual(
            balls,
            [
                {"id": 0, "x": 0.5, "y": 0.25},
                {"id": 9, "x": 1.6, "y": 0.9},
            ],
        )
        self.assertTrue(any("1 个球未能确定球号" in item for item in warnings))

    def test_duplicate_labels_keep_the_more_confident_detection(self):
        from backend.vision_api import VisionDetection, detections_to_balls

        balls, warnings = detections_to_balls(
            [
                VisionDetection("3", 0.1, 0.2, 0.9, 0.7),
                VisionDetection("3", 0.7, 0.8, 0.9, 0.95),
            ],
            length=2.0,
            width=1.0,
        )

        self.assertEqual(balls[0]["id"], 3)
        self.assertAlmostEqual(balls[0]["x"], 1.4)
        self.assertAlmostEqual(balls[0]["y"], 0.2)
        self.assertTrue(any("重复识别到 3 号球" in item for item in warnings))

    def test_data_url_decoder_validates_type_base64_and_size(self):
        from backend.vision_api import ImageTooLarge, decode_image_data_url

        encoded = base64.b64encode(b"photo-bytes").decode("ascii")
        self.assertEqual(
            decode_image_data_url(f"data:image/jpeg;base64,{encoded}"),
            b"photo-bytes",
        )
        with self.assertRaisesRegex(ValueError, "PNG、JPEG 或 WebP"):
            decode_image_data_url(f"data:text/plain;base64,{encoded}")
        with self.assertRaisesRegex(ValueError, "Base64"):
            decode_image_data_url("data:image/png;base64,not-valid-***")
        with self.assertRaises(ImageTooLarge):
            decode_image_data_url(
                f"data:image/webp;base64,{encoded}", max_bytes=4
            )

    def test_route_uses_injected_recognizer_and_returns_api_contract(self):
        from backend.vision_api import (
            VisionDetection,
            VisionRecognition,
            VisionRequest,
            recognize_photo,
        )

        class FakeRecognizer:
            def recognize(self, image_bytes, corners):
                self.image_bytes = image_bytes
                self.corners = corners
                return VisionRecognition(
                    detections=(VisionDetection("cue", 0.1, 0.2, 0.8, 0.9),),
                    warnings=("光线较暗",),
                    elapsed_ms=12.5,
                )

        recognizer = FakeRecognizer()
        image = base64.b64encode(SMALL_PNG).decode("ascii")
        request = VisionRequest(
            image=f"data:image/png;base64,{image}",
            corners=[
                {"x": 1, "y": 2},
                {"x": 101, "y": 2},
                {"x": 101, "y": 52},
                {"x": 1, "y": 52},
            ],
        )

        response = recognize_photo(request, recognizer)

        self.assertEqual(recognizer.image_bytes, SMALL_PNG)
        self.assertEqual(response["balls"][0]["id"], 0)
        self.assertEqual(response["detections"][0]["label"], "cue")
        self.assertEqual(response["elapsedMs"], 12.5)
        self.assertIn("光线较暗", response["warnings"])

    def test_missing_default_classifier_is_a_service_error(self):
        from PIL import Image

        from backend.vision_api import load_vision_recognizer

        load_vision_recognizer.cache_clear()
        clean_environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("CUEMASTER_VISION_")
        }
        photo = io.BytesIO()
        Image.new("RGB", (100, 50)).save(photo, format="PNG")
        image = base64.b64encode(photo.getvalue()).decode("ascii")
        payload = {
            "image": f"data:image/png;base64,{image}",
            "corners": [{"x": x, "y": y} for x, y in [(5, 5), (95, 5), (95, 45), (5, 45)]],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.dict(os.environ, clean_environment, clear=True),
                patch("backend.vision_api.ROOT", root),
            ):
                status, response = _post_asgi(json.dumps(payload).encode())

        self.assertEqual(status, 503)
        self.assertIn(
            str(root / "vision" / "artifacts" / "classifier" / "classifier_best.pt"),
            response["detail"],
        )
        self.assertIn("CUEMASTER_VISION_CLASSIFIER", response["detail"])

    def test_default_classifier_is_found_and_explicit_override_takes_precedence(self):
        from backend.vision_api import VisionUnavailable, load_vision_recognizer

        load_vision_recognizer.cache_clear()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default = root / "vision" / "artifacts" / "classifier" / "classifier_best.pt"
            default.parent.mkdir(parents=True)
            default.touch()
            clean_environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("CUEMASTER_VISION_")
            }
            with (
                patch.dict(os.environ, clean_environment, clear=True),
                patch("backend.vision_api.ROOT", root),
            ):
                with self.assertRaisesRegex(VisionUnavailable, "视觉配置不存在"):
                    load_vision_recognizer()

                override = root / "custom.pt"
                os.environ["CUEMASTER_VISION_CLASSIFIER"] = str(override)
                with self.assertRaises(VisionUnavailable) as caught:
                    load_vision_recognizer()
                self.assertIn(str(override), str(caught.exception))

    def test_empty_recognition_does_not_clear_the_current_layout(self):
        from backend.vision_api import (
            VisionRecognition,
            VisionRequest,
            recognize_photo,
        )

        class EmptyRecognizer:
            def recognize(self, image_bytes, corners):
                return VisionRecognition(detections=())

        image = base64.b64encode(SMALL_PNG).decode("ascii")
        request = VisionRequest(
            image=f"data:image/jpeg;base64,{image}",
            corners=[
                {"x": 1, "y": 1},
                {"x": 100, "y": 1},
                {"x": 100, "y": 50},
                {"x": 1, "y": 50},
            ],
        )

        with self.assertRaises(HTTPException) as raised:
            recognize_photo(request, EmptyRecognizer())

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("没有识别到", raised.exception.detail)

    def test_concurrent_inference_is_rejected_before_running_a_second_model(self):
        from backend.vision_api import (
            VisionRecognition,
            VisionRequest,
            inference_slot,
            recognize_photo,
        )

        class ShouldNotRun:
            def recognize(self, image_bytes, corners):
                self.called = True
                return VisionRecognition(detections=())

        recognizer = ShouldNotRun()
        recognizer.called = False
        image = base64.b64encode(SMALL_PNG).decode("ascii")
        request = VisionRequest(
            image=f"data:image/jpeg;base64,{image}",
            corners=[
                {"x": 1, "y": 1},
                {"x": 100, "y": 1},
                {"x": 100, "y": 50},
                {"x": 1, "y": 50},
            ],
        )

        self.assertTrue(inference_slot.acquire(blocking=False))
        try:
            with self.assertRaises(HTTPException) as raised:
                recognize_photo(request, recognizer)
        finally:
            inference_slot.release()

        self.assertEqual(raised.exception.status_code, 429)
        self.assertFalse(recognizer.called)

    def test_unexpected_inference_error_returns_stable_non_sensitive_message(self):
        from backend.vision_api import VisionRequest, recognize_photo

        class BrokenRecognizer:
            def recognize(self, image_bytes, corners):
                raise KeyError("private-model-detail")

        image = base64.b64encode(SMALL_PNG).decode("ascii")
        request = VisionRequest(
            image=f"data:image/png;base64,{image}",
            corners=[
                {"x": 1, "y": 1},
                {"x": 100, "y": 1},
                {"x": 100, "y": 50},
                {"x": 1, "y": 50},
            ],
        )

        with self.assertLogs("backend.vision_api", level="ERROR"):
            with self.assertRaises(HTTPException) as raised:
                recognize_photo(request, BrokenRecognizer())

        self.assertEqual(raised.exception.status_code, 500)
        self.assertEqual(raised.exception.detail, "照片识别服务暂时不可用")


if __name__ == "__main__":
    unittest.main()
