"""Framework-independent demo state plus a lazily imported Gradio UI."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from ..calibration import normalized_to_rectified_pixel, rectify_table
from ..interfaces import BallClassifier, Detector
from ..pipeline import recognize_layout
from ..postprocess import BallCorrection, apply_corrections
from ..types import (
    CLASS_NAMES,
    BallPrediction,
    BoundingBox,
    Point,
    RecognitionResult,
    TableCorners,
)
from ..visualization import draw_layout


_CORNER_LABELS = ("TL", "TR", "BR", "BL")
_DEFAULT_CONFIG: dict[str, Any] = {
    "rectified_size": (1280, 640),
    "crop_expansion": 0.15,
    "min_detection_confidence": 0.25,
    "min_classification_confidence": 0.60,
}


@dataclass(frozen=True)
class DemoState:
    image_bgr: np.ndarray | None = None
    corner_points: tuple[Point, ...] = ()
    result: RecognitionResult | None = None

    @property
    def corner_labels(self) -> tuple[str, ...]:
        return _CORNER_LABELS[: len(self.corner_points)]

    @property
    def table_corners(self) -> TableCorners | None:
        if len(self.corner_points) != 4:
            return None
        return TableCorners(*self.corner_points)


def add_corner_click(state: DemoState, x: float, y: float) -> DemoState:
    if state.image_bgr is None:
        raise ValueError("upload an image before selecting corners")
    if len(state.corner_points) >= 4:
        raise ValueError("four corners are already selected; reset to select again")
    height, width = state.image_bgr.shape[:2]
    if not 0 <= x <= width - 1 or not 0 <= y <= height - 1:
        raise ValueError("corner click lies outside the image")
    return replace(
        state,
        corner_points=state.corner_points + (Point(float(x), float(y)),),
        result=None,
    )


def reset_calibration(state: DemoState) -> DemoState:
    return DemoState(image_bgr=state.image_bgr)


def _manual_ball(
    label: str,
    x: float,
    y: float,
    result: RecognitionResult,
    source: BallPrediction | None = None,
) -> BallPrediction:
    if source is not None:
        bbox = source.bbox
        detection_confidence = source.detection_confidence
    else:
        size = result.metadata.get("rectified_size", {"width": 1280, "height": 640})
        output_size = (int(size["width"]), int(size["height"]))
        pixel = normalized_to_rectified_pixel(Point(float(x), float(y)), output_size)
        radius = max(4.0, min(output_size) * 0.018)
        bbox = BoundingBox(
            max(0.0, pixel.x - radius),
            max(0.0, pixel.y - radius),
            min(float(output_size[0]), pixel.x + radius),
            min(float(output_size[1]), pixel.y + radius),
        )
        detection_confidence = 1.0
    return BallPrediction(
        id=label,
        x=float(x),
        y=float(y),
        detection_confidence=detection_confidence,
        classification_confidence=1.0,
        bbox=bbox,
    )


def apply_demo_edits(
    result: RecognitionResult, edits: Sequence[Mapping[str, Any]]
) -> RecognitionResult:
    source_layout = result.corrected_layout or result.raw_prediction
    corrections: list[BallCorrection] = []
    for edit in edits:
        action = str(edit["action"])
        if action == "delete":
            corrections.append(BallCorrection(action="delete", index=int(edit["index"])))
        elif action == "replace":
            index = int(edit["index"])
            source_ball = source_layout.balls[index]
            corrections.append(
                BallCorrection(
                    action="replace",
                    index=index,
                    ball=_manual_ball(
                        str(edit["id"]),
                        float(edit["x"]),
                        float(edit["y"]),
                        result,
                        source_ball,
                    ),
                )
            )
        elif action == "add":
            corrections.append(
                BallCorrection(
                    action="add",
                    ball=_manual_ball(
                        str(edit["id"]),
                        float(edit["x"]),
                        float(edit["y"]),
                        result,
                    ),
                )
            )
        else:
            raise ValueError(f"unsupported demo edit action: {action}")
    corrected = apply_corrections(source_layout, corrections)
    return replace(result, corrected_layout=corrected)


def _corner_preview(state: DemoState) -> np.ndarray | None:
    if state.image_bgr is None:
        return None
    preview = state.image_bgr.copy()
    for index, point in enumerate(state.corner_points):
        location = (int(round(point.x)), int(round(point.y)))
        cv2.circle(preview, location, 7, (30, 210, 245), -1, cv2.LINE_AA)
        cv2.putText(
            preview,
            _CORNER_LABELS[index],
            (location[0] + 8, location[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (30, 210, 245),
            2,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)


def _layout_rows(result: RecognitionResult) -> list[list[Any]]:
    layout = result.corrected_layout or result.raw_prediction
    return [
        [
            index,
            ball.id,
            round(ball.x, 6),
            round(ball.y, 6),
            round(ball.detection_confidence, 4),
            round(ball.classification_confidence, 4),
        ]
        for index, ball in enumerate(layout.balls)
    ]


def _rows_to_edits(result: RecognitionResult, rows: Any) -> list[dict[str, Any]]:
    if hasattr(rows, "values"):
        rows = rows.values.tolist()
    rows = list(rows or [])
    source = result.corrected_layout or result.raw_prediction
    seen: set[int] = set()
    edits: list[dict[str, Any]] = []
    for row in rows:
        if len(row) < 4:
            continue
        raw_index, label, x, y = row[:4]
        if label not in CLASS_NAMES:
            raise ValueError(f"ball id must be one of {CLASS_NAMES}")
        if raw_index in (None, "") or (isinstance(raw_index, float) and np.isnan(raw_index)):
            edits.append({"action": "add", "id": label, "x": x, "y": y})
        else:
            index = int(raw_index)
            seen.add(index)
            edits.append(
                {"action": "replace", "index": index, "id": label, "x": x, "y": y}
            )
    for index in range(len(source.balls) - 1, -1, -1):
        if index not in seen:
            edits.append({"action": "delete", "index": index})
    return edits


def _write_temp_json(result: RecognitionResult) -> str:
    descriptor, path = tempfile.mkstemp(prefix="cuemaster-layout-", suffix=".json")
    os.close(descriptor)
    result.to_json(path)
    return path


def build_demo(
    detector: Detector,
    classifier: BallClassifier,
    config: Mapping[str, Any] | None = None,
):
    """Build the Gradio app while keeping Gradio optional for core users."""

    try:
        import gradio as gr
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Gradio is required for the demo; run pip install -e '.[demo]'"
        ) from error
    resolved_config = dict(config or _DEFAULT_CONFIG)

    def on_upload(image_rgb):
        if image_rgb is None:
            return DemoState(), None, "请上传照片。"
        image_bgr = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        state = DemoState(image_bgr=image_bgr)
        return state, image_rgb, "依次点击有效台面的左上、右上、右下、左下角。"

    def on_click(state: DemoState, event):
        x, y = event.index
        state = add_corner_click(state, x, y)
        return state, _corner_preview(state), f"已选择 {len(state.corner_points)}/4 个角点。"

    on_click.__annotations__["event"] = gr.SelectData

    def on_reset(state: DemoState):
        state = reset_calibration(state)
        return state, _corner_preview(state), "角点已清除。"

    def on_recognize(state: DemoState):
        if state.image_bgr is None or state.table_corners is None:
            raise gr.Error("请先上传照片并选满四个角点。")
        result = recognize_layout(
            state.image_bgr,
            state.table_corners,
            detector,
            classifier,
            resolved_config,
        )
        state = replace(state, result=result)
        size = resolved_config.get("rectified_size", (1280, 640))
        if isinstance(size, Mapping):
            output_size = (int(size["width"]), int(size["height"]))
        else:
            output_size = (int(size[0]), int(size[1]))
        rectified, _ = rectify_table(state.image_bgr, state.table_corners, output_size)
        annotated = draw_layout(rectified, result.raw_prediction)
        return (
            state,
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            _layout_rows(result),
            _write_temp_json(result),
            f"识别完成：{len(result.raw_prediction.balls)} 颗球。",
        )

    def on_apply(state: DemoState, rows):
        if state.result is None or state.table_corners is None or state.image_bgr is None:
            raise gr.Error("请先完成识别。")
        edited = apply_demo_edits(state.result, _rows_to_edits(state.result, rows))
        state = replace(state, result=edited)
        size = resolved_config.get("rectified_size", (1280, 640))
        if isinstance(size, Mapping):
            output_size = (int(size["width"]), int(size["height"]))
        else:
            output_size = (int(size[0]), int(size[1]))
        rectified, _ = rectify_table(state.image_bgr, state.table_corners, output_size)
        annotated = draw_layout(rectified, edited.corrected_layout or edited.raw_prediction)
        return (
            state,
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            _layout_rows(edited),
            _write_temp_json(edited),
            "人工修正已保存；原始预测仍保留在 JSON 中。",
        )

    with gr.Blocks(title="CueMaster 实物球局识别") as app:
        gr.Markdown("# CueMaster · 实物球局识别")
        gr.Markdown("上传静态九球照片，依次点击 TL → TR → BR → BL，然后识别并确认球号。")
        state = gr.State(DemoState())
        status = gr.Markdown("请上传照片。")
        with gr.Row():
            source = gr.Image(type="numpy", label="原始照片与四角标定", interactive=True)
            annotated = gr.Image(type="numpy", label="识别结果", interactive=False)
        with gr.Row():
            reset_button = gr.Button("重选四角")
            recognize_button = gr.Button("识别球局", variant="primary")
            apply_button = gr.Button("应用人工修正")
        table = gr.Dataframe(
            headers=["index", "id", "x", "y", "det_conf", "class_conf"],
            datatype=["number", "str", "number", "number", "number", "number"],
            interactive=True,
            row_count=(0, "dynamic"),
            column_count=(6, "fixed"),
            label="球局结果（可删行、改号和坐标；新行 index 留空）",
        )
        download = gr.File(label="下载球局 JSON")
        source.upload(on_upload, inputs=source, outputs=[state, source, status])
        source.select(on_click, inputs=state, outputs=[state, source, status])
        reset_button.click(on_reset, inputs=state, outputs=[state, source, status])
        recognize_button.click(
            on_recognize,
            inputs=state,
            outputs=[state, annotated, table, download, status],
        )
        apply_button.click(
            on_apply,
            inputs=[state, table],
            outputs=[state, annotated, table, download, status],
        )
    return app
