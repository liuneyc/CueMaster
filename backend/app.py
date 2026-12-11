from math import atan2, degrees, dist, hypot, sqrt
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .coach import ChatRequest, Strategy, coach_chat, coach_shot
from .llm_settings import configured_model, local_settings_allowed, router as llm_settings_router
from .physics import (
    LENGTH,
    WIDTH,
    RADIUS,
    POCKETS,
    POCKET_RADII,
    CUSHIONS,
    MIN_STROKE_SPEED,
    MAX_STROKE_SPEED,
    Layout,
    Outcome,
    SimulationError,
    ball_in_hand,
    serialize_layout,
    simulate,
)
from .planner import OFFSETS, analyze
from .vision_api import VisionBodyLimitMiddleware, router as vision_router

PRESET = ((0, 0.731, 0.810), (8, 0.962, 0.326), (9, 0.923, 0.749))
# The small clearance avoids simultaneous contacts in the initial diamond.
RACK_RADIUS = RADIUS * 1.001
RACK_ROWS = ((1,), (2, 3), (4, 9, 5), (6, 7), (8,))
BREAK_RACK: Layout = tuple(
    sorted(
        [(0, 0.23 * LENGTH, 0.62 * WIDTH)]
        + [
            (
                n,
                0.75 * LENGTH + row * sqrt(3) * RACK_RADIUS,
                0.5 * WIDTH + (2 * column + 1 - len(ids)) * RACK_RADIUS,
            )
            for row, ids in enumerate(RACK_ROWS)
            for column, n in enumerate(ids)
        ]
    )
)
app = FastAPI(title="CueMaster")
app.add_middleware(VisionBodyLimitMiddleware)
app.include_router(vision_router)
app.include_router(llm_settings_router)
analysis_lock = Lock()


@app.exception_handler(RequestValidationError)
async def request_validation_error(request: Request, exc: RequestValidationError):
    if request.url.path == "/api/vision/recognize":
        return JSONResponse(
            {"detail": "照片或四角参数格式不正确"}, status_code=400
        )
    if request.url.path.rstrip("/") in ("/api/settings/llm", "/api/settings/llm/test"):
        return JSONResponse(
            {"detail": "请填写有效的 HTTP(S) API 地址、模型名称和密钥。"},
            status_code=422,
            headers={"Cache-Control": "no-store"},
        )
    return await request_validation_exception_handler(request, exc)


class Ball(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    id: int = Field(strict=True, ge=0, le=9)
    x: float = Field(ge=-RADIUS, le=LENGTH + RADIUS)
    y: float = Field(ge=-RADIUS, le=WIDTH + RADIUS)


class Board(BaseModel):
    balls: list[Ball] = Field(min_length=2, max_length=10)
    practice_break: bool = Field(False, alias="practiceBreak")


class CoachBoard(Board):
    strategy: Strategy = "ai"


class Stroke(Board):
    model_config = ConfigDict(allow_inf_nan=False)
    angle: float = Field(ge=0, lt=360)
    speed: float = Field(ge=MIN_STROKE_SPEED, le=MAX_STROKE_SPEED)
    tip_right: float = Field(alias="tipX", ge=-0.75, le=0.75)
    tip_up: float = Field(alias="tipY", ge=-0.75, le=0.75)


@app.get("/api/table")
def table_route(request: Request):
    return {**table(), "llmSettingsAvailable": local_settings_allowed(request)}


def table():
    model = configured_model()
    return dict(
        length=LENGTH,
        width=WIDTH,
        radius=RADIUS,
        strokeSpeedRange=dict(min=MIN_STROKE_SPEED, max=MAX_STROKE_SPEED),
        pockets=POCKETS,
        pocketRadii=POCKET_RADII,
        cushions=CUSHIONS,
        preset=serialize_layout(PRESET),
        defaultPreset="break",
        presets={
            "break": dict(name="九球开球阵", balls=serialize_layout(BREAK_RACK)),
            "lesson": dict(name="8 号接 9 号", balls=serialize_layout(PRESET)),
        },
        offsets=OFFSETS,
        engine="Pooltool 0.5",
        aiCoachEnabled=model is not None,
        aiCoachRevision=model.revision if model else None,
    )


def checked_layout(board: Board) -> Layout:
    numbers = {ball.id for ball in board.balls}
    if len(numbers) != len(board.balls) or not {0, 9} <= numbers:
        raise HTTPException(422, "球号须唯一，并包含母球和 9 号球")
    for i, ball in enumerate(board.balls):
        if any(
            dist((ball.x, ball.y), (b.x, b.y)) < 2 * RADIUS - 1e-6
            for b in board.balls[:i]
        ):
            raise HTTPException(422, "球的位置重叠，请重新摆球")
    return tuple(sorted((b.id, b.x, b.y) for b in board.balls))


def is_break_rack(layout: Layout) -> bool:
    if len(layout) != len(BREAK_RACK):
        return False
    _, x, y = layout[0]
    return (
        RADIUS <= x <= LENGTH / 4
        and RADIUS <= y <= WIDTH - RADIUS
        and all(
            n == ref[0] and dist((bx, by), ref[1:]) <= 1e-8
            for (n, bx, by), ref in zip(layout[1:], BREAK_RACK[1:])
        )
    )


@app.post("/api/analyze")
def plan(board: Board):
    layout = checked_layout(board)
    if board.practice_break and is_break_rack(layout):
        _, x, y = layout[0]
        _, target_x, target_y = layout[1]
        angle = degrees(atan2(target_y - y, target_x - x)) % 360
        return dict(
            choices={},
            safety=None,
            recommended=None,
            same=False,
            candidates=0,
            # A tiny negative bearing can round to exactly 360 after wrapping.
            breakStroke=dict(angle=angle % 360, speed=3.0, tipX=0, tipY=0),
        )
    with analysis_lock:
        return analyze(layout)


@app.post("/api/shoot")
def shoot(stroke: Stroke):
    layout = checked_layout(stroke)
    if hypot(stroke.tip_right, stroke.tip_up) > 0.75 + 1e-12:
        raise HTTPException(422, "击点超出可选圆盘")
    with analysis_lock:
        try:
            result = simulate(
                layout,
                stroke.angle,
                stroke.speed,
                stroke.tip_up,
                tip_right=stroke.tip_right,
            )
        except SimulationError as exc:
            raise HTTPException(422, str(exc)) from exc
        if (
            stroke.practice_break
            and is_break_rack(layout)
            and result.outcome == Outcome.MISS
        ):
            result.outcome = Outcome.CONTINUE
            result.reason = "开球未进，继续练习"
        replay = result.replay()
        if result.outcome == Outcome.FOUL:
            replay["ballInHand"] = serialize_layout(ball_in_hand(result.layout))
        return replay


@app.post("/api/coach/shot")
def select_coach_shot(board: CoachBoard):
    model = configured_model()
    if model is None:
        raise HTTPException(503, "AI 教练尚未配置。")
    layout = checked_layout(board)
    if board.practice_break and is_break_rack(layout):
        raise HTTPException(422, "开球后可使用 AI 教练。")
    return coach_shot(layout, board.strategy, analysis_lock, model)


@app.post("/api/coach/chat")
def chat_with_coach(chat: ChatRequest):
    model = configured_model()
    if model is None:
        raise HTTPException(503, "AI 教练尚未配置。")
    return coach_chat(chat, analysis_lock, model)


assets = Path(__file__).resolve().parents[1] / "dist"
if assets.is_dir():
    app.mount("/", StaticFiles(directory=assets, html=True), name="web")
