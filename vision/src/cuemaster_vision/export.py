"""Strategy-layout selection and PoolTool coordinate integration."""

from __future__ import annotations

import math
from typing import Any

from .types import LayoutPrediction, RecognitionResult


def select_layout(
    result: RecognitionResult, *, prefer_corrected: bool
) -> LayoutPrediction:
    if prefer_corrected and result.corrected_layout is not None:
        return result.corrected_layout
    return result.raw_prediction


def to_pooltool_positions(
    layout: LayoutPrediction,
    table_width_m: float,
    table_length_m: float,
) -> dict[str, tuple[float, float]]:
    """Map horizontal-long-axis photo coordinates to PoolTool x/y axes."""

    if (
        not math.isfinite(table_width_m)
        or not math.isfinite(table_length_m)
        or table_width_m <= 0
        or table_length_m <= 0
    ):
        raise ValueError("table dimensions must be positive finite values")
    positions: dict[str, tuple[float, float]] = {}
    for ball in layout.balls:
        if ball.id == "unknown":
            continue
        if ball.id in positions:
            raise ValueError(f"duplicate ball identity cannot be exported: {ball.id}")
        positions[ball.id] = (
            ball.y * table_width_m,
            ball.x * table_length_m,
        )
    return positions


def apply_to_pooltool_system(
    system: Any,
    layout: LayoutPrediction,
    table_width_m: float,
    table_length_m: float,
    *,
    allow_extra_balls: bool = False,
    clear_dynamics: bool = True,
) -> None:
    """Reconcile a stationary layout into an existing PoolTool-like system.

    By default an existing system must contain exactly the recognized readable
    balls. Callers may opt into preserving extra balls explicitly, but this is
    unsafe for ordinary photo reconstruction because it can create ghost balls.
    """

    positions = to_pooltool_positions(layout, table_width_m, table_length_m)
    system_ids = set(system.balls)
    position_ids = set(positions)
    extra_ids = sorted(system_ids - position_ids)
    if extra_ids and not allow_extra_balls:
        raise ValueError(
            "PoolTool system contains extra balls not present in layout: "
            + ", ".join(extra_ids)
        )
    for ball_id, (x_position, y_position) in positions.items():
        if ball_id not in system.balls:
            raise KeyError(f"PoolTool system has no ball {ball_id!r}")
        state = system.balls[ball_id].state
        state.rvw[0, 0] = x_position
        state.rvw[0, 1] = y_position
        if clear_dynamics:
            state.rvw[1:, :] = 0.0
