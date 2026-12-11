"""Adapter around Group 1's real Pooltool physics engine and candidate generator.

This module strictly reuses `backend/physics.py`, `backend/planner.py`, and
`backend/coach.py` without modifying any Group 1 code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from math import dist
from random import Random
from time import perf_counter
from typing import Any, Literal, Mapping, Sequence

from backend.coach import candidates_for as coach_candidates_for
from backend.physics import (
    LENGTH,
    MAX_STROKE_SPEED,
    MIN_STROKE_SPEED,
    POCKETS,
    POCKET_RADII,
    RADIUS,
    WIDTH,
    Layout,
    Outcome,
    Result,
    SimulationError,
    serialize_layout,
    simulate,
)
from backend.planner import (
    OFFSETS,
    SPEEDS,
    SPINS,
    WINS,
    Route,
    attacking_shots,
    route_tiers,
    route_type as planner_route_type,
)

from .protocol import EpisodeSpec, normalize_balls, validate_balls

CandidateMode = Literal["coach_capped", "coach_full", "planner_valid"]

DEFAULT_CANDIDATE_MODE: CandidateMode = "coach_capped"
DEFAULT_MAX_ROUTES = 2
DEFAULT_MAX_CANDIDATES = 18


def balls_to_layout(balls: Sequence[Mapping[str, Any]]) -> Layout:
    """Convert canonical ball dicts to backend.physics.Layout tuple."""
    norm = normalize_balls(balls)
    return tuple((int(b["id"]), float(b["x"]), float(b["y"])) for b in norm)


def layout_to_balls(layout: Layout) -> list[dict[str, Any]]:
    """Convert backend.physics.Layout tuple to canonical sorted ball dicts."""
    return normalize_balls(serialize_layout(layout))


def table_metadata() -> dict[str, Any]:
    """Return exact Group 1 table geometry and stroke metadata."""
    return {
        "rules": "nine_ball",
        "length": LENGTH,
        "width": WIDTH,
        "radius": RADIUS,
        "pockets": {k: [round(v[0], 6), round(v[1], 6)] for k, v in POCKETS.items()},
        "pocket_radii": {k: round(v, 6) for k, v in POCKET_RADII.items()},
        "stroke_speed_range": {"min": MIN_STROKE_SPEED, "max": MAX_STROKE_SPEED},
        "speeds": list(SPEEDS),
        "spins": list(SPINS),
        "offsets": list(OFFSETS),
    }


def _route_to_candidate_dict(
    action_id: str,
    route: Route,
    speed: float,
    spin: float,
) -> dict[str, Any]:
    r_type = "bank" if route.bank_rail else ("combination" if route.first != route.target else "direct")
    return {
        "action_id": action_id,
        "first": int(route.first),
        "target": int(route.target),
        "pocket": str(route.pocket),
        "angle": round(float(route.angle) % 360.0, 6) % 360.0,
        "speed": float(speed),
        "tipX": 0.0,
        "tipY": float(spin),
        "cut": round(float(route.cut), 4),
        "travel": round(float(route.travel), 6),
        "route_type": r_type,
    }


def _deterministic_shuffle(layout: Layout, items: list[Any]) -> None:
    seed = int.from_bytes(sha256(repr(layout).encode("utf-8")).digest(), "big")
    Random(seed).shuffle(items)


def generate_candidates(
    balls: Sequence[Mapping[str, Any]],
    *,
    mode: CandidateMode = DEFAULT_CANDIDATE_MODE,
    max_routes: int = DEFAULT_MAX_ROUTES,
    max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
    shuffle: bool = True,
) -> list[dict[str, Any]]:
    """Generate unified Group 2 candidate actions for a nine-ball layout.

    Modes:
    - ``coach_capped`` (Group 2 default):
        Reuses `backend.planner.route_tiers` with the same geometric candidate
        philosophy as `backend.coach.candidates_for`, selecting up to `max_routes`
        routes (default 2 routes -> 2 * 3 speeds * 3 spins = 18 candidates),
        preserving full speed/spin coverage per route for positional play, and
        deterministically shuffling so `action_id` (`C000`, `C001`, ...) never
        encodes difficulty order.
    - ``coach_full``:
        Exact alignment with `backend.coach.candidates_for(layout)` (up to 6
        routes -> 54 shuffled candidates), used when testing full web-coach parity.
    - ``planner_valid``:
        Pre-simulated pottable candidates from `backend.planner.attacking_shots`,
        capped at `max_candidates` and deterministically shuffled.
    """
    layout = balls_to_layout(balls)

    if mode == "coach_full":
        raw = coach_candidates_for(layout)
        items = [
            _route_to_candidate_dict(key, route, speed, spin)
            for key, (route, speed, spin) in raw.items()
        ]
        if max_candidates is not None and len(items) > max_candidates:
            items = items[:max_candidates]
        return items

    if mode == "coach_capped":
        centers, offsets, refinements = route_tiers(layout)
        chosen: list[Route] = []
        remaining: list[Route] = []

        # Prioritize distinct center routes first; fill remaining slots from offsets then refinements.
        # This matches coach.py's tier ordering while respecting a smaller route budget cleanly.
        for tier in (centers, offsets, refinements):
            ordered = sorted(tier, key=lambda r: r.difficulty)
            needed = max(0, max_routes - len(chosen))
            chosen.extend(ordered[:needed])
            remaining.extend(ordered[needed:])

        if len(chosen) < max_routes and remaining:
            remaining.sort(key=lambda r: r.difficulty)
            chosen.extend(remaining[: max_routes - len(chosen)])

        actions: list[tuple[Route, float, float]] = [
            (replace(route, angle=round(route.angle % 360.0, 8) % 360.0), speed, spin)
            for route in chosen
            for speed in SPEEDS
            for spin in SPINS
        ]
        if max_candidates is not None and len(actions) > max_candidates:
            actions = actions[:max_candidates]
        if shuffle:
            _deterministic_shuffle(layout, actions)
        return [
            _route_to_candidate_dict(f"C{i:03d}", route, speed, spin)
            for i, (route, speed, spin) in enumerate(actions)
        ]

    if mode == "planner_valid":
        shots = list(attacking_shots(layout, SPINS))
        actions_valid = [
            (replace(s.route, angle=round(s.route.angle % 360.0, 8) % 360.0), s.speed, s.spin)
            for s in shots
        ]
        if max_candidates is not None and len(actions_valid) > max_candidates:
            # Keep top-scoring valid shots before shuffling so action_id still does not leak rank.
            shots.sort(key=lambda s: s.key, reverse=True)
            actions_valid = [
                (replace(s.route, angle=round(s.route.angle % 360.0, 8) % 360.0), s.speed, s.spin)
                for s in shots[:max_candidates]
            ]
        if shuffle:
            _deterministic_shuffle(layout, actions_valid)
        return [
            _route_to_candidate_dict(f"C{i:03d}", route, speed, spin)
            for i, (route, speed, spin) in enumerate(actions_valid)
        ]

    raise ValueError(f"Unsupported candidate mode: {mode!r}")


@dataclass
class SimStepResult:
    """Structured outcome of executing one real Pooltool stroke."""

    ok: bool
    outcome: Outcome | None
    reason: str
    next_balls: list[dict[str, Any]]
    pocketed: dict[int, str]
    first_contact: int | None
    rail_after: bool
    sim_time_s: float
    duration_s: float = 0.0
    error: str | None = None

    @property
    def is_foul(self) -> bool:
        return self.outcome == Outcome.FOUL

    @property
    def is_clear(self) -> bool:
        return self.outcome == Outcome.CLEAR

    @property
    def is_early_win(self) -> bool:
        return self.outcome == Outcome.EARLY

    @property
    def is_win(self) -> bool:
        return self.outcome in WINS

    @property
    def is_continue(self) -> bool:
        return self.outcome == Outcome.CONTINUE

    @property
    def legal_potted_count(self) -> int:
        """Number of object balls legally pocketed on this stroke (0 on foul or error)."""
        if not self.ok or self.outcome in (Outcome.FOUL, Outcome.MISS, None):
            return 0
        return sum(1 for bid in self.pocketed if bid != 0)


def simulate_candidate(
    balls: Sequence[Mapping[str, Any]],
    candidate: Mapping[str, Any],
) -> SimStepResult:
    """Execute one candidate action in the real Pooltool engine."""
    layout = balls_to_layout(balls)
    angle = float(candidate["angle"]) % 360.0
    speed = float(candidate["speed"])
    tip_right = float(candidate.get("tipX", 0.0))
    tip_up = float(candidate.get("tipY", candidate.get("spin", 0.0)))

    start = perf_counter()
    try:
        res: Result = simulate(layout, angle, speed, tip_up, tip_right=tip_right)
    except SimulationError as exc:
        return SimStepResult(
            ok=False,
            outcome=None,
            reason=str(exc),
            next_balls=normalize_balls(balls),
            pocketed={},
            first_contact=None,
            rail_after=False,
            sim_time_s=perf_counter() - start,
            error=f"SimulationError: {exc}",
        )
    elapsed = perf_counter() - start
    duration = float(res.shot.events[-1].time) if res.shot.events else 0.0
    return SimStepResult(
        ok=True,
        outcome=res.outcome,
        reason=res.reason,
        next_balls=layout_to_balls(res.layout),
        pocketed=dict(res.pocketed),
        first_contact=res.first,
        rail_after=bool(res.rail_after),
        sim_time_s=elapsed,
        duration_s=duration,
    )


def _point_clear_of_pockets(x: float, y: float, margin: float = 0.015) -> bool:
    return all(
        dist((x, y), center) > POCKET_RADII[pid] + RADIUS + margin
        for pid, center in POCKETS.items()
    )


def generate_random_layout(
    num_object_balls: int,
    rng: Random,
    *,
    require_candidates: bool = True,
    candidate_mode: CandidateMode = DEFAULT_CANDIDATE_MODE,
    max_routes: int = DEFAULT_MAX_ROUTES,
    max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
    rail_margin: float = 0.035,
    max_attempts: int = 200,
) -> list[dict[str, Any]]:
    """Generate a legal random nine-ball layout with 1 cue ball + N object balls (including 9).

    Intended for deterministic local testing and smoke benchmarks before Xue Wenqi's
    official independent `test.jsonl` is delivered.
    """
    if not (1 <= num_object_balls <= 9):
        raise ValueError(f"num_object_balls must be in [1, 9], got {num_object_balls}")

    # Standard nine-ball endgame numbering: e.g., 2 balls -> [8, 9], 3 -> [7, 8, 9], ..., 5 -> [5, 6, 7, 8, 9].
    object_ids = list(range(10 - num_object_balls, 10))
    all_ids = [0, *object_ids]
    min_x, max_x = RADIUS + rail_margin, LENGTH - RADIUS - rail_margin
    min_y, max_y = RADIUS + rail_margin, WIDTH - RADIUS - rail_margin
    min_sep = 2.0 * RADIUS + 0.01

    for _ in range(max_attempts):
        placed: list[tuple[int, float, float]] = []
        ok = True
        for bid in all_ids:
            for _ in range(100):
                x = round(rng.uniform(min_x, max_x), 4)
                y = round(rng.uniform(min_y, max_y), 4)
                if not _point_clear_of_pockets(x, y):
                    continue
                if all(dist((x, y), (px, py)) >= min_sep for _, px, py in placed):
                    placed.append((bid, x, y))
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        balls = [{"id": bid, "x": x, "y": y} for bid, x, y in placed]
        if validate_balls(balls):
            continue
        if require_candidates:
            cands = generate_candidates(
                balls,
                mode=candidate_mode,
                max_routes=max_routes,
                max_candidates=max_candidates,
            )
            if not cands:
                continue
        return balls
    raise RuntimeError(
        f"Failed to sample a valid {num_object_balls}-ball layout after {max_attempts} attempts."
    )


def generate_benchmark_episodes(
    ball_counts: Sequence[int] = (2, 3, 4, 5),
    episodes_per_count: int = 50,
    *,
    seed: int = 42,
    candidate_mode: CandidateMode = DEFAULT_CANDIDATE_MODE,
    max_routes: int = DEFAULT_MAX_ROUTES,
    max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
) -> list[EpisodeSpec]:
    """Generate a balanced, deterministic set of independent nine-ball test episodes."""
    rng = Random(seed)
    episodes: list[EpisodeSpec] = []
    idx = 1
    for count in ball_counts:
        for _ in range(episodes_per_count):
            balls = generate_random_layout(
                count,
                rng,
                require_candidates=True,
                candidate_mode=candidate_mode,
                max_routes=max_routes,
                max_candidates=max_candidates,
            )
            episodes.append(
                EpisodeSpec(
                    episode_id=f"eval_{count}ball_{idx:04d}",
                    balls=balls,
                    num_object_balls=count,
                    seed=seed,
                    metadata={"source": "local_seeded_generator"},
                )
            )
            idx += 1
    return episodes
