"""Pooltool adapter. Public coordinates are in metres, long rail left to right."""

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from math import dist, sqrt
from typing import Literal

from .engine_config import load_pooltool

pt = load_pooltool()

MIN_STROKE_SPEED = pt.ani.constants.min_stroke_speed
MAX_STROKE_SPEED = pt.ani.constants.max_stroke_speed
DEFAULT_TABLE = pt.Table.default()
LENGTH, WIDTH = float(DEFAULT_TABLE.l), float(DEFAULT_TABLE.w)
RADIUS = pt.Ball.create("cue").params.R
MAX_SIMULATION_EVENTS = 256
FROZEN_CLEARANCE = 1e-6
RailSide = Literal["left", "right", "top", "bottom"]
Point = tuple[float, float]
Layout = tuple[tuple[int, float, float], ...]


def table_xy(vector) -> Point:
    return float(vector[1]), float(vector[0])


POCKETS = {k: table_xy(p.center) for k, p in DEFAULT_TABLE.pockets.items()}
POCKET_RADII = {k: float(p.radius) for k, p in DEFAULT_TABLE.pockets.items()}
RAIL_SEGMENTS = ((3, 2, 4), (6, 5, 7), (9, 8, 10), (12, 11, 13), (15, 14, 16), (18, 17, 1))


def cushion_geometry():
    segments = DEFAULT_TABLE.cushion_segments

    def jaw(segment_id, nose):
        line = segments.linear[segment_id]
        circle = segments.circular[segment_id + "t"]
        center = table_xy(circle.center)
        tip, back = sorted(
            (table_xy(line.p1), table_xy(line.p2)), key=lambda p: dist(p, center)
        )
        return dict(
            nose=min(nose, key=lambda p: dist(p, center)),
            tip=tip,
            back=back,
            center=center,
            radius=float(circle.radius),
        )

    # Walk the six Pooltool rail noses clockwise in public coordinates. Each jaw
    # line has a matching circular segment tangent to both the line and the nose.
    rails = []
    for nose_id, first, last in RAIL_SEGMENTS:
        line = segments.linear[str(nose_id)]
        nose = (table_xy(line.p1), table_xy(line.p2))
        start, end = jaw(str(first), nose), jaw(str(last), nose)
        pocket = min(POCKETS, key=lambda k: dist(start["back"], POCKETS[k]))
        rails.append(dict(start=start, end=end, startPocket=pocket))
    return rails


CUSHIONS = cushion_geometry()


@dataclass(frozen=True)
class StraightCushion:
    id: str
    axis: int
    span: tuple[float, float]
    edge: float
    inward: int
    pockets: tuple[str, str]

    def near(self, point: Point, clearance: float) -> bool:
        gap = self.inward * (point[1 - self.axis] - self.edge) - RADIUS
        return self.span[0] <= point[self.axis] <= self.span[1] and (
            -1e-9 <= gap <= clearance
        )


def straight_cushions():
    for i, rail in enumerate(CUSHIONS):
        a, b = rail["start"]["nose"], rail["end"]["nose"]
        axis = int(a[0] == b[0])
        yield StraightCushion(
            str(RAIL_SEGMENTS[i][0]),
            axis,
            (min(a[axis], b[axis]), max(a[axis], b[axis])),
            a[1 - axis],
            1 if a[1 - axis] == 0 else -1,
            (rail["startPocket"], CUSHIONS[(i + 1) % len(CUSHIONS)]["startPocket"]),
        )


STRAIGHT_CUSHIONS = tuple(straight_cushions())
STRAIGHT_CUSHION_IDS = frozenset(rail.id for rail in STRAIGHT_CUSHIONS)
CUSHION_SIDES: dict[str, RailSide] = {
    rail.id: ("left" if rail.inward > 0 else "right") if rail.axis == 1
    else ("top" if rail.inward > 0 else "bottom")
    for rail in STRAIGHT_CUSHIONS
}


def release_frozen_balls(layout: Layout) -> Layout:
    positions = {n: (x, y) for n, x, y in layout}
    for n, point in positions.items():
        for rail in STRAIGHT_CUSHIONS:
            if not rail.near(point, 1e-9):
                continue
            # A small starting clearance lets Pooltool resolve the first rail
            # contact as a positive-time event, even on a frozen ball.
            shift = rail.inward * FROZEN_CLEARANCE
            x, y = point
            moved = (x, y + shift) if rail.axis == 0 else (x + shift, y)
            if all(dist(moved, p) >= 2 * RADIUS for k, p in positions.items() if k != n):
                positions[n] = moved
            break
    return tuple((n, *point) for n, point in positions.items())


class Outcome(StrEnum):
    CONTINUE = "continue"
    MISS = "miss"
    FOUL = "foul"
    EARLY = "early"
    CLEAR = "clear"


class SimulationError(Exception):
    """The engine could not resolve this stroke into a physical result."""


def judge(numbers, first, pocketed, rail_after):
    if 0 in pocketed:
        return Outcome.FOUL, "母球落袋"
    if first is None:
        return Outcome.FOUL, "打空，母球未碰到目标球"
    lowest = min(n for n in numbers if n)
    if first != lowest:
        return Outcome.FOUL, f"应先碰 {lowest} 号，实际先碰 {first} 号"
    if not pocketed and not rail_after:
        return Outcome.FOUL, "碰球后无球落袋或碰库"
    if 9 in pocketed:
        if set(numbers) - {0} - set(pocketed):
            return Outcome.EARLY, "提前进 9 获胜"
        return Outcome.CLEAR, "清台获胜"
    if pocketed:
        return Outcome.CONTINUE, "合法进球"
    return Outcome.MISS, "合法未进球"


def number(key):
    return 0 if key == "cue" else int(key)


def position(state):
    return table_xy(state.rvw[0])


def serialize_layout(layout):
    return [dict(id=n, x=x, y=y) for n, x, y in layout]


def spot_on_long_string(objects: Layout, start: float) -> Point:
    """Find the first free centre on the foot side, then on the head side."""
    y = WIDTH / 2
    clearance = 2 * RADIUS + 1e-6
    blocked = []
    for _, bx, by in objects:
        if abs(by - y) < clearance:
            dx = sqrt(clearance**2 - (by - y) ** 2)
            blocked.append((bx - dx, bx + dx))
    for forward in (True, False):
        x = start
        for left, right in sorted(blocked, reverse=not forward):
            if left < x < right:
                x = right if forward else left
        if RADIUS <= x <= LENGTH - RADIUS:
            return x, y
    raise ValueError("No space on the long string")


def ball_in_hand(layout: Layout) -> Layout:
    objects = tuple(b for b in layout if b[0] != 0)
    if not any(n == 9 for n, _, _ in objects):
        objects += ((9, *spot_on_long_string(objects, 0.75 * LENGTH)),)
    cue = next(((x, y) for n, x, y in layout if n == 0), None)
    if (
        cue is None
        or not (
            RADIUS <= cue[0] <= LENGTH - RADIUS and RADIUS <= cue[1] <= WIDTH - RADIUS
        )
        or any(dist(cue, (x, y)) < 2 * RADIUS for _, x, y in objects)
    ):
        cue = spot_on_long_string(objects, 0.25 * LENGTH)
    return tuple(sorted(((0, *cue), *objects)))


@dataclass
class Result:
    shot: pt.System
    layout: Layout
    pocketed: dict[int, str]
    outcome: Outcome
    reason: str
    first: int | None
    rail_after: bool
    cue_rails_before: int

    @cached_property
    def cue_rail(self) -> RailSide | None:
        """Name the cushion only for a single straight-rail contact before a ball."""
        if self.cue_rails_before != 1:
            return None
        for event in self.shot.events:
            if "cue" not in event.ids:
                continue
            if event.event_type == pt.EventType.BALL_BALL:
                break
            if event.event_type == pt.EventType.BALL_LINEAR_CUSHION:
                return CUSHION_SIDES.get(event.ids[1])
        return None

    @cached_property
    def object_contacts(self):
        contacts = set()
        for event in self.shot.events:
            if event.event_type == pt.EventType.BALL_BALL and "cue" not in event.ids:
                contacts.add(frozenset(number(ball) for ball in event.ids))
        return contacts

    @cached_property
    def object_banks(self):
        banks: dict[int, list[str]] = {}
        for event in self.shot.events:
            if event.event_type == pt.EventType.BALL_LINEAR_CUSHION:
                ball, cushion = event.ids
                if ball != "cue" and cushion in STRAIGHT_CUSHION_IDS:
                    banks.setdefault(number(ball), []).append(cushion)
        return banks

    @cached_property
    def pocket_entries(self):
        entries = {}
        for event in self.shot.events:
            if event.event_type == pt.EventType.BALL_POCKET:
                ball = event.ids[0]
                point = position(event.get_ball(ball).state)
                entries[number(ball)] = (round(point[0], 6), round(point[1], 6))
        return entries

    @cached_property
    def frames(self):
        pt.continuize(self.shot, dt=1 / 30, inplace=True)
        tracks = {}
        for key, ball in self.shot.balls.items():
            tracks[number(key)] = [
                [
                    round(float(s.t), 5),
                    *[round(v, 6) for v in position(s)],
                    int(s.s == pt.constants.pocketed),
                ]
                for s in ball.history_cts
            ]
        return tracks

    def replay(self):
        return dict(
            first=self.first,
            cueRail=self.cue_rail,
            pockets=self.pocketed,
            pocketEntries=self.pocket_entries,
            potted=sorted(self.pocketed),
            tracks=self.frames,
            end=serialize_layout(self.layout),
            outcome=self.outcome,
            reason=self.reason,
            duration=float(self.shot.events[-1].time),
        )


def simulate(
    layout: Layout, angle: float, speed: float, spin: float, *, tip_right: float = 0.0
) -> Result:
    balls = [
        pt.Ball.create("cue" if n == 0 else str(n), xy=(y, x))
        for n, x, y in release_frozen_balls(layout)
    ]
    # Pocket membership is mutable in Pooltool. Each rollout needs clean pockets.
    shot = pt.System(table=DEFAULT_TABLE.copy(), balls=balls, cue=pt.Cue.default())
    # Screen angles increase clockwise; Pooltool's positive horizontal offset is left.
    shot.cue.set_state(V0=speed, phi=(90 - angle % 360) % 360, a=-tip_right, b=spin)
    incomplete = "这一杆未能完成仿真，请微调角度或力度后再出杆。"
    try:
        pt.simulate(shot, inplace=True, max_events=MAX_SIMULATION_EVENTS)
    except ValueError as exc:
        # Pooltool 0.5's quartic solver can receive a lower-degree polynomial
        # on collinear paths. Never publish a partial simulation as a shot.
        if "cannot assign slice of shape" not in str(exc):
            raise
        raise SimulationError(incomplete) from exc
    if shot.events[-1].event_type != pt.EventType.NONE:
        raise SimulationError(incomplete)
    first, rail_after, pocketed = None, False, {}
    cue_rails_before = 0
    for event in shot.events:
        if (
            event.event_type == pt.EventType.BALL_BALL
            and first is None
            and "cue" in event.ids
        ):
            first = number(next(k for k in event.ids if k != "cue"))
        elif event.event_type == pt.EventType.BALL_POCKET:
            ball, pocket = event.ids
            pocketed[number(ball)] = pocket
        elif event.event_type in (
            pt.EventType.BALL_LINEAR_CUSHION,
            pt.EventType.BALL_CIRCULAR_CUSHION,
        ):
            if first is not None:
                rail_after = True
            elif "cue" in event.ids:
                cue_rails_before += 1
    remaining = tuple(
        sorted(
            (number(k), *position(b.state))
            for k, b in shot.balls.items()
            if number(k) not in pocketed
        )
    )
    outcome, reason = judge([n for n, _, _ in layout], first, pocketed, rail_after)
    return Result(
        shot, remaining, pocketed, outcome, reason, first, rail_after, cue_rails_before
    )
