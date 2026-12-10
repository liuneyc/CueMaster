"""Generate straight pots and low-ball-to-nine combinations, then rank real shots."""

from dataclasses import dataclass
from functools import lru_cache
from math import acos, asin, atan2, copysign, cos, degrees, dist, hypot, radians, sin, sqrt

from .physics import (
    LENGTH,
    WIDTH,
    RADIUS,
    POCKETS,
    POCKET_RADII,
    STRAIGHT_CUSHIONS,
    Layout,
    Point,
    Outcome,
    Result,
    SimulationError,
    simulate,
)

SPEEDS = (1.05, 1.55, 2.10)
SPINS = (0.0, -0.55, 0.50)
OFFSETS = (-0.65, 0.0, 0.65)
PROBE_EXTRA_ROUTES = 4
WINS = (Outcome.EARLY, Outcome.CLEAR)


@dataclass(frozen=True)
class Route:
    first: int
    target: int
    pocket: str
    ghost: Point
    angle: float
    cut: float
    travel: float

    @property
    def difficulty(self):
        return self.cut / 75 + self.travel / LENGTH


def unit(a, b):
    d = dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d) if d > 1e-8 else (0.0, 0.0)


def contact(ball, dest):
    ux, uy = unit(ball, dest)
    return (ball[0] - 2 * RADIUS * ux, ball[1] - 2 * RADIUS * uy)


def cut_angle(a, b, c, d):
    u, v = unit(a, b), unit(c, d)
    return degrees(acos(max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))))


def path_open(a, b, obstacles):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 < 1e-12:
        return False
    for x, y in obstacles:
        t = min(1.0, max(0.0, ((x - a[0]) * dx + (y - a[1]) * dy) / length2))
        if hypot(x - a[0] - t * dx, y - a[1] - t * dy) < 2 * RADIUS - 1e-5:
            return False
    return True


def pocket_entry(obj, center, radius, fraction):
    bearing = atan2(center[1] - obj[1], center[0] - obj[0])
    distance = dist(obj, center)
    if distance <= radius:
        return center if fraction == 0 else None
    offset = fraction * asin(radius / distance)
    sideways = distance * sin(offset)
    travel = distance * cos(offset) - sqrt(radius**2 - sideways**2)
    direction = bearing + offset
    return obj[0] + travel * cos(direction), obj[1] + travel * sin(direction)


def along_cushion(obj, pocket, center, radius):
    for rail in STRAIGHT_CUSHIONS:
        if pocket in rail.pockets and rail.near(obj, RADIUS):
            axis = rail.axis
            along = center[axis] - obj[axis]
            across = center[1 - axis] - obj[1 - axis]
            end = center[axis]
            if abs(across) < radius:
                entry = sqrt(radius**2 - across**2)
                if abs(along) > entry:
                    end -= copysign(entry, along)
            # A parallel route can also reach the pocket after hitting the jaw.
            return (end, obj[1]) if axis == 0 else (obj[0], end)
    return None


def route_to(balls, first, target, pocket, aim):
    cue, low, obj = balls[0], balls[first], balls[target]
    exit_point = aim if target == first else contact(obj, aim)
    if target != first and cut_angle(low, exit_point, obj, aim) > 76:
        return None
    ghost = contact(low, exit_point)
    cut = cut_angle(cue, ghost, low, exit_point)
    if cut > 76 or not (
        RADIUS <= ghost[0] <= LENGTH - RADIUS
        and RADIUS <= ghost[1] <= WIDTH - RADIUS
    ):
        return None
    segments = [(cue, ghost, {0, first}), (low, exit_point, {0, first, target})]
    if first != target:
        segments.append((obj, aim, {0, first, target}))
    if any(
        not path_open(a, b, [p for n, p in balls.items() if n not in skip])
        for a, b, skip in segments
    ):
        return None
    return Route(
        first,
        target,
        pocket,
        ghost,
        degrees(atan2(ghost[1] - cue[1], ghost[0] - cue[0])),
        cut,
        sum(dist(a, b) for a, b, _ in segments),
    )


def route_tiers(layout: Layout):
    balls = {n: (x, y) for n, x, y in layout}
    first = min(n for n in balls if n)
    centers, offsets, refinements = [], [], []
    for target in dict.fromkeys((first, 9)):
        obj = balls[target]
        for pocket, center in POCKETS.items():
            radius = POCKET_RADII[pocket]
            seen = set()
            for tier, fractions in (
                (centers, (0.0,)),
                (offsets, (-0.5, 0.5, -0.875, 0.875)),
                (refinements, (-0.25, 0.25, -0.75, 0.75)),
            ):
                aims = [
                    pocket_entry(obj, center, radius, fraction)
                    for fraction in fractions
                ]
                if tier is offsets:
                    aims.append(along_cushion(obj, pocket, center, radius))
                for aim in aims:
                    if aim is None:
                        continue
                    route = route_to(balls, first, target, pocket, aim)
                    if route is not None and round(route.angle, 6) not in seen:
                        seen.add(round(route.angle, 6))
                        tier.append(route)
    return centers, offsets, refinements


@dataclass
class Shot:
    route: Route
    speed: float
    spin: float
    result: Result
    hits: int
    following: "Shot | None" = None

    @property
    def key(self):
        return (
            self.result.outcome in WINS,
            self.hits,
            -self.route.difficulty,
            -self.speed,
            -abs(self.spin),
        )


def successful(result, route):
    return result is not None and (
        result.outcome in WINS
        or (
            result.outcome == Outcome.CONTINUE
            and result.pocketed.get(route.target) == route.pocket
        )
    )


def trial(layout, angle, speed, spin):
    try:
        return simulate(layout, angle, speed, spin)
    except SimulationError:
        return None


def score(layout, route, speed, spin):
    result = trial(layout, route.angle, speed, spin)
    if not successful(result, route):
        return None
    hits = 1 + sum(
        successful(trial(layout, route.angle + d, speed, spin), route)
        for d in OFFSETS
        if d
    )
    return Shot(route, speed, spin, result, hits)


def route_shots(layout, route, spins):
    for speed in SPEEDS:
        for spin in spins:
            shot = score(layout, route, speed, spin)
            if shot:
                yield shot


def attacking_shots(layout, spins, *, extra_limit=None, prefer_nine=False):
    centers, offsets, refinements = route_tiers(layout)

    def order(route):
        return (prefer_nine and route.target != 9, route.difficulty)

    stable = set()
    potted = set()
    for route in sorted(centers, key=order):
        key = (route.target, route.pocket)
        for shot in route_shots(layout, route, spins):
            potted.add(key)
            if shot.hits == len(OFFSETS):
                stable.add(key)
            yield shot

    extra = 0
    for index, tier in enumerate((offsets, refinements)):
        skip = stable if index == 0 else potted.copy()
        for route in sorted(tier, key=order):
            key = (route.target, route.pocket)
            if key in skip:
                continue
            if extra_limit is not None and extra >= extra_limit:
                return
            extra += 1
            for shot in route_shots(layout, route, spins):
                potted.add(key)
                if shot.hits == len(OFFSETS):
                    stable.add(key)
                yield shot


def next_shot(layout):
    best = None
    for shot in attacking_shots(
        layout, (0.0,), extra_limit=PROBE_EXTRA_ROUTES, prefer_nine=True
    ):
        if best is None or shot.key > best.key:
            best = shot
        if (
            best.hits == len(OFFSETS)
            and (best.result.outcome in WINS or shot.route.target != 9)
        ):
            break
    return best


def position_key(shot):
    nxt = shot.following
    return (
        shot.result.outcome in WINS,
        shot.hits
        * (len(OFFSETS) if shot.result.outcome in WINS else nxt.hits if nxt else 0),
        bool(nxt and nxt.result.outcome in WINS),
        -nxt.route.difficulty if nxt else -10.0,
        shot.key,
    )


def describe(shot):
    r, res = shot.route, shot.result
    next_line = None
    if shot.following:
        nxt = shot.following
        target = 9 if nxt.result.outcome in WINS else nxt.route.target
        entry = nxt.result.pocket_entries[target]
        next_line = dict(
            first=nxt.route.first,
            target=target,
            pocket=nxt.result.pocketed[target],
            ghost=nxt.route.ghost,
            cut=round(nxt.route.cut, 1),
            hits=nxt.hits,
            targetPath=[
                (x, y) for _, x, y, potted in nxt.result.frames[target] if not potted
            ] + [entry],
        )
    # A combination can accidentally pot the nine through a different pocket.
    target = 9 if res.outcome in WINS else r.target
    return dict(
        **res.replay(),
        angle=r.angle % 360,
        target=target,
        pocket=res.pocketed[target],
        speed=shot.speed,
        spin=shot.spin,
        cut=round(r.cut, 1),
        hits=shot.hits,
        next=next_line,
    )


def attack_analysis(layout: Layout):
    candidates = list(attacking_shots(layout, SPINS))
    if not candidates:
        return dict(choices={}, same=False, candidates=0)
    greedy = max(candidates, key=lambda s: s.key)
    for shot in candidates:
        if shot.result.outcome not in WINS:
            shot.following = next_shot(shot.result.layout)
    positional = max(candidates, key=position_key)
    chosen = describe(greedy)
    attacks = dict(
        choices=dict(
            greedy=chosen,
            position=chosen if positional is greedy else describe(positional),
        ),
        same=positional is greedy,
        candidates=len(candidates),
    )
    # Both original policies can prefer a risky early nine over a reliable pot.
    if max(greedy.hits, positional.hits) < len(OFFSETS):
        steady = max(
            (s for s in candidates if s.hits == len(OFFSETS)),
            key=position_key,
            default=None,
        )
        if steady:
            attacks["steadyAttack"] = describe(steady)
    return attacks


def safety_angles(cue, low):
    # Reflect the target across each cushion at the radius of the rolling ball.
    x, y = low
    images = [
        low,
        (2 * RADIUS - x, y),
        (2 * (LENGTH - RADIUS) - x, y),
        (x, 2 * RADIUS - y),
        (x, 2 * (WIDTH - RADIUS) - y),
    ]
    for index, (tx, ty) in enumerate(images):
        bearing = degrees(atan2(ty - cue[1], tx - cue[0]))
        aperture = degrees(asin(min(1, 2 * RADIUS / max(dist(cue, (tx, ty)), 1e-8))))
        for fraction in (0, -0.5, 0.5, -0.9, 0.9):
            yield (bearing + fraction * aperture) % 360, int(index != 0)


def opponent_hits(layout, stop_at=len(OFFSETS)):
    best = 0
    for shot in attacking_shots(layout, SPINS, extra_limit=PROBE_EXTRA_ROUTES):
        best = max(best, shot.hits)
        if best >= stop_at:
            break
    return best


def open_approach(positions, first, angle, rails):
    # Before its first collision a centre-ball stroke travels in a straight line.
    x, y = positions[0]
    dx, dy = cos(radians(angle)), sin(radians(angle))
    edges = [
        ((size - RADIUS if direction > 0 else RADIUS) - start) / direction
        for start, direction, size in [(x, dx, LENGTH), (y, dy, WIDTH)]
        if abs(direction) > 1e-10
    ]
    limit = min(edges)
    nearest = None
    for n, (bx, by) in positions.items():
        if not n:
            continue
        along = (bx - x) * dx + (by - y) * dy
        across = abs((bx - x) * dy - (by - y) * dx)
        if along > 0 and across < 2 * RADIUS:
            contact_at = along - sqrt((2 * RADIUS) ** 2 - across**2)
            if contact_at < limit:
                nearest, limit = n, contact_at
    return nearest is None if rails else nearest == first


def safety_key(hits, reply):
    return (hits >= 2 and reply <= 1, hits, -reply)


def best_safety(layout):
    positions = {n: (x, y) for n, x, y in layout}
    first = min(n for n in positions if n)
    best_key = None
    best = None
    for angle, rails in safety_angles(positions[0], positions[first]):
        if not open_approach(positions, first, angle, rails):
            continue
        for speed in (0.65, *SPEEDS):
            result = trial(layout, angle, speed, 0)
            if (
                not result
                or result.outcome != Outcome.MISS
                or result.cue_rails_before != rails
            ):
                continue
            variants = [trial(layout, angle + d, speed, 0) for d in OFFSETS if d]
            if any(sample is None for sample in variants):
                continue
            hits = 1 + sum(sample.outcome == Outcome.MISS for sample in variants)
            stop_at = len(OFFSETS)
            if best_key is not None:
                if safety_key(hits, 0) <= best_key:
                    continue
                # Once the opponent has this many hits, this safety cannot beat
                # the current best even if further replies are found.
                stop_at = next(
                    (reply for reply in range(1, len(OFFSETS))
                     if safety_key(hits, reply) <= best_key),
                    stop_at,
                )
            reply = opponent_hits(result.layout, stop_at)
            key = safety_key(hits, reply)
            if best_key is None or key > best_key:
                best_key = key
                best = (result, angle, speed, hits, reply)
            if hits == len(OFFSETS) and reply == 0:
                break
        if best_key == (True, len(OFFSETS), 0):
            break
    if best is None:
        return None
    result, angle, speed, hits, reply = best
    return dict(
        **result.replay(),
        target=first,
        pocket=None,
        next=None,
        angle=angle,
        speed=speed,
        spin=0,
        hits=hits,
        opponentHits=reply,
        cueRailsBefore=result.cue_rails_before,
    )


def recommendation(choices, safety):
    for strategy in ("position", "greedy"):
        if strategy in choices and choices[strategy]["hits"] == len(OFFSETS):
            return strategy
    if safety and (
        not choices or (safety["hits"] >= 2 and safety["opponentHits"] <= 1)
    ):
        return "safety"
    return "position" if choices else None


@lru_cache(maxsize=48)
def analyze(layout: Layout):
    attacks = attack_analysis(layout)
    safety = best_safety(layout)
    return dict(
        **attacks,
        safety=safety,
        recommended=(
            "steadyAttack"
            if "steadyAttack" in attacks
            else recommendation(attacks["choices"], safety)
        ),
    )
