"""Generate direct, combination, and bank routes, then rank simulated shots."""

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
    RailSide,
    SimulationError,
    simulate,
)

SPEEDS = (1.05, 1.55, 2.10)
SPINS = (0.0, -0.55, 0.50)
OFFSETS = (-0.65, 0.0, 0.65)
PROBE_EXTRA_ROUTES = 4
SPECIAL_ROUTE_LIMIT = 12
PROBE_SPECIAL_ROUTES = 3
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
    bank_rail: str | None = None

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


def route_to(balls, first, target, pocket, aim, *, bounce=None, bank_rail=None):
    cue, low, obj = balls[0], balls[first], balls[target]
    exit_point = (bounce or aim) if target == first else contact(obj, aim)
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
    if bounce is not None:
        segments.append((bounce, aim, {0, first}))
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
        bank_rail,
    )


def route_tiers(layout: Layout, targets=None):
    balls = {n: (x, y) for n, x, y in layout}
    first = min(n for n in balls if n)
    centers, offsets, refinements = [], [], []
    if targets is None:
        targets = dict.fromkeys((first, 9))
    for target in targets:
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


def bank_routes(layout: Layout):
    balls = {n: (x, y) for n, x, y in layout}
    first = min(n for n in balls if n)
    obj = balls[first]
    groups = []
    for rail in STRAIGHT_CUSHIONS:
        axis, normal = rail.axis, 1 - rail.axis
        edge = rail.edge + rail.inward * RADIUS
        incoming = rail.inward * (obj[normal] - edge)
        if incoming < 2 * RADIUS:
            continue
        for pocket, center in POCKETS.items():
            outgoing = rail.inward * (center[normal] - edge)
            if outgoing <= 0:
                continue
            routes, seen = [], set()
            # Sample both geometric and shortened rebounds before simulating the shot.
            for rebound, fraction in ((1.2, 0), (1.0, 0), (1.4, 0), (1.2, -0.6), (1.2, 0.6)):
                along = obj[axis] + (center[axis] - obj[axis]) * incoming / (
                    incoming + rebound * outgoing
                )
                bounce = (along, edge) if axis == 0 else (edge, along)
                aim = pocket_entry(bounce, center, POCKET_RADII[pocket], fraction)
                if aim is None or rail.inward * (aim[normal] - edge) <= 0:
                    continue
                along = obj[axis] + (aim[axis] - obj[axis]) * incoming / (
                    incoming + rebound * rail.inward * (aim[normal] - edge)
                )
                if not rail.span[0] + RADIUS <= along <= rail.span[1] - RADIUS:
                    continue
                bounce = (along, edge) if axis == 0 else (edge, along)
                route = route_to(balls, first, first, pocket, aim, bounce=bounce, bank_rail=rail.id)
                if route and round(route.angle, 5) not in seen:
                    routes.append(route)
                    seen.add(round(route.angle, 5))
            if routes:
                groups.append(routes)
    groups.sort(key=lambda routes: routes[0].difficulty)
    # Probe distinct cushions and pockets before revisiting a route with a different rebound.
    return [group[i] for i in range(5) for group in groups if len(group) > i]


@dataclass
class Shot:
    route: Route
    speed: float
    spin: float
    result: Result
    hits: int
    win_hits: int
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
    if result is None or result.first != route.first:
        return False
    if route.bank_rail or route.first != route.target:
        if result.outcome not in (*WINS, Outcome.CONTINUE):
            return False
        if result.pocketed.get(route.target) != route.pocket:
            return False
        if result.outcome in WINS and route.target != 9:
            return False
        if route.bank_rail:
            return result.object_banks.get(route.target) == [route.bank_rail]
        return frozenset((route.first, route.target)) in result.object_contacts
    return (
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


def score(layout, route, speed, spin, *, rollout=None):
    run_trial = rollout or trial
    result = run_trial(layout, route.angle, speed, spin)
    if not successful(result, route):
        return None
    hits = 1
    win_hits = int(result.outcome in WINS)
    for offset in OFFSETS:
        if offset == 0:
            continue
        sample = run_trial(layout, route.angle + offset, speed, spin)
        if successful(sample, route):
            hits += 1
            win_hits += sample.outcome in WINS
    return Shot(route, speed, spin, result, hits, win_hits)


def route_shots(layout, route, spins):
    for speed in SPEEDS:
        for spin in spins:
            shot = score(layout, route, speed, spin)
            if shot:
                yield shot


def special_shots(layout, spins, limit):
    first = min(n for n, _, _ in layout if n)
    others = [n for n, _, _ in layout if n not in (0, first, 9)]
    combinations = [
        route for tier in route_tiers(layout, others)
        for route in sorted(tier, key=lambda route: route.difficulty)
    ]
    for routes in (combinations, bank_routes(layout)):
        for route in routes[:limit]:
            yield from route_shots(layout, route, spins)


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
    def next_key(shot):
        return (shot.win_hits == len(OFFSETS), shot.hits >= 2, shot.key)

    best = None
    for shot in attacking_shots(
        layout, (0.0,), extra_limit=PROBE_EXTRA_ROUTES, prefer_nine=True
    ):
        if best is None or next_key(shot) > next_key(best):
            best = shot
        if (
            best.win_hits == len(OFFSETS)
            or best.hits == len(OFFSETS) and shot.route.target != 9
        ):
            break
    if best is None or best.hits < 2:
        for shot in special_shots(layout, (0.0,), PROBE_SPECIAL_ROUTES):
            if best is None or next_key(shot) > next_key(best):
                best = shot
    return best


def position_ready(hits, next_hits):
    return min(hits, next_hits) >= 2


def position_key(shot):
    nxt = shot.following
    return (
        shot.win_hits == len(OFFSETS),
        bool(nxt and position_ready(shot.hits, nxt.hits)),
        shot.result.outcome in WINS,
        shot.hits
        * (len(OFFSETS) if shot.result.outcome in WINS else nxt.hits if nxt else 0),
        bool(nxt and nxt.result.outcome in WINS),
        -nxt.route.difficulty if nxt else -10.0,
        shot.key,
    )


def route_type(shot):
    if shot.route.bank_rail:
        return "bank"
    if shot.route.first != shot.route.target:
        return "combination"
    return "direct"


def attack_target(shot):
    return 9 if shot.result.outcome in WINS else shot.route.target


def stroke_key(angle, speed, spin):
    return (round(angle % 360, 8) % 360, speed, spin)


def coach_attack_rank(shot):
    return (
        shot.win_hits == len(OFFSETS),
        bool(shot.following and position_ready(shot.hits, shot.following.hits)),
        shot.hits == len(OFFSETS),
        shot.hits,
        position_key(shot),
    )


def coach_attacks(candidates, limit):
    """Prefer distinct routes, then fill extra slots with other verified strokes."""
    distinct, repeats = [], []
    strokes, routes, positions = set(), set(), set()
    for shot in sorted(candidates, key=coach_attack_rank, reverse=True):
        stroke = stroke_key(shot.route.angle, shot.speed, shot.spin)
        if stroke in strokes:
            continue
        strokes.add(stroke)
        target = attack_target(shot)
        route = (route_type(shot), target, shot.result.pocketed[target])
        cue_stop = next(
            ((round(x, 2), round(y, 2)) for n, x, y in shot.result.layout if n == 0), None,
        )
        next_hits = shot.following.hits if shot.following else 0
        position = (route, cue_stop, shot.hits, shot.win_hits, next_hits)
        if position in positions:
            continue
        positions.add(position)
        if route in routes:
            repeats.append(shot)
        else:
            routes.add(route)
            distinct.append(shot)
    return (*distinct, *repeats)[:limit]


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
            routeType=route_type(nxt),
            targetPath=[
                (x, y) for _, x, y, potted in nxt.result.frames[target] if not potted
            ] + [entry],
        )
    # A combination can accidentally pot the nine through a different pocket.
    target = attack_target(shot)
    return dict(
        **res.replay(),
        angle=r.angle % 360,
        target=target,
        pocket=res.pocketed[target],
        speed=shot.speed,
        spin=shot.spin,
        cut=round(r.cut, 1),
        hits=shot.hits,
        winHits=shot.win_hits,
        routeType=route_type(shot),
        next=next_line,
    )


def attack_analysis(layout: Layout, *, collected: list[Shot] | None = None):
    candidates = list(attacking_shots(layout, SPINS))
    candidates.extend(special_shots(layout, SPINS, SPECIAL_ROUTE_LIMIT))
    if collected is not None:
        collected.extend(candidates)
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
    for name in ("combination", "bank"):
        alternate = max(
            (shot for shot in candidates if route_type(shot) == name),
            key=position_key,
            default=None,
        )
        if alternate is not None:
            attacks[name] = describe(alternate)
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


def safety_angles(cue, low, rail: RailSide | None = None):
    # Reflect the target across each cushion at the radius of the rolling ball.
    x, y = low
    images = {
        None: low,
        "left": (2 * RADIUS - x, y),
        "right": (2 * (LENGTH - RADIUS) - x, y),
        "top": (x, 2 * RADIUS - y),
        "bottom": (x, 2 * (WIDTH - RADIUS) - y),
    }
    fractions = (0, -0.5, 0.5, -0.9, 0.9)
    if rail is not None:
        images = {rail: images[rail]}
        fractions += (-1.3, 1.3, -1.7, 1.7)
    for side, (tx, ty) in images.items():
        bearing = degrees(atan2(ty - cue[1], tx - cue[0]))
        aperture = degrees(asin(min(1, 2 * RADIUS / max(dist(cue, (tx, ty)), 1e-8))))
        for fraction in fractions:
            yield (bearing + fraction * aperture) % 360, int(side is not None)


def legal_rail_escape(result: Result | None, first: int, side: RailSide) -> bool:
    return bool(result and result.first == first and result.cue_rail == side and result.outcome != Outcome.FOUL)


def one_rail_escape(layout: Layout, side: RailSide, spin: float = 0.0, speed: float | None = None):
    positions = {n: (x, y) for n, x, y in layout}
    first = min(n for n in positions if n)
    best = best_key = None
    speeds = (0.65, *SPEEDS) if speed is None else (speed,)
    for angle, rails in safety_angles(positions[0], positions[first], side):
        if not open_approach(positions, first, angle, rails):
            continue
        for velocity in speeds:
            result = trial(layout, angle, velocity, spin)
            if not legal_rail_escape(result, first, side):
                continue
            hits = 1 + sum(
                legal_rail_escape(trial(layout, angle + offset, velocity, spin), first, side)
                for offset in OFFSETS if offset
            )
            key = (hits, result.outcome in WINS, result.outcome == Outcome.CONTINUE, -velocity)
            if best_key is None or key > best_key:
                best_key = key
                best = (angle, velocity, result, hits)
    return best


def opponent_hits(layout, stop_at=len(OFFSETS)):
    best = 0
    for shot in attacking_shots(layout, SPINS, extra_limit=PROBE_EXTRA_ROUTES):
        best = max(best, shot.hits)
        if best >= stop_at:
            return best
    if best < 2:
        for shot in special_shots(layout, (0.0,), PROBE_SPECIAL_ROUTES):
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


def recommendation(choices, safety, steady_attack=None):
    for strategy in ("position", "greedy"):
        if choices.get(strategy, {}).get("winHits") == len(OFFSETS):
            return strategy
    position = choices.get("position")
    if position and position.get("next") and position_ready(position["hits"], position["next"]["hits"]):
        return "position"
    if steady_attack:
        return "steadyAttack"
    for strategy in ("position", "greedy"):
        if strategy in choices and choices[strategy]["hits"] == len(OFFSETS):
            return strategy
    if safety and (
        not choices or (safety["hits"] >= 2 and safety["opponentHits"] <= 1)
    ):
        return "safety"
    return "position" if position else "greedy" if "greedy" in choices else None


@lru_cache(maxsize=48)
def analyzed_shots(layout: Layout):
    candidates: list[Shot] = []
    attacks = attack_analysis(layout, collected=candidates)
    safety = best_safety(layout)
    rules = dict(
        **attacks,
        safety=safety,
        recommended=recommendation(attacks["choices"], safety, attacks.get("steadyAttack")),
    )
    # Keep a bounded set of results for replay and just the keys of the other strokes.
    verified = frozenset(
        stroke_key(shot.route.angle, shot.speed, shot.spin) for shot in candidates
    )
    return rules, coach_attacks(candidates, 6), verified


def analyze(layout: Layout):
    rules, _, _ = analyzed_shots(layout)
    return rules
