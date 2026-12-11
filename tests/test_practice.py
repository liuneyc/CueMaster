import unittest
from math import cos, dist, sin, tau

from backend.app import PRESET, Board, Stroke, checked_layout, shoot
from backend.physics import (
    LENGTH,
    WIDTH,
    RADIUS,
    Outcome,
    ball_in_hand,
    serialize_layout,
    simulate,
)
from backend.planner import OFFSETS, analyze, opponent_hits, recommendation

BLOCKED = ((0, 0.32, 0.5), (6, 0.54, 0.5), (7, 0.46, 0.5), (9, 0.62, 0.5))


class PracticeTests(unittest.TestCase):
    def test_precontact_rail_does_not_make_escape_legal(self):
        shot = simulate(BLOCKED, 283.1341183580627, 0.7, 0)
        self.assertEqual(
            (shot.cue_rails_before, shot.first, shot.rail_after), (1, 6, False)
        )
        self.assertEqual(shot.outcome, Outcome.FOUL)

    def test_safety_and_offensive_recommendations_reproduce(self):
        for layout, strategy in [
            (PRESET, "position"),
            (BLOCKED, "safety"),
        ]:
            plan = analyze(layout)
            self.assertEqual(plan["recommended"], strategy)
            s = plan["safety"]
            if layout == BLOCKED:
                self.assertEqual(s["cueRailsBefore"], 1)
            self.assertIsNone(s["pocket"])
            trials = [
                simulate(layout, s["angle"] + offset, s["speed"], s["spin"])
                for offset in OFFSETS
            ]
            self.assertEqual(s["hits"], sum(t.outcome == Outcome.MISS for t in trials))
            middle = trials[1]
            self.assertTrue(middle.rail_after)
            self.assertEqual(middle.cue_rails_before, s["cueRailsBefore"])
            self.assertEqual(s["opponentHits"], opponent_hits(middle.layout))
            actual = shoot(
                Stroke(
                    balls=serialize_layout(layout),
                    angle=s["angle"],
                    speed=s["speed"],
                    tipX=0,
                    tipY=s["spin"],
                )
            )
            for k in ("outcome", "first", "end", "tracks", "pockets"):
                self.assertEqual(actual[k], s[k])

    def test_automatic_selection_thresholds(self):
        safety = dict(hits=2, opponentHits=1)
        for g, p, guard, want in [
            (3, 3, safety, "position"),
            (3, 2, safety, "greedy"),
            (2, 2, safety, "safety"),
            (2, 1, dict(hits=1, opponentHits=0), "position"),
            (2, 2, dict(hits=3, opponentHits=2), "position"),
        ]:
            self.assertEqual(
                recommendation(
                    {"greedy": dict(hits=g), "position": dict(hits=p)}, guard
                ),
                want,
            )
        self.assertEqual(recommendation({}, safety), "safety")
        self.assertIsNone(recommendation({}, None))

    def test_automatic_prefers_two_playable_shots_except_for_a_stable_win(self):
        safety = dict(hits=3, opponentHits=0)
        steady = dict(hits=3, winHits=0)
        position = dict(hits=2, next=dict(hits=2))
        choices = {"greedy": steady, "position": position}
        self.assertEqual(recommendation(choices, safety, steady), "position")
        self.assertEqual(recommendation({**choices, "greedy": {**steady, "winHits": 3}}, safety), "greedy")

        position["next"] = dict(hits=1)
        self.assertEqual(recommendation(choices, safety), "greedy")
        choices["greedy"] = dict(hits=2, winHits=0)
        self.assertEqual(recommendation(choices, safety), "safety")

    def test_completely_surrounded_cue_has_no_invented_plan(self):
        ring = [
            (
                i + 2,
                0.5 + (2 * RADIUS + 0.001) * cos(i * tau / 6),
                0.5 + (2 * RADIUS + 0.001) * sin(i * tau / 6),
            )
            for i in range(6)
        ]
        layout = ((0, 0.5, 0.5), (1, 1.5, 0.75), *ring, (9, 1.3, 0.24))
        plan = analyze(layout)
        self.assertFalse(plan["choices"])
        self.assertIsNone(plan["safety"])
        self.assertIsNone(plan["recommended"])

    def test_foul_continuation_does_not_change_physical_endpoint(self):
        x, y = LENGTH * 0.75, WIDTH / 2
        for spin in (0, 0.5):
            layout = ((0, LENGTH / 2, 0.27), (8, x, y), (9, LENGTH / 2, 0.10))
            played = shoot(
                Stroke(
                    balls=serialize_layout(layout),
                    angle=270,
                    speed=1.55,
                    tipX=0,
                    tipY=spin,
                )
            )
            self.assertEqual(played["outcome"], "foul")
            self.assertIn(9, played["potted"])
            self.assertEqual(0 in played["potted"], spin != 0)
            self.assertNotIn(9, [b["id"] for b in played["end"]])
            free = checked_layout(Board(balls=played["ballInHand"]))
            self.assertEqual(free[1], (8, x, y))
            self.assertAlmostEqual(free[2][1], x + 2 * RADIUS, places=5)
            self.assertEqual(free[2][2], y)
        self.assertEqual(ball_in_hand(())[-1], (9, x, y))

    def test_nine_spots_headward_when_foot_side_is_occupied(self):
        spot = LENGTH * 0.75
        row = tuple((i + 1, spot + i * 0.095, WIDTH / 2) for i in range(6))
        restored = ball_in_hand(row)
        nine = restored[-1]
        self.assertAlmostEqual(nine[1], spot - 2 * RADIUS, places=5)
        self.assertTrue(all(dist(b[1:], nine[1:]) >= 2 * RADIUS for b in row))
