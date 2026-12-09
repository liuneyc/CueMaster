import unittest
from math import dist

from fastapi import HTTPException
from pydantic import ValidationError

from backend.app import PRESET, Stroke, shoot
from backend.physics import serialize_layout
from backend.planner import analyze


def stroke(layout, angle, speed=1.55, tip_x=0, tip_y=0):
    return Stroke(
        balls=serialize_layout(layout), angle=angle, speed=speed, tipX=tip_x, tipY=tip_y
    )


class PlayerTests(unittest.TestCase):
    def test_coach_parameters_reproduce_each_rollout(self):
        for name, coach in analyze(PRESET)["choices"].items():
            with self.subTest(name=name):
                inputs = stroke(
                    PRESET, coach["angle"], coach["speed"], tip_y=coach["spin"]
                )
                actual = shoot(inputs)
                for key in ("first", "pockets", "outcome", "duration", "end", "tracks"):
                    self.assertEqual(actual[key], coach[key])

    def test_misses_and_fouls_have_playable_results(self):
        cases = [
            (PRESET, 0, 0.3, None, "foul", {}),
            (((0, 0.8, 0.5), (8, 1.5, 0.7), (9, 1.02, 0.5)), 0, 1.0, 9, "foul", {}),
            (
                ((0, 0.9906, 0.15), (8, 1.4, 0.4), (9, 0.4, 0.4)),
                270,
                1.2,
                None,
                "foul",
                {0: "lc"},
            ),
            (((0, 0.3, 0.36), (8, 0.7, 0.36), (9, 0.32, 0.75)), 0, 1.5, 8, "miss", {}),
        ]
        for layout, angle, speed, first, outcome, pockets in cases:
            with self.subTest(layout=layout):
                result = shoot(stroke(layout, angle, speed))
                self.assertEqual(
                    (result["first"], result["outcome"], result["pockets"]),
                    (first, outcome, pockets),
                )
                self.assertGreater(result["duration"], 0)
                self.assertEqual(set(result["tracks"]), {b[0] for b in layout})
                for number, frames in result["tracks"].items():
                    self.assertEqual(frames[-1][-1], int(number in pockets))

    def test_left_and_right_offsets_change_the_actual_rollout(self):
        left = shoot(stroke(PRESET, 0, 1.55, -0.45, 0.15))
        right = shoot(stroke(PRESET, 0, 1.55, 0.45, 0.15))
        self.assertNotEqual(left["tracks"][0], right["tracks"][0])
        self.assertGreater(
            dist(left["tracks"][0][-1][1:3], right["tracks"][0][-1][1:3]), 0.025
        )

    def test_parameter_limits_and_shared_layout_validation(self):
        for angle, speed in [
            (-0.1, 1.0),
            (360.0, 1.0),
            (float("nan"), 1.0),
            (0, 0.049),
            (0, 7.001),
        ]:
            with self.assertRaises(ValidationError):
                stroke(PRESET, angle, speed)
        with self.assertRaises(HTTPException):
            shoot(stroke(PRESET, 0, tip_x=0.6, tip_y=0.6))
        with self.assertRaises(HTTPException):
            shoot(stroke(((0, 0.3, 0.3), (9, 0.3, 0.3)), 0))
        for angle, speed, tip in [(0, 0.05, -0.75), (359.9, 7.0, 0.75)]:
            self.assertIn("end", shoot(stroke(PRESET, angle, speed, tip)))
