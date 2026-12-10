import unittest
from math import atan2, degrees, dist, nextafter

from fastapi import HTTPException
from pydantic import ValidationError

from backend.app import Board, Stroke, checked_layout, is_break_rack, plan, shoot, table


class BreakTests(unittest.TestCase):
    def setUp(self):
        self.table = table()
        self.balls = self.table["presets"]["break"]["balls"]
        self.defaults = plan(Board(balls=self.balls, practiceBreak=True))["breakStroke"]

    def hit(self, balls=None, practice=True, **changes):
        return shoot(
            Stroke(
                balls=balls or self.balls,
                practiceBreak=practice,
                **(self.defaults | changes)
            )
        )

    def test_presets_and_diamond(self):
        self.assertEqual(self.table["defaultPreset"], "break")
        self.assertEqual(set(self.table["presets"]), {"break", "lesson"})
        cue, *targets = self.balls
        columns = sorted(set(b["x"] for b in targets))
        rows = [[b for b in targets if b["x"] == x] for x in columns]
        self.assertEqual([len(row) for row in rows], [1, 2, 3, 2, 1])
        self.assertEqual(rows[0][0]["id"], 1)
        self.assertEqual(sorted(rows[2], key=lambda b: b["y"])[1]["id"], 9)
        self.assertLess(cue["x"], self.table["length"] / 4)
        self.assertTrue(is_break_rack(checked_layout(Board(balls=self.balls))))

    def test_all_counts_and_required_balls(self):
        for count in range(1, 10):
            balls = self.balls[:count] + [self.balls[9]]
            self.assertEqual(len(checked_layout(Board(balls=balls))), count + 1)
        for invalid in [self.balls[1:], self.balls[:-1]]:
            with self.assertRaises(HTTPException):
                plan(Board(balls=invalid))
        with self.assertRaises(ValidationError):
            Board(balls=self.balls + [self.balls[9]])

    def test_default_break_scatter_and_next_analysis(self):
        cue, one = self.balls[:2]
        angle = degrees(atan2(one["y"] - cue["y"], one["x"] - cue["x"])) % 360
        self.assertEqual(self.defaults, dict(angle=angle, speed=3.0, tipX=0, tipY=0))
        result = self.hit()
        self.assertEqual(
            (result["first"], result["potted"], result["outcome"], result["reason"]),
            (1, [], "continue", "开球未进，继续练习"),
        )
        for ball, end in zip(self.balls[1:], result["end"][1:], strict=True):
            self.assertGreater(dist((ball["x"], ball["y"]), (end["x"], end["y"])), 0.03)
        after = plan(Board(balls=result["end"], practiceBreak=True))
        self.assertNotIn("breakStroke", after)
        attack = after["choices"]["greedy"]
        replay = self.hit(
            result["end"],
            angle=attack["angle"],
            speed=attack["speed"],
            tipY=attack["spin"],
        )
        self.assertIn(replay["outcome"], ("continue", "clear", "early"))
        self.assertEqual(replay["pockets"][attack["target"]], attack["pocket"])

    def test_horizontal_break_parameters_are_accepted_by_shoot(self):
        aligned = [
            {**self.balls[0], "y": nextafter(self.balls[1]["y"], 1)}
        ] + self.balls[1:]
        stroke = plan(Board(balls=aligned, practiceBreak=True))["breakStroke"]
        self.assertEqual(self.hit(aligned, **stroke)["first"], 1)

    def test_only_verified_practice_break_may_continue_on_miss(self):
        self.assertEqual(self.hit(practice=False)["outcome"], "miss")
        moved_cue = [{**self.balls[0], "x": 0.35}] + self.balls[1:]
        self.assertIn("breakStroke", plan(Board(balls=moved_cue, practiceBreak=True)))
        for ball_id, x in [(0, 0.6), (8, 1.8)]:
            custom = [{**b, "x": x} if b["id"] == ball_id else b for b in self.balls]
            self.assertNotIn(
                "breakStroke", plan(Board(balls=custom, practiceBreak=True))
            )
            actual = self.hit(custom)
            self.assertEqual(
                actual["reason"], self.hit(custom, practice=False)["reason"]
            )
        cue = self.balls[0]
        x, y = self.table["pockets"]["rb"]
        scratch = self.hit(angle=degrees(atan2(y - cue["y"], x - cue["x"])) % 360)
        self.assertEqual((scratch["outcome"], scratch["reason"]), ("foul", "母球落袋"))
        self.assertEqual(self.hit(angle=180, speed=0.3)["outcome"], "foul")
