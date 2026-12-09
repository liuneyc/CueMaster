import unittest
from math import dist

from fastapi import HTTPException

from backend.app import PRESET, Board, plan, table
from backend.physics import DEFAULT_TABLE, Outcome, judge, serialize_layout, simulate
from backend.planner import analyze


class NineBallTests(unittest.TestCase):
    def test_table_outline_matches_simulated_contacts(self):
        info = table()
        segments = DEFAULT_TABLE.cushion_segments
        rails = info["cushions"]
        lines, rounds = set(), set()
        for i, rail in enumerate(rails):
            a, b = rail["start"], rail["end"]
            lines.add(frozenset((a["nose"], b["nose"])))
            for jaw in (a, b):
                lines.add(frozenset((jaw["tip"], jaw["back"])))
                rounds.add((jaw["center"], jaw["radius"]))
                for endpoint in (jaw["tip"], jaw["nose"]):
                    self.assertAlmostEqual(dist(endpoint, jaw["center"]), jaw["radius"])
            pocket = rail["startPocket"]
            for mouth in (a, rails[i - 1]["end"]):
                self.assertEqual(
                    pocket,
                    min(
                        info["pockets"],
                        key=lambda k: dist(mouth["back"], info["pockets"][k]),
                    ),
                )
        self.assertEqual(
            lines,
            {
                frozenset((tuple(s.p1[1::-1]), tuple(s.p2[1::-1])))
                for s in segments.linear.values()
            },
        )
        self.assertEqual(
            rounds,
            {(tuple(s.center[1::-1]), s.radius) for s in segments.circular.values()},
        )
        self.assertCountEqual(
            [r["startPocket"] for r in rails], DEFAULT_TABLE.pockets.keys()
        )
        for k, p in DEFAULT_TABLE.pockets.items():
            self.assertEqual(info["pockets"][k], tuple(p.center[1::-1]))
            self.assertEqual(info["pocketRadii"][k], p.radius)

    def test_scratch_overrides_winning_nine(self):
        self.assertEqual(judge([0, 8, 9], 8, {0: "lc", 9: "rb"}, True)[0], Outcome.FOUL)

    def test_wrong_first_contact_overrides_win(self):
        self.assertEqual(judge([0, 8, 9], 9, {9: "rb"}, True)[0], Outcome.FOUL)

    def test_miss_and_no_rail(self):
        self.assertEqual(judge([0, 8, 9], 8, {}, True)[0], Outcome.MISS)
        self.assertEqual(judge([0, 8, 9], 8, {}, False)[0], Outcome.FOUL)
        self.assertEqual(judge([0, 8, 9], None, {}, True)[0], Outcome.FOUL)

    def test_headless_cushion_and_contact_events(self):
        shot = simulate(((0, 0.8, 0.3), (8, 0.8, 0.6), (9, 1.3, 0.8)), 90, 1.5, 0)
        self.assertEqual(shot.first, 8)
        self.assertTrue(shot.rail_after)

    def test_combination_early_win(self):
        p = ((0, 0.84, 0.42), (8, 0.6, 0.3), (9, 0.36, 0.18))
        for s in analyze(p)["choices"].values():
            self.assertEqual(
                (s["first"], s["target"], s["outcome"]), (8, 9, Outcome.EARLY)
            )
            self.assertIn(8, [b["id"] for b in s["end"]])

    def test_default_lesson_and_exact_replay_endpoint(self):
        a = analyze(PRESET)
        g, p = a["choices"]["greedy"], a["choices"]["position"]
        self.assertFalse(a["same"])
        self.assertEqual(g["pocket"], p["pocket"])
        self.assertGreater(
            dist(
                (g["end"][0]["x"], g["end"][0]["y"]),
                (p["end"][0]["x"], p["end"][0]["y"]),
            ),
            0.20,
        )
        self.assertLess(p["next"]["cut"], g["next"]["cut"])
        for k, s in a["choices"].items():
            self.assertEqual(s["potted"], [8])
            self.assertEqual(s["outcome"], Outcome.CONTINUE)
            for b in s["end"]:
                final = s["tracks"][b["id"]][-1]
                self.assertAlmostEqual(final[1], b["x"], places=5)
                self.assertAlmostEqual(final[2], b["y"], places=5)
            self.assertEqual(s["tracks"][8][-1][3], 1)
            end = tuple((b["id"], b["x"], b["y"]) for b in s["end"])
            self.assertEqual(analyze(end)["choices"][k]["outcome"], Outcome.CLEAR)

    def test_blocked_layout_has_no_invented_shot(self):
        blocked = ((0, 0.32, 0.50), (6, 0.54, 0.50), (7, 0.46, 0.50), (9, 0.62, 0.50))
        self.assertEqual(analyze(blocked)["choices"], {})

    def test_api_rejects_overlaps_and_duplicate_numbers(self):
        for invalid in [
            ((0, 0.3, 0.3), (8, 0.31, 0.31), (9, 0.6, 0.6)),
            ((0, 0.3, 0.3), (9, 0.6, 0.6), (9, 0.8, 0.8)),
        ]:
            with self.assertRaises(HTTPException):
                plan(Board(balls=serialize_layout(invalid)))


if __name__ == "__main__":
    unittest.main()
