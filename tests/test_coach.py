import unittest
from math import dist
from unittest.mock import patch

from fastapi import HTTPException

from backend.app import PRESET, Board, Stroke, plan, shoot, table
from backend.physics import (
    DEFAULT_TABLE,
    POCKETS,
    POCKET_RADII,
    RADIUS,
    WIDTH,
    Outcome,
    judge,
    position,
    pt,
    release_frozen_balls,
    serialize_layout,
    simulate,
)
from backend.planner import analyze, next_shot, path_open, trial

# Ball centres read from the screenshot, mapped to the playing surface in metres.
SCREENSHOT_LAYOUT = (
    (0, 0.237571, 0.398405),
    (3, 0.595821, 0.674474),
    (4, 1.789628, 0.719944),
    (5, 1.923837, 0.922395),
    (6, 1.918425, 0.071454),
    (7, 1.411896, 0.572708),
    (8, 0.812287, 0.957039),
    (9, 1.840497, 0.761084),
)


def coach_stroke(layout, shot):
    return Stroke(
        balls=serialize_layout(layout),
        angle=shot["angle"],
        speed=shot["speed"],
        tipX=0,
        tipY=shot["spin"],
    )


class NineBallTests(unittest.TestCase):
    def test_pocket_window_finds_three_past_eight(self):
        layout = SCREENSHOT_LAYOUT
        three, eight = layout[1][1:], layout[-2][1:]
        self.assertFalse(path_open(three, POCKETS["rc"], [eight]))

        analysis = plan(Board(balls=serialize_layout(layout)))
        shot = analysis["choices"][analysis["recommended"]]
        actual = shoot(coach_stroke(layout, shot))
        self.assertEqual(
            (actual["first"], actual["pockets"], actual["outcome"]),
            (3, {3: "rc"}, Outcome.CONTINUE),
        )
        replay = simulate(layout, shot["angle"], shot["speed"], shot["spin"])
        for event in replay.shot.events:
            if event.event_type == pt.EventType.BALL_BALL:
                self.assertNotEqual(set(event.ids), {"3", "8"})
        entry_event = next(
            event for event in replay.shot.events
            if event.event_type == pt.EventType.BALL_POCKET
        )
        entry = actual["pocketEntries"][3]
        self.assertEqual(entry, shot["pocketEntries"][3])
        for coordinate, simulated in zip(entry, position(entry_event.get_ball("3").state)):
            self.assertAlmostEqual(coordinate, simulated, places=6)
        self.assertAlmostEqual(dist(entry, POCKETS["rc"]), POCKET_RADII["rc"], delta=1e-6)

    def test_frozen_and_near_rail_pots_are_replayable(self):
        for gap in (0.0, 0.001):
            with self.subTest(gap=gap):
                layout = ((0, 0.68, 0.86), (3, 0.38, WIDTH - RADIUS - gap), (9, 0.90, 0.40))
                shot = plan(Board(balls=serialize_layout(layout)))["choices"]["greedy"]
                actual = shoot(coach_stroke(layout, shot))
                self.assertEqual(
                    (actual["first"], actual["pockets"], actual["outcome"]),
                    (3, {3: "rb"}, Outcome.CONTINUE),
                )
                self.assertEqual(actual["tracks"], shot["tracks"])
                self.assertEqual(actual["pocketEntries"], shot["pocketEntries"])

    def test_rail_clearance_preserves_a_touching_neighbour(self):
        y = WIDTH - RADIUS
        layout = ((0, 0.68, 0.86), (3, 0.38, y), (9, 0.38, y - 2 * RADIUS))
        self.assertEqual(release_frozen_balls(layout), layout)

    def test_event_limit_discards_incomplete_shots(self):
        layout = SCREENSHOT_LAYOUT
        shot = {"angle": 37.1446, "speed": 1.55, "spin": -0.55}
        with patch("backend.physics.MAX_SIMULATION_EVENTS", 1):
            self.assertIsNone(trial(layout, shot["angle"], shot["speed"], shot["spin"]))
            with self.assertRaises(HTTPException) as error:
                shoot(coach_stroke(layout, shot))
        self.assertEqual(error.exception.status_code, 422)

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

    def test_combination_can_pot_a_ball_other_than_nine(self):
        layout = ((0, 0.84, 0.42), (2, 0.60, 0.30), (4, 0.36, 0.18), (9, 1.53, 0.70))
        shot = plan(Board(balls=serialize_layout(layout)))["combination"]
        self.assertEqual((shot["routeType"], shot["first"], shot["target"]), ("combination", 2, 4))
        actual = shoot(coach_stroke(layout, shot))
        self.assertEqual((actual["first"], actual["pockets"], actual["outcome"]), (2, {4: "lb"}, Outcome.CONTINUE))
        replay = simulate(layout, shot["angle"], shot["speed"], shot["spin"])
        self.assertIn(frozenset((2, 4)), replay.object_contacts)

    def test_bank_replays_a_single_object_cushion_contact_and_pots(self):
        layout = ((0, 0.39, 0.62), (9, 0.64, 0.46))
        shot = plan(Board(balls=serialize_layout(layout)))["bank"]
        self.assertEqual((shot["routeType"], shot["first"], shot["target"]), ("bank", 9, 9))
        actual = shoot(coach_stroke(layout, shot))
        self.assertEqual((actual["pockets"], actual["outcome"]), ({9: shot["pocket"]}, Outcome.CLEAR))
        replay = simulate(layout, shot["angle"], shot["speed"], shot["spin"])
        self.assertEqual(len(replay.object_banks[9]), 1)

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
            following = next_shot(end)
            next_line = s["next"]
            predicted_entry = following.result.pocket_entries[next_line["target"]]
            self.assertEqual(next_line["targetPath"][-1], predicted_entry)
            self.assertAlmostEqual(
                dist(predicted_entry, POCKETS[next_line["pocket"]]),
                POCKET_RADII[next_line["pocket"]],
                delta=1e-6,
            )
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
