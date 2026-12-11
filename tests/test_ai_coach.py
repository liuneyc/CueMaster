import json
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from backend.app import (
    BREAK_RACK, PRESET, CoachBoard, chat_with_coach, select_coach_shot, table,
)
from backend.coach import (
    Change, ChatRequest, CoachModel, ModelUnavailable, candidates_for, get_context,
)
from backend.physics import Outcome, serialize_layout, simulate
from backend.planner import analyze, score


class AICoachTests(unittest.TestCase):
    def setUp(self):
        self.board = CoachBoard(balls=serialize_layout(PRESET))
        self.model = Mock(spec=CoachModel)
        self.configuration = patch("backend.app.configured_model", return_value=self.model)
        self.configuration.start()
        self.addCleanup(self.configuration.stop)

    def choose(self, accepted=True):
        def complete(_, payload, __):
            self.assertEqual(payload["balls"], self.board.model_dump()["balls"])
            self.assertEqual(payload["rules"], "nine_ball")
            self.assertLessEqual(len(payload["candidates"]), 54)
            self.assertEqual(set(payload["candidates"][0]), {
                "candidate_id", "first", "target", "pocket", "angle", "speed",
                "tipX", "tipY", "cut", "travel",
            })
            actions = candidates_for(PRESET)
            for candidate in payload["candidates"]:
                action = actions[candidate["candidate_id"]]
                checked = score(PRESET, *action)
                if bool(checked and checked.hits >= 2) == accepted:
                    return {"candidate_id": candidate["candidate_id"]}
            self.fail("The lesson must contain both usable and unusable test candidates")

        self.model.complete.side_effect = complete
        response = select_coach_shot(self.board)
        self.model.complete.side_effect = None
        return response

    def test_configuration_and_break_keep_the_existing_flow(self):
        with patch("backend.app.configured_model", return_value=None):
            self.assertFalse(table()["aiCoachEnabled"])
            with self.assertRaises(HTTPException) as error:
                select_coach_shot(self.board)
            self.assertEqual(error.exception.status_code, 503)
        self.assertTrue(table()["aiCoachEnabled"])
        with self.assertRaises(HTTPException) as error:
            select_coach_shot(CoachBoard(balls=serialize_layout(BREAK_RACK), practiceBreak=True))
        self.assertEqual(error.exception.status_code, 422)
        self.model.complete.assert_not_called()

    def test_selection_replays_and_supplies_actual_comparison_evidence(self):
        selected = self.choose()
        self.assertEqual(selected["source"], "ai")
        shot = selected["shot"]
        self.assertGreaterEqual(shot["hits"], 2)
        self.assertEqual(shot["first"], 8)
        context = get_context(selected["contextId"])
        self.assertEqual(context.layout, PRESET)
        self.assertIn("兼顾下一杆", context.alternatives)
        self.model.complete.return_value = {"reply": "根据复核结果解释。"}
        reply = chat_with_coach(ChatRequest(contextId=selected["contextId"]))
        self.assertEqual(reply["source"], "ai")
        facts = self.model.complete.call_args.args[1]["selected"]
        self.assertEqual(facts["hits"], shot["hits"])
        self.assertEqual(facts["next"]["hits"], shot["next"]["hits"])

        alternative = -0.55 if shot["spin"] != -0.55 else 0.5
        change = Change(tipY=alternative)
        comparison = chat_with_coach(ChatRequest(contextId=selected["contextId"], change=change))
        simulated = simulate(PRESET, shot["angle"], shot["speed"], alternative)
        self.assertEqual(comparison["comparison"]["replay"]["end"], simulated.replay()["end"])
        self.assertEqual(self.model.complete.call_args.args[1]["verifiedComparison"]["tipY"], alternative)
        self.assertIsInstance(comparison["comparison"]["replay"]["outcome"], Outcome)
        self.assertEqual(get_context(selected["contextId"]).layout, PRESET)

        self.model.complete.side_effect = [
            {"change": {"speed": 1.45}},
            {"reply": "这次只比较了速度。"},
        ]
        response = chat_with_coach(ChatRequest(
            contextId=selected["contextId"], message="改成 1.45 米每秒试试",
        ))
        self.assertEqual(response["comparison"]["speed"], 1.45)
        self.assertEqual(response["comparison"]["tipY"], shot["spin"])

    def test_invalid_id_timeout_and_failed_trial_fall_back(self):
        self.model.complete.return_value = {"candidate_id": "invented"}
        invalid = select_coach_shot(self.board)
        self.assertIn("编号", invalid["fallback"])

        self.model.complete.side_effect = ModelUnavailable
        timeout = select_coach_shot(self.board)
        self.assertIn("暂时不可用", timeout["fallback"])

        unverified = self.choose(accepted=False)
        self.assertIn("未通过", unverified["fallback"])
        for response in (invalid, timeout, unverified):
            self.assertEqual(response["source"], "rule")
            self.assertEqual(response["strategy"], analyze(PRESET)["recommended"])

    def test_expiry_and_unavailable_explanation(self):
        selected = self.choose()
        self.model.complete.side_effect = ModelUnavailable
        request = ChatRequest(contextId=selected["contextId"])
        reply = chat_with_coach(request)
        self.assertEqual(reply["source"], "rule")
        self.assertIn(str(selected["shot"]["hits"]) + "/", reply["reply"])
        with patch("backend.coach.monotonic", return_value=float("inf")):
            with self.assertRaises(HTTPException) as error:
                chat_with_coach(request)
            self.assertEqual(error.exception.status_code, 410)

    def test_chat_completions_transport_timeout_and_secret_header(self):
        model = CoachModel("https://example.invalid/v1/chat/completions", "qwen-test", "test-key")
        with patch("backend.coach.urlopen", side_effect=TimeoutError) as send:
            with self.assertRaises(ModelUnavailable):
                model.complete("系统指令", {"sample": "球形"}, 100)
        sent = send.call_args.args[0]
        self.assertEqual(sent.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(json.loads(sent.data)["model"], "qwen-test")
        self.assertEqual(send.call_args.kwargs["timeout"], 20)
