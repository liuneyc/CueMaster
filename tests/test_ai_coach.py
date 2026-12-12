from dataclasses import replace
from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from backend.app import (
    BREAK_RACK, PRESET, CoachBoard, chat_with_coach, select_coach_shot, table,
)
from backend.coach import (
    Change, ChatRequest, CoachModel, ModelUnavailable, candidates_for, compare, get_context,
    verified_coach_options,
)
from backend.physics import LENGTH, Outcome, serialize_layout, simulate
from backend.planner import score, trial
from test_practice import BLOCKED


class AICoachTests(unittest.TestCase):
    def setUp(self):
        self.board = CoachBoard(balls=serialize_layout(PRESET))
        self.model = Mock(spec=CoachModel)
        self.configuration = patch("backend.app.configured_model", return_value=self.model)
        self.configuration.start()
        self.addCleanup(self.configuration.stop)

    def choose(self):
        def complete(_, payload, max_tokens, *, timeout):
            self.assertEqual(max_tokens, 12_800)
            self.assertEqual(timeout, 60)
            self.assertEqual(payload["balls"], self.board.model_dump()["balls"])
            self.assertEqual(payload["rules"], "nine_ball")
            self.assertEqual(payload["trials"], 3)
            candidates = payload["candidates"]
            self.assertGreater(len(candidates), 1)
            self.assertLessEqual(len(candidates), 6)
            self.assertTrue(any(shot["hits"] == 1 for shot in candidates))
            self.assertTrue(any(shot.get("opponentHits") == 0 for shot in candidates))
            self.assertTrue(any(shot["next"] and shot["cueStop"] for shot in candidates))
            for candidate in candidates:
                self.assertNotIn("tracks", candidate)
                self.assertGreaterEqual(candidate["hits"], 1)
            return {"candidate_id": candidates[0]["candidate_id"]}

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
        self.assertEqual(
            shot["tracks"],
            simulate(PRESET, shot["angle"], shot["speed"], shot["spin"]).replay()["tracks"],
        )
        context = get_context(selected["contextId"])
        self.assertEqual(context.layout, PRESET)
        self.assertIn("兼顾下一杆", context.alternatives)
        self.model.complete.return_value = {"reply": "根据复核结果解释。"}
        reply = chat_with_coach(ChatRequest(contextId=selected["contextId"]))
        self.assertEqual(reply["source"], "ai")
        payload = self.model.complete.call_args.args[1]
        facts = payload["selected"]
        self.assertEqual(facts["next"]["first"], shot["next"]["first"])
        self.assertEqual(list(payload["ballPositions"][0]), ["ball", "area"])
        self.assertIsInstance(facts["cueStop"], str)
        self.assertNotIn("hits", facts)
        self.assertNotIn("speed", facts)
        self.assertNotIn("measurements", payload)

        chat_with_coach(ChatRequest(contextId=selected["contextId"], message="出杆速度是多少？"))
        precise = self.model.complete.call_args.args[1]["measurements"]
        self.assertEqual(precise["speed"], shot["speed"])

        alternative = -0.55 if shot["spin"] != -0.55 else 0.5
        change = Change(tipY=alternative)
        comparison = chat_with_coach(ChatRequest(contextId=selected["contextId"], change=change))
        simulated = simulate(PRESET, shot["angle"], shot["speed"], alternative)
        self.assertEqual(comparison["comparison"]["replay"]["end"], simulated.replay()["end"])
        reported = self.model.complete.call_args.args[1]["verifiedComparison"]
        self.assertEqual(reported["spin"], "低杆" if alternative < 0 else "高杆")
        self.assertNotIn("hits", reported)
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
        self.assertIn("strengthChange", self.model.complete.call_args.args[1]["verifiedComparison"])

    def test_invalid_id_and_model_failures_use_a_verified_fallback(self):
        self.model.complete.return_value = {"candidate_id": "invented"}
        invalid = select_coach_shot(self.board)
        self.assertIn("编号", invalid["fallback"])

        self.model.complete.side_effect = ModelUnavailable("timeout")
        timeout = select_coach_shot(self.board)
        self.assertIn("超时", timeout["fallback"])

        self.model.complete.side_effect = ModelUnavailable("truncated")
        truncated = select_coach_shot(self.board)
        self.assertIn("长度上限", truncated["fallback"])

        for response in (invalid, timeout, truncated):
            self.assertEqual(response["source"], "rule")
            self.assertIs(response["shot"], verified_coach_options(PRESET)[0])

    def test_empty_shortlist_has_no_shot_or_model_request(self):
        with patch("backend.coach.verified_coach_options", return_value=()):
            response = select_coach_shot(self.board)
        self.assertIsNone(response["contextId"])
        self.assertIsNone(response["shot"])
        self.assertIn("没有通过试打", response["fallback"])
        self.model.complete.assert_not_called()

    def test_only_verified_safety_is_used_without_asking_the_model(self):
        response = select_coach_shot(CoachBoard(balls=serialize_layout(BLOCKED)))
        self.assertEqual(response["source"], "rule")
        self.assertEqual(response["strategy"], "safety")
        self.assertIn("只有这一杆", response["fallback"])
        self.assertEqual(response["shot"]["outcome"], Outcome.MISS)
        self.assertGreaterEqual(response["shot"]["hits"], 2)
        self.assertLessEqual(response["shot"]["opponentHits"], 1)
        self.model.complete.assert_not_called()

    def test_repeated_selection_reuses_verified_trials_and_replay(self):
        options = verified_coach_options(PRESET)
        self.model.complete.return_value = {"candidate_id": "C001"}
        with patch("backend.coach.score", side_effect=AssertionError("repeated trial")):
            for _ in range(2):
                response = select_coach_shot(self.board)
                self.assertEqual(response["source"], "ai")
                self.assertIs(response["shot"], options[1])

    def test_successful_offset_is_recentered_and_sent_as_a_one_hit_option(self):
        raw = {
            key: action for key, action in candidates_for(PRESET).items()
            if round(action[0].angle, 3) == 290.799 and action[2] == 0.5
            and action[1] in (1.05, 1.55)
        }
        self.assertEqual(len(raw), 2)
        for action in raw.values():
            self.assertIsNone(score(PRESET, *action))

        verified_coach_options.cache_clear()
        self.addCleanup(verified_coach_options.cache_clear)
        with (
            patch("backend.coach.analyzed_shots", return_value=({"safety": None}, (), ())),
            patch("backend.coach.candidates_for", return_value=raw),
            patch("backend.coach.trial", wraps=trial) as rollouts,
        ):
            options = verified_coach_options(PRESET)
        self.assertEqual(len(options), 2)
        called = [call.args for call in rollouts.call_args_list]
        self.assertEqual(len(called), len(set(called)))
        checked = {speed: route for route, speed, _ in raw.values()}
        for shot in options:
            original = checked[shot["speed"]]
            self.assertAlmostEqual(shot["angle"], original.angle - 0.65)
            route = replace(original, angle=shot["angle"])
            expected = score(PRESET, route, shot["speed"], shot["spin"])
            self.assertEqual(shot["hits"], expected.hits)
            self.assertEqual(shot["hits"], 1)
            self.assertEqual(shot["tracks"], expected.result.replay()["tracks"])

        def choose_offset(_, payload, max_tokens, *, timeout):
            self.assertEqual([shot["hits"] for shot in payload["candidates"]], [1, 1])
            self.assertEqual(payload["candidates"][0]["angle"], options[0]["angle"])
            return {"candidate_id": "C000"}

        self.model.complete.side_effect = choose_offset
        response = select_coach_shot(self.board)
        self.assertEqual(response["source"], "ai")
        self.assertIs(response["shot"], options[0])

    def test_expiry_and_unavailable_explanation(self):
        selected = self.choose()
        self.model.complete.side_effect = ModelUnavailable
        request = ChatRequest(contextId=selected["contextId"])
        reply = chat_with_coach(request)
        self.assertEqual(reply["source"], "rule")
        self.assertIn("母球", reply["reply"])
        self.assertNotIn(str(selected["shot"]["hits"]) + "/", reply["reply"])
        with patch("backend.coach.monotonic", return_value=float("inf")):
            with self.assertRaises(HTTPException) as error:
                chat_with_coach(request)
            self.assertEqual(error.exception.status_code, 410)

    def test_defense_coaching_uses_the_available_ball_and_avoids_log_style(self):
        selected = select_coach_shot(CoachBoard(balls=serialize_layout(BLOCKED), strategy="safety"))
        self.model.complete.return_value = {
            "reply": "现有复核数据表明，试打记录为3次命中，母球停在(1.737,0.305)。"
        }
        reply = chat_with_coach(ChatRequest(
            contextId=selected["contextId"], message="那你觉得有进攻思路吗",
        ))
        payload = self.model.complete.call_args.args[1]
        self.assertTrue(payload["selected"]["defense"])
        self.assertTrue(payload["selected"]["cueBanksFirst"])
        self.assertNotIn("防守", payload["alternatives"])
        self.assertEqual(reply["source"], "rule")
        self.assertIn("6 号", reply["reply"])
        self.assertNotIn("复核数据", reply["reply"])
        self.assertNotIn("1.737", reply["reply"])

        self.model.complete.return_value = {"reply": "先看看 6 号能不能直达袋口，找到方向再考虑薄切。"}
        reply = chat_with_coach(ChatRequest(contextId=selected["contextId"], message="有进攻思路吗？"))
        self.assertEqual(reply["source"], "ai")
        self.assertIn("直达袋口", reply["reply"])

    def test_coach_sends_follow_ups_as_chat_turns_with_separate_table_context(self):
        model = CoachModel("https://example.invalid/v1/chat/completions", "qwen-test", "")
        response = BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps({"reply": "test"})}}]}).encode())
        history = [
            {"role": "assistant", "content": "先打一杆防守。"},
            {"role": "user", "content": "我想试一试进攻。"},
            {"role": "assistant", "content": "先看看最低号球通哪个袋。"},
        ]
        with patch("backend.coach.urlopen", return_value=response) as send:
            model.complete("球桌旁的教练", {"question": "如果翻袋呢？", "ballPositions": []}, 200, history=history)
        messages = json.loads(send.call_args.args[0].data)["messages"]
        self.assertEqual([item["role"] for item in messages], [
            "system", "user", "assistant", "user", "assistant", "user",
        ])
        self.assertEqual(messages[3]["content"], history[1]["content"])
        self.assertTrue(messages[-1]["content"].startswith("如果翻袋呢？"))
        self.assertIn("ballPositions", messages[-1]["content"])

    def test_right_rail_question_checks_physics_and_keeps_it_for_rod_changes(self):
        # The lesson has a verified left kick, so its mirror has a right kick.
        layout = tuple((n, LENGTH - x, y) for n, x, y in PRESET)
        selected = select_coach_shot(CoachBoard(balls=serialize_layout(layout), strategy="auto"))
        query = ChatRequest(
            contextId=selected["contextId"], message="那我们用右边的一库去接可以吗",
        )
        response = chat_with_coach(query)
        preview = response["comparison"]
        self.assertEqual(preview["cueRail"], "right")
        self.assertEqual(preview["replay"]["cueRail"], "right")
        self.assertEqual(preview["replay"]["first"], 8)
        self.assertNotEqual(preview["replay"]["outcome"], Outcome.FOUL)
        self.assertIn("右库", response["reply"])
        reference = get_context(selected["contextId"]).rail_check.shot
        self.assertEqual(reference["angle"], preview["angle"])

        for spin in (0.5, -0.55, 0.0):
            amended = chat_with_coach(ChatRequest(contextId=selected["contextId"], change=Change(tipY=spin)))
            actual = simulate(layout, reference["angle"], reference["speed"], spin)
            self.assertEqual(amended["comparison"]["replay"], actual.replay())
            self.assertEqual(amended["comparison"]["tipY"], spin)
            self.assertIn("右库", amended["reply"])
        self.model.complete.assert_not_called()

    def test_unverified_requested_rail_is_not_replaced_by_the_original_route(self):
        selected = select_coach_shot(CoachBoard(balls=serialize_layout(PRESET), strategy="auto"))
        question = "能不能从右边一库去解？"
        with patch("backend.coach.one_rail_escape", return_value=None) as find:
            result = chat_with_coach(ChatRequest(contextId=selected["contextId"], message=question))
            self.assertIn("暂时没找到", result["reply"])
            self.assertIsNone(result["comparison"])
            chat_with_coach(ChatRequest(contextId=selected["contextId"], change=Change(tipY=-0.55)))
        self.assertEqual(find.call_args.args[1:3], ("right", -0.55))
        self.model.complete.assert_not_called()

    def test_plain_model_replies_work_for_chat_only(self):
        model = CoachModel("https://example.invalid/v1/chat/completions", "qwen-test", "")
        reply = "你好，我是 CueMaster 的九球教练。"
        data = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}).encode()
        with patch("backend.coach.urlopen", side_effect=lambda *args, **kwargs: BytesIO(data)):
            self.assertEqual(
                model.complete("教练", {"question": "你是谁？"}, 200, history=[]),
                {"reply": reply},
            )
            with self.assertRaises(ModelUnavailable) as error:
                model.complete("选杆", {"candidates": []}, 200)
            self.assertEqual(error.exception.reason, "invalid_response")

    def test_thinking_and_truncated_output_are_not_displayed(self):
        model = CoachModel("https://example.invalid/v1/chat/completions", "qwen-test", "")
        reply = "你好，可以一起练练走位。"
        data = json.dumps({"choices": [{"finish_reason": "stop", "message": {
            "content": [{"type": "text", "text": "<think>内部内容</think>" + reply}],
        }}]}).encode()
        with patch("backend.coach.urlopen", return_value=BytesIO(data)):
            self.assertEqual(
                model.complete("教练", {"question": "你好"}, 200, history=[]),
                {"reply": reply},
            )
        data = json.dumps({"choices": [{"finish_reason": "length", "message": {
            "content": "", "reasoning_content": "内部内容",
        }}]}).encode()
        with patch("backend.coach.urlopen", return_value=BytesIO(data)):
            with self.assertRaises(ModelUnavailable) as error:
                model.complete("教练", {"question": "你好"}, 200, history=[])
            self.assertEqual(error.exception.reason, "truncated")

    def test_truncated_chat_retries_at_the_configured_limit(self):
        selected = select_coach_shot(CoachBoard(balls=serialize_layout(PRESET), strategy="auto"))
        self.model.complete.side_effect = [
            ModelUnavailable("truncated"), {"reply": "这条三库路线还需要试打。"},
        ]
        result = chat_with_coach(ChatRequest(
            contextId=selected["contextId"], message="那我能不能大力高杆，然后走三库",
        ))
        self.assertEqual(result["source"], "ai")
        self.assertIn("三库", result["reply"])
        initial, retry = self.model.complete.call_args_list
        self.assertEqual((initial.args[2], retry.args[2]), (12_800, 12_800))
        self.assertEqual(initial.args[1], retry.args[1])
        self.assertEqual(initial.kwargs["history"], retry.kwargs["history"])

    def test_retrying_truncated_comparison_does_not_repeat_the_simulation(self):
        selected = self.choose()
        self.model.complete.reset_mock()
        request = ChatRequest(
            contextId=selected["contextId"], change=Change(tipY=0.5),
        )
        self.model.complete.side_effect = [
            ModelUnavailable("truncated"), {"reply": "看回放里的母球停点。"},
        ]
        with patch("backend.coach.compare", wraps=compare) as simulate_comparison:
            result = chat_with_coach(request)
        self.assertEqual(simulate_comparison.call_count, 1)
        self.assertEqual(self.model.complete.call_count, 2)
        self.assertEqual(result["source"], "ai")
        self.assertIsNotNone(result["comparison"])

    def test_failed_chat_does_not_repeat_the_shot_explanation(self):
        selected = select_coach_shot(CoachBoard(balls=serialize_layout(BLOCKED), strategy="safety"))
        self.model.complete.side_effect = ModelUnavailable("timeout")
        replies = {
            question: chat_with_coach(ChatRequest(contextId=selected["contextId"], message=question))
            for question in ("", "你好", "你是谁", "怎么握杆比较稳？")
        }
        self.assertIn("防一杆", replies[""]["reply"])
        self.assertIn("你好", replies["你好"]["reply"])
        self.assertIn("我是 CueMaster", replies["你是谁"]["reply"])
        self.assertEqual(replies["怎么握杆比较稳？"]["reply"], "")
        for question, answer in replies.items():
            self.assertIn("超时", answer["notice"])
            if question:
                self.assertNotIn("防一杆", answer["reply"])

    def test_chat_completions_transport_timeout_and_secret_header(self):
        model = CoachModel("https://example.invalid/v1/chat/completions", "qwen-test", "test-key")
        with patch("backend.coach.urlopen", side_effect=TimeoutError) as send:
            with self.assertRaises(ModelUnavailable):
                model.complete("系统指令", {"sample": "球形"}, 100)
        sent = send.call_args.args[0]
        self.assertEqual(sent.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(json.loads(sent.data)["model"], "qwen-test")
        self.assertEqual(send.call_args.kwargs["timeout"], 20)
