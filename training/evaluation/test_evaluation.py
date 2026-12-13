"""Unit and real-Pooltool integration tests for training/common and training/evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from backend.app import PRESET
from backend.physics import Outcome, serialize_layout
from training.common import (
    LEAKAGE_FIELDS,
    EpisodeSpec,
    RewardWeights,
    build_messages,
    build_sft_example,
    compute_reward,
    generate_candidates,
    generate_random_layout,
    load_test_episodes,
    parse_action_response,
    save_jsonl,
    simulate_candidate,
    validate_balls,
    validate_dataset_record,
)
from training.evaluation import (
    BaseQwenAgent,
    GRPOAgent,
    GreedyAgent,
    MockFirstAgent,
    MockRandomAgent,
    QwenInferenceConfig,
    SFTAgent,
    run_benchmark,
    run_episode,
)


class CommonProtocolTests(unittest.TestCase):
    def test_validate_balls_and_dataset_record(self):
        balls = serialize_layout(PRESET)
        self.assertEqual(validate_balls(balls), [])

        cands = generate_candidates(balls, mode="coach_capped", max_routes=2, max_candidates=18)
        self.assertGreater(len(cands), 0)
        self.assertLessEqual(len(cands), 18)

        # Deterministic shuffling check
        cands2 = generate_candidates(balls, mode="coach_capped", max_routes=2, max_candidates=18)
        self.assertEqual(cands, cands2)

        # coach_full matches backend/coach.py 54 candidates
        full_cands = generate_candidates(balls, mode="coach_full", max_candidates=None)
        self.assertEqual(len(full_cands), 54)

        record = {
            "state_id": "state_000001",
            "episode_id": "game_000001",
            "balls": balls,
            "candidates": cands,
            "best_action_id": cands[0]["action_id"],
            "action_outcomes": {
                c["action_id"]: {"total_potted": 1, "clear": False, "fouls": 0}
                for c in cands
            },
        }
        self.assertEqual(validate_dataset_record(record), [])

        # Leakage field embedded inside candidate must fail validation
        bad_record = dict(record)
        bad_cands = [dict(cands[0], reward=5.0), *cands[1:]]
        bad_record["candidates"] = bad_cands
        errs = validate_dataset_record(bad_record)
        self.assertTrue(any("leakage" in e.lower() for e in errs))

    def test_prompt_zero_leakage_and_sft_format(self):
        balls = serialize_layout(PRESET)
        cands = generate_candidates(balls)
        # Even if caller passes extra unexpected keys, prompt sanitizer must strip them.
        polluted = [dict(c, best_action_id="C000", action_outcomes={"x": 1}, reward=9.0) for c in cands]
        example = build_sft_example(balls, polluted, cands[0]["action_id"])
        user_payload = json.loads(example["prompt"][1]["content"])
        for c in user_payload["candidates"]:
            self.assertFalse(LEAKAGE_FIELDS.intersection(c.keys()))
        self.assertEqual(
            json.loads(example["completion"][0]["content"]),
            {"action_id": cands[0]["action_id"]},
        )

    def test_parse_action_response_edges(self):
        valid = {"C000", "C001", "C002"}

        ok = parse_action_response('{"action_id":"C001"}', valid)
        self.assertTrue(ok.is_valid and ok.strict_json and ok.action_id == "C001")

        # Compatible alias candidate_id (backend/coach.py)
        alias = parse_action_response('{"candidate_id": "C002"}', valid)
        self.assertTrue(alias.is_valid and alias.action_id == "C002" and alias.parsed_key == "candidate_id")

        # Fenced JSON accepted by default, rejected when require_strict_json=True
        fenced = parse_action_response("```json\n{\"action_id\": \"C000\"}\n```", valid)
        self.assertTrue(fenced.is_valid and not fenced.strict_json)
        fenced_strict = parse_action_response(
            "```json\n{\"action_id\": \"C000\"}\n```", valid, require_strict_json=True
        )
        self.assertFalse(fenced_strict.is_valid)

        # Unknown ID and malformed JSON must NEVER silently fall back
        unknown = parse_action_response('{"action_id":"C999"}', valid)
        self.assertFalse(unknown.is_valid)
        self.assertEqual(unknown.error, "unknown_action_id")

        malformed = parse_action_response("I choose C001 because it is easy.", valid)
        self.assertFalse(malformed.is_valid)
        self.assertEqual(malformed.error, "invalid_json")

    def test_compute_reward_formula(self):
        w = RewardWeights()
        self.assertAlmostEqual(compute_reward({"total_potted": 3, "clear": True, "fouls": 0}, w), 8.0)
        self.assertAlmostEqual(compute_reward({"total_potted": 0, "clear": False, "fouls": 1}, w), -3.0)
        self.assertAlmostEqual(w.invalid_output_penalty, -5.0)

    def test_load_test_episodes_deduplicates_initial_state(self):
        balls_step0 = serialize_layout(PRESET)
        balls_step1 = [{"id": 0, "x": 0.6, "y": 0.5}, {"id": 9, "x": 0.9, "y": 0.7}]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.jsonl"
            save_jsonl(
                p,
                [
                    {"state_id": "s2", "episode_id": "ep_1", "step_index": 1, "balls": balls_step1},
                    {"state_id": "s1", "episode_id": "ep_1", "step_index": 0, "balls": balls_step0},
                ],
            )
            eps = load_test_episodes(p)
            self.assertEqual(len(eps), 1)
            self.assertEqual(eps[0].episode_id, "ep_1")
            self.assertEqual(eps[0].num_object_balls, 2)


class RealPhysicsEvaluationTests(unittest.TestCase):
    def test_greedy_agent_plays_preset_in_real_physics(self):
        episode = EpisodeSpec(episode_id="preset_8_9", balls=serialize_layout(PRESET))
        agent = GreedyAgent(use_offset_stability=True)
        res = run_episode(agent, episode, candidate_mode="coach_capped", max_routes=2, max_candidates=18)
        self.assertEqual(res.strategy, "greedy")
        self.assertEqual(res.invalid_outputs, 0)
        self.assertGreaterEqual(res.shots_executed, 1)
        self.assertGreaterEqual(res.consecutive_legal_pots, 1)
        self.assertIn(res.termination_reason, ("clear", "early", "miss", "foul", "no_candidates"))
        # On the PRESET 8->9 lesson, Greedy should pot 8 and clear 9 cleanly.
        self.assertTrue(res.cleared, f"Expected Greedy to clear PRESET, got {res.termination_reason}")
        self.assertEqual(res.consecutive_legal_pots, 2)

    def test_qwen_agents_share_prompt_and_handle_invalid_output_without_retry(self):
        balls = serialize_layout(PRESET)
        cands = generate_candidates(balls)
        valid_id = cands[0]["action_id"]

        def fake_urlopen(req, timeout=30.0):
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["temperature"], 0.0)
            self.assertEqual(len(body["messages"]), 2)
            resp = MagicMock()
            resp.__enter__.return_value = resp
            resp.read.return_value = json.dumps(
                {"choices": [{"message": {"content": json.dumps({"action_id": valid_id})}}]}
            ).encode("utf-8")
            return resp

        cfg = QwenInferenceConfig(
            backend="openai_api",
            model_name_or_path="Qwen2.5-1.5B-Instruct",
            api_base_url="http://127.0.0.1:9999/v1",
            api_key="dummy-key",
        )
        base_agent = BaseQwenAgent(cfg)
        sft_agent = SFTAgent(cfg)
        grpo_agent = GRPOAgent(cfg)

        with patch("training.evaluation.agents.urlopen", side_effect=fake_urlopen) as mock_http:
            self.assertEqual(base_agent.select_action(balls, cands), valid_id)
            self.assertEqual(sft_agent.select_action(balls, cands), valid_id)
            self.assertEqual(grpo_agent.select_action(balls, cands), valid_id)
            # Confirm identical prompts sent by all three Qwen strategies
            sent_messages = [
                json.loads(call.args[0].data.decode("utf-8"))["messages"]
                for call in mock_http.call_args_list
            ]
            self.assertEqual(sent_messages[0], sent_messages[1])
            self.assertEqual(sent_messages[1], sent_messages[2])

        # Invalid output must immediately end the episode with NO silent retry
        def fake_bad_urlopen(req, timeout=30.0):
            resp = MagicMock()
            resp.__enter__.return_value = resp
            resp.read.return_value = json.dumps(
                {"choices": [{"message": {"content": '{"action_id":"DOES_NOT_EXIST"}'}}]}
            ).encode("utf-8")
            return resp

        with patch("training.evaluation.agents.urlopen", side_effect=fake_bad_urlopen) as mock_bad:
            ep_res = run_episode(base_agent, EpisodeSpec("preset_bad", balls))
            self.assertEqual(mock_bad.call_count, 1)
            self.assertEqual(ep_res.termination_reason, "invalid_output")
            self.assertEqual(ep_res.decisions_made, 1)
            self.assertEqual(ep_res.valid_outputs, 0)
            self.assertEqual(ep_res.invalid_outputs, 1)
            self.assertEqual(ep_res.shots_executed, 0)

    def test_run_benchmark_outputs_and_resume(self):
        rng = Random(123)
        episodes = [
            EpisodeSpec(episode_id="ep_2b", balls=serialize_layout(PRESET), num_object_balls=2),
            EpisodeSpec(
                episode_id="ep_3b",
                balls=generate_random_layout(3, rng),
                num_object_balls=3,
            ),
        ]
        agents = [GreedyAgent(use_offset_stability=False), MockFirstAgent()]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run1"
            summary1 = run_benchmark(agents, episodes, out_dir, resume=False)
            self.assertTrue((out_dir / "benchmark.csv").exists())
            self.assertTrue((out_dir / "shots.jsonl").exists())
            self.assertTrue((out_dir / "summary.csv").exists())
            self.assertTrue((out_dir / "summary.json").exists())
            self.assertTrue((out_dir / "report_table.md").exists())
            self.assertEqual(len(summary1["strategies"]), 2)

            # Re-running with resume=True must reuse checkpoints without duplicating rows
            summary2 = run_benchmark(agents, episodes, out_dir, resume=True)
            for s1, s2 in zip(summary1["strategies"], summary2["strategies"]):
                self.assertEqual(s1["episodes"], s2["episodes"])
                self.assertEqual(s1["clearance_rate"], s2["clearance_rate"])

    def test_v2_test_set_and_prompt_alignment(self):
        v2_test = Path("data/v2/sft/test.jsonl")
        if not v2_test.exists():
            self.skipTest("data/v2/sft/test.jsonl not present")
        episodes = load_test_episodes(v2_test)
        self.assertEqual(len(episodes), 38)
        balls = episodes[0].balls
        cands = generate_candidates(balls)
        msgs = build_messages(balls, cands, prompt_style="v2")
        grpo_tpl_path = Path("training/grpo/results/selected/grpo_adapter/prompt_template.json")
        if grpo_tpl_path.exists():
            tpl = json.loads(grpo_tpl_path.read_text(encoding="utf-8"))
            self.assertEqual(msgs[0]["content"], tpl["system"])
        payload = json.loads(msgs[1]["content"])
        self.assertEqual(
            set(payload.keys()),
            {"schema", "rules", "objective", "table", "balls", "candidates"},
        )
        self.assertEqual(payload["schema"], "cuemaster-data-v2")
        self.assertIn("candidate_id", payload["candidates"][0])


if __name__ == "__main__":
    unittest.main()
