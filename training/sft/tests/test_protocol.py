from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from training.sft.protocol import (
    DataValidationError,
    find_forbidden_prompt_keys,
    normalize_candidates,
    parse_model_output,
    prepare_row,
    prompt_completion_from_item,
    read_jsonl,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[3]


def test_real_training_row_converts_and_answer_is_legal():
    row = read_jsonl(ROOT / "data" / "v2" / "sft" / "train.jsonl")[0]
    assert {"state_id", "episode_id", "step"} <= set(row)
    prepared = prepare_row(row)
    assert set(prepared) == {"prompt", "completion"}
    assert [message["role"] for message in prepared["prompt"]] == ["system", "user"]
    assert [message["role"] for message in prepared["completion"]] == ["assistant"]
    prompt, answer = prompt_completion_from_item(prepared)
    payload = json.loads(prompt[1]["content"])
    assert answer in {
        candidate["candidate_id"] for candidate in payload["candidates"]
    }
    assert not find_forbidden_prompt_keys(payload)


def test_model_output_is_strict_and_must_name_a_candidate():
    candidates = [{"candidate_id": "C000"}, {"candidate_id": "C001"}]
    assert parse_model_output('{"candidate_id":"C001"}', candidates) == (
        "C001",
        None,
    )
    assert parse_model_output('{"action_id":"C000"}', candidates) == (
        "C000",
        None,
    )
    fenced_id, fenced_error = parse_model_output(
        '```json\n{"candidate_id":"C001"}\n```',
        candidates,
    )
    assert fenced_id is None
    assert fenced_error.startswith("invalid_json:")
    assert parse_model_output('{"candidate_id":"C999"}', candidates) == (
        None,
        "unknown_candidate_id",
    )
    assert parse_model_output('{"candidate_id":"C000","x":1}', candidates)[0] is None


def test_future_result_field_is_rejected():
    row = read_jsonl(ROOT / "data" / "v2" / "sft" / "train.jsonl")[0]
    payload = json.loads(row["messages"][1]["content"])
    payload["action_outcomes"] = {}
    row["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
    with pytest.raises(DataValidationError, match="forbidden"):
        prepare_row(row)


def test_agent_candidate_bridge_preserves_action_id():
    candidates = normalize_candidates(
        [{"action_id": "A", "angle": 10}, {"candidate_id": "B", "angle": 20}]
    )
    assert [candidate["candidate_id"] for candidate in candidates] == ["A", "B"]
    assert candidates[0]["action_id"] == "A"


def test_prepared_manifest_counts_and_hashes_match_files():
    prepared = ROOT / "data" / "prepared"
    manifest = json.loads((prepared / "manifest.json").read_text("utf-8"))
    assert manifest["train"]["rows"] == 870
    assert manifest["validation"]["rows"] == 111
    assert manifest["train_validation_layout_overlap"] == 0
    assert manifest["train_validation_episode_overlap"] == 0
    assert manifest["source_metadata_in_prompt"] is False
    assert sha256_file(prepared / "train.jsonl") == manifest["train"]["output_sha256"]
    assert (
        sha256_file(prepared / "validation.jsonl")
        == manifest["validation"]["output_sha256"]
    )
    assert (prepared / "train_metadata.jsonl").is_file()
    assert (prepared / "validation_metadata.jsonl").is_file()


def test_all_yaml_configs_parse_and_keep_4096_formal_context():
    config_dir = ROOT / "training" / "sft"
    for name in (
        "config.yaml",
        "config-qlora-gpu.yaml",
    ):
        config = yaml.safe_load((config_dir / name).read_text("utf-8"))
        assert config["model"]["name_or_path"].startswith("Qwen/")
        assert config["training"]["max_length"] > 0
        if name in {"config.yaml", "config-qlora-gpu.yaml"}:
            assert config["training"]["max_length"] == 4096

