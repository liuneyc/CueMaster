"""CueMaster v2 protocol: preserve SFT prompts and look up actual simulation returns."""

import hashlib
import json
import math
import statistics
from pathlib import Path


BASE_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SFT_SHA256 = "cd4291d4fdd04d6dcd2901fa7485cc43b7f607a1af49d0700190a26979928f01"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def parse_completion(value):
    if isinstance(value, list):
        if len(value) != 1 or value[0].get("role") != "assistant":
            raise ValueError("Expected one assistant message")
        value = value[0]["content"]
    if not isinstance(value, str) or len(value) > 1024:
        raise ValueError("Expected short JSON")
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = item
        return result
    answer = json.loads(value, object_pairs_hook=unique)
    if not isinstance(answer, dict) or set(answer) != {"candidate_id"}:
        raise ValueError("Expected candidate_id only")
    if not isinstance(answer["candidate_id"], str):
        raise ValueError("Expected string candidate_id")
    return answer["candidate_id"]


def score(prompt, completion, state_id, table):
    row = table[state_id]
    if not isinstance(prompt, list) or any(set(message) != {"role", "content"} for message in prompt):
        raise ValueError("Unexpected chat message fields")
    canonical_prompt = [{"role": message["role"], "content": message["content"]} for message in prompt]
    if digest(canonical_prompt) != row["prompt_sha256"]:
        raise ValueError(f"Prompt/reward mismatch: {state_id}")
    try:
        cid = parse_completion(completion)
    except (ValueError, TypeError, KeyError):
        cid = None
    valid = cid in row["rewards"]
    return float(row["rewards"][cid]) if valid else -3.0, cid, valid


def load_data(root):
    root = Path(root)
    splits = {split: read_jsonl(root / "grpo" / f"{split}.jsonl")
              for split in ("train", "validation")}
    wanted = {row["state_id"] for rows in splits.values() for row in rows}
    # The supplied table contains test returns too; discard them immediately.
    table = {}
    for row in read_jsonl(root / "reward_lookup.jsonl"):
        if row["state_id"] in wanted:
            if row["state_id"] in table:
                raise ValueError("Duplicate reward state")
            table[row["state_id"]] = row
    if set(table) != wanted:
        raise ValueError("Missing reward states")
    episodes, states, layouts, report = {}, {}, {}, {}
    for split, rows in splits.items():
        if not rows:
            raise ValueError("Empty split")
        episodes[split], states[split], layouts[split] = set(), set(), set()
        spreads, candidate_counts = [], []
        for row in rows:
            if set(row) != {"prompt", "state_id", "episode_id", "step"}:
                raise ValueError("Unexpected model input columns")
            sid = row["state_id"]
            if sid in states[split]:
                raise ValueError("Duplicate prompt state")
            states[split].add(sid)
            episodes[split].add(row["episode_id"])
            prompt = row["prompt"]
            if [message["role"] for message in prompt] != ["system", "user"]:
                raise ValueError("Invalid chat prompt")
            payload = json.loads(prompt[1]["content"])
            if set(payload) != {"schema", "rules", "objective", "table", "balls", "candidates"}:
                raise ValueError("Unexpected prompt fields")
            if payload["schema"] != "cuemaster-data-v2":
                raise ValueError("Expected v2 data")
            layouts[split].add(digest(sorted((b["id"], b["x"], b["y"]) for b in payload["balls"])))
            ids = [c["candidate_id"] for c in payload["candidates"]]
            if len(ids) != len(set(ids)) or set(ids) != set(table[sid]["rewards"]):
                raise ValueError("Candidate/reward mismatch")
            if any(set(c) != {"kind", "first", "target", "pocket", "angle", "speed",
                              "tipX", "tipY", "cut", "travel", "candidate_id"}
                   for c in payload["candidates"]):
                raise ValueError("Unexpected candidate fields")
            score(prompt, '{"candidate_id":"INVALID"}', sid, table)
            values = list(table[sid]["rewards"].values())
            if not all(math.isfinite(v) and v > -3 for v in values):
                raise ValueError("Illegal reward range")
            spreads.append(max(values) - min(values))
            candidate_counts.append(len(ids))
        report[split] = {"states": len(rows), "episodes": len(episodes[split]),
                         "flat_rewards": sum(x == 0 for x in spreads),
                         "mean_reward_spread": statistics.mean(spreads),
                         "candidate_count_min": min(candidate_counts),
                         "candidate_count_max": max(candidate_counts)}
    for collection in (episodes, states, layouts):
        if collection["train"] & collection["validation"]:
            raise ValueError("Train/validation overlap")
    return splits, table, report


def summarize(predictions):
    return {"states": len(predictions),
            "legal_output_rate": statistics.mean(p["valid"] for p in predictions),
            "mean_simulated_return": statistics.mean(p["reward"] for p in predictions),
            "tied_best_match_rate": statistics.mean(p["best"] for p in predictions),
            "mean_regret": statistics.mean(p["regret"] for p in predictions)}
