"""Convert annotated chat rows to TRL prompt-completion JSONL."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .protocol import (
    DataValidationError,
    compact_json,
    prepare_row,
    pretty_json,
    read_jsonl,
    scene_fingerprint,
    sha256_file,
    source_metadata,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN = ROOT / "data" / "v2" / "sft" / "train.jsonl"
DEFAULT_VALIDATION = ROOT / "data" / "v2" / "sft" / "validation.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "prepared"


def convert_split(
    source: Path,
    destination: Path,
    tokenizer: Any | None,
    max_length: int,
) -> dict[str, Any]:
    rows = read_jsonl(source)
    prepared = []
    metadata_rows = []
    layouts: set[str] = set()
    state_ids: set[str] = set()
    episode_ids: set[str] = set()
    candidate_counts: Counter[int] = Counter()
    label_counts: Counter[str] = Counter()
    label_indices: Counter[int] = Counter()
    token_lengths: list[int] = []
    char_lengths: list[int] = []

    for index, row in enumerate(rows, start=1):
        item = prepare_row(row, f"{source.name}:{index}")
        meta = source_metadata(row, f"{source.name}:{index}")
        payload = json.loads(item["prompt"][1]["content"])
        if payload.get("schema") == "cuemaster-data-v2":
            missing = {"state_id", "episode_id", "step"} - set(meta)
            if missing:
                raise DataValidationError(
                    f"{source}:{index}: missing v2 metadata {sorted(missing)}"
                )
        layout = scene_fingerprint(payload)
        if layout in layouts:
            raise DataValidationError(f"{source}: duplicate layout {layout}")
        layouts.add(layout)
        candidates = payload["candidates"]
        answer = json.loads(item["completion"][0]["content"])
        candidate_id = answer["candidate_id"]
        if "state_id" in meta:
            if meta["state_id"] in state_ids:
                raise DataValidationError(
                    f"{source}: duplicate state_id {meta['state_id']}"
                )
            state_ids.add(meta["state_id"])
        if "episode_id" in meta:
            episode_ids.add(meta["episode_id"])
        label_counts[candidate_id] += 1
        candidate_counts[len(candidates)] += 1
        label_indices[
            next(
                i
                for i, candidate in enumerate(candidates)
                if candidate["candidate_id"] == candidate_id
            )
        ] += 1
        char_lengths.append(len(compact_json(item)))
        if tokenizer is not None:
            text = tokenizer.apply_chat_template(
                item["prompt"] + item["completion"],
                tokenize=False,
                add_generation_prompt=False,
            )
            length = len(tokenizer(text, add_special_tokens=False).input_ids)
            token_lengths.append(length)
        prepared.append(item)
        metadata_rows.append(
            {
                "source_row": index,
                "split": destination.stem,
                "state_id": meta.get("state_id"),
                "episode_id": meta.get("episode_id"),
                "step": meta.get("step"),
                "expected_candidate_id": candidate_id,
                "layout_id": layout,
                "candidate_count": len(candidates),
            }
        )

    if tokenizer is not None and max(token_lengths) > max_length:
        raise DataValidationError(
            f"{source}: max tokenized length {max(token_lengths)} exceeds "
            f"max_length {max_length}; refusing to truncate candidates or answer"
        )
    write_jsonl(destination, prepared)
    metadata_destination = destination.with_name(
        f"{destination.stem}_metadata.jsonl"
    )
    write_jsonl(metadata_destination, metadata_rows)
    result: dict[str, Any] = {
        "source": source.name,
        "output": destination.name,
        "rows": len(prepared),
        "episodes": len(episode_ids),
        "unique_layouts": len(layouts),
        "unique_states": len(state_ids),
        "source_sha256": sha256_file(source),
        "output_sha256": sha256_file(destination),
        "metadata_output": metadata_destination.name,
        "metadata_sha256": sha256_file(metadata_destination),
        "candidate_count_histogram": {
            str(key): value for key, value in sorted(candidate_counts.items())
        },
        "label_candidate_histogram_top": dict(label_counts.most_common(20)),
        "label_position_histogram": {
            str(key): value for key, value in sorted(label_indices.items())
        },
        "char_length": {
            "min": min(char_lengths),
            "max": max(char_lengths),
            "mean": round(sum(char_lengths) / len(char_lengths), 2),
        },
    }
    if token_lengths:
        ordered = sorted(token_lengths)
        result["token_length"] = {
            "min": min(ordered),
            "p50": ordered[len(ordered) // 2],
            "p90": ordered[int(len(ordered) * 0.9)],
            "max": max(ordered),
            "mean": round(sum(ordered) / len(ordered), 2),
        }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Optional Hugging Face tokenizer id or local directory for length checks.",
    )
    parser.add_argument("--max-length", type=int, default=4096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer,
            trust_remote_code=False,
        )

    train_report = convert_split(
        args.train,
        args.out_dir / "train.jsonl",
        tokenizer,
        args.max_length,
    )
    validation_report = convert_split(
        args.validation,
        args.out_dir / "validation.jsonl",
        tokenizer,
        args.max_length,
    )
    def split_sets(path: Path) -> tuple[set[str], set[str]]:
        layouts = set()
        episodes = set()
        for index, row in enumerate(read_jsonl(path), start=1):
            item = prepare_row(row, f"{path.name}:{index}")
            payload = json.loads(item["prompt"][1]["content"])
            layouts.add(scene_fingerprint(payload))
            metadata = source_metadata(row)
            if "episode_id" in metadata:
                episodes.add(metadata["episode_id"])
        return layouts, episodes

    train_layouts, train_episodes = split_sets(args.train)
    validation_layouts, validation_episodes = split_sets(args.validation)
    layout_overlap = train_layouts.intersection(validation_layouts)
    episode_overlap = train_episodes.intersection(validation_episodes)
    if layout_overlap:
        raise DataValidationError(
            f"train/validation layout overlap detected: {sorted(layout_overlap)}"
        )
    if episode_overlap:
        raise DataValidationError(
            f"train/validation episode overlap detected: {sorted(episode_overlap)}"
        )
    manifest = {
        "schema": "cuemaster-sft-prompt-completion-v2",
        "answer_field": "candidate_id",
        "prompt_contains_future_results": False,
        "completion_only_loss_required": True,
        "source_metadata_in_prompt": False,
        "metadata_sidecars": True,
        "train": train_report,
        "validation": validation_report,
        "train_validation_layout_overlap": 0,
        "train_validation_episode_overlap": 0,
    }
    (args.out_dir / "manifest.json").write_text(
        pretty_json(manifest) + "\n",
        encoding="utf-8",
    )
    print(pretty_json(manifest))


if __name__ == "__main__":
    main()

