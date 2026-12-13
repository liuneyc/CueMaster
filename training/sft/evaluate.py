"""Evaluate SFT exact match, legal-output rate, and decision latency."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from .infer import DEFAULT_MODEL, run_inference
from .protocol import pretty_json, read_jsonl


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def evaluate(
    input_path: Path,
    output_dir: Path,
    model_name: str,
    adapter_path: Path | None,
    revision: str | None,
    limit: int | None,
    max_new_tokens: int,
    cpu_dtype: str = "bfloat16",
    resume: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "val_predictions.jsonl"
    inference_summary = run_inference(
        input_path=input_path,
        output_path=predictions_path,
        model_name=model_name,
        adapter_path=adapter_path,
        revision=revision,
        limit=limit,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        cpu_dtype=cpu_dtype,
        resume=resume,
    )
    predictions = read_jsonl(predictions_path)
    rows = read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]
    expected_positions = []
    predicted_positions = []
    for row, prediction in zip(rows, predictions, strict=True):
        prompt = row["prompt"] if "prompt" in row else row["messages"][:2]
        candidates = json.loads(prompt[1]["content"])["candidates"]
        candidate_ids = [candidate["candidate_id"] for candidate in candidates]
        expected = prediction["expected_candidate_id"]
        predicted = prediction["candidate_id"]
        expected_positions.append(candidate_ids.index(expected))
        predicted_positions.append(
            candidate_ids.index(predicted) if predicted in candidate_ids else None
        )

    count = len(predictions)
    exact = sum(row["exact_match"] for row in predictions)
    legal = sum(row["valid_output"] for row in predictions)
    times = [float(row["decision_time_ms"]) for row in predictions]
    errors = Counter(
        row["parse_error"] or "none" for row in predictions if not row["valid_output"]
    )
    summary = {
        "schema": "cuemaster-sft-validation-v1",
        "status": "completed",
        "input": str(input_path),
        "adapter": str(adapter_path) if adapter_path else None,
        "model": model_name,
        "revision": inference_summary["revision"],
        "rows": count,
        "exact_matches": exact,
        "exact_match_rate": round(exact / count, 6) if count else None,
        "legal_outputs": legal,
        "legal_output_rate": round(legal / count, 6) if count else None,
        "invalid_output_reasons": dict(errors),
        "decision_time_ms": {
            "mean": round(statistics.fmean(times), 3) if times else None,
            "p50": percentile(times, 0.50),
            "p95": percentile(times, 0.95),
            "min": min(times) if times else None,
            "max": max(times) if times else None,
        },
        "expected_candidate_position_counts": dict(
            sorted(Counter(expected_positions).items(), key=lambda item: item[0])
        ),
        "predicted_candidate_position_counts": dict(
            sorted(
                Counter(predicted_positions).items(),
                key=lambda item: -1 if item[0] is None else item[0],
            )
        ),
        "first_candidate_prediction_rate": (
            round(
                sum(position == 0 for position in predicted_positions if position is not None)
                / legal,
                6,
            )
            if legal
            else None
        ),
        "inference": inference_summary,
        "evaluation_complete": count == len(rows),
    }
    (output_dir / "val_results.json").write_text(
        pretty_json(summary) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "val_results.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        fieldnames = [
            "row",
            "expected_candidate_id",
            "candidate_id",
            "exact_match",
            "valid_output",
            "parse_error",
            "raw_output",
            "prompt_tokens",
            "generated_tokens",
            "decision_time_ms",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in predictions:
            writer.writerow({key: row.get(key) for key in fieldnames})
    print(pretty_json(summary), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "data"
        / "prepared"
        / "validation.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "training"
        / "sft"
        / "artifacts",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--cpu-dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        input_path=args.input,
        output_dir=args.output_dir,
        model_name=args.model,
        adapter_path=args.adapter,
        revision=args.revision,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        cpu_dtype=args.cpu_dtype,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

