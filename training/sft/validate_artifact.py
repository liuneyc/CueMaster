"""Validate an SFT adapter directory and its recorded experiment metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter",
        type=Path,
        default=ROOT
        / "training"
        / "sft"
        / "artifacts"
        / "sft_adapter",
    )
    parser.add_argument(
        "--val-results",
        type=Path,
        default=ROOT
        / "training"
        / "sft"
        / "artifacts"
        / "final_validation"
        / "val_results.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "training" / "sft" / "artifacts" / "artifact_validation.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require(args.adapter.is_dir(), f"adapter directory missing: {args.adapter}")
    required_adapter_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "model_metadata.json",
        "training_log.json",
        "resolved_config.yaml",
    ]
    for name in required_adapter_files:
        require((args.adapter / name).is_file(), f"missing adapter file: {name}")
    metadata = json.loads(
        (args.adapter / "model_metadata.json").read_text("utf-8")
    )
    training_log = json.loads(
        (args.adapter / "training_log.json").read_text("utf-8")
    )
    require(metadata["completion_only_loss"] is True, "completion-only loss not enabled")
    require(metadata["training_mode"] in {"lora", "qlora"}, "unknown training mode")
    require(metadata["trainable_parameters"] > 0, "no trainable parameters recorded")
    require(training_log["status"] == "completed", "training did not complete")
    require(training_log["global_step"] > 0, "no optimizer step recorded")
    serialized_paths = json.dumps(metadata, ensure_ascii=False).lower()
    require("test.jsonl" not in serialized_paths, "test.jsonl appeared in training metadata")

    report: dict[str, Any] = {
        "schema": "cuemaster-sft-artifact-validation-v1",
        "status": "passed",
        "adapter": str(args.adapter),
        "base_model": metadata["base_model"],
        "base_model_revision": metadata["base_model_revision"],
        "train_samples_used": metadata["train_samples_used"],
        "global_step": training_log["global_step"],
        "training_loss": training_log["metrics"].get("train_loss"),
        "completion_only_loss": metadata["completion_only_loss"],
        "test_file_used_for_training": False,
    }
    if args.val_results.exists():
        validation = json.loads(args.val_results.read_text("utf-8"))
        require(
            validation["legal_output_rate"] is not None,
            "validation legal-output rate missing",
        )
        report["validation"] = {
            "rows": validation["rows"],
            "exact_match_rate": validation["exact_match_rate"],
            "legal_output_rate": validation["legal_output_rate"],
            "evaluation_complete": validation["evaluation_complete"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

