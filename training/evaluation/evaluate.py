"""CLI entry point for running CueMaster Group 2 real-physics strategy benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from training.common.physics_adapter import (
    DEFAULT_CANDIDATE_MODE,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_ROUTES,
    generate_benchmark_episodes,
)
from training.common.protocol import EpisodeSpec, load_test_episodes, save_jsonl

from .agents import create_agent
from .evaluator import EpisodeResult, format_markdown_report_table, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run CueMaster Group 2 real-physics strategy evaluation benchmark."
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["greedy"],
        help="Strategies to evaluate: greedy, base_qwen, sft, grpo, mock_first, mock_random.",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=None,
        help="Path to independent test.jsonl (from Xue Wenqi). Mutually exclusive with --generate-test-set.",
    )
    parser.add_argument(
        "--generate-test-set",
        action="store_true",
        help="Generate a local seeded test episode set (for dev/smoke tests before test.jsonl arrives).",
    )
    parser.add_argument(
        "--ball-counts",
        nargs="+",
        type=int,
        default=[2, 3, 4, 5],
        help="Remaining object ball counts when generating a local test set.",
    )
    parser.add_argument(
        "--episodes-per-count",
        type=int,
        default=5,
        help="Episodes per ball count when using --generate-test-set (default: 5; full benchmark: 50).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of episodes loaded from --test-file.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training/artifacts/eval_run"),
        help="Directory to store benchmark.csv, shots.jsonl, summary.csv, summary.json, report_table.md.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing episodes_checkpoint.jsonl in --output-dir.",
    )

    # Shared candidate generation parameters
    parser.add_argument(
        "--candidate-mode",
        choices=["coach_capped", "coach_full", "planner_valid"],
        default=DEFAULT_CANDIDATE_MODE,
        help="Candidate action generator mode (default: coach_capped).",
    )
    parser.add_argument(
        "--max-routes",
        type=int,
        default=DEFAULT_MAX_ROUTES,
        help="Max routes in coach_capped mode (default: 2 -> 18 candidates).",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=DEFAULT_MAX_CANDIDATES,
        help="Max candidates cap (default: 18; use 54 with --candidate-mode coach_full).",
    )
    parser.add_argument(
        "--max-shots",
        type=int,
        default=12,
        help="Maximum strokes allowed per episode (default: 12).",
    )
    parser.add_argument(
        "--greedy-no-offsets",
        action="store_true",
        help="Disable 3-offset angle stability checks in GreedyAgent (faster ablation).",
    )

    # Shared Qwen inference parameters (BaseQwen / SFT / GRPO)
    parser.add_argument(
        "--qwen-backend",
        choices=["hf", "openai_api"],
        default="hf",
        help="Inference backend for Qwen agents (hf or openai_api).",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base Qwen HuggingFace repo/path or OpenAI API model name.",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Pinned HuggingFace model revision (e.g. 989aa7980e4cf806f80c7fef2b1adb7bc71aa306).",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["v1", "v2"],
        default="v2",
        help="Prompt schema style: 'v2' matches trained SFT/GRPO cuemaster-data-v2 adapters (default: v2).",
    )
    parser.add_argument(
        "--sft-adapter",
        default=None,
        help="Path to SFT LoRA adapter directory (from Su Guo).",
    )
    parser.add_argument(
        "--sft-model",
        default=None,
        help="Optional merged SFT model path or OpenAI API model name.",
    )
    parser.add_argument(
        "--grpo-adapter",
        default=None,
        help="Path to GRPO LoRA adapter directory (from Wu Bo).",
    )
    parser.add_argument(
        "--grpo-model",
        default=None,
        help="Optional merged GRPO model path or OpenAI API model name.",
    )
    parser.add_argument(
        "--api-base-url",
        default=None,
        help="OpenAI-compatible API base URL (or set CUEMASTER_LLM_BASE_URL).",
    )
    parser.add_argument(
        "--api-key-env",
        default="CUEMASTER_LLM_API_KEY",
        help="Environment variable holding the API key.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.test_file is not None and args.generate_test_set:
        parser.error("Specify either --test-file or --generate-test-set, not both.")
    if args.test_file is None and not args.generate_test_set:
        parser.error("Must specify --test-file <path> or --generate-test-set.")

    max_candidates = None if args.candidate_mode == "coach_full" and args.max_candidates == DEFAULT_MAX_CANDIDATES else args.max_candidates

    episodes: list[EpisodeSpec]
    if args.test_file is not None:
        episodes = load_test_episodes(args.test_file)
        if args.limit is not None:
            episodes = episodes[: args.limit]
    else:
        episodes = generate_benchmark_episodes(
            ball_counts=args.ball_counts,
            episodes_per_count=args.episodes_per_count,
            seed=args.seed,
            candidate_mode=args.candidate_mode,
            max_routes=args.max_routes,
            max_candidates=max_candidates,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        save_jsonl(args.output_dir / "generated_test_episodes.jsonl", [e.to_dict() for e in episodes])

    agents = [
        create_agent(
            strategy,
            backend=args.qwen_backend,
            base_model=args.base_model,
            model_revision=args.model_revision,
            prompt_style=args.prompt_style,
            sft_adapter=args.sft_adapter,
            sft_model=args.sft_model,
            grpo_adapter=args.grpo_adapter,
            grpo_model=args.grpo_model,
            api_base_url=args.api_base_url,
            api_key_env=args.api_key_env,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            greedy_offset_stability=not args.greedy_no_offsets,
            seed=args.seed,
        )
        for strategy in args.strategies
    ]

    def on_progress(strategy: str, idx: int, total: int, res: EpisodeResult) -> None:
        if not args.quiet:
            print(
                f"[{strategy}] {idx}/{total} {res.episode_id} "
                f"({res.initial_object_balls} balls) -> {res.termination_reason} "
                f"(pots={res.consecutive_legal_pots}, shots={res.shots_executed}, "
                f"dec={res.total_decision_time_s*1000:.0f}ms)",
                flush=True,
            )

    summary = run_benchmark(
        agents=agents,
        episodes=episodes,
        output_dir=args.output_dir,
        candidate_mode=args.candidate_mode,
        max_routes=args.max_routes,
        max_candidates=max_candidates,
        max_shots=args.max_shots,
        resume=args.resume,
        progress_callback=on_progress,
    )

    if not args.quiet:
        print("\n=== Evaluation Summary ===")
        print(format_markdown_report_table(summary["strategies"]))
        print(f"Artifacts saved to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
