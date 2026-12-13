"""Plot only metrics present in actual SFT JSON artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text("utf-8"))


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent / "artifacts"
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-log", type=Path, default=base / "sft_adapter" / "training_log.json")
    parser.add_argument(
        "--val-results",
        type=Path,
        default=base / "final_validation" / "val_results.json",
    )
    parser.add_argument("--figures-dir", type=Path, default=base / "figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    training_log = read_json(args.training_log)
    if training_log:
        points = [
            (entry["step"], entry["loss"])
            for entry in training_log.get("log_history", [])
            if "step" in entry and "loss" in entry
        ]
        if points:
            figure, axis = plt.subplots(figsize=(7.2, 4.2))
            axis.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                color="#1f5f8b",
                marker="o",
                linewidth=2,
            )
            axis.set_title("SFT training loss (actual log)")
            axis.set_xlabel("Optimizer step")
            axis.set_ylabel("Training loss")
            axis.grid(alpha=0.25)
            if len(points) == 1:
                axis.text(
                    0.98,
                    0.92,
                    "One-step CPU smoke; formal curve requires GPU",
                    transform=axis.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9,
                    color="#555555",
                )
            figure.tight_layout()
            path = args.figures_dir / "sft_training_loss.png"
            figure.savefig(path, dpi=180)
            plt.close(figure)
            outputs.append(str(path))

    val_results = read_json(args.val_results)
    if val_results and val_results.get("rows"):
        labels = ["Legal output", "Exact match"]
        values = [
            val_results["legal_output_rate"],
            val_results["exact_match_rate"],
        ]
        figure, axis = plt.subplots(figsize=(6.4, 4.2))
        bars = axis.bar(labels, values, color=["#4f8a67", "#c78335"])
        axis.set_ylim(0, 1)
        axis.set_ylabel("Rate")
        axis.set_title(
            f"SFT validation (n={val_results['rows']}, actual results)"
        )
        for bar, value in zip(bars, values, strict=True):
            text_y = value - 0.05 if value > 0.9 else value + 0.02
            vertical_alignment = "top" if value > 0.9 else "bottom"
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                text_y,
                f"{value:.1%}",
                ha="center",
                va=vertical_alignment,
                color="white" if value > 0.9 else "black",
            )
        axis.grid(axis="y", alpha=0.2)
        figure.tight_layout()
        path = args.figures_dir / "sft_validation_rates.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        outputs.append(str(path))
    if not outputs:
        raise RuntimeError("No actual loss or validation results found; refusing to draw empty charts")
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

