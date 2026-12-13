"""Generate publication-ready comparison charts from real CueMaster experiment logs.

Produces up to five figures strictly from real saved JSON logs (never fabricated data):
1. clearance_comparison.png     - Overall clearance rate & 9-ball win rate by strategy
2. clearance_by_ball_count.png  - Clearance rate across 2 / 3 / 4 / 5 remaining balls
3. metrics_overview.png         - Single-shot pot rate, avg consecutive pots, foul rate, valid output rate
4. sft_loss_curve.png           - SFT training / validation loss curve (from Su Guo's training_log.json)
5. grpo_reward_curve.png        - GRPO mean reward curve (from Wu Bo's reward_log.json)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


def _configure_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plot_results.py requires `matplotlib`. Install it via: "
            "uv pip install --python .venv\\Scripts\\python.exe matplotlib"
        ) from exc

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


STRATEGY_LABELS = {
    "greedy": "Greedy",
    "base_qwen": "Base Qwen",
    "sft": "SFT",
    "grpo": "GRPO",
    "mock_first": "MockFirst (Test)",
    "mock_random": "MockRandom (Test)",
}


def _display_name(strategy: str) -> str:
    return STRATEGY_LABELS.get(strategy, strategy)


def plot_clearance_comparison(strategies: Sequence[Mapping[str, Any]], out_path: Path) -> Path:
    plt = _configure_matplotlib()
    names = [_display_name(str(s["strategy"])) for s in strategies]
    clear_vals = [float(s["clearance_rate"]) * 100.0 for s in strategies]
    win_vals = [float(s["nine_ball_win_rate"]) * 100.0 for s in strategies]

    x = list(range(len(names)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=160)
    b1 = ax.bar([i - width / 2 for i in x], clear_vals, width, label="清台成功率 (Clearance)", color="#2563EB")
    b2 = ax.bar([i + width / 2 for i in x], win_vals, width, label="九球获胜率 (Clear + Early 9)", color="#10B981")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_ylabel("比率 (%)")
    ax.set_title("CueMaster 策略对比：清台成功率与九球获胜率")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(116.0, max(clear_vals + win_vals, default=0.0) + 20.0))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_clearance_by_ball_count(strategies: Sequence[Mapping[str, Any]], out_path: Path) -> Path:
    plt = _configure_matplotlib()
    all_counts = sorted(
        {int(k) for s in strategies for k in s.get("by_ball_count", {}).keys()}
    )
    if not all_counts:
        all_counts = [2, 3, 4, 5]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    colors = ["#2563EB", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#64748B"]
    markers = ["o", "s", "^", "D", "v", "x"]

    for idx, strat in enumerate(strategies):
        by_ball = strat.get("by_ball_count", {})
        xs = [c for c in all_counts if str(c) in by_ball]
        ys = [float(by_ball[str(c)]["clearance_rate"]) * 100.0 for c in xs]
        if not xs:
            continue
        ax.plot(
            xs,
            ys,
            marker=markers[idx % len(markers)],
            linewidth=2.0,
            markersize=7,
            color=colors[idx % len(colors)],
            label=_display_name(str(strat["strategy"])),
        )
        for cx, cy in zip(xs, ys):
            ax.annotate(
                f"{cy:.1f}%",
                xy=(cx, cy),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    ax.set_xlabel("初始剩余目标球数量")
    ax.set_ylabel("清台成功率 (%)")
    ax.set_title("不同剩余球数下的清台成功率对比")
    ax.set_xticks(all_counts)
    ax.set_xticklabels([f"{c} 球" for c in all_counts])
    ax.set_ylim(0, 108)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_metrics_overview(strategies: Sequence[Mapping[str, Any]], out_path: Path) -> Path:
    plt = _configure_matplotlib()
    names = [_display_name(str(s["strategy"])) for s in strategies]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8), dpi=160)

    specs = [
        ("单杆进球率 (%)", [float(s["single_shot_pot_rate"]) * 100 for s in strategies], "#2563EB", "{:.1f}%"),
        ("平均连续进球数", [float(s["avg_consecutive_pots"]) for s in strategies], "#10B981", "{:.2f}"),
        ("犯规率 (%)", [float(s["foul_rate"]) * 100 for s in strategies], "#EF4444", "{:.1f}%"),
        ("合法输出率 (%)", [float(s["valid_output_rate"]) * 100 for s in strategies], "#8B5CF6", "{:.1f}%"),
    ]
    for ax, (title, vals, color, fmt) in zip(axes.flat, specs):
        bars = ax.bar(names, vals, color=color, width=0.55)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        upper = max(vals, default=1.0)
        ax.set_ylim(0, max(105.0, upper * 1.18) if "%" in title else max(1.0, upper * 1.25))
        for bar, v in zip(bars, vals):
            ax.annotate(
                fmt.format(v),
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.suptitle("CueMaster 核心评估指标总览", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _extract_series(log_obj: Any, value_keys: Sequence[str]) -> tuple[list[float], list[float]]:
    records = log_obj.get("log_history", []) if isinstance(log_obj, dict) else log_obj
    if not isinstance(records, list):
        return [], []
    xs: list[float] = []
    ys: list[float] = []
    for idx, item in enumerate(records, start=1):
        if not isinstance(item, Mapping):
            continue
        val = next((item[k] for k in value_keys if k in item and item[k] is not None), None)
        if val is None:
            continue
        step = item.get("step", item.get("global_step", item.get("call", idx)))
        xs.append(float(step))
        ys.append(float(val))
    return xs, ys


def plot_sft_loss_curve(sft_log_path: Path, out_path: Path) -> Path | None:
    plt = _configure_matplotlib()
    data = json.loads(sft_log_path.read_text(encoding="utf-8"))
    tr_x, tr_y = _extract_series(data, ("loss", "train_loss"))
    ev_x, ev_y = _extract_series(data, ("eval_loss", "val_loss"))
    if not tr_x and not ev_x:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=160)
    if tr_x:
        ax.plot(tr_x, tr_y, label="Train Loss", color="#2563EB", linewidth=1.8)
    if ev_x:
        ax.plot(ev_x, ev_y, label="Val Loss", color="#F59E0B", marker="o", linewidth=1.8)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("SFT 训练与验证 Loss 曲线")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_grpo_reward_curve(grpo_log_path: Path, out_path: Path) -> Path | None:
    plt = _configure_matplotlib()
    data = json.loads(grpo_log_path.read_text(encoding="utf-8"))
    rx, ry = _extract_series(data, ("reward", "rewards/mean", "mean_reward", "train/reward"))
    if not rx:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=160)
    ax.plot(rx, ry, label="Mean Reward", color="#10B981", linewidth=2.0)
    ax.set_xlabel("Step")
    ax.set_ylabel("平均奖励 (Mean Reward)")
    ax.set_title("GRPO 训练平均奖励曲线")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_plots(
    *,
    summary_json: Path | None,
    output_dir: Path,
    sft_log: Path | None = None,
    grpo_log: Path | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    if summary_json is not None and summary_json.exists():
        payload = json.loads(summary_json.read_text(encoding="utf-8"))
        strategies = payload.get("strategies", [])
        if strategies:
            generated.append(plot_clearance_comparison(strategies, output_dir / "clearance_comparison.png"))
            generated.append(plot_clearance_by_ball_count(strategies, output_dir / "clearance_by_ball_count.png"))
            generated.append(plot_metrics_overview(strategies, output_dir / "metrics_overview.png"))

    if sft_log is not None and sft_log.exists():
        p = plot_sft_loss_curve(sft_log, output_dir / "sft_loss_curve.png")
        if p:
            generated.append(p)

    if grpo_log is not None and grpo_log.exists():
        p = plot_grpo_reward_curve(grpo_log, output_dir / "grpo_reward_curve.png")
        if p:
            generated.append(p)

    return generated


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot real CueMaster Group 2 benchmark & training figures.")
    parser.add_argument("--summary-json", type=Path, default=None, help="Path to evaluation summary.json.")
    parser.add_argument("--sft-log", type=Path, default=None, help="Path to SFT training_log.json.")
    parser.add_argument("--grpo-log", type=Path, default=None, help="Path to GRPO reward_log.json.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training/evaluation/figures"),
        help="Output directory for PNG charts.",
    )
    args = parser.parse_args(argv)
    if not any((args.summary_json, args.sft_log, args.grpo_log)):
        parser.error("Provide at least one of --summary-json, --sft-log, or --grpo-log.")

    paths = generate_all_plots(
        summary_json=args.summary_json,
        output_dir=args.output_dir,
        sft_log=args.sft_log,
        grpo_log=args.grpo_log,
    )
    for p in paths:
        print(f"Generated: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
