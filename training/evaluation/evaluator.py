"""Automated multi-shot real-physics benchmark runner and metrics aggregation."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from backend.physics import Outcome
from training.common.physics_adapter import (
    DEFAULT_CANDIDATE_MODE,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_ROUTES,
    CandidateMode,
    generate_candidates,
    simulate_candidate,
)
from training.common.protocol import EpisodeSpec, load_jsonl, normalize_balls, save_jsonl

from .agents import BaseAgent

logger = logging.getLogger(__name__)


@dataclass
class ShotTrace:
    """One decision + real-physics simulation step inside an episode."""

    strategy: str
    episode_id: str
    initial_object_balls: int
    step_index: int
    remaining_object_balls_before: int
    num_candidates: int
    selected_action_id: str | None
    valid_output: bool
    strict_json: bool
    decision_time_s: float
    sim_time_s: float
    decision_error: str | None
    raw_output: str
    angle: float | None
    speed: float | None
    tipX: float | None
    tipY: float | None
    target: int | None
    pocket: str | None
    outcome: str
    reason: str
    first_contact: int | None
    potted: list[int]
    legal_potted_count: int
    is_foul: bool


@dataclass
class EpisodeResult:
    """Aggregated outcome of one strategy playing one full episode in real physics."""

    strategy: str
    is_mock: bool
    episode_id: str
    initial_object_balls: int
    cleared: bool
    early_win: bool
    nine_ball_win: bool
    termination_reason: str
    decisions_made: int
    valid_outputs: int
    invalid_outputs: int
    shots_executed: int
    legal_pot_shots: int
    consecutive_legal_pots: int
    fouls: int
    remaining_object_balls_end: int
    total_decision_time_s: float
    total_sim_time_s: float
    shots: list[ShotTrace] = field(default_factory=list)

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "is_mock": int(self.is_mock),
            "episode_id": self.episode_id,
            "initial_object_balls": self.initial_object_balls,
            "cleared": int(self.cleared),
            "early_win": int(self.early_win),
            "nine_ball_win": int(self.nine_ball_win),
            "termination_reason": self.termination_reason,
            "decisions_made": self.decisions_made,
            "valid_outputs": self.valid_outputs,
            "invalid_outputs": self.invalid_outputs,
            "shots_executed": self.shots_executed,
            "legal_pot_shots": self.legal_pot_shots,
            "consecutive_legal_pots": self.consecutive_legal_pots,
            "fouls": self.fouls,
            "remaining_object_balls_end": self.remaining_object_balls_end,
            "total_decision_time_s": round(self.total_decision_time_s, 6),
            "total_sim_time_s": round(self.total_sim_time_s, 6),
        }


def run_episode(
    agent: BaseAgent,
    episode: EpisodeSpec,
    *,
    candidate_mode: CandidateMode = DEFAULT_CANDIDATE_MODE,
    max_routes: int = DEFAULT_MAX_ROUTES,
    max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
    max_shots: int = 12,
) -> EpisodeResult:
    """Run one full continuous nine-ball episode for `agent` in real Pooltool physics.

    Rules & fairness:
    - All strategies receive identical initial balls, candidate generator, and termination rules.
    - No silent retries on invalid model output: an invalid output ends the episode
      immediately with `termination_reason="invalid_output"`.
    - Early legal 9-ball pot (`Outcome.EARLY`) and full table clearance (`Outcome.CLEAR`)
      are recorded separately (`early_win` vs `cleared`), while `nine_ball_win = cleared or early_win`.
    """
    balls = normalize_balls(episode.balls)
    initial_objects = sum(1 for b in balls if b["id"] != 0)
    traces: list[ShotTrace] = []

    decisions_made = 0
    valid_outputs = 0
    invalid_outputs = 0
    shots_executed = 0
    legal_pot_shots = 0
    consecutive_legal_pots = 0
    fouls = 0
    total_decision_time_s = 0.0
    total_sim_time_s = 0.0

    cleared = False
    early_win = False
    termination_reason = "max_shots"

    for step_idx in range(max_shots):
        remaining_before = sum(1 for b in balls if b["id"] != 0)
        candidates = generate_candidates(
            balls,
            mode=candidate_mode,
            max_routes=max_routes,
            max_candidates=max_candidates,
            shuffle=True,
        )
        if not candidates:
            termination_reason = "no_candidates"
            traces.append(
                ShotTrace(
                    strategy=agent.name,
                    episode_id=episode.episode_id,
                    initial_object_balls=initial_objects,
                    step_index=step_idx,
                    remaining_object_balls_before=remaining_before,
                    num_candidates=0,
                    selected_action_id=None,
                    valid_output=False,
                    strict_json=False,
                    decision_time_s=0.0,
                    sim_time_s=0.0,
                    decision_error="no_candidates",
                    raw_output="",
                    angle=None,
                    speed=None,
                    tipX=None,
                    tipY=None,
                    target=None,
                    pocket=None,
                    outcome="no_candidates",
                    reason="当前球形无几何进攻候选动作",
                    first_contact=None,
                    potted=[],
                    legal_potted_count=0,
                    is_foul=False,
                )
            )
            break

        cand_map = {c["action_id"]: c for c in candidates}
        decision = agent.select_action_detailed(balls=balls, candidates=candidates)
        decisions_made += 1
        total_decision_time_s += decision.decision_time_s

        if not decision.valid_output or decision.action_id not in cand_map:
            invalid_outputs += 1
            termination_reason = "invalid_output"
            traces.append(
                ShotTrace(
                    strategy=agent.name,
                    episode_id=episode.episode_id,
                    initial_object_balls=initial_objects,
                    step_index=step_idx,
                    remaining_object_balls_before=remaining_before,
                    num_candidates=len(candidates),
                    selected_action_id=decision.action_id,
                    valid_output=False,
                    strict_json=decision.strict_json,
                    decision_time_s=decision.decision_time_s,
                    sim_time_s=0.0,
                    decision_error=decision.error or "invalid_action_id",
                    raw_output=decision.raw_output[:400],
                    angle=None,
                    speed=None,
                    tipX=None,
                    tipY=None,
                    target=None,
                    pocket=None,
                    outcome="invalid_output",
                    reason=f"模型输出非法动作 ({decision.error or 'invalid_action_id'})",
                    first_contact=None,
                    potted=[],
                    legal_potted_count=0,
                    is_foul=False,
                )
            )
            break

        valid_outputs += 1
        chosen = cand_map[decision.action_id]
        sim = simulate_candidate(balls, chosen)
        total_sim_time_s += sim.sim_time_s

        if not sim.ok or sim.outcome is None:
            termination_reason = "simulation_error"
            traces.append(
                ShotTrace(
                    strategy=agent.name,
                    episode_id=episode.episode_id,
                    initial_object_balls=initial_objects,
                    step_index=step_idx,
                    remaining_object_balls_before=remaining_before,
                    num_candidates=len(candidates),
                    selected_action_id=decision.action_id,
                    valid_output=True,
                    strict_json=decision.strict_json,
                    decision_time_s=decision.decision_time_s,
                    sim_time_s=sim.sim_time_s,
                    decision_error=None,
                    raw_output=decision.raw_output[:400],
                    angle=chosen["angle"],
                    speed=chosen["speed"],
                    tipX=chosen["tipX"],
                    tipY=chosen["tipY"],
                    target=chosen["target"],
                    pocket=chosen["pocket"],
                    outcome="simulation_error",
                    reason=sim.reason,
                    first_contact=None,
                    potted=[],
                    legal_potted_count=0,
                    is_foul=False,
                )
            )
            break

        shots_executed += 1
        potted_count = sim.legal_potted_count
        if potted_count > 0:
            legal_pot_shots += 1
            consecutive_legal_pots += potted_count
        if sim.is_foul:
            fouls += 1

        traces.append(
            ShotTrace(
                strategy=agent.name,
                episode_id=episode.episode_id,
                initial_object_balls=initial_objects,
                step_index=step_idx,
                remaining_object_balls_before=remaining_before,
                num_candidates=len(candidates),
                selected_action_id=decision.action_id,
                valid_output=True,
                strict_json=decision.strict_json,
                decision_time_s=decision.decision_time_s,
                sim_time_s=sim.sim_time_s,
                decision_error=None,
                raw_output=decision.raw_output[:400],
                angle=chosen["angle"],
                speed=chosen["speed"],
                tipX=chosen["tipX"],
                tipY=chosen["tipY"],
                target=chosen["target"],
                pocket=chosen["pocket"],
                outcome=str(sim.outcome.value),
                reason=sim.reason,
                first_contact=sim.first_contact,
                potted=sorted(sim.pocketed.keys()),
                legal_potted_count=potted_count,
                is_foul=sim.is_foul,
            )
        )

        balls = sim.next_balls

        if sim.outcome == Outcome.CLEAR:
            cleared = True
            termination_reason = "clear"
            break
        if sim.outcome == Outcome.EARLY:
            early_win = True
            termination_reason = "early"
            break
        if sim.outcome == Outcome.MISS:
            termination_reason = "miss"
            break
        if sim.outcome == Outcome.FOUL:
            termination_reason = "foul"
            break
        # Outcome.CONTINUE -> continue shooting from updated `balls`

    remaining_end = sum(1 for b in balls if b["id"] != 0)
    return EpisodeResult(
        strategy=agent.name,
        is_mock=agent.is_mock,
        episode_id=episode.episode_id,
        initial_object_balls=initial_objects,
        cleared=cleared,
        early_win=early_win,
        nine_ball_win=cleared or early_win,
        termination_reason=termination_reason,
        decisions_made=decisions_made,
        valid_outputs=valid_outputs,
        invalid_outputs=invalid_outputs,
        shots_executed=shots_executed,
        legal_pot_shots=legal_pot_shots,
        consecutive_legal_pots=consecutive_legal_pots,
        fouls=fouls,
        remaining_object_balls_end=remaining_end,
        total_decision_time_s=total_decision_time_s,
        total_sim_time_s=total_sim_time_s,
        shots=traces,
    )


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den > 0 else 0.0


def summarize_strategy_rows(
    strategy: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    model_load_time_s: float = 0.0,
) -> dict[str, Any]:
    """Compute all Group 2 evaluation metrics overall and broken down by initial ball count."""
    n = len(rows)
    total_shots = sum(int(r["shots_executed"]) for r in rows)
    total_pot_shots = sum(int(r["legal_pot_shots"]) for r in rows)
    total_consec_pots = sum(int(r["consecutive_legal_pots"]) for r in rows)
    total_fouls = sum(int(r["fouls"]) for r in rows)
    total_decisions = sum(int(r["decisions_made"]) for r in rows)
    total_valid = sum(int(r["valid_outputs"]) for r in rows)
    total_decision_s = sum(float(r["total_decision_time_s"]) for r in rows)
    total_sim_s = sum(float(r["total_sim_time_s"]) for r in rows)

    cleared_n = sum(int(r["cleared"]) for r in rows)
    early_n = sum(int(r["early_win"]) for r in rows)
    win_n = sum(int(r["nine_ball_win"]) for r in rows)
    term_counts = dict(Counter(str(r["termination_reason"]) for r in rows))

    by_ball_count: dict[str, dict[str, Any]] = {}
    counts_present = sorted({int(r["initial_object_balls"]) for r in rows})
    for count in counts_present:
        subset = [r for r in rows if int(r["initial_object_balls"]) == count]
        sn = len(subset)
        s_shots = sum(int(r["shots_executed"]) for r in subset)
        s_pot_shots = sum(int(r["legal_pot_shots"]) for r in subset)
        s_consec = sum(int(r["consecutive_legal_pots"]) for r in subset)
        s_fouls = sum(int(r["fouls"]) for r in subset)
        s_dec = sum(int(r["decisions_made"]) for r in subset)
        s_val = sum(int(r["valid_outputs"]) for r in subset)
        by_ball_count[str(count)] = {
            "episodes": sn,
            "clearance_rate": round(_safe_div(sum(int(r["cleared"]) for r in subset), sn), 6),
            "early_win_rate": round(_safe_div(sum(int(r["early_win"]) for r in subset), sn), 6),
            "nine_ball_win_rate": round(_safe_div(sum(int(r["nine_ball_win"]) for r in subset), sn), 6),
            "avg_consecutive_pots": round(_safe_div(s_consec, sn), 4),
            "single_shot_pot_rate": round(_safe_div(s_pot_shots, s_shots), 6),
            "foul_rate": round(_safe_div(s_fouls, s_shots), 6),
            "valid_output_rate": round(_safe_div(s_val, s_dec), 6),
        }

    is_mock = any(bool(int(r.get("is_mock", 0))) for r in rows)
    return {
        "strategy": strategy,
        "is_mock": is_mock,
        "episodes": n,
        "single_shot_pot_rate": round(_safe_div(total_pot_shots, total_shots), 6),
        "avg_consecutive_pots": round(_safe_div(total_consec_pots, n), 4),
        "clearance_rate": round(_safe_div(cleared_n, n), 6),
        "early_win_rate": round(_safe_div(early_n, n), 6),
        "nine_ball_win_rate": round(_safe_div(win_n, n), 6),
        "foul_rate": round(_safe_div(total_fouls, total_shots), 6),
        "valid_output_rate": round(_safe_div(total_valid, total_decisions), 6),
        "avg_decision_time_ms": round(_safe_div(total_decision_s, total_decisions) * 1000.0, 3),
        "avg_sim_time_ms": round(_safe_div(total_sim_s, total_shots) * 1000.0, 3),
        "model_load_time_s": round(model_load_time_s, 4),
        "total_decisions": total_decisions,
        "total_shots_executed": total_shots,
        "termination_counts": term_counts,
        "by_ball_count": by_ball_count,
    }


def _summary_to_flat_csv_row(summary: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "strategy": summary["strategy"],
        "is_mock": int(summary["is_mock"]),
        "episodes": summary["episodes"],
        "single_shot_pot_rate": summary["single_shot_pot_rate"],
        "avg_consecutive_pots": summary["avg_consecutive_pots"],
        "clearance_rate": summary["clearance_rate"],
        "early_win_rate": summary["early_win_rate"],
        "nine_ball_win_rate": summary["nine_ball_win_rate"],
        "foul_rate": summary["foul_rate"],
        "valid_output_rate": summary["valid_output_rate"],
        "avg_decision_time_ms": summary["avg_decision_time_ms"],
        "avg_sim_time_ms": summary["avg_sim_time_ms"],
        "model_load_time_s": summary["model_load_time_s"],
    }
    by_ball = summary.get("by_ball_count", {})
    for b in ("2", "3", "4", "5"):
        row[f"clearance_rate_{b}ball"] = by_ball[b]["clearance_rate"] if b in by_ball else ""
        row[f"win_rate_{b}ball"] = by_ball[b]["nine_ball_win_rate"] if b in by_ball else ""
    return row


def format_markdown_report_table(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Format a Markdown table matching Group 2 Handbook Section 7 Step 7."""
    if not summaries:
        return "_暂无评估结果_\n"

    names = [str(s["strategy"]) for s in summaries]

    def pct(val: Any) -> str:
        if val is None or val == "":
            return "—"
        return f"{float(val) * 100:.2f}%"

    def num(val: Any, fmt: str = "{:.3f}") -> str:
        if val is None or val == "":
            return "—"
        return fmt.format(float(val))

    rows_spec = [
        ("测试局数", lambda s: str(s["episodes"])),
        ("单杆进球率", lambda s: pct(s["single_shot_pot_rate"])),
        ("平均连续进球数", lambda s: num(s["avg_consecutive_pots"], "{:.3f}")),
        ("总体清台率", lambda s: pct(s["clearance_rate"])),
        ("2球清台率", lambda s: pct(s["by_ball_count"].get("2", {}).get("clearance_rate"))),
        ("3球清台率", lambda s: pct(s["by_ball_count"].get("3", {}).get("clearance_rate"))),
        ("4球清台率", lambda s: pct(s["by_ball_count"].get("4", {}).get("clearance_rate"))),
        ("5球清台率", lambda s: pct(s["by_ball_count"].get("5", {}).get("clearance_rate"))),
        ("提前进9率", lambda s: pct(s["early_win_rate"])),
        ("九球获胜率", lambda s: pct(s["nine_ball_win_rate"])),
        ("犯规率", lambda s: pct(s["foul_rate"])),
        ("合法输出率", lambda s: pct(s["valid_output_rate"])),
        ("平均决策时间 (ms)", lambda s: num(s["avg_decision_time_ms"], "{:.1f}")),
    ]

    lines = [
        "| 指标 | " + " | ".join(names) + " |",
        "|---|" + "|".join(["---:" for _ in names]) + "|",
    ]
    for label, fn in rows_spec:
        vals = [fn(s) for s in summaries]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    agents: Sequence[BaseAgent],
    episodes: Sequence[EpisodeSpec],
    output_dir: str | Path,
    *,
    candidate_mode: CandidateMode = DEFAULT_CANDIDATE_MODE,
    max_routes: int = DEFAULT_MAX_ROUTES,
    max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
    max_shots: int = 12,
    resume: bool = True,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Run a fair multi-strategy benchmark on identical episodes with resume & full logging.

    Outputs written to `output_dir`:
    - `episodes_checkpoint.jsonl`: per-episode rows (supports `--resume`)
    - `shots.jsonl`: per-shot full trace
    - `benchmark.csv`: per-episode CSV
    - `summary.csv` & `summary.json`: aggregated overall & per-ball-count metrics
    - `report_table.md`: Markdown comparison table
    - `errors.log`: error log for runtime / simulation / inference failures
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out / "episodes_checkpoint.jsonl"
    shots_path = out / "shots.jsonl"
    benchmark_csv_path = out / "benchmark.csv"
    summary_csv_path = out / "summary.csv"
    summary_json_path = out / "summary.json"
    report_md_path = out / "report_table.md"
    error_log_path = out / "errors.log"

    completed_rows: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, str]] = set()
    if resume and checkpoint_path.exists():
        for rec in load_jsonl(checkpoint_path):
            key = (str(rec["strategy"]), str(rec["episode_id"]))
            if key not in completed_keys:
                completed_keys.add(key)
                completed_rows.append(rec)
    elif not resume:
        for p in (checkpoint_path, shots_path):
            if p.exists():
                p.unlink()

    load_times: dict[str, float] = {}
    strategy_order: list[str] = []

    for agent in agents:
        if agent.name not in strategy_order:
            strategy_order.append(agent.name)
        try:
            load_times[agent.name] = agent.warmup()
        except Exception as exc:
            with error_log_path.open("a", encoding="utf-8") as err_f:
                err_f.write(f"[warmup][{agent.name}] {type(exc).__name__}: {exc}\n")
            raise

        for idx, ep in enumerate(episodes, start=1):
            key = (agent.name, ep.episode_id)
            if key in completed_keys:
                continue
            try:
                ep_res = run_episode(
                    agent,
                    ep,
                    candidate_mode=candidate_mode,
                    max_routes=max_routes,
                    max_candidates=max_candidates,
                    max_shots=max_shots,
                )
            except Exception as exc:
                with error_log_path.open("a", encoding="utf-8") as err_f:
                    err_f.write(
                        f"[episode][{agent.name}][{ep.episode_id}] {type(exc).__name__}: {exc}\n"
                    )
                logger.exception("Episode failed for %s on %s", agent.name, ep.episode_id)
                continue

            row = ep_res.to_csv_row()
            completed_rows.append(row)
            completed_keys.add(key)
            save_jsonl(checkpoint_path, [row], append=True)
            save_jsonl(shots_path, [asdict(s) for s in ep_res.shots], append=True)

            if ep_res.termination_reason in ("invalid_output", "simulation_error", "no_candidates"):
                with error_log_path.open("a", encoding="utf-8") as err_f:
                    err_f.write(
                        f"[termination][{agent.name}][{ep.episode_id}] reason={ep_res.termination_reason}\n"
                    )

            if progress_callback is not None:
                progress_callback(agent.name, idx, len(episodes), ep_res)

        agent.release()

    # Include any pre-existing strategies from resumed checkpoints in stable order.
    for r in completed_rows:
        sname = str(r["strategy"])
        if sname not in strategy_order:
            strategy_order.append(sname)

    summaries: list[dict[str, Any]] = []
    for sname in strategy_order:
        s_rows = [r for r in completed_rows if str(r["strategy"]) == sname]
        if not s_rows:
            continue
        summaries.append(
            summarize_strategy_rows(
                sname,
                s_rows,
                model_load_time_s=load_times.get(sname, 0.0),
            )
        )

    _write_csv(benchmark_csv_path, completed_rows)
    _write_csv(summary_csv_path, [_summary_to_flat_csv_row(s) for s in summaries])

    payload = {
        "config": {
            "candidate_mode": candidate_mode,
            "max_routes": max_routes,
            "max_candidates": max_candidates,
            "max_shots": max_shots,
            "num_episodes": len(episodes),
        },
        "strategies": summaries,
    }
    summary_json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_md_path.write_text(format_markdown_report_table(summaries), encoding="utf-8")
    return payload
