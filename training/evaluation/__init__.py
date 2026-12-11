"""CueMaster Group 2 unified strategy agents and evaluation framework."""

from .agents import (
    AgentDecision,
    BaseAgent,
    BaseQwenAgent,
    GRPOAgent,
    GreedyAgent,
    MockFirstAgent,
    MockRandomAgent,
    QwenAgentBase,
    QwenInferenceConfig,
    SFTAgent,
    create_agent,
)
from .evaluator import (
    EpisodeResult,
    ShotTrace,
    format_markdown_report_table,
    run_benchmark,
    run_episode,
    summarize_strategy_rows,
)

__all__ = [
    "AgentDecision",
    "BaseAgent",
    "BaseQwenAgent",
    "EpisodeResult",
    "GRPOAgent",
    "GreedyAgent",
    "MockFirstAgent",
    "MockRandomAgent",
    "QwenAgentBase",
    "QwenInferenceConfig",
    "SFTAgent",
    "ShotTrace",
    "create_agent",
    "format_markdown_report_table",
    "run_benchmark",
    "run_episode",
    "summarize_strategy_rows",
]
