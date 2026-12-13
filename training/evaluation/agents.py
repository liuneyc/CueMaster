"""Unified strategy agent interface and implementations for CueMaster Group 2.

Every strategy exposes the unified interface:
    action_id = agent.select_action(balls=balls, candidates=candidates)

and the richer diagnostic variant:
    decision = agent.select_action_detailed(balls=balls, candidates=candidates)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import gc
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any, Literal, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from backend.physics import LENGTH, Outcome
from backend.planner import OFFSETS, WINS, trial
from training.common.physics_adapter import balls_to_layout
from training.common.prompting import ParseResult, PromptStyle, build_messages, parse_action_response
from training.common.protocol import normalize_candidate

InferenceBackend = Literal["hf", "openai_api"]


@dataclass
class AgentDecision:
    """Detailed result of one policy decision step."""

    action_id: str | None
    valid_output: bool
    decision_time_s: float
    raw_output: str = ""
    error: str | None = None
    strict_json: bool = True
    meta: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Unified base class for all CueMaster Group 2 decision policies."""

    name: str = "base"
    is_mock: bool = False

    def __init__(self, name: str | None = None) -> None:
        if name is not None:
            self.name = name
        self.load_time_s: float = 0.0

    def warmup(self) -> float:
        """Optional explicit model loading hook; returns load time in seconds."""
        return self.load_time_s

    def release(self) -> None:
        """Optional hook to free GPU/CPU memory after finishing this strategy."""
        return None

    def select_action(
        self,
        balls: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]],
    ) -> str | None:
        """Unified Group 2 decision interface returning chosen `action_id` (or None if invalid)."""
        decision = self.select_action_detailed(balls=balls, candidates=candidates)
        return decision.action_id if decision.valid_output else None

    @abstractmethod
    def select_action_detailed(
        self,
        balls: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]],
    ) -> AgentDecision:
        """Select a candidate action and return full timing/validity telemetry."""


class GreedyAgent(BaseAgent):
    """Single-shot greedy baseline using ONLY current-stroke physics (zero lookahead).

    Strict fairness guarantees:
    - Never reads `best_action_id`, `action_outcomes`, or any future rollout data.
    - Never performs next-shot lookahead (unlike `backend/planner.py`'s `positional` policy).
    - Ranks candidates by current-stroke legal pot/win outcome, optional 3-offset angle
      stability (`OFFSETS = (-0.65, 0.0, 0.65)` matching `backend/planner.py`), and
      lower geometric difficulty / speed / spin magnitude.
    """

    name = "greedy"

    def __init__(
        self,
        name: str = "greedy",
        *,
        use_offset_stability: bool = True,
    ) -> None:
        super().__init__(name=name)
        self.use_offset_stability = use_offset_stability

    @staticmethod
    def _single_shot_pot_ok(result, first: int, target: int, pocket: str) -> bool:
        if result is None or result.first != first:
            return False
        if result.outcome in WINS:
            return True
        if result.outcome == Outcome.CONTINUE:
            if pocket:
                return result.pocketed.get(target) == pocket or len(result.pocketed) > 0
            return len(result.pocketed) > 0
        return False

    @staticmethod
    def _candidate_difficulty(cand: Mapping[str, Any]) -> float:
        cut = float(cand.get("cut", 45.0))
        travel = float(cand.get("travel", LENGTH))
        return cut / 75.0 + travel / LENGTH

    def select_action_detailed(
        self,
        balls: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]],
    ) -> AgentDecision:
        start = perf_counter()
        if not candidates:
            return AgentDecision(
                action_id=None,
                valid_output=False,
                decision_time_s=perf_counter() - start,
                error="no_candidates",
            )

        layout = balls_to_layout(balls)
        best_action_id: str | None = None
        best_score: tuple[Any, ...] | None = None
        best_meta: dict[str, Any] = {}

        for raw in candidates:
            cand = normalize_candidate(raw)
            aid = cand["action_id"]
            angle = cand["angle"]
            speed = cand["speed"]
            tip_y = cand["tipY"]
            first = cand["first"]
            target = cand["target"]
            pocket = cand.get("pocket", "")
            difficulty = self._candidate_difficulty(cand)

            # Evaluate center stroke in real physics (single-shot only).
            center = trial(layout, angle, speed, tip_y)
            potted = self._single_shot_pot_ok(center, first, target, pocket)
            is_win = bool(center is not None and center.outcome in WINS)
            is_legal_nonfoul = bool(
                center is not None and center.outcome in (Outcome.CLEAR, Outcome.EARLY, Outcome.CONTINUE, Outcome.MISS)
            )
            potted_count = (
                sum(1 for bid in center.pocketed if bid != 0)
                if (center is not None and potted)
                else 0
            )

            hits = 0
            win_hits = 0
            if potted:
                hits = 1
                win_hits = int(is_win)
                if self.use_offset_stability:
                    for offset in OFFSETS:
                        if offset == 0:
                            continue
                        sample = trial(layout, (angle + offset) % 360.0, speed, tip_y)
                        if self._single_shot_pot_ok(sample, first, target, pocket):
                            hits += 1
                            win_hits += int(sample.outcome in WINS)

            # Pure single-shot ranking key:
            # 1. Legal pot > legal miss > foul/sim-error
            # 2. Immediate win > non-win pot
            # 3. 3-offset stability hits (matching backend/planner.py Shot.key)
            # 4. More balls potted on this single stroke
            # 5. Lower geometric difficulty, lower speed, less spin
            score_key = (
                int(potted),
                int(is_legal_nonfoul),
                int(is_win),
                win_hits,
                hits,
                potted_count,
                -difficulty,
                -speed,
                -abs(tip_y),
            )
            if best_score is None or score_key > best_score:
                best_score = score_key
                best_action_id = aid
                best_meta = {
                    "potted": potted,
                    "is_win": is_win,
                    "hits": hits,
                    "win_hits": win_hits,
                    "difficulty": round(difficulty, 4),
                }

        return AgentDecision(
            action_id=best_action_id,
            valid_output=best_action_id is not None,
            decision_time_s=perf_counter() - start,
            raw_output=json.dumps({"action_id": best_action_id}, ensure_ascii=False),
            meta=best_meta,
        )


@dataclass
class QwenInferenceConfig:
    """Shared inference configuration across BaseQwen, SFT, and GRPO agents."""

    backend: InferenceBackend = "hf"
    model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    model_revision: str | None = None
    adapter_path: str | None = None
    prompt_style: PromptStyle = "v1"
    # OpenAI-compatible HTTP backend settings (e.g., vLLM / DashScope / Ollama)
    api_base_url: str | None = None
    api_key: str | None = None
    api_key_env: str = "CUEMASTER_LLM_API_KEY"
    timeout_s: float = 30.0
    # Shared deterministic decoding parameters for fair evaluation
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int = 64
    include_table_info: bool = True
    require_strict_json: bool = False
    # Local HuggingFace loading options
    device_map: str = "auto"
    torch_dtype: str = "auto"
    trust_remote_code: bool = False


class QwenAgentBase(BaseAgent):
    """Shared Qwen policy base class ensuring identical prompts, decoding, and parsing.

    Supports two backends:
    - ``hf``: local `transformers` (+ optional `peft` LoRA adapter for SFT/GRPO).
    - ``openai_api``: OpenAI-compatible `/chat/completions` HTTP endpoint.
    """

    def __init__(self, name: str, config: QwenInferenceConfig) -> None:
        super().__init__(name=name)
        self.config = config
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded: bool = False

    def _resolve_api_url(self) -> str:
        base = (self.config.api_base_url or os.getenv("CUEMASTER_LLM_BASE_URL", "")).strip().rstrip("/")
        if not base:
            raise RuntimeError(
                f"{self.name}: openai_api backend requires api_base_url or CUEMASTER_LLM_BASE_URL."
            )
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _resolve_api_key(self) -> str:
        if self.config.api_key is not None:
            return self.config.api_key.strip()
        return os.getenv(self.config.api_key_env, "").strip()

    def warmup(self) -> float:
        """Load local HF/PEFT weights (if backend='hf') and record `load_time_s`."""
        if self._loaded:
            return self.load_time_s
        if self.config.backend == "openai_api":
            # Validate URL eagerly so misconfigurations fail fast.
            self._resolve_api_url()
            self._loaded = True
            self.load_time_s = 0.0
            return 0.0

        start = perf_counter()
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                f"{self.name}: local 'hf' backend requires `torch` and `transformers`. "
                "Install them in your GPU training/inference environment, or use backend='openai_api'."
            ) from exc

        dtype: Any
        if self.config.torch_dtype != "auto":
            dtype = getattr(torch, self.config.torch_dtype, torch.float16)
        elif torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        revision = self.config.model_revision
        if revision is None and self.config.adapter_path:
            adapter_cfg = Path(self.config.adapter_path) / "adapter_config.json"
            if adapter_cfg.exists():
                try:
                    revision = json.loads(adapter_cfg.read_text(encoding="utf-8")).get("revision")
                except (OSError, ValueError):
                    revision = None

        tokenizer_source = self.config.model_name_or_path
        if self.config.adapter_path and (Path(self.config.adapter_path) / "tokenizer_config.json").exists():
            tokenizer_source = self.config.adapter_path

        tok_kwargs: dict[str, Any] = {"trust_remote_code": self.config.trust_remote_code}
        if tokenizer_source == self.config.model_name_or_path and revision:
            tok_kwargs["revision"] = revision
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tok_kwargs)
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        use_device_map = self.config.device_map not in ("auto", "cuda", "cpu", None, "")
        model_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "trust_remote_code": self.config.trust_remote_code,
        }
        if use_device_map:
            model_kwargs["device_map"] = self.config.device_map
        if revision and not Path(self.config.model_name_or_path).exists():
            model_kwargs["revision"] = revision
        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name_or_path,
            **model_kwargs,
        )

        if self.config.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError(
                    f"{self.name}: loading LoRA adapter '{self.config.adapter_path}' requires `peft`."
                ) from exc
            adapter_dir = Path(self.config.adapter_path)
            if not adapter_dir.exists():
                raise FileNotFoundError(
                    f"{self.name}: adapter path does not exist: {adapter_dir}"
                )
            base_model = PeftModel.from_pretrained(base_model, str(adapter_dir))

        if not use_device_map:
            target_device = (
                self.config.device_map
                if self.config.device_map in ("cuda", "cpu")
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            base_model = base_model.to(target_device)

        base_model.eval()
        self._model = base_model
        self._loaded = True
        self.load_time_s = perf_counter() - start
        return self.load_time_s

    def release(self) -> None:
        """Unload local HF/PEFT model and clear CUDA cache between strategies."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._loaded = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _generate_hf(self, messages: list[dict[str, str]]) -> str:
        import torch

        if not self._loaded:
            self.warmup()

        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        device = getattr(self._model, "device", None)
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}

        do_sample = self.config.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.config.temperature
            gen_kwargs["top_p"] = self.config.top_p

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][prompt_len:]
        return self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _generate_openai_api(self, messages: list[dict[str, str]]) -> str:
        url = self._resolve_api_url()
        api_key = self._resolve_api_key()
        body = {
            "model": self.config.model_name_or_path,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_new_tokens,
        }
        req = Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if api_key:
            req.add_unredirected_header("Authorization", f"Bearer {api_key}")

        with urlopen(req, timeout=self.config.timeout_s) as resp:
            payload = json.loads(resp.read(512 * 1024).decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        return content.strip() if isinstance(content, str) else ""

    def _generate_raw(self, messages: list[dict[str, str]]) -> str:
        if self.config.backend == "hf":
            return self._generate_hf(messages)
        if self.config.backend == "openai_api":
            return self._generate_openai_api(messages)
        raise ValueError(f"Unsupported inference backend: {self.config.backend!r}")

    def select_action_detailed(
        self,
        balls: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]],
    ) -> AgentDecision:
        if not candidates:
            return AgentDecision(
                action_id=None,
                valid_output=False,
                decision_time_s=0.0,
                error="no_candidates",
            )

        # Ensure model loading time is NOT charged to per-shot decision latency.
        if not self._loaded:
            self.warmup()

        valid_ids = [normalize_candidate(c)["action_id"] for c in candidates]
        messages = build_messages(
            balls,
            candidates,
            include_table_info=self.config.include_table_info,
            prompt_style=self.config.prompt_style,
        )

        start = perf_counter()
        try:
            raw_text = self._generate_raw(messages)
        except (HTTPError, URLError, TimeoutError, OSError, KeyError, IndexError, ValueError) as exc:
            return AgentDecision(
                action_id=None,
                valid_output=False,
                decision_time_s=perf_counter() - start,
                raw_output="",
                error=f"inference_error:{type(exc).__name__}:{exc}",
                strict_json=False,
            )
        elapsed = perf_counter() - start

        parsed: ParseResult = parse_action_response(
            raw_text,
            valid_ids,
            require_strict_json=self.config.require_strict_json,
        )
        return AgentDecision(
            action_id=parsed.action_id if parsed.is_valid else None,
            valid_output=parsed.is_valid,
            decision_time_s=elapsed,
            raw_output=raw_text,
            error=parsed.error,
            strict_json=parsed.strict_json,
            meta={"parsed_key": parsed.parsed_key, "extracted_id": parsed.action_id},
        )


class BaseQwenAgent(QwenAgentBase):
    """Unmodified base Qwen instruct model (zero task-specific fine-tuning)."""

    name = "base_qwen"

    def __init__(
        self,
        config: QwenInferenceConfig | None = None,
        *,
        name: str = "base_qwen",
    ) -> None:
        cfg = config or QwenInferenceConfig()
        if cfg.adapter_path is not None:
            raise ValueError("BaseQwenAgent must not load a fine-tuned adapter_path.")
        super().__init__(name=name, config=cfg)


class SFTAgent(QwenAgentBase):
    """Qwen model fine-tuned via Supervised Fine-Tuning (苏果's deliverable)."""

    name = "sft"

    def __init__(
        self,
        config: QwenInferenceConfig | None = None,
        *,
        adapter_path: str | None = None,
        name: str = "sft",
    ) -> None:
        cfg = config or QwenInferenceConfig()
        if adapter_path is not None:
            cfg = QwenInferenceConfig(**{**cfg.__dict__, "adapter_path": adapter_path})
        super().__init__(name=name, config=cfg)


class GRPOAgent(QwenAgentBase):
    """Qwen model further post-trained via GRPO reinforcement learning (吴博's deliverable)."""

    name = "grpo"

    def __init__(
        self,
        config: QwenInferenceConfig | None = None,
        *,
        adapter_path: str | None = None,
        name: str = "grpo",
    ) -> None:
        cfg = config or QwenInferenceConfig()
        if adapter_path is not None:
            cfg = QwenInferenceConfig(**{**cfg.__dict__, "adapter_path": adapter_path})
        super().__init__(name=name, config=cfg)


class MockFirstAgent(BaseAgent):
    """[MOCK / SMOKE-TEST ONLY] Always selects the first shuffled candidate."""

    name = "mock_first"
    is_mock = True

    def __init__(self, name: str = "mock_first") -> None:
        super().__init__(name=name)

    def select_action_detailed(
        self,
        balls: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]],
    ) -> AgentDecision:
        start = perf_counter()
        if not candidates:
            return AgentDecision(None, False, perf_counter() - start, error="no_candidates")
        aid = normalize_candidate(candidates[0])["action_id"]
        return AgentDecision(
            action_id=aid,
            valid_output=True,
            decision_time_s=perf_counter() - start,
            raw_output=json.dumps({"action_id": aid}),
            meta={"mock": True},
        )


class MockRandomAgent(BaseAgent):
    """[MOCK / SMOKE-TEST ONLY] Uniformly samples a random candidate with a fixed seed."""

    name = "mock_random"
    is_mock = True

    def __init__(self, seed: int = 42, name: str = "mock_random") -> None:
        super().__init__(name=name)
        self._rng = Random(seed)

    def select_action_detailed(
        self,
        balls: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]],
    ) -> AgentDecision:
        start = perf_counter()
        if not candidates:
            return AgentDecision(None, False, perf_counter() - start, error="no_candidates")
        chosen = self._rng.choice(list(candidates))
        aid = normalize_candidate(chosen)["action_id"]
        return AgentDecision(
            action_id=aid,
            valid_output=True,
            decision_time_s=perf_counter() - start,
            raw_output=json.dumps({"action_id": aid}),
            meta={"mock": True},
        )


def create_agent(
    strategy: str,
    *,
    backend: InferenceBackend = "hf",
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    model_revision: str | None = None,
    prompt_style: PromptStyle = "v1",
    sft_adapter: str | None = None,
    sft_model: str | None = None,
    grpo_adapter: str | None = None,
    grpo_model: str | None = None,
    api_base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str = "CUEMASTER_LLM_API_KEY",
    temperature: float = 0.0,
    max_new_tokens: int = 64,
    include_table_info: bool = True,
    greedy_offset_stability: bool = True,
    seed: int = 42,
) -> BaseAgent:
    """Factory creating a unified strategy agent by canonical strategy name."""
    key = strategy.strip().lower()
    if key == "greedy":
        return GreedyAgent(use_offset_stability=greedy_offset_stability)
    if key == "mock_first":
        return MockFirstAgent()
    if key == "mock_random":
        return MockRandomAgent(seed=seed)

    common_cfg = dict(
        backend=backend,
        model_revision=model_revision,
        prompt_style=prompt_style,
        api_base_url=api_base_url,
        api_key=api_key,
        api_key_env=api_key_env,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        include_table_info=include_table_info,
    )
    if key == "base_qwen":
        return BaseQwenAgent(
            QwenInferenceConfig(model_name_or_path=base_model, adapter_path=None, **common_cfg)
        )
    if key == "sft":
        if backend == "hf" and not sft_adapter and not sft_model:
            raise ValueError("SFT strategy with 'hf' backend requires --sft-adapter or --sft-model.")
        return SFTAgent(
            QwenInferenceConfig(
                model_name_or_path=sft_model or base_model,
                adapter_path=sft_adapter,
                **common_cfg,
            )
        )
    if key == "grpo":
        if backend == "hf" and not grpo_adapter and not grpo_model:
            raise ValueError("GRPO strategy with 'hf' backend requires --grpo-adapter or --grpo-model.")
        return GRPOAgent(
            QwenInferenceConfig(
                model_name_or_path=grpo_model or base_model,
                adapter_path=grpo_adapter,
                **common_cfg,
            )
        )
    raise ValueError(
        f"Unknown strategy {strategy!r}. Expected one of: greedy, base_qwen, sft, grpo, mock_first, mock_random."
    )
