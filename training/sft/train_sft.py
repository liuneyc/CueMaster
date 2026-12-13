"""LoRA/QLoRA SFT training for CueMaster candidate selection."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "training" / "sft" / "config.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: configuration must be a mapping")
    return value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def resolve_revision(model_name_or_path: str) -> str | None:
    path = Path(model_name_or_path)
    if path.exists() or "/" not in model_name_or_path:
        return None
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_name_or_path).sha
    except Exception as error:
        print(f"warning: could not resolve model revision: {error}", flush=True)
        return None


def environment() -> dict[str, Any]:
    import accelerate
    import datasets
    import peft
    import torch
    import transformers
    import trl

    gpu = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu = {
            "name": properties.name,
            "total_memory_gb": round(properties.total_memory / 1024**3, 2),
            "bf16_supported": torch.cuda.is_bf16_supported(),
        }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
        "accelerate": accelerate.__version__,
        "datasets": datasets.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu,
        "cpu_threads": torch.get_num_threads(),
    }


def latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, path))
    return max(checkpoints, default=(0, None))[1]


def ensure_no_truncation(dataset: Any, tokenizer: Any, max_length: int) -> None:
    violations = []
    for index in range(len(dataset)):
        row = dataset[index]
        text = tokenizer.apply_chat_template(
            row["prompt"] + row["completion"],
            tokenize=False,
            add_generation_prompt=False,
        )
        token_length = len(tokenizer(text, add_special_tokens=False).input_ids)
        if token_length > max_length:
            violations.append((index, token_length))
    if violations:
        preview = violations[:5]
        raise ValueError(
            "Refusing to truncate candidate actions or answer. "
            f"Rows over max_length={max_length}: {preview}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", default=None)
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--validation-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint path, or 'auto' to use the latest checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    overrides: dict[str, Any] = {}
    if args.model:
        overrides.setdefault("model", {})["name_or_path"] = args.model
    if args.train_file:
        overrides.setdefault("data", {})["train_file"] = str(args.train_file)
    if args.validation_file:
        overrides.setdefault("data", {})["validation_file"] = str(
            args.validation_file
        )
    if args.output_dir:
        overrides.setdefault("runtime", {})["output_dir"] = str(args.output_dir)
    if args.max_steps is not None:
        overrides.setdefault("training", {})["max_steps"] = args.max_steps
    if args.max_samples is not None:
        overrides.setdefault("data", {})["max_samples"] = args.max_samples
    if args.max_length is not None:
        overrides.setdefault("training", {})["max_length"] = args.max_length
    if args.learning_rate is not None:
        overrides.setdefault("training", {})["learning_rate"] = args.learning_rate
    if args.epochs is not None:
        overrides.setdefault("training", {})["num_train_epochs"] = args.epochs
    config = deep_merge(config, overrides)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    runtime = config["runtime"]
    training = config["training"]
    data_config = config["data"]
    model_config = config["model"]
    lora_config = config["lora"]
    seed = int(training["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if runtime.get("cpu_threads"):
        torch.set_num_threads(int(runtime["cpu_threads"]))
    train_file = resolve_path(data_config["train_file"])
    validation_file = resolve_path(data_config["validation_file"])
    if not train_file.exists() or not validation_file.exists():
        raise FileNotFoundError(
            f"prepared datasets not found: {train_file}, {validation_file}"
        )
    output_dir = resolve_path(runtime["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = Dataset.from_json(str(train_file))
    validation_dataset = Dataset.from_json(str(validation_file))
    max_samples = data_config.get("max_samples")
    if max_samples:
        max_samples = int(max_samples)
        train_dataset = train_dataset.select(
            range(min(max_samples, len(train_dataset)))
        )
        validation_dataset = validation_dataset.select(
            range(min(max_samples, len(validation_dataset)))
        )

    cuda_available = torch.cuda.is_available()
    precision = str(training.get("precision", "auto")).lower()
    cpu_dtype = str(training.get("cpu_dtype", "float32")).lower()
    use_bf16 = (
        cuda_available
        and precision in {"auto", "bf16"}
        and torch.cuda.is_bf16_supported()
    )
    use_fp16 = cuda_available and (
        precision == "fp16" or (precision == "auto" and not use_bf16)
    )
    if not cuda_available and precision not in {"auto", "fp32", "bfloat16"}:
        raise ValueError(
            "CPU training supports fp32 or bfloat16 model weights in this module"
        )
    if not cuda_available and cpu_dtype not in {"float32", "bfloat16"}:
        raise ValueError("training.cpu_dtype must be float32 or bfloat16")

    model_name = model_config["name_or_path"]
    revision = model_config.get("revision") or resolve_revision(model_name)
    trust_remote_code = bool(model_config.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        trust_remote_code=trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    max_length = int(training["max_length"])
    ensure_no_truncation(
        train_dataset,
        tokenizer,
        max_length,
    )
    eval_strategy = str(training.get("eval_strategy", "no"))
    if eval_strategy != "no":
        ensure_no_truncation(
            validation_dataset,
            tokenizer,
            max_length,
        )

    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    use_qlora = bool(model_config.get("use_qlora", False))
    if use_qlora and not cuda_available:
        raise RuntimeError("QLoRA requires a CUDA device in this configuration")
    if use_qlora:
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=str(
                    model_config.get("bnb_4bit_quant_type", "nf4")
                ),
                bnb_4bit_use_double_quant=bool(
                    model_config.get("bnb_4bit_use_double_quant", True)
                ),
                bnb_4bit_compute_dtype=(
                    torch.bfloat16 if use_bf16 else torch.float16
                ),
            )
            model_kwargs["device_map"] = "auto"
        except ImportError as error:
            raise RuntimeError(
                "QLoRA requires bitsandbytes; install the GPU optional requirements"
            ) from error
    elif cuda_available:
        model_kwargs["dtype"] = torch.bfloat16 if use_bf16 else torch.float16
    else:
        model_kwargs["dtype"] = (
            torch.bfloat16 if cpu_dtype == "bfloat16" else torch.float32
        )

    print(f"loading base model {model_name} revision={revision}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if use_qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(training.get("gradient_checkpointing", True)),
        )
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    peft_config = LoraConfig(
        r=int(lora_config["r"]),
        lora_alpha=int(lora_config["alpha"]),
        lora_dropout=float(lora_config["dropout"]),
        bias=str(lora_config.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=list(lora_config["target_modules"]),
    )
    save_strategy = str(training.get("save_strategy", "epoch"))
    configured_optimizer = training.get("optim")
    optimizer = (
        str(configured_optimizer)
        if configured_optimizer
        else ("adamw_torch_fused" if cuda_available else "adamw_torch")
    )
    sft_config = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(
            training["per_device_train_batch_size"]
        ),
        per_device_eval_batch_size=int(
            training.get("per_device_eval_batch_size", 1)
        ),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        learning_rate=float(training["learning_rate"]),
        num_train_epochs=float(training["num_train_epochs"]),
        max_steps=int(training.get("max_steps", -1)),
        warmup_ratio=float(training.get("warmup_ratio", 0.0)),
        logging_steps=int(training.get("logging_steps", 1)),
        save_strategy=save_strategy,
        save_steps=float(training.get("save_steps", 100)),
        save_total_limit=int(training.get("save_total_limit", 2)),
        eval_strategy=eval_strategy,
        eval_steps=(
            float(training["eval_steps"])
            if training.get("eval_steps") is not None
            else None
        ),
        seed=seed,
        data_seed=seed,
        bf16=use_bf16,
        fp16=use_fp16,
        use_cpu=not cuda_available,
        logging_first_step=True,
        report_to=[],
        max_length=max_length,
        truncation_mode="keep_start",
        completion_only_loss=True,
        packing=False,
        padding_free=False,
        pad_to_multiple_of=None,
        gradient_checkpointing=bool(training.get("gradient_checkpointing", False)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=int(runtime.get("dataloader_num_workers", 0)),
        dataloader_pin_memory=cuda_available,
        remove_unused_columns=True,
        optim=optimizer,
        disable_tqdm=bool(runtime.get("disable_tqdm", False)),
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset if eval_strategy != "no" else None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()
    trainable = sum(
        parameter.numel()
        for parameter in trainer.model.parameters()
        if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in trainer.model.parameters())
    started = time.perf_counter()
    resume_path = args.resume_from_checkpoint
    if resume_path == "auto":
        checkpoint = latest_checkpoint(output_dir)
        resume_path = str(checkpoint) if checkpoint else None
    train_result = trainer.train(
        resume_from_checkpoint=resume_path,
    )
    elapsed_seconds = time.perf_counter() - started
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    evaluation_metrics = None
    if eval_strategy != "no":
        evaluation_metrics = trainer.evaluate()

    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    metadata = {
        "base_model": model_name,
        "base_model_revision": revision,
        "training_mode": "qlora" if use_qlora else "lora",
        "train_file": display_path(train_file),
        "validation_file": display_path(validation_file),
        "train_samples_used": len(train_dataset),
        "validation_samples_used": len(validation_dataset),
        "completion_only_loss": True,
        "max_length": max_length,
        "model_dtype_on_cpu": cpu_dtype if not cuda_available else None,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": round(100 * trainable / total, 6),
        "environment": environment(),
        "output_dir": display_path(output_dir),
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    model_card = f"""# CueMaster SFT adapter

Base model: `{model_name}`

Base revision: `{revision}`

Training mode: `{metadata['training_mode']}`

Train samples used: {len(train_dataset)}

Completion-only loss: true

This adapter selects one legal candidate id for a nine-ball residual layout. Load it with `training.sft.agent.SFTAgent` or `transformers` + `peft`. The training log and exact parameters are stored beside this file.
"""
    (output_dir / "README.md").write_text(model_card, encoding="utf-8")
    history = trainer.state.log_history
    training_log = {
        "schema": "cuemaster-sft-training-log-v1",
        "status": "completed",
        "started_unix": time.time() - elapsed_seconds,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "metrics": train_result.metrics,
        "evaluation_metrics": evaluation_metrics,
        "log_history": history,
        "best_metric": trainer.state.best_metric,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "model_metadata": metadata,
    }
    (output_dir / "training_log.json").write_text(
        json.dumps(training_log, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "output_dir": str(output_dir),
                "elapsed_seconds": training_log["elapsed_seconds"],
                "global_step": training_log["global_step"],
                "train_samples_used": len(train_dataset),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

