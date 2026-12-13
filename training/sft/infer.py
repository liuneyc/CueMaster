"""Load a base model or LoRA adapter and select candidate actions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .protocol import (
    DataValidationError,
    parse_model_output,
    pretty_json,
    prompt_completion_from_item,
    read_jsonl,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def adapter_metadata(adapter_path: Path | None) -> dict[str, Any] | None:
    if adapter_path is None:
        return None
    metadata_path = adapter_path / "model_metadata.json"
    if not metadata_path.exists():
        return None
    return json.loads(metadata_path.read_text("utf-8"))


def load_model(
    model_name: str,
    adapter_path: Path | None,
    revision: str | None = None,
    cpu_dtype: str = "bfloat16",
) -> tuple[Any, Any, str, str | None]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    metadata = adapter_metadata(adapter_path)
    if metadata is not None:
        if metadata.get("base_model") != model_name:
            raise ValueError(
                f"adapter base model is {metadata.get('base_model')}, "
                f"but caller requested {model_name}"
            )
        revision = revision or metadata.get("base_model_revision")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        trust_remote_code=False,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        model_kwargs["dtype"] = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        device = "cuda"
    else:
        dtype_map = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        if cpu_dtype not in dtype_map:
            raise ValueError("cpu_dtype must be float32 or bfloat16")
        model_kwargs["dtype"] = dtype_map[cpu_dtype]
        device = "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if adapter_path is not None:
        if not adapter_path.exists():
            raise FileNotFoundError(f"adapter not found: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.to(device)
    model.eval()
    return model, tokenizer, device, revision


def generate_action(
    model: Any,
    tokenizer: Any,
    device: str,
    prompt: list[dict[str, str]],
    candidates: list[dict[str, Any]],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
) -> dict[str, Any]:
    import torch

    prompt_text = tokenizer.apply_chat_template(
        prompt,
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    )
    input_length = encoded["input_ids"].shape[1]
    encoded = {key: value.to(device) for key, value in encoded.items()}
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
    else:
        generation_kwargs.update(
            {"temperature": None, "top_p": None, "top_k": None}
        )
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**encoded, **generation_kwargs)
    elapsed_ms = (time.perf_counter() - started) * 1000
    new_tokens = generated[0, input_length:]
    raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    candidate_id, error = parse_model_output(raw_output, candidates)
    return {
        "candidate_id": candidate_id,
        "valid_output": candidate_id is not None,
        "parse_error": error,
        "raw_output": raw_output,
        "prompt_tokens": input_length,
        "generated_tokens": int(new_tokens.shape[0]),
        "decision_time_ms": round(elapsed_ms, 3),
    }


def run_inference(
    input_path: Path,
    output_path: Path,
    model_name: str,
    adapter_path: Path | None,
    limit: int | None,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    revision: str | None = None,
    cpu_dtype: str = "bfloat16",
    resume: bool = False,
) -> dict[str, Any]:
    rows = read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]
    model, tokenizer, device, revision = load_model(
        model_name,
        adapter_path,
        revision,
        cpu_dtype=cpu_dtype,
    )
    existing: dict[int, dict[str, Any]] = {}
    if resume and output_path.exists():
        for line in output_path.read_text("utf-8").splitlines():
            if line.strip():
                prediction = json.loads(line)
                row_number = int(prediction["row"])
                if 1 <= row_number <= len(rows):
                    existing[row_number] = prediction
    predictions: list[dict[str, Any]] = [existing[key] for key in sorted(existing)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle = output_path.open(
        "a" if existing else "w",
        encoding="utf-8",
        newline="\n",
    )
    if not existing:
        handle.close()
        handle = output_path.open("w", encoding="utf-8", newline="\n")
    for index, row in enumerate(rows, start=1):
        if index in existing:
            print(f"inference {index}/{len(rows)} resumed", flush=True)
            continue
        prompt, expected = prompt_completion_from_item(row)
        payload = json.loads(prompt[1]["content"])
        result = generate_action(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=prompt,
            candidates=payload["candidates"],
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
        )
        prediction = {
            "row": index,
            "expected_candidate_id": expected,
            "exact_match": (
                result["candidate_id"] is not None
                and result["candidate_id"] == expected
            ),
            **result,
        }
        predictions.append(prediction)
        handle.write(
            json.dumps(prediction, ensure_ascii=False, separators=(",", ":"))
            + "\n"
        )
        handle.flush()
        print(
            f"inference {index}/{len(rows)} valid={result['valid_output']} "
            f"match={predictions[-1]['exact_match']} output={result['raw_output']!r}",
            flush=True,
        )
    handle.close()
    predictions = sorted(predictions, key=lambda item: int(item["row"]))
    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "model": model_name,
        "revision": revision,
        "adapter": str(adapter_path) if adapter_path else None,
        "device": device,
        "cpu_dtype": cpu_dtype if device == "cpu" else None,
        "rows": len(predictions),
        "valid_outputs": sum(row["valid_output"] for row in predictions),
        "exact_matches": sum(row["exact_match"] for row in predictions),
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature if do_sample else None,
        "resume": resume,
    }
    print(pretty_json(summary), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--cpu-dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.do_sample and args.temperature <= 0:
        raise ValueError("--temperature must be positive when --do-sample is used")
    run_inference(
        input_path=args.input,
        output_path=args.output,
        model_name=args.model,
        adapter_path=args.adapter,
        revision=args.revision,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        cpu_dtype=args.cpu_dtype,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

