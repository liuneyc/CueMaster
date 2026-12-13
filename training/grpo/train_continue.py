"""Single/multiple GPU GRPO continued from Su Guo's verified SFT adapter."""

import argparse
import hashlib
import json
import os
import statistics
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from .v2 import BASE_ID, REVISION, SFT_SHA256, load_data, score, summarize


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                                    default=str) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path)
    parser.add_argument("--base-model", default=BASE_ID)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    parser.add_argument("--max-completion-length", type=int, default=32)
    parser.add_argument("--max-hours", type=float, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--evaluation-adapter", type=Path)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    parser.add_argument("--initial-sha256", required=True)
    args = parser.parse_args()
    splits, table, data_report = load_data(args.data)
    if args.validate_only:
        print(json.dumps(data_report, ensure_ascii=False))
        return
    if not args.output or not args.sft_adapter:
        parser.error("Training requires --output and --sft-adapter")
    if args.output.exists():
        raise ValueError("Use a new output directory")
    adapter_hash = hashlib.sha256((args.sft_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    if adapter_hash != SFT_SHA256:
        raise ValueError("SFT adapter does not match the delivered checkpoint")
    sft_config = json.loads((args.sft_adapter / "adapter_config.json").read_text())
    if sft_config["base_model_name_or_path"] != BASE_ID or sft_config["revision"] != REVISION:
        raise ValueError("Unexpected SFT base model/revision")

    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from peft import PeftModel, get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use Ampere or newer NVIDIA GPUs with BF16 support")
    rank, world, local_rank = (int(os.environ.get(key, default)) for key, default in
                               (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    torch.cuda.set_device(local_rank)
    if args.num_generations < 2 or world * args.gradient_accumulation % args.num_generations:
        raise ValueError("World size times gradient accumulation must be divisible by group size")
    if min(args.max_steps, args.max_hours, args.learning_rate) <= 0:
        raise ValueError("Steps, time and learning rate must be positive")
    set_seed(args.seed)
    config = GRPOConfig(
        output_dir=str(args.output), remove_unused_columns=False, max_steps=args.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.gradient_accumulation,
        num_generations=args.num_generations, temperature=args.temperature, top_p=1.0,
        max_prompt_length=args.max_prompt_length, max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate, beta=0.0, bf16=True, tf32=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, logging_steps=1, logging_first_step=True,
        save_strategy="steps", save_steps=50, save_total_limit=2, save_only_model=True,
        report_to="none", seed=args.seed, data_seed=args.seed, disable_dropout=True,
        mask_truncated_completions=True, dataloader_num_workers=0,
    )
    # TrainingArguments initializes distributed execution under torchrun.
    device = config.device
    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter, padding_side="left")
    lengths = []
    for row in splits["train"] + splits["validation"]:
        length = len(tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True))
        if length > args.max_prompt_length:
            raise ValueError(f"Prompt would be truncated: {row['state_id']}: {length}")
        lengths.append(length)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, revision=REVISION if args.base_model == BASE_ID else None,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    if args.base_model != BASE_ID:
        weights = Path(args.base_model) / "model.safetensors"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee":
            raise ValueError("Local base weights differ from SFT model")
    initial_hash = hashlib.sha256((args.initial_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    if initial_hash != args.initial_sha256:
        raise ValueError("Continuation adapter checksum differs")
    initial_config = json.loads((args.initial_adapter / "adapter_config.json").read_text())
    if initial_config["base_model_name_or_path"] != BASE_ID or initial_config["revision"] != REVISION:
        raise ValueError("Continuation adapter uses another base model")
    selected_adapter = args.evaluation_adapter or args.initial_adapter
    model = PeftModel.from_pretrained(model, str(selected_adapter), is_trainable=not args.eval_only)
    model.peft_config["default"].base_model_name_or_path = BASE_ID
    model.peft_config["default"].revision = REVISION
    model.to(device)
    model.enable_input_require_grads()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    initial = {n: p.detach().cpu().clone() for n, p in trainable.items()}
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        write(args.output / "config.json", {**vars(args), "base_id": BASE_ID, "base_revision": REVISION,
             "sft_sha256": adapter_hash, "world_size": world,
             "reward": "unchanged cuemaster-data-v2 simulation return; invalid=-3",
             "beta": 0.0, "prompt_max_tokens": max(lengths), "data_report": data_report,
             "gpu": torch.cuda.get_device_name(),
             "packages": {p: version(p) for p in ("torch", "trl", "transformers", "peft", "datasets", "accelerate")}})
    if dist.is_initialized():
        dist.barrier()

    def gather(items):
        if not dist.is_initialized():
            return items
        result = [None] * world
        dist.all_gather_object(result, items)
        return [row for part in result for row in part]

    class Recorder:
        def __init__(self):
            self.records = []
            self.calls = 0

        def reward(self, prompts, completions, state_id, **kwargs):
            if not len(prompts) == len(completions) == len(state_id):
                raise ValueError("Reward batch lengths disagree")
            batch, values = [], []
            for prompt, completion, sid in zip(prompts, completions, state_id):
                value, cid, valid = score(prompt, completion, sid, table)
                batch.append({"state_id": sid, "candidate_id": cid, "valid": valid,
                              "reward": value, "completion": completion})
                values.append(value)
            full = gather(batch)
            if rank == 0:
                groups = defaultdict(list)
                for item in full:
                    groups[item["state_id"]].append(item)
                grouped = list(groups.values())
                entry = {"call": self.calls, "samples": len(full),
                         "mean_reward": statistics.mean(p["reward"] for p in full),
                         "legal_output_rate": statistics.mean(p["valid"] for p in full),
                         "mean_group_variance": statistics.mean(statistics.pvariance(p["reward"] for p in g) for g in grouped),
                         "nonflat_group_rate": statistics.mean(len({p["reward"] for p in g}) > 1 for g in grouped),
                         "duplicate_answer_ratio": statistics.mean(1 - len({json.dumps(p["completion"], sort_keys=True) for p in g}) / len(g) for g in grouped)}
                self.records.append(entry)
                with (args.output / "reward_samples.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"call": self.calls, "samples": full}, ensure_ascii=False) + "\n")
                with (args.output / "reward_log.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.calls += 1
            return values

    recorder = Recorder()
    start = time.monotonic()

    class TimeLimit(TrainerCallback):
        def on_step_end(self, args_, state, control, **kwargs):
            if time.monotonic() - start > args.max_hours * 3600:
                control.should_training_stop = True
                control.should_save = True

    validation_checkpoints = []

    class PeriodicValidation(TrainerCallback):
        def on_step_end(self, args_, state, control, **kwargs):
            if state.global_step % 50:
                return
            predictions = evaluate()
            if rank == 0:
                target = args.output / ("validated_step_" + str(state.global_step))
                target.mkdir(exist_ok=False)
                current = trainer.accelerator.unwrap_model(trainer.model)
                current.save_pretrained(target / "grpo_adapter", safe_serialization=True, save_embedding_layers=False)
                tokenizer.save_pretrained(target / "grpo_adapter")
                write(target / "val_results.json", {"summary": summarize(predictions), "predictions": predictions})
                validation_checkpoints.append({"step": state.global_step, "summary": summarize(predictions), "path": str(target)})
                write(args.output / "validation_checkpoints.json", validation_checkpoints)
                print("PERIODIC_VALIDATION " + json.dumps(validation_checkpoints[-1]), flush=True)
            if dist.is_initialized():
                dist.barrier()

    trainer = GRPOTrainer(model=model, args=config, processing_class=tokenizer,
                          reward_funcs=recorder.reward,
                          train_dataset=Dataset.from_list(splits["train"]),
                          callbacks=[TimeLimit(), PeriodicValidation()])

    def evaluate():
        current = trainer.accelerator.unwrap_model(trainer.model)
        current.eval()
        predictions = []
        with torch.inference_mode():
            for row in splits["validation"][rank::world]:
                prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
                encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
                output = current.generate(**encoded, do_sample=False, max_new_tokens=args.max_completion_length,
                                          pad_token_id=tokenizer.pad_token_id, synced_gpus=False,
                                          use_cache=True)
                completion = tokenizer.decode(output[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)
                reward, cid, valid = score(row["prompt"], completion, row["state_id"], table)
                best_reward = max(table[row["state_id"]]["rewards"].values())
                predictions.append({"state_id": row["state_id"], "completion": completion,
                                    "candidate_id": cid, "valid": valid, "reward": reward,
                                    "best": valid and abs(reward - best_reward) < 1e-8,
                                    "regret": best_reward - reward})
        result = sorted(gather(predictions), key=lambda p: p["state_id"])
        current.train()
        return result

    baseline = evaluate()
    if rank == 0:
        validation_checkpoints.append({"step": 0, "summary": summarize(baseline), "path": str(args.initial_adapter)})
        write(args.output / "validation_checkpoints.json", validation_checkpoints)
    if rank == 0:
        write(args.output / "val_baseline.json", {"summary": summarize(baseline), "predictions": baseline})
    if args.eval_only:
        return
    try:
        trainer.train()
    finally:
        if rank == 0:
            write(args.output / "trainer_log.json", trainer.state.log_history)
            write(args.output / "reward_log.json", recorder.records)
    if rank == 0:
        changed = sum(not torch.equal(initial[n], p.detach().cpu()) for n, p in trainable.items())
        if not all(torch.isfinite(p).all().item() for p in trainable.values()):
            raise RuntimeError("Non-finite trained parameters")
        write(args.output / "parameter_updates.json", {"trainable_tensors": len(trainable), "changed_tensors": changed})
        if not changed:
            raise RuntimeError("No parameters updated")
        if not any(r["nonflat_group_rate"] > 0 for r in recorder.records):
            raise RuntimeError("No within-group learning signal")
        final_model = trainer.accelerator.unwrap_model(trainer.model)
        final_model.peft_config["default"].base_model_name_or_path = BASE_ID
        final_model.peft_config["default"].revision = REVISION
        output_adapter = args.output / "grpo_adapter"
        final_model.save_pretrained(output_adapter, safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(output_adapter)
        actual = load_peft_weights(str(output_adapter), device="cpu")
        expected = get_peft_model_state_dict(final_model, save_embedding_layers=False)
        if set(actual) != set(expected) or any(not torch.equal(actual[n], p.detach().cpu()) for n, p in expected.items()):
            raise RuntimeError("Saved adapter differs from trained parameters")
        write(args.output / "adapter_verification.json", {"exact_tensor_readback": True,
              "sha256": hashlib.sha256((output_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()})
    if dist.is_initialized():
        dist.barrier()
    final = evaluate()
    if rank == 0:
        before, after = summarize(baseline), summarize(final)
        write(args.output / "val_results.json", {"summary": after, "predictions": final})
        write(args.output / "val_comparison.json", {"initial_grpo": before, "grpo": after,
              "delta": {key: after[key] - before[key] for key in before if key != "states"},
              "seconds": time.monotonic() - start})
        (args.output / "TRAINING_COMPLETE").write_text("Training, parameter-update and tensor readback checks passed.\n")
        print(json.dumps({"initial_grpo": before, "grpo": after}, ensure_ascii=False))


if __name__ == "__main__":
    main()
