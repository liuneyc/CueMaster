"""Standalone select_action interface for the trained v2 GRPO adapter."""
import json
from pathlib import Path
from .v2 import BASE_ID, REVISION, parse_completion

class GRPOAgent:
    def __init__(self, adapter_path, prompt_template_path=None, base_model=BASE_ID, device=None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        adapter_path = Path(adapter_path)
        metadata = json.loads((adapter_path / "adapter_config.json").read_text())
        if metadata["base_model_name_or_path"] != BASE_ID or metadata["revision"] != REVISION:
            raise ValueError("Adapter does not use the agreed SFT base model/revision")
        prompt_template_path = Path(prompt_template_path) if prompt_template_path else adapter_path / "prompt_template.json"
        self.template = json.loads(prompt_template_path.read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        cuda = str(self.device).startswith("cuda")
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
        base = AutoModelForCausalLM.from_pretrained(base_model, revision=REVISION if base_model == BASE_ID else None, torch_dtype=dtype)
        self.model = PeftModel.from_pretrained(base, adapter_path).to(self.device).eval()
        self.torch = torch

    def select_action(self, balls, candidates):
        candidate_ids = [candidate["candidate_id"] for candidate in candidates]
        if not candidate_ids or len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Candidate IDs must be nonempty and unique")
        payload = {**self.template["payload"], "balls": balls, "candidates": candidates}
        prompt = [{"role": "system", "content": self.template["system"]}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)}]
        encoded = self.tokenizer.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(self.device)
        if encoded.input_ids.shape[1] > 4096:
            raise ValueError("Prompt exceeds trained limit; candidates were not truncated")
        with self.torch.inference_mode():
            output = self.model.generate(**encoded, do_sample=False, max_new_tokens=32, pad_token_id=self.tokenizer.pad_token_id)
        text = self.tokenizer.decode(output[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)
        cid = parse_completion(text)
        if cid not in candidate_ids:
            raise ValueError(f"Model returned an unknown candidate: {cid}")
        return cid
