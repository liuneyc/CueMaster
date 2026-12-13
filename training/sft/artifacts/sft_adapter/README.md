# CueMaster SFT adapter

Base model: `Qwen/Qwen2.5-1.5B-Instruct`

Base revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`

Training mode: `lora`

Train samples used: 870

Completion-only loss: true

Training: 3 epochs, 327 optimizer steps, LoRA r=16 / alpha=32.

Validation:

- 111/111 legal outputs (100%)
- 34/111 exact teacher-action matches (30.63%)
- mean decision time 623.826 ms
- P95 decision time 656.015 ms

Adapter SHA256: `cd4291d4fdd04d6dcd2901fa7485cc43b7f607a1af49d0700190a26979928f01`

This adapter selects one legal candidate id for a nine-ball residual layout. Load it with `training.sft.agent.SFTAgent` or `transformers` + `peft`. The training log and exact parameters are stored beside this file.

This offline teacher-action match rate is not a physical clearance-rate result. Use the sealed test set and the team evaluation module for billiards performance.
