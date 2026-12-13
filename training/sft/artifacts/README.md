# 正式 SFT 产物

| 路径 | 内容 |
|---|---|
| `sft_adapter/` | Qwen2.5-1.5B LoRA adapter、tokenizer、model metadata、训练日志、checkpoint |
| `final_validation/` | 111 条 validation 的逐条预测、CSV 和汇总 JSON |
| `figures/` | 实际 SFT Loss 曲线和验证指标图 |
| `environment.json` | 实际 Python、PyTorch、CUDA、GPU 和包版本 |
| `training_log.json` | 正式训练日志副本 |
| `val_results.json` | 正式验证结果副本 |
| `val_predictions.jsonl` | 正式逐条预测副本 |
| `artifact_validation.json` | adapter 与日志自动验收结果 |
| `base_model_sha256.txt` | 实际 Qwen 权重 SHA256 |
| `adapter_sha256.txt` | 正式 LoRA adapter SHA256 |
| `remote_training_console.log` | 最后一次正式远程序列的控制台日志 |
| `READY` | 远程完整流程结束标记 |

只向吴博和许迈交接 `sft_adapter/`、`training_log.json`、`val_results.json` 和 `model_metadata.json` 即可；test 集和真实物理评估由许迈负责。

