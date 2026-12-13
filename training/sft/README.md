# CueMaster 苏果｜Qwen SFT 正式训练模块

本目录完成 CueMaster 第二组的 SFT：把 `cuemaster-data-v2` 的九球决策样本转换为 TRL prompt-completion 数据，用 Qwen2.5-1.5B-Instruct、聊天模板、LoRA 和 completion-only loss 微调，保存 adapter，并在独立验证集上统计合法输出率、教师动作命中率和决策时间。

## 正式配置

| 项目 | 值 |
|---|---|
| 基础模型 | `Qwen/Qwen2.5-1.5B-Instruct` |
| 模型 revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| 数据协议 | `cuemaster-data-v2` |
| 训练/验证 | 870 / 111 条 |
| 候选数量 | 6、15、24 |
| 最长 prompt+answer | 2,443 tokens |
| 最大序列长度 | 4,096 |
| 微调 | LoRA，r=16，alpha=32，dropout=0.05 |
| 可训练参数 | 18,464,768 / 1,562,179,072（1.1820%） |
| Epoch | 3 |
| Batch / 梯度累积 | 1 / 8 |
| 优化步数 | 327 |
| 学习率 | 1e-4 |
| Loss | completion-only |
| Test 集 | 封存，不参与训练和调参 |

## 数据

源数据位于 `data/v2/sft/`，完整 manifest 和校验报告位于 `data/v2/`。`state_id/episode_id/step` 只保存在 sidecar，不进入模型 prompt。

运行：

```bash
python -m training.sft.prepare_dataset \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct \
  --max-length 4096
```

输出：

- `data/prepared/train.jsonl`
- `data/prepared/validation.jsonl`
- `data/prepared/train_metadata.jsonl`
- `data/prepared/validation_metadata.jsonl`
- `data/prepared/manifest.json`

转换会强制检查：

- prompt 不含参考答案、未来收益或教师评分；
- 答案必须属于当前候选表；
- train/validation 无 layout 或 episode 重叠；
- 全部候选与答案 tokenizer 后不超过 4,096；超长直接报错，不静默截断；
- `test.jsonl` 没有进入训练脚本。

## 环境

正式训练实际环境：

- Ubuntu，Python 3.12.4
- PyTorch 2.9.1 + CUDA 12.8
- Transformers 4.57.6
- TRL 1.18.2
- PEFT 0.22.0
- Accelerate 1.16.0
- Datasets 5.0.1
- NVIDIA GeForce RTX 3090 24 GB

本地复现：

```bash
python -m venv .venv-sft
. .venv-sft/bin/activate
python -m pip install -r training/sft/requirements-sft-gpu-cu128.txt
python -m training.sft.environment_check
```

Windows 将激活命令替换为：

```powershell
.\.venv-sft\Scripts\Activate.ps1
```

## 训练

```bash
python -m training.sft.train_sft \
  --config training/sft/config.yaml
```

显存不足时的 4-bit QLoRA 备用配置：

```bash
python -m pip install -r training/sft/requirements-bitsandbytes.txt
python -m training.sft.train_sft \
  --config training/sft/config-qlora-gpu.yaml
```

脚本会锁定模型 revision，保存 adapter、tokenizer、解析后的配置、`model_metadata.json` 和完整 `training_log.json`。设置 `--resume-from-checkpoint auto` 可从最新 checkpoint 续训。

## 推理与统一接口

批量推理：

```bash
python -m training.sft.infer \
  --input data/prepared/validation.jsonl \
  --output training/sft/artifacts/predictions.jsonl \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter training/sft/artifacts/sft_adapter \
  --max-new-tokens 20
```

交给吴博和许迈的接口：

```python
from training.sft.agent import SFTAgent

agent = SFTAgent(
    model_name="Qwen/Qwen2.5-1.5B-Instruct",
    adapter_path="training/sft/artifacts/sft_adapter",
)
action_id = agent.select_action(balls=balls, candidates=candidates)
```

候选可以写 `candidate_id` 或 `action_id`。模型输出必须是单个严格 JSON 对象；Markdown 围栏、未知编号、空输出和额外字段都会记录为非法，不会静默替换。

## 验证

```bash
python -m training.sft.evaluate \
  --input data/prepared/validation.jsonl \
  --output-dir training/sft/artifacts/final_validation \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter training/sft/artifacts/sft_adapter
```

指标包括：

- 合法输出率；
- 教师候选完全匹配率；
- 平均/P50/P95 决策时间；
- 非法输出原因；
- 预测候选位置分布。

正式结果：

- 3 epochs / 327 steps 完成；
- 最终 train Loss 0.216605；
- 111/111 条 validation 输出合法；
- 教师动作完全匹配 34/111（30.63%）；
- 平均决策时间 623.826 ms，P95 656.015 ms；
- 总选第一个候选比例 3.60%。

## 图表与产物检查

```bash
python -m training.sft.plot_results \
  --training-log training/sft/artifacts/sft_adapter/training_log.json \
  --val-results training/sft/artifacts/final_validation/val_results.json \
  --figures-dir training/sft/artifacts/figures

python -m training.sft.validate_artifact \
  --adapter training/sft/artifacts/sft_adapter \
  --val-results training/sft/artifacts/final_validation/val_results.json
```

## 文件

| 文件 | 用途 |
|---|---|
| `protocol.py` | 数据校验、泄漏检查、严格 JSON 解析 |
| `prepare_dataset.py` | chat JSONL → prompt-completion 及 metadata sidecar |
| `train_sft.py` | LoRA/QLoRA 训练与保存 |
| `infer.py` | adapter 重载与动作推理 |
| `agent.py` | `select_action(balls, candidates)` |
| `evaluate.py` | 验证指标与逐条预测 |
| `plot_results.py` | 真实日志图表 |
| `validate_artifact.py` | adapter 与实验日志验收 |
| `remote_train.sh` | 本次 GPU 远程完整流程 |

## 范围和限制

- 教师标签是有限候选集合和固定 rollout 评分下的最优动作，不是连续动作空间或整局全局最优。
- SFT 命中率衡量离线候选选择，不等于真实清台率；最终物理仿真评价由许迈负责。
- 训练数据为随机合成残局，不覆盖开球、完整比赛、防守或人工专家标注。
- 所有报告数字来自实际日志，不使用 test 集美化结果。

