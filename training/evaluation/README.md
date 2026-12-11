# `training/evaluation` — 统一策略接口、基准算法与真实物理评估

本模块由许迈负责，提供四种策略（`GreedyAgent`、`BaseQwenAgent`、`SFTAgent`、`GRPOAgent`）的统一调用接口、自动连续真实物理仿真评估流水线、指标汇总及真实图表生成。

## 1. 文件说明

| 文件 | 用途 |
|---|---|
| `agents.py` | 统一 `BaseAgent.select_action(balls, candidates)` 接口；实现单杆贪心 `GreedyAgent`、共享 Prompt/解码/解析的 `BaseQwenAgent` / `SFTAgent` / `GRPOAgent`（支持本地 `hf`+PEFT 与 `openai_api` 双后端）及仅用于冒烟测试的 `MockFirstAgent` / `MockRandomAgent` |
| `evaluator.py` | 单局连续真实物理击球循环 `run_episode`、批量公平对比与断点续跑 `run_benchmark`、总体与分球数（2/3/4/5）指标统计及 Markdown 报告表生成 |
| `evaluate.py` | 命令行评估入口，输出 `benchmark.csv`、`shots.jsonl`、`summary.csv`、`summary.json`、`report_table.md`、`errors.log` |
| `plot_results.py` | 严格读取真实日志生成对比图（清台率/获胜率、分球数清台率、综合指标、SFT Loss 曲线、GRPO 奖励曲线） |
| `test_evaluation.py` | 单元测试与真实 Pooltool 端到端集成测试 |

## 2. 环境配置

在仓库根目录 `CueMaster/` 下使用 `uv` 与 Python 3.12 创建独立仿真环境（Windows 需加 `--prerelease=allow` 以安装 Pooltool 0.5.0 依赖的 `panda3d==1.11.0.dev3702`）：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --prerelease=allow --find-links https://archive.panda3d.org/simple/panda3d/ -r requirements.txt
# 如需绘图（plot_results.py）：
uv pip install --python .venv\Scripts\python.exe matplotlib
```

> 说明：本机无 NVIDIA GPU 时，可直接在 `.venv` 运行 `GreedyAgent`、单元测试以及通过 `--qwen-backend openai_api` 调用远程/API 部署的 Qwen；使用本地 LoRA 权重（`--qwen-backend hf`）评估 `BaseQwen` / `SFT` / `GRPO` 时，需在配有 GPU、已安装 `torch`、`transformers`、`peft` 的训练/推理环境中执行。

## 3. 实际运行与测试命令

### 3.1 运行单元测试与真实物理集成测试

```powershell
.\.venv\Scripts\python.exe -m unittest training/evaluation/test_evaluation.py -v
```

### 3.2 小规模真实物理评估（Greedy 基准 + 冒烟 Mock 对照）

```powershell
.\.venv\Scripts\python.exe -m training.evaluation.evaluate `
  --strategies greedy mock_random `
  --generate-test-set `
  --episodes-per-count 3 `
  --seed 42 `
  --output-dir training/artifacts/smoke_eval
```

### 3.3 使用 OpenAI 兼容接口评估原始 Qwen（无需本地 GPU）

```powershell
$env:CUEMASTER_LLM_BASE_URL="http://127.0.0.1:8002/v1"
$env:CUEMASTER_LLM_API_KEY="your-key"
.\.venv\Scripts\python.exe -m training.evaluation.evaluate `
  --strategies greedy base_qwen `
  --test-file training/artifacts/test.jsonl `
  --qwen-backend openai_api `
  --base-model Qwen2.5-1.5B-Instruct `
  --output-dir training/artifacts/eval_base_qwen `
  --resume
```

### 3.4 接入苏果（SFT）与吴博（GRPO）LoRA 权重进行四策略正式对比

```bash
python -m training.evaluation.evaluate \
  --strategies greedy base_qwen sft grpo \
  --test-file training/artifacts/test.jsonl \
  --qwen-backend hf \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --sft-adapter training/artifacts/sft_adapter \
  --grpo-adapter training/artifacts/grpo_adapter \
  --output-dir training/artifacts/final_benchmark \
  --resume
```

### 3.5 从真实日志生成汇报图表

```powershell
.\.venv\Scripts\python.exe -m training.evaluation.plot_results `
  --summary-json training/artifacts/smoke_eval/summary.json `
  --output-dir training/artifacts/smoke_eval/figures
```

拿到 SFT 与 GRPO 日志后可一并传入 `--sft-log training/artifacts/training_log.json --grpo-log training/artifacts/reward_log.json`。

## 4. 公平评估原则与交接需求

- **严格零泄漏**：所有策略均接收同一批初始球局和相同候选生成配置；`GreedyAgent` 仅做当前单杆仿真评估，绝不读取未来专家答案或下一杆搜索结果；三种 Qwen 策略共享 Prompt、解码温度（默认 `0.0`）与解析逻辑。
- **严禁静默重试**：模型输出非法 JSON 或未知 `action_id` 时立即记录失败并终止当前局，计入 `valid_output_rate` 与 `termination_reason="invalid_output"`。
- **待其他组员交付的正式依赖**：
  1. 薛文琦：独立测试集 `test.jsonl`（与 `train/val` 严格按 `episode_id` 隔离，覆盖 2/3/4/5 剩余球各 50 局）。
  2. 苏果：SFT LoRA 权重目录 `sft_adapter/`、基础模型精确版本号、实际训练日志 `training_log.json`。
  3. 吴博：GRPO LoRA 权重目录 `grpo_adapter/`、实际奖励日志 `reward_log.json`。
