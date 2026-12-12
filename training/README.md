# CueMaster 第二组｜策略微调与统一评估标准

本目录包含第二组（Qwen 九球击球策略微调与评估）的共享协议、统一接口和评估框架，与第一组 `backend/`、`web/` 完全解耦，不修改第一组原有代码。

## 1. 目录结构

```text
training/
├── README.md              # 本文件：第二组统一规范与总入口（许迈）
├── common/                # 共享协议、物理仿真适配、Prompt 与解析（许迈，全员复用）
│   ├── protocol.py        # 数据校验、防泄漏黑名单、奖励公式、JSONL/测试集加载
│   ├── physics_adapter.py # 封装 backend/physics.py 与 planner.py，统一候选生成与仿真
│   ├── prompting.py       # 共享 SYSTEM_PROMPT、白名单防泄漏构造、严格 JSON 解析
│   ├── schema.json        # JSONL 样本标准 Schema
│   └── README.md          # 各组员复用 API 示例
├── evaluation/            # 统一策略接口、基准算法、连续真实仿真评估与绘图（许迈）
│   ├── agents.py          # Greedy / BaseQwen / SFT / GRPO / Mock 统一接口
│   ├── evaluator.py       # 连续真实仿真、断点续跑、分球数统计
│   ├── evaluate.py        # 命令行评估入口
│   ├── plot_results.py    # 真实实验日志绘图脚本
│   ├── test_evaluation.py # 单元测试与真实物理集成测试
│   └── README.md          # 运行命令与交接说明
├── data/                  # 训练数据构建（薛文琦）
├── sft/                   # SFT 监督微调（苏果）
├── grpo/                  # GRPO 强化学习（吴博）
└── artifacts/             # 本地数据集、权重与评估结果（已 gitignore）
```

## 2. 第二组统一技术标准（v1.0.0）

| 规范项 | 统一标准 | 实现入口 |
|---|---|---|
| 物理与规则 | 完全复用 `backend/physics.py`（Pooltool 0.5.0 九球规则，`1.9812m × 0.9906m`，球半径 `0.028575m`，必须含 `0` 号母球与 `9` 号球） | [physics_adapter.py](common/physics_adapter.py) |
| 候选动作生成 | 默认 `coach_capped`：复用 `planner.route_tiers`，每杆取最多 2 条路线 × 3 力度 × 3 杆法 = **最多 18 个确定性乱序候选**（`C000`…）；`mode="coach_full"` 使用最多 54 个几何候选。网页端 AI 选杆会先试打再提交候选 | [physics_adapter.py](common/physics_adapter.py) |
| 数据集 JSONL 协议 | 每行含 `state_id`、`episode_id`、`balls`、`candidates`、`best_action_id`、`action_outcomes`，按 `episode_id` 划分 `train/val/test` 杜绝泄漏 | [schema.json](common/schema.json) · [protocol.py](common/protocol.py) |
| Prompt 防泄漏 | `build_messages` / `build_sft_example` 走字段白名单，`best_action_id`、`action_outcomes`、奖励等字段严禁进入模型输入 | [prompting.py](common/prompting.py) |
| 模型输出与解析 | 标准输出 `{"action_id":"C000"}`（解析器同时兼容网页端 `{"candidate_id":"..."}`），非法输出严禁静默重试或兜底 | [prompting.py](common/prompting.py) |
| 统一奖励公式 | `R = 1.0 * total_potted + 5.0 * int(clear) + 0.0 * int(early_win) - 3.0 * fouls`，非法输出 `-5.0`（权重可配置）；提前进 9 (`early_win`) 与全部清台 (`clear`) 分别记录 | [protocol.py](common/protocol.py) |
| 统一策略接口 | `action_id = agent.select_action(balls=balls, candidates=candidates)`；三种 Qwen 模型共享 Prompt、解码配置（默认 `temperature=0.0`）与解析器，支持本地 `hf`+PEFT 与 `openai_api` 双后端 | [agents.py](evaluation/agents.py) |
| 评估指标 | 总体与 2/3/4/5 球分档：单杆进球率、平均连续进球数、清台成功率、提前进 9 率、九球获胜率、犯规率、合法输出率、平均决策时间 | [evaluator.py](evaluation/evaluator.py) |

## 3. 各组员对接方式

- **薛文琦（`training/data`）**：导入 `training.common` 的 `generate_candidates`、`simulate_candidate`、`compute_reward`、`validate_dataset_record`；交付 `train.jsonl`、`val.jsonl` 与独立 `test.jsonl`。
- **苏果（`training/sft`）**：导入 `training.common` 的 `build_sft_example`、`parse_action_response`；交付 `sft_adapter/`、基础模型精确版本号、`training_log.json`。
- **吴博（`training/grpo`）**：导入 `training.common` 的 `build_messages`、`parse_action_response`、`RewardWeights`、`compute_reward`；交付 `grpo_adapter/`、`reward_log.json`。
- **许迈（`training/common` & `training/evaluation`）**：维护统一标准，运行独立 `test.jsonl` 四策略公平对比实验并生成报告与图表。

详细 API 与运行命令见 [training/common/README.md](common/README.md) 与 [training/evaluation/README.md](evaluation/README.md)。
