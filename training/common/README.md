# `training/common` — CueMaster 第二组共享协议与仿真接口

本目录由许迈维护，供第二组四位成员（薛文琦、苏果、吴博、许迈）共同复用，保证数据格式、候选动作生成、Prompt 模板、输出解析、奖励公式和物理引擎调用完全一致，避免重复造轮子或口径错位。

## 1. 模块一览

| 文件 | 用途 | 主要复用成员 |
|---|---|---|
| `protocol.py` | 统一 JSONL 数据结构校验、防泄漏字段黑名单、`RewardWeights` / `compute_reward`、JSONL 读写、独立测试集加载 | 全员 |
| `physics_adapter.py` | 封装第一组 `backend/physics.py`、`backend/planner.py`、`backend/coach.py`（不改动第一组源码），提供统一 `generate_candidates`、`simulate_candidate`、`generate_random_layout` | 薛文琦、许迈 |
| `prompting.py` | 统一系统指令 `SYSTEM_PROMPT`、白名单防泄漏构造 `build_messages` / `build_sft_example`、严格 JSON 动作解析 `parse_action_response` | 苏果、吴博、许迈 |
| `schema.json` | 统一 JSONL 样本的 JSON Schema 定义 | 全员 |

## 2. 统一约定（已对齐第一组最新仓库）

1. **坐标系与规则**：完全复用第一组 `backend/physics.py` 的九球规则和 Pooltool 0.5.0 物理引擎（台面 `1.9812m × 0.9906m`，球半径 `0.028575m`，`id=0` 为母球，`id=1..9` 为目标球且必须包含 `0` 和 `9`）。
2. **候选动作生成默认口径 (`coach_capped`)**：
   - 复用第一组 `backend/planner.py:route_tiers` 的几何路线分层，默认每杆取最多 **2 条路线 × 3 力度 × 3 杆法 = 最多 18 个候选动作**，并使用 `sha256(repr(layout))` 确定性打乱编号为 `C000`、`C001`…，确保编号不泄漏难度排序，同时保留每条路线完整的力度/杆法组合以支持母球走位规划。
   - 传 `mode="coach_full"` 可使用 `backend/coach.py` 生成的最多 54 个几何候选。网页端 AI 选杆会先试打再提交候选。
3. **统一输出协议**：
   - 模型标准输出：`{"action_id":"C003"}`
   - `parse_action_response` 同时兼容 `{"candidate_id":"C003"}`（方便后续无缝接入 `backend/coach.py`），绝不静默兜底伪造合法动作。
4. **统一奖励函数（默认值，可配置）**：
   - `R = 1.0 * total_potted + 5.0 * int(clear) + 0.0 * int(early_win) - 3.0 * fouls`
   - 非法输出固定奖励 `-5.0`（`RewardWeights.invalid_output_penalty`）。
   - 九球“合法提前进 9 获胜 (`early_win`)”与“全部清台 (`clear`)”分别记录。

## 3. 各组员快速调用示例

### 薛文琦（数据构建 `training/data`）

```python
from random import Random
from training.common import (
    compute_reward,
    generate_candidates,
    generate_random_layout,
    simulate_candidate,
    validate_dataset_record,
)

balls = generate_random_layout(num_object_balls=3, rng=Random(42))
candidates = generate_candidates(balls)  # 默认 coach_capped，最多 18 个乱序候选
step = simulate_candidate(balls, candidates[0])
# 校验最终生成的每条样本：
errors = validate_dataset_record(record)
assert not errors, errors
```

### 苏果（SFT 微调 `training/sft`）

```python
from training.common import build_sft_example, load_jsonl, parse_action_response

records = load_jsonl("training/artifacts/train.jsonl")
sft_rows = [
    build_sft_example(r["balls"], r["candidates"], r["best_action_id"])
    for r in records
]
# build_sft_example 内部走字段白名单，保证 best_action_id / action_outcomes 绝不会进入 prompt
```

### 吴博（GRPO 强化学习 `training/grpo`）

```python
from training.common import RewardWeights, build_messages, compute_reward, parse_action_response

weights = RewardWeights()
parsed = parse_action_response(model_output, valid_action_ids=action_outcomes.keys())
if not parsed.is_valid:
    reward = weights.invalid_output_penalty
else:
    reward = compute_reward(action_outcomes[parsed.action_id], weights)
```
