# CueMaster 第二组｜苏果 SFT 正式交付报告

日期：2026-12-13

## 交付范围

本交付完成 `cuemaster-data-v2` 上的 Qwen2.5-1.5B-Instruct 候选动作选择监督微调，包括：

- Qwen chat template 与 prompt-completion 数据转换；
- completion-only loss；
- LoRA 训练、保存、重载；
- 111 条独立 validation 推理；
- 合法输出率、教师动作命中率和决策时间统计；
- `SFTAgent.select_action(balls, candidates)` 交接接口；
- 实际训练日志和图表。

## 数据

| 项目 | 数量/结果 |
|---|---:|
| 初始球局 | 400 |
| SFT train | 870 |
| SFT validation | 111 |
| SFT test | 116（封存） |
| train episodes | 297 |
| validation episodes | 38 |
| train/validation layout 重叠 | 0 |
| train/validation episode 重叠 | 0 |
| 候选数量 | 6 / 15 / 24 |
| 最长完整序列 | 2,443 tokens |

`state_id/episode_id/step` 只在 sidecar，prompt 不含参考答案、收益、教师评分或未来仿真结果。正式训练最长长度 4,096，并拒绝任何会截掉候选或答案的样本。

## 环境

- NVIDIA GeForce RTX 3090 24 GB
- 90 GB 内存，200 GB 临时磁盘
- Python 3.12.4
- PyTorch 2.9.1 + CUDA 12.8
- Transformers 4.57.6
- TRL 1.18.2
- PEFT 0.22.0
- Accelerate 1.16.0
- Datasets 5.0.1

基础模型：

- ID：`Qwen/Qwen2.5-1.5B-Instruct`
- revision：`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- ModelScope 权重 SHA256：`dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`
- 与本地 Hugging Face 同 revision 权重 SHA256 完全一致

## 训练配置

| 参数 | 值 |
|---|---:|
| 微调方法 | LoRA |
| rank / alpha / dropout | 16 / 32 / 0.05 |
| 可训练参数 | 18,464,768 |
| 总参数 | 1,562,179,072 |
| 可训练比例 | 1.1820% |
| Epoch | 3 |
| Batch / 梯度累积 | 1 / 8 |
| 优化步数 | 327 |
| 学习率 | 1e-4 |
| 最大长度 | 4,096 |
| Loss | completion-only |

### 实际训练结果

| 指标 | 实际值 |
|---|---:|
| 优化步数 | 327 |
| 总训练时长 | 1,620.863 秒（27 分 0.9 秒） |
| 最终 train Loss | 0.216605 |
| 训练吞吐 | 1.61 samples/s |
| 最终 validation Loss | 0.227437 |
| 最终 validation token accuracy | 91.40% |
| Adapter 大小 | 73,911,112 bytes |
| Adapter SHA256 | `cd4291d4fdd04d6dcd2901fa7485cc43b7f607a1af49d0700190a26979928f01` |

逐轮 validation：

| Epoch | Step | Loss | Token accuracy |
|---|---:|---:|---:|
| 1 | 109 | 0.230879 | 91.56% |
| 2 | 218 | 0.234320 | 91.73% |
| 3 | 327 | 0.227437 | 91.40% |

## 验证结果

| 指标 | 实际值 |
|---|---:|
| 样本数 | 111 |
| 合法输出 | 111 / 111（100%） |
| 教师动作完全匹配 | 34 / 111（30.63%） |
| 平均决策时间 | 623.826 ms |
| P50 | 639.238 ms |
| P95 | 656.015 ms |
| 最短 / 最长 | 516.802 / 1,129.893 ms |
| 非法输出 | 0 |
| 总选第一个候选比例 | 3.60% |

111 条验证的候选数分布使均匀随机命中约 5.07%；模型离线教师动作命中率为 30.63%。这只能说明模型在当前有限候选集合上学会了部分教师选择规则，不代表真实物理清台率。

分层结果：

| 候选数 | 样本 | 合法 | 完全匹配 | 匹配率 |
|---:|---:|---:|---:|---:|
| 6 | 1 | 1 | 0 | 0.00% |
| 15 | 35 | 35 | 10 | 28.57% |
| 24 | 75 | 75 | 24 | 32.00% |

| 剩余目标球 | 样本 | 完全匹配 | 匹配率 |
|---:|---:|---:|---:|
| 1 | 29 | 9 | 31.03% |
| 2 | 33 | 8 | 24.24% |
| 3 | 25 | 8 | 32.00% |
| 4 | 16 | 7 | 43.75% |
| 5 | 8 | 2 | 25.00% |

6 候选只有 1 条样本，不应单独解读。其余分层样本也较小，仅用于描述当前 validation，不作为泛化保证。

![SFT 正式训练 Loss](training/sft/artifacts/figures/sft_training_loss.png)

![SFT 正式验证合法输出率与完全匹配率](training/sft/artifacts/figures/sft_validation_rates.png)

## 结论

Qwen2.5-1.5B LoRA 已按计划完成 3 个 epoch 的训练、保存、独立重载和 111 条 validation 推理。合法输出率 100%，教师动作命中率 30.63%，候选位置偏差较低（首个候选预测率 3.60%），说明 completion-only SFT 已稳定学会输出格式和部分候选选择规律。

该结果不能替代许迈的真实物理环境比较。SFT 在连续击球中的单杆进球率、清台率、九球胜率和犯规率需要在封存 test 球局上由统一 Greedy/BaseQwen/SFT/GRPO 评估流程产生。

## 交接

给吴博：

- 基础模型 ID 和 revision；
- `training/sft/artifacts/sft_adapter/`；
- `training_log.json`；
- `val_results.json`；
- `SFTAgent` 加载命令。

给许迈：

- 使用 `SFTAgent.select_action`；
- 在独立 test 球局上运行真实物理仿真对比；
- 不要把本报告的离线教师动作命中率当作清台率或九球胜率。

## 测试和完整性

- `pytest training/sft/tests -q`：通过。
- `python -m training.sft.validate_artifact`：通过。
- `python -m training.sft.verify_checksums`：通过。
- 所有数值来自实际训练与验证日志；test 集没有参与训练或调参。

## 范围限制

- 教师标签是有限候选集合和固定 rollout 评分下的搜索结果，不是全局最优。
- 数据为随机合成残局，不覆盖开球、完整比赛、防守或人工专家标注。
- 离线 action match 不等于真实连续清台能力；最终比较由许迈执行。

