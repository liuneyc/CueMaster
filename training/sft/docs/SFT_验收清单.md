# CueMaster 苏果 SFT 验收清单

## 数据和格式

- [x] 使用 `cuemaster-data-v2`，不混用旧版数据。
- [x] train/validation/test 为 870/111/116。
- [x] test 集未参与训练或调参。
- [x] train/validation 无 layout 或 episode 重叠。
- [x] prompt 不含答案、收益或未来仿真结果。
- [x] state/episode/step 保存在 sidecar。
- [x] 最大完整序列 2,443 tokens，正式上限 4,096。
- [x] 加入超长拒绝逻辑，不截掉候选或答案。

## 训练和保存

- [x] Qwen2.5-1.5B-Instruct 成功加载。
- [x] LoRA 可训练参数 18,464,768。
- [x] 完成 3 epochs / 327 optimizer steps。
- [x] completion-only loss 生效。
- [x] 保存 adapter、tokenizer、配置、revision、日志。
- [x] 独立进程重新加载 adapter 并输出合法动作。

## 验证和交接

- [x] 完成 111 条 validation 推理。
- [x] 统计合法 JSON/候选输出率。
- [x] 统计教师动作完全匹配率和决策时间。
- [x] 生成真实 Loss 与验证图表。
- [x] 实现 `SFTAgent.select_action`。
- [x] 6 项自动测试通过。
- [x] artifact 检查和 SHA256 校验通过。

## 正式结果

- [x] 完成 3 epochs / 327 optimizer steps。
- [x] 最终 train Loss 0.216605。
- [x] 训练总时长 1,620.863 秒。
- [x] 第 3 轮 validation Loss 0.227437，token accuracy 91.40%。
- [x] 111 / 111 条 validation 输出合法。
- [x] 教师动作完全匹配 34 / 111（30.63%）。
- [x] 平均决策时间 623.826 ms，P95 656.015 ms。
- [x] 非法输出 0，总选首个候选比例 3.60%。
- [x] Adapter SHA256：`cd4291d4fdd04d6dcd2901fa7485cc43b7f607a1af49d0700190a26979928f01`。

最终物理环境中的单杆进球率、清台率和九球胜率由许迈使用封存 test 集统一评估，不在本 SFT 离线模块中虚构。

