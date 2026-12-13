# 给负责 SFT 的同学

1. 读取 `data/sft/train.jsonl` 和 `data/sft/validation.jsonl`。`test.jsonl` 保留到最终评测。
2. 使用目标 Qwen tokenizer 自带的 chat template；按现有 SFT 框架对 assistant 输出计算 loss。元数据 `state_id,episode_id,step` 不拼进对话文本。
3. 先统计 tokenizer 后的完整长度，确保候选表和 assistant 答案没有被截断；不要把 audit、收益、轨迹加到 prompt。
4. 输出目标只有一个合法 candidate_id，执行时由数据管线的 `resolve_action` 映射回出杆参数。不要让模型重新编造角度／速度，否则和这份标签的任务不同。
5. 根据验证集表现决定是否继续用生成器扩量。数据条数不是充分训练或泛化的保证。

加载示例（训练环境自行安装 datasets 与对应模型框架）：

```python
from datasets import load_dataset
data = load_dataset('json', data_files={
    'train':'data/sft/train.jsonl',
    'validation':'data/sft/validation.jsonl',
})
train = data['train'].remove_columns(['state_id','episode_id','step'])
# train 的每行仅含标准 messages；交给现有 Qwen SFT 流程。
```

不要在 prompt 里额外加“已知最优编号”、收益表或隐含答案的候选排序。交付的 sample fixture 可用来检查训练前后输入／输出字段。

这份模块没有启动模型微调。完成 SFT 后，应把模型／LoRA 权重、tokenizer、输出 JSON 约定以及同版候选生成器一起交给负责 GRPO 的同学。
