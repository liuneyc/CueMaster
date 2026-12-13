# CueMaster Group2 吴博 GRPO 续训交付

请先阅读《续训结果与使用说明.md》。本包与上一轮正式交付分开保存。

- 最终采用的权重位于 results/selected/grpo_adapter/，不是自动取最后一步。
- results/selected_model.json 记录全部阶段指标和选择规则。
- results/last_trained_step/ 保留最后训练一步的验证与参数记录；它与所选交付版本可能不同。
- results/selected/independent_reload_verification.json 记录独立重载核验。
- results/delivery_summary.json 为指标汇总，checkpoint_comparison.csv 为阶段对比。
- data/ 包含训练877条、验证113条和对应奖励；原始SFT的111条验证仅用于对齐口径。封存test未包含在训练中。
- training/grpo/train_continue.py 是本次实际运行的训练代码；continued_command.json 是实际启动参数。

Python 3.10；依赖版本见 requirements.txt。使用适合机器CUDA的torch 2.6.0，实际训练CUDA 12.4。
基础模型 Qwen/Qwen2.5-1.5B-Instruct，固定 revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306。基础权重需另行下载，不在本包中。

```python
from training.grpo.agent_v2 import GRPOAgent
agent = GRPOAgent('results/selected/grpo_adapter')
candidate_id = agent.select_action(balls, candidates)
```

若已离线下载同一基础模型，可向构造函数传入 base_model='/path/to/base'。不需要先加载或叠加SFT、上一轮GRPO adapter。balls和candidates必须使用数据组v2结构，返回candidate_id字符串。

复现续训需另外准备苏果输入SFT与上一轮GRPO权重，参考 continued_command.json 的实际命令并替换路径。不能复用已存在的output目录。已备好本地权重时使用 HF_HUB_OFFLINE=1 和 TRANSFORMERS_OFFLINE=1 避免checkpoint保存时访问网络。

验证集用于挑选checkpoint，因此其结果不能替代独立测试集成绩。此结果为离线候选动作选择，不等于真实清台率或胜率。
