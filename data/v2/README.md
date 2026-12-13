# CueMaster：苏果负责的数据构建交付

此模块完成截图中第一项工作：对接物理仿真、随机生成 2—5 球残局、搜索并计算候选动作收益、制作 SFT 与 GRPO 数据。生成数量和验收结果见 `data/manifest.json`、`data/validation_report.json` 和 `交付验收.md`。

## 交付对应关系

| 分工中的工作 | 实现与证据 |
|---|---|
| 对接第一组物理仿真 | `data_pipeline/core.py` 的本地引擎与 HTTP 两种适配器；真实 `GET /api/table`、`POST /api/shoot` 本机联调报告 |
| 随机生成球局 | 固定种子生成 400 个初始球局，2、3、4、5 颗目标球各 100 局；可以用 CLI 扩量或读取自备球位 |
| 候选动作收益 | 对每个状态的所有枚举候选执行三档角度试打，实际模拟后续击球，保存即时奖励、累计收益与终态 |
| 搜索教师答案 | 在当前候选集合中比较固定后续策略的 rollout 评分，输出得分最高动作；每次实际击球后重新搜索 |
| SFT 数据 | `data/sft/{train,validation,test}.jsonl`，多杆过程中的合格决策状态与教师动作编号 |
| GRPO 数据 | `data/grpo/` 提示集、`reward_lookup.jsonl` 查询表及 `LookupReward` 回调；另有可选实时仿真奖励适配器 |
| 统一接口、可复现和验收 | `docs/DATA_CONTRACT.md`、`contracts/`、逐局 checkpoints、依赖锁文件、校验器与自动测试 |

这份包负责数据构建；Qwen 微调、GRPO 参数更新及四模型对比是其他分工。本包未执行这两项模型训练，没有模型权重或模型评测成绩。

## 先交给谁

- 给负责 SFT 的同学：`data/sft/` 和 [SFT 接入说明](docs/HANDOFF_SFT.md)。
- 给负责 GRPO 的同学：`data/grpo/`、`data/reward_lookup.jsonl`、`data_pipeline/rewards.py` 和 [GRPO 接入说明](docs/HANDOFF_GRPO.md)。
- 给负责仿真和整合的同学：[字段协议](docs/DATA_CONTRACT.md)、`contracts/` 与 `reports/interface_report.json`。这是按仓库接口完成的本机联调，不代表已在队友服务器上部署或得到人工确认。

## 安装与运行

Windows PowerShell，在解压目录执行。推荐 CPython 3.12；本次实际依赖版本保存在锁文件。

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --find-links https://archive.panda3d.org/simple/panda3d/ -r requirements-lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m data_pipeline.generate --roots 400 --seed 20261211 --workers 4 --out generated_400
.\.venv\Scripts\python.exe -m data_pipeline.validate generated_400 --workers 4 --alternative-states 20
```

首次仿真可能编译数值内核。macOS/Linux 将 Python 路径改为 `.venv/bin/python`，并使用原项目对应平台的 Pooltool 安装方法；锁文件来自 Windows，其他平台可用 `requirements.txt` 解析依赖。

`--roots` 是初始球局数，不是最终训练样本条数。每局每次合法进球后继续搜索，因此决策状态数量更大。批量 CLI 要求 roots 为 40 的正倍数，以保证球数分层与精确的 80/10/10 初始局划分。例如扩量至 4000 局，使用新的 `--out generated_4000`。同一目录、相同配置重跑会复用 `checkpoints/`；源代码、种子、初始局数等变化会拒绝混用旧记录。交付包包含本次全部 checkpoints，必要时可以复核原始逐局产出。

单独给一张外部球形做标注：

```powershell
.\.venv\Scripts\python.exe -m data_pipeline.label --layout contracts/layout_example.json --out single_label.json
```

批量读取自备球形：`--layouts layouts.jsonl --roots 400`，每行是含 `balls` 的 JSON 对象，行数须与 roots 相同，初始局面仍限定 2—5 颗目标球。单局标注 CLI 也支持只剩 9 号的后续状态。

## 接第一组实际 HTTP 服务

原接口保持不变。默认直接调用同版本引擎，提高离线构建效率。切换服务时：

```powershell
.\.venv\Scripts\python.exe -m data_pipeline.label --layout contracts/layout_example.json --api-url http://127.0.0.1:8000 --out remote_label.json
.\.venv\Scripts\python.exe -m data_pipeline.check_interface --url http://127.0.0.1:8000 --out interface_report.json
```

批量生成也接受 `--api-url`。适配器先核对桌面尺寸、球半径和袋口。HTTP/连接错误会中止，不会当成“击球失败”悄悄写入标签；已排查物理参数后再恢复任务。原服务会串行处理仿真，多进程 HTTP 模式不一定加速。`check_interface --start-local` 可在本机临时启动服务，核验后自动关闭。

## 奖励和搜索的准确含义

单杆奖励：合法进球每颗 `+0.2`；合法进 9 获胜另加 `+1.0`，实际清空目标球另加 `+1.2`（两种胜利奖金互斥）；合法未进 `-0.05`；犯规 `-1.0`；引擎未能完成仿真 `-1.25`。犯规时不再叠加进球奖励。折扣率为 `0.95`。

候选评分：`Q = 0.8 × G_nominal + 0.2 × mean(r_-0.65°, r_0°, r_+0.65°)`。`G_nominal` 是从标准角度出杆后，以固定后续策略实际模拟到胜利、丢失球权、犯规或最多 5 杆所得的折扣累计奖励。三档角度的后续分支没有全部展开，所以 Q 是明确规定的训练代理目标，不是真实扰动分布下的期望收益。

根节点枚举至多两条几何路线，每条路线 3 档速度 × 3 档纵向击点，并增加最多 6 个低速解球／薄碰动作。后续 rollout 每步尝试至多两条路线 × 3 档速度、中杆，用本杆奖励和几何难度决定继续动作。标准球形每次实际击球后，会再次用完整候选集合搜索。因此保存了逐候选评分时采用的固定 rollout 轨迹，也保存了重新规划后的实际教师整局轨迹，两者可能不同。

“教师最优”指当前有限候选集合中，该固定评分下的最大值；没有宣称连续动作空间或整局策略的全局最优。数据同时保留候选参数、三档仿真、后续轨迹和分数，便于检查或替换奖励公式。

## 数据划分与筛选

初始球局按球数分层，分为 320/40/40 局；同一局的所有中间状态跟随原局进入同一个集合，并检查初始局面和中间球形没有重复。SFT 仅收录教师标准角度不犯规、且三档试打至少两档合法的状态。GRPO 排除全部候选同分的状态，避免完全没有奖励差异的题目。其余原始状态仍在 `data/states/` 和 `data/episodes/`，不会被删除或伪造为优质示范。

不要把 `states/`、收益查询表或审计轨迹拼进模型输入。Prompt 只有规则、球位、桌面信息、候选动作及其几何字段；答案和收益在外部保存。GRPO 的“候选组”由模型在同一 prompt 上生成多个回答形成，预计算候选评分表本身不是 GRPO 策略更新。

## 范围

遵循现有九球规则，合法提前进 9 也算获胜，报告会和真正清台分开。只模拟单人一轮连续击球；合法未进结束本轮，当前奖励未计算对手反击与完整比赛防守价值。初始局为随机合成残局，未包含真实照片标注、完整九球开球或人工专家审定。这些范围已写入 manifest。

代码对齐仓库提交 `3e3f5a17372c3654f28e02c9b3c1801789a76ab9`：https://github.com/liuneyc/CueMaster 。引擎文件出处与 Git blob 校验值见 `SOURCE_ORIGIN.json`。集成回原项目时复制新增的 `data_pipeline/`、数据和说明即可，保留原前端；若对方引擎更新，应重新跑接口检查并重建数据。
