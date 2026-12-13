# 数据与物理接口协议 v2

协议标识 `cuemaster-data-v2`。模型输入、答案、环境执行参数和奖励查询相互对应。

| 字段 | 语义 |
|---|---|
| `balls` | 球列表，每个对象为 `id:int, x:float, y:float`，坐标单位米 |
| `id=0` | 母球；必须包含 0 和 9，球号唯一 |
| `x/y` | x 沿长边向右、y 沿短边向下；尺寸由 `/api/table` 提供 |
| `candidate_id` | 当前状态内的动作编号，不能跨状态单独解释 |
| `angle` | 向右为 0 度，顺时针递增，执行值在 `[0,360)` |
| `speed` | 出杆速度 m/s，和第一组 API 定义相同 |
| `tipX/tipY` | 相对球半径的击点，向右／向上为正；圆盘半径不超过 0.75 |
| `first/target/pocket` | 计划首碰球、拟进球目标、目标袋口；`recovery` 的 pocket 可为 null |
| `kind` | `attack` 或 `recovery`，来自生成时的几何意图，不表示试打一定成功 |
| `cut/travel` | 几何切角（度）和路径长度（米）；解球动作可为 null |
| `state_id` | 排序后的完整精度球位的 SHA256 前 24 位 |
| `episode_id/step` | 所属初始球局和从 0 开始的决策步，用于轨迹与集合隔离 |

## 模型调用

Prompt 为两条 chat 消息：system 写规则和输出约束；user 的 content 是 JSON 字符串，含 `schema,rules,objective,table,balls,candidates`。候选编号由球位固定种子打乱，不根据事后收益排序。

模型只输出严格 JSON：`{"candidate_id":"C012"}`。不接受 Markdown 围栏、额外评分字段、重复键或不存在的编号。将结果交给 `resolve_action(prompt, completion)`，取回完整候选动作，再由 `shot_body(layout, action)` 生成 `/api/shoot` 请求。

SFT 每行字段为 `messages,state_id,episode_id,step`。实际传入 tokenizer 的只有 messages。GRPO 每行字段为 `prompt,state_id,episode_id,step`，prompt 中没有答案或收益；额外字段只交给奖励回调。

## 环境执行

`GET /api/table` 获取 `length,width,radius,pockets,strokeSpeedRange` 等字段。`contracts/table.schema.json` 和请求样例用于对照。

`POST /api/shoot` 请求为 `balls,angle,speed,tipX,tipY`。响应原样保留第一组的 `first,pockets,potted,tracks,end,outcome,reason,duration` 等字段；构建器只提取物理判定和终态，避免为每个候选保存大量动画帧。

`outcome` 包括 `continue`（合法进球继续）、`miss`（合法未进，结束本轮）、`foul`、`early`（合法提前进 9）和 `clear`（目标球清空）。本地适配器额外使用 `simulation_error` 标识引擎未完成的仿真，绝不将部分仿真当成功。HTTP 接口返回错误时构建器中止，等待修复后续跑。

## 候选收益

`data/states/*.jsonl` 每个状态保留：prompt、candidates、evaluations、selected_id、sft_eligible、reward_spread、split。每个 evaluation 有 `reward,nominal_return,mean_immediate,legal_probes,pot_probes,trials,continuation,rollout_terminal,horizon_truncated`。

三条 trials 依次对应 `-0.65,0,+0.65` 度。每条 continuation 保存执行前球位、动作、执行结果和即时奖励。五杆截断会显式标为 horizon，不会冒充清台。最终整局策略会重新搜索，与固定 rollout 后续路径分开保存。

`reward_lookup.jsonl` 每行含 `state_id,prompt_sha256,rewards`，rewards 是“候选编号 → 分数”映射。查询必须同时匹配状态编号和完整 prompt 哈希，防止把同编号的另一张候选表误用。未知状态或题目被改动会抛出集成错误；模型格式错误／未知候选编号得到 -3。

旧版 200 条 SFT 的 schema 和引擎版本不同，请使用本次 v2 的 SFT／GRPO 数据配套训练，避免直接混合旧查询表。
