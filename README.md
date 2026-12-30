# CueMaster 九球训练台

同样把 8 号送进上方中袋，母球停在哪里，才容易接上 9 号？CueMaster 是我们在深度学习与人工智能课程中开发的九球训练台。

**我们基于通义千问（Qwen2.5-1.5B-Instruct）训练了一个九球选杆模型。** 通过监督微调（SFT）和强化学习续训（GRPO），模型学习从 Pooltool 试打筛选出的打法中，选择更有利于下一杆的走位。在[同一批 38 个残局的离线评测](#选杆策略评测)中，原版千问清台 22 局，训练后的模型清台 **31 局（81.58%）**。

**我们还用合成图像和实拍照片训练了三个视觉模型，用来还原实拍球桌上的球形。** YOLO11s-Pose 定位球桌四角和中袋，YOLO11s 检测球体，MobileNetV3-Small 区分母球和各号目标球。[三折分组验证](vision/reports/v3/README.md)的 6 张整桌照片共有 47 颗球，系统检出 **44 颗**，其中 **41 颗**球号正确。导入前可以逐球核对并调整位置。

训练台通过几何搜索找出候选路线。学生可以在网页上回放不同打法，比较母球停点、下一杆的进球机会和防守效果，也可以只改力度或击点再试一次。接入模型服务后，还可以让 [AI 教练](#ai-教练试用)选杆并解释理由。

**核心仿真只需 CPU**，无需模型权重、GPU 或 API 密钥。仓库随附三个 V3 视觉模型的权重，安装独立的视觉依赖后即可[离线识别实拍球桌](#实物照片识别)。

![8 号接 9 号残局。教练选择高杆将 8 号送进上方中袋，球桌标出母球停点和下一杆打 9 号的路线](docs/images/position.webp)

[核心功能](#核心功能展示) · [选杆评测](#选杆策略评测) · [首次部署](#首次部署) · [AI 教练](#ai-教练试用) · [照片识别](#实物照片识别) · [课堂局域网](#课堂局域网) · [服务器常驻](#linux-服务器常驻) · [课堂演示](#课堂演示) · [接口与开发](#接口与开发) · [常见问题](#常见问题)

## 核心功能展示

### 从实拍照片还原球形

在「摆球设置 → 图像识别」上传整桌照片。V3 会定位球桌四角、检测球心并识别球号。下面三张图展示同一局球从实拍到导入的过程，可以对照相邻的母球和 9 号检查位置。

<p align="center">
  <a href="docs/images/vision-photo.webp"><img src="docs/images/vision-photo.webp" width="248" alt="实拍台面上有母球和 1、2、3、4、8、9 号球"></a>
  <a href="docs/images/vision-review.webp"><img src="docs/images/vision-review.webp" width="248" alt="校准界面在实拍底图上叠加球号和可拖动的球心圆环"></a>
  <a href="docs/images/vision-import.webp"><img src="docs/images/vision-import.webp" width="248" alt="导入草稿并隐藏底图后，母球和 9 号在虚拟台面左上方相邻"></a>
</p>

<p align="center">
  <a href="docs/images/vision-labels.webp"><img src="docs/images/vision-labels.webp" width="321" alt="复核栏中的 1 号、母球和 9 号，9 号有白色条带"></a>
  <a href="docs/images/vision-labels-rest.webp"><img src="docs/images/vision-labels-rest.webp" width="429" alt="复核栏中的 2、3、4、8 号球和分类置信度"></a>
</p>

这张照片中，V3 识别出母球和 6 颗目标球。复核时可以先看两颗黄色球，纯黄色的是 1 号，带白色区域的是 9 号。图中百分比表示单球分类置信度。导入前请清点球数，必要时用下拉框改号、拖动圆环调整球心。[查看独立分组评估与漏检案例](vision/reports/v3/README.md)

### 同一球形，两种走位

打开「8 号接 9 号」，看图中的**金色虚线**。两种打法都能把 8 号送进上方中袋，三档角度试打也都进球。区别在于母球停在哪里。

<p align="center">
  <a href="docs/images/strategy-greedy.webp"><img src="docs/images/strategy-greedy.webp" width="376" alt="当前进球优先。中杆 1.05 m/s，母球停在右上方，打 9 号切角 18.2°，三次试打进两次"></a>
  <a href="docs/images/strategy-position.webp"><img src="docs/images/strategy-position.webp" width="376" alt="兼顾下一杆。高杆 2.10 m/s，母球停在 9 号右侧，切角 1.3°，三次试打全部进球"></a>
</p>

「当前进球优先」让母球停在右上方，接打 9 号的切角为 18.2°，三次试打进了两次。「兼顾下一杆」让母球停在 9 号右侧，切角减到 1.3°，三次都进了。[在训练台复现这两杆](#课堂演示)

### 向 AI 教练追问

上面两杆同时改变了速度和击点。**如果只把高杆改成中杆，母球会停在哪儿？** 在「AI 选杆」里追问教练，再点「换杆法试试 → 中杆」和「回放对比」。

<p align="center">
  <a href="docs/images/coach-demo.webp"><img src="docs/images/coach-demo.webp" width="376" alt="模拟对话。教练建议高杆打 8 号，回答为什么用高杆，并解释换成中杆的结果"></a>
  <a href="docs/images/coach-replay.webp"><img src="docs/images/coach-replay.webp" width="376" alt="同一角度和 2.10 m/s 速度下，高杆预计停在 9 号右侧，中杆实际停在上方中袋旁"></a>
</p>

**模拟对话** · 本例模拟了 AI 选杆和回复，球位、轨迹和切角由 Pooltool 实际计算。保持瞄准角度和 2.10 m/s 的速度，换成中杆后，母球停在上方中袋旁。接打 9 号的切角从 1.3° 增至 16.7°，两种杆法在随后三次试打中都打进了 9 号。

## 选杆策略评测

我们在 38 个未参与训练或选模的残局上，对比了单杆贪心策略、原版千问、SFT 模型和 GRPO 模型。每局剩余 2–5 颗目标球。每杆由 Pooltool 先试打，保留最多 18 种能进球的打法供策略选择。出杆后，系统根据母球和目标球的实际停点重新生成下一杆候选。

![四种策略的清台率和九球获胜率。GRPO 清台率最高，单杆贪心总获胜率最高](training/evaluation/figures/clearance_comparison.png)

| 选杆策略 | 清台局数 | 清台率 | 提前进 9 获胜局数 | 总获胜率 |
| --- | ---: | ---: | ---: | ---: |
| 单杆贪心（Greedy） | 21 | 55.26% | 13 | 89.47% |
| 原版 Qwen2.5-1.5B-Instruct | 22 | 57.89% | 7 | 76.32% |
| 监督微调（SFT） | 30 | 78.95% | 3 | 86.84% |
| 强化学习续训（GRPO） | **31** | **81.58%** | 2 | 86.84% |

九球规则允许提前合法打进 9 号获胜，评测将这类胜局与清台分开统计。单杆贪心策略有 13 局提前进 9，总获胜率最高。GRPO 清台次数最多，比 SFT 多清台 1 局，两者都赢了 33 局。

以上数据来自离线评测。网页「AI 选杆」使用你配置的模型服务，每杆最多提交 6 种已验证的进攻或防守打法。模型和候选范围都会影响实际表现。

[完整实验报告与训练曲线](training/evaluation/EXPERIMENT_REPORT.md) · [38 局逐局结果](training/evaluation/results/final_v2_test_38_valid_cands/benchmark.csv) · [116 个决策状态的单杆评测](training/evaluation/results/final_v2_offline_test_116/offline_summary.json)

## 首次部署

**一台电脑就能提供整个训练台。** Vite 将网页构建到 `dist/`，FastAPI 在同一端口提供网页和仿真接口。上课前完成安装、构建，并实际播放一杆，之后在这台电脑上可离线演示。

### 1. 准备工具和项目目录

安装 Node.js 22.12 或更高版本（含 npm）以及 uv。以下命令使用 CPython 3.12，uv 可以查找或下载解释器。[Node.js 下载](https://nodejs.org/en/download) · [uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)

取得项目源码或解压项目压缩包，用 VS Code 打开包含 `package.json`、`requirements.txt`、`backend/` 和 `web/` 的文件夹。在这个目录打开终端，先确认工具可用。

```bash
node --version
npm --version
uv --version
```

### 2. 安装 Python 仿真环境

**按部署机器选择下面一组命令。** `.venv` 位于项目目录内，后续命令直接调用其中的 Python。

**macOS，Apple 芯片（M 系列）**

```bash
uv venv --python cpython-3.12-macos-aarch64-none .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

**Linux x86_64**（例如 Ubuntu 24.04）

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --find-links https://archive.panda3d.org/simple/panda3d/ -r requirements.txt
```

**Windows x64，PowerShell**

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --find-links https://archive.panda3d.org/simple/panda3d/ -r requirements.txt
```

Pooltool 0.5.0 在 Linux 和 Windows 上指定 `panda3d==1.11.0.dev3702`，上面两条安装命令会到 Panda3D 官方归档查找对应的二进制包。macOS 使用 Pooltool 指定的 1.10 系列。[Pooltool 安装说明](https://pooltool.readthedocs.io/en/latest/getting_started/install.html) · [Panda3D 软件包归档](https://archive.panda3d.org/simple/panda3d/)

M 系列 Mac 已从空环境完成安装、启动和浏览器验收。Windows x64 已完成本地部署和演示。Linux x86_64 已核对依赖，仍待整机实测。使用 Intel Mac 或 ARM Linux 的同学也可直接用浏览器连接课堂演示机。

### 3. 构建网页并启动

各平台先在项目根目录执行一次构建。

```bash
npm ci
npm run build
```

看到 `dist/index.html` 和 `dist/assets/` 后启动服务。macOS 和 Linux 执行以下命令。

```bash
npm start
```

Windows 构建后可双击「启动CueMaster.bat」，自动打开浏览器并优先使用端口 8000，必要时改用 8001。双击「停止CueMaster.bat」停止由该脚本启动的服务。也可以在 PowerShell 中手动启动，用 Ctrl+C 停止。

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

等终端显示 `Uvicorn running on http://127.0.0.1:8000`，用浏览器打开训练台。首次启动或击球时，Numba 会编译数值内核，可能需要稍等。[打开本地训练台](http://127.0.0.1:8000/)

### 4. 确认部署成功

1. 打开球桌接口，确认 `defaultPreset` 为 `break`，`pockets` 中有六个袋口。[查看本机球桌配置](http://127.0.0.1:8000/api/table)
2. 回到网页，首屏应是「自己击球」和完整九球开球阵，出杆速度为 **3.00 m/s**。点击「出杆」，应看到球阵散开，球局记录新增一杆。这个步骤同时验证网页、Python 仿真和动画回放。
3. 演示期间保持服务终端打开。用完后按 `Ctrl+C` 停止。下次上课只需回到项目目录，重新执行第 3 步中对应平台的**启动命令**。更新前端源码后再运行 `npm run build`，更新后端代码后重启服务。

![默认开球界面。母球位于开球线后，瞄准菱形阵顶端的 1 号，右侧显示中杆和 3.00 m/s](docs/images/break.webp)

## AI 教练试用

在演示机上用 `localhost` 或 `127.0.0.1` 直连 CueMaster，从顶部打开「设置」。填写兼容 Chat Completions 的 API 基地址（例如 `http://127.0.0.1:8002/v1`）或完整接口地址、模型名和所需密钥。点「测试连接」可以验证当前表单，点「保存」让 AI 教练立即使用这套配置。课堂局域网设备共用演示机的模型，已打开的页面刷新后显示最新状态。

网页配置持久化到演示机的 `.cache/llm/settings.json`，密钥由后端读取。也可以在启动环境中设置 `CUEMASTER_LLM_BASE_URL`、`CUEMASTER_LLM_MODEL` 和 `CUEMASTER_LLM_API_KEY`。网页配置优先，「清除网页配置」会恢复环境变量配置。模型未配置时可继续使用现有训练功能。

进入「摆球设置 → 8 号接 9 号」，切到「AI 选杆」。看完「为什么选这杆」后，可以追问走位、点击「换杆法试试」，或输入「把力度改成 1.55 米每秒试试」。试打结果可在球桌回放，正式练习仍由「击这一杆」推进。配置的服务会收到当前球形、候选、试打摘要和提交的近期对话。对话上下文在服务进程中最多保留 30 分钟，同一页面可回看已经显示的历史回复。

AI 选杆先用 Pooltool 试打，最多把 6 杆已验证的攻球或防守交给模型选择。模型能看到本杆的三档成功次数和下一杆的试打结果。只有 1 档能进的攻球也可以入选，回放使用实际试进的出杆角度。模型不可用时，系统使用本地已验证的打法。

## 实物照片识别

[查看 V3 训练与评估报告](vision/reports/v3/README.md)，包括三折分组验证、Hough 与 YOLO 对比、训练曲线和识别失败案例。

完成主程序部署后，按 [V3 安装与使用说明](vision/V3.md) 创建独立的 `vision/.venv` 环境。三个模型及 [SHA-256 清单](vision/models/v3/ready.json) 随 Git 提供，首次识别时校验并加载。无需下载训练照片或重新训练。

在「摆球设置 → 图像识别」上传整桌照片。检查台呢内沿的四角，拖动实拍底图上的圆环调整球位，确认黄色待核对项并修改球号。选择「确认导入草稿」后可继续增删和移动球，最后点「应用球形」。若母球或 9 号漏检，请检查草稿自动保留的位置。

旧版手动标定、Gradio 和评估工具见 [视觉模块说明](vision/README.md)。使用 V3 时请清除旧版的 `CUEMASTER_VISION_CLASSIFIER` 和 `CUEMASTER_VISION_DETECTOR` 环境变量。

## 课堂局域网

投影演示可以直接使用本机地址。如果要让同学用手机或自己的电脑操作，只需在一台演示机上部署，其他设备使用浏览器。

1. 让设备接入同一个可互访的 Wi-Fi。先用 `Ctrl+C` 停止仅监听本机的服务。
2. 在演示机上改为监听局域网网卡。macOS / Linux 使用下方命令，Windows 将开头的 `.venv/bin/python` 换成 `.\.venv\Scripts\python.exe`。

```bash
.venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

3. 在演示机的网络设置中查看 Wi-Fi 的 IPv4 地址。例如演示机为 `192.168.1.23`，同学就在手机浏览器输入 `http://192.168.1.23:8000/`。`0.0.0.0` 仅用于服务监听，手机上的 `127.0.0.1` 指向手机自身。
4. 在手机上打开「摆球设置」，用手指拖球并应用，即可检验触摸操作。每个页面保有自己的球局。同一服务进程会依次处理分析与出杆请求，多人同时试打时可能需要排队。

## Linux 服务器常驻

以下是使用 **systemd 用户服务**的部署示例。假设部署账号的项目目录为 `~/CueMaster`，已在服务器上按「首次部署」安装依赖、完成构建并验证过前台启动。服务账号需要能写入项目下的 `.cache/pooltool/`。先停止前台进程，避免两个进程争用端口。

1. 在服务器执行 `mkdir -p ~/.config/systemd/user`，将下面内容保存为 `~/.config/systemd/user/cuemaster.service`。如果实际目录不同，请同步修改 `WorkingDirectory` 和 `ExecStart`。

```ini
[Unit]
Description=CueMaster nine-ball trainer

[Service]
WorkingDirectory=%h/CueMaster
ExecStart=%h/CueMaster/.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

2. 在部署账号下启用服务并查看状态。

```bash
systemctl --user daemon-reload
systemctl --user enable --now cuemaster
systemctl --user status cuemaster --no-pager
curl -fsS http://127.0.0.1:8000/api/table
```

3. 这个示例监听服务器本机地址。在有 SSH 权限的电脑上运行下方命令，将 `user@server` 换成自己的账号和主机名。保持 SSH 窗口打开，然后在这台电脑的浏览器访问 `http://127.0.0.1:18000/`。

```bash
ssh -N -L 18000:127.0.0.1:8000 user@server
```

查看实时日志可用 `journalctl --user -u cuemaster -f`。更新代码并完成构建后用 `systemctl --user restart cuemaster` 重启。若需要服务器开机即运行、退出登录后仍保留服务，可由管理员为部署账号执行 `loginctl enable-linger 用户名`。

## 课堂演示

### 用「8 号接 9 号」比较走位

1. 打开「摆球设置」，选择「8 号接 9 号」，点「应用球形」。页面进入教练演示。先让同学观察母球、8 号、9 号的位置，猜测打完 8 号后母球应该停在哪里。
2. 在同一球形上切换两种进攻策略，观察金色袋沿、母球停点和下一杆瞄准线。下表来自这个预设的实际试打。两种打法都把 8 号送入上方中袋，差异出现在接打 9 号时。

| 策略 | 打 8 号的参数 | 本杆偏差试打 | 打 9 号的切角 | 下一杆偏差试打 |
| --- | --- | --- | --- | --- |
| 当前进球优先 | 中杆，1.05 m/s | 3 / 3 进球 | 18.2° | 2 / 3 进球 |
| 兼顾下一杆 | 高杆，2.10 m/s | 3 / 3 进球 | 1.3° | 3 / 3 进球 |

3. 点「击这一杆」查看实际停点，或点「连续演示」播放到 9 号落袋。每杆结束后，教练从新球形重新规划。点「回到上一步」可以回到刚刚出杆前，换一种打法再试。

### 自己击球与摆题

- **瞄准和击点。** 切换到「自己击球」会带入教练参数。点按桌面或拖动瞄准线调整方向，`±0.1°` 按钮用于微调。右侧的母球示意图使用出杆者视角，向右拖加右塞，向上拖打高杆。速度范围为 0.05–7.00 m/s，每档 0.05 m/s。
- **单变量练习。** 先照教练参数打一次，再撤回，只把高杆改为低杆，保持方向和速度。淡色线显示教练轨迹，实线表示自己的瞄准方向。切换参考策略会保留已调参数，点「采用教练参数」才重新对齐。
- **自定义球形。** 在摆球窗口拖动位置，点球号增减 1 至 8 号。桌上可有 1–9 颗目标球，母球和 9 号固定保留。「应用球形」建立新的重置起点。「取消」、关闭或 Esc 会保留原局和记录。也可以从「图像识别」导入实物球桌照片，再手动调整草稿。
- **调整开球位。** 选择「九球开球阵」后可在开球线后移动母球。把母球移过开球线，或移动、增减阵中目标球，应用后会进入普通练习。想恢复标准阵型，重新选择开球预设即可。

![摆球设置窗口。上方选择九球开球阵或 8 号接 9 号，中间拖球，下方选择球号并应用](docs/images/setup.webp)

### 规则与续打

每杆须先碰台面上号码最小的球。合法进 9 后获胜，台上仍有目标球时记为「提前进 9 获胜」，其余目标球均已落袋时记为「清台获胜」。母球落袋、打空、先碰错球，以及首碰后既无球进袋也无球碰库，均判犯规。进 9 同时洗袋按犯规处理。

合法未进球后可以从实际停点继续练习。犯规后可撤回，也可选「摆自由球继续」并确认母球位置。其他球保留实际停点，犯规落袋的 9 号会复位。每杆均可撤回，包括获胜的一杆。「回到初始球形」则重开整局。

## 接口与开发

React、TypeScript 和 Canvas 负责编辑、瞄准与回放。FastAPI 接收球形，调用策略搜索及无窗口的 Pooltool 引擎。球心坐标以米为单位，`x` 沿长边向右，`y` 沿短边向下。`id=0` 表示母球，`id=1…9` 表示目标球。

| 接口 | 输入或用途 | 返回内容 |
| --- | --- | --- |
| `GET /api/table` | 初始化训练台 | 尺寸、袋口中心和半径、库边几何、预设球形、速度范围 |
| `POST /api/analyze` | `balls`，开球练习另传 `practiceBreak: true` | 两种进攻选择、可选防守、自动推荐、试打次数和轨迹。经核对的开球阵返回 `breakStroke` |
| `POST /api/shoot` | `balls`、`angle`、`speed`、`tipX`、`tipY`，可选 `practiceBreak` | 首碰、落袋、逐帧轨迹、最终球位及判定原因。犯规时另有 `ballInHand` 续打球形 |
| `POST /api/coach/shot` | `balls`、可选 `strategy` | 复核后的打法、来源和对话上下文 ID |
| `POST /api/coach/chat` | `contextId`、可选 `message`、`history` 或单参数 `change` | 讲解或追问回复，以及可选的对比试打和回放 |
| `/api/settings/llm`、`POST /api/settings/llm/test` | 演示机本机读取、保存、清除配置，或测试表单中的 `baseUrl`、`model` 和可选 `apiKey` | 配置状态或连接测试结果 |
| `POST /api/vision/recognize` | PNG、JPEG 或 WebP 照片的 Base64 data URL `image`，可选的顺时针四角坐标 `corners` 和方向 `rotation` | 四角、可选底图 `rectifiedImage`、待复核检测结果、可导入球位 `balls`、警告及耗时。缺少模型配置时返回 `503`。 |

例如，只剩 9 号时，下面这一杆从右下往左上打。角度以向右为 0°，顺时针递增，范围为 `[0, 360)`。击点向右、向上为正，距球心最多 0.75 个球半径。在服务运行期间，另开一个终端执行示例，即可同时验证物理仿真和胜负判定。

```bash
curl -fsS http://127.0.0.1:8000/api/shoot \
  -H 'Content-Type: application/json' \
  --data '{"balls":[{"id":0,"x":0.56,"y":0.56},{"id":9,"x":0.28,"y":0.28}],"angle":225,"speed":1.55,"tipX":0,"tipY":0}' |
  .venv/bin/python -c 'import json,sys; r=json.load(sys.stdin); print(r["outcome"], r["first"], r["pockets"])'
```

预期输出为 `clear 9 {'9': 'lb'}`，表示首碰 9 号、9 号进左上角袋并清台。也可以在网页中查看请求结构并试调接口。[本机接口文档](http://127.0.0.1:8000/docs)

### 教练如何选杆

进攻搜索尝试直接进球、通过最低号球传进其他目标球，以及最低号球碰一次直库后翻袋。三类路线都用 Pooltool 复核首碰、入袋结果和犯规判定。找到可打的传球或翻袋时，策略栏会显示对应选项。系统用 −0.65°、0°、+0.65° 三档角度试打，并从本杆中央试打的实际停点验证下一杆。

「自动攻守」优先三次试打都合法打进 9 号的打法。其次选择本杆和下一杆均至少两次进球的走位方案。其余情况再比较单杆的进球稳定性和防守效果。若进攻欠稳，防守至少两次合法交杆且对手在试打里至多进球一次，就推荐防守。教练完成防守会暂停，同学可以选「我来解球」检验留下的球形。

### 修改与测试

| 要修改的内容 | 源码入口 |
| --- | --- |
| 接口、预设和开球核对 | [backend/app.py](backend/app.py) |
| 仿真、规则判定与轨迹 | [backend/physics.py](backend/physics.py) |
| 候选打法与攻守策略 | [backend/planner.py](backend/planner.py) |
| 球局、撤回与回放控制 | [web/main.tsx](web/main.tsx) |
| 球桌绘制、触摸操作与摆球窗口 | [tableSurface.ts](web/tableSurface.ts) · [TableView.tsx](web/TableView.tsx) · [SetupDialog.tsx](web/SetupDialog.tsx) |

开发前端时，保持 Python 服务运行在 `127.0.0.1:8000`，另开终端运行 `npm run dev`，打开 Vite 在终端打印的地址（通常为 `http://localhost:5173`）。`vite.config.ts` 将 `/api` 代理到 Python 服务。调试后端时，可用 `.venv/bin/python -m uvicorn backend.app:app --reload --port 8000` 替换普通启动命令。

在 macOS 或 Linux 上，以下命令检查规则、仿真、策略和前端构建。

```bash
.venv/bin/python -m unittest discover -s tests -v
npm run build
```

桌面及手机触摸验收使用 Playwright。先按部署步骤启动构建后的网页，再在第二个终端运行以下命令。截图保存到 `.cache/screenshots/`。通过 `--url` 可指定其他端口的测试实例。

```bash
uv pip install --python .venv/bin/python playwright
.venv/bin/python -m playwright install chromium
.venv/bin/python tests/browser_smoke.py --screenshots .cache/screenshots
```

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| `/api/table` 正常，首页却返回 404 | 在项目根目录执行 `npm ci` 和 `npm run build`，确认 `dist/index.html` 存在，然后重启 Python。后端在启动时挂载 `dist/`。 |
| 提示端口 8000 已占用 | 若已有训练台在运行，直接打开即可。要另开实例，可用 `.venv/bin/python -m uvicorn backend.app:app --port 8001` 并访问 `http://127.0.0.1:8001/`。 |
| M 系列 Mac 安装时尝试从源码编译 llvmlite | 用 `.venv/bin/python -c 'import platform; print(platform.machine())'` 检查架构。若为 `x86_64`，先移走旧虚拟环境，再使用上文的 `aarch64` 命令创建原生环境。 |
| Linux 或 Windows 提示找不到指定版本的 Panda3D | 检查解释器为 64 位 Python 3.12，并使用对应平台步骤中的 `--find-links` 参数。 |
| 电脑能打开，手机连不上 | 确认服务监听 `0.0.0.0`、手机输入演示机的局域网 IP、主机防火墙允许该网络的 TCP 8000 入站。启用客户端隔离的访客 Wi-Fi 会阻断设备互访。 |
| 首次打开后正在计算，或复杂球形暂时没有建议 | 首次仿真会编译内核，等分析结束后再出杆。若出现「暂无可行方案」，可切换策略、手动解球或在摆球窗口调整布局。 |
