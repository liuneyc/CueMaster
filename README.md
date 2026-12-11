# CueMaster 九球训练台

同样把 8 号送进上方中袋，母球停在哪里，才容易接上 9 号？CueMaster 是一个深度学习与人工智能课程项目。学生可以在网页上比较两种打法，照着教练的参数出杆，再只改力度或击点，观察下一杆发生什么变化。

当前 Demo 由几何搜索选择候选打法，Pooltool 逐杆仿真，网页根据试打结果解释进攻与防守。课程后续计划在同一批候选打法上比较 Qwen、SFT 和 GRPO。核心仿真只需 CPU，无需模型权重、GPU 或 API 密钥。实物照片识别需要另装视觉依赖并配置分类器权重。

![8 号接 9 号残局。教练选择高杆将 8 号送进上方中袋，球桌标出母球停点和下一杆打 9 号的路线](docs/images/position.webp)

[首次部署](#首次部署) · [AI 教练试用](#ai-教练试用) · [实物照片识别](#实物照片识别) · [课堂局域网](#课堂局域网) · [服务器常驻](#linux-服务器常驻) · [课堂演示](#课堂演示) · [接口与开发](#接口与开发) · [常见问题](#常见问题)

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

M 系列 Mac 已从空环境完成安装、启动和浏览器验收。Linux x86_64 和 Windows x64 已核对 Python 依赖及对应平台的安装包，仍待整机实测。使用 Intel Mac 或 ARM Linux 的同学也可直接用浏览器连接课堂演示机。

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

Windows 在 PowerShell 中直接启动同一个服务。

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

## 实物照片识别

照片识别是可选模块。网页中的「摆球设置 → 图像识别」支持上传俯拍照片、按左上 → 右上 → 右下 → 左下顺序标定台面四角，并把识别出的母球和 1—9 号球导入摆球草稿。母球或 9 号球漏检时，界面会提示并保留对应的草稿位置。原位置与识别球重叠时，系统会将缺失的球临时放到空位。

### 1. 安装视觉依赖

先完成「首次部署」中的基础环境，再在仓库根目录执行：

```bash
uv pip install --python .venv/bin/python -r requirements-vision.txt
```

Windows 将解释器路径改为 `.venv\Scripts\python.exe`。该依赖组会安装仓库内的 `vision/` 包、OpenCV、PyTorch、TorchVision、Ultralytics 和评估工具；不使用照片识别时无需安装。

### 2. 配置权重

先用实拍数据训练分类器，或使用小组已经验证过的权重。训练步骤见 [视觉模块说明](vision/README.md)。在启动服务的同一终端设置权重路径。

```bash
export CUEMASTER_VISION_CLASSIFIER="$PWD/vision/artifacts/classifier/classifier_best.pt"
# export CUEMASTER_VISION_DETECTOR="$PWD/vision/artifacts/detector/detector/weights/best.pt"
```

PowerShell 写法：

```powershell
$env:CUEMASTER_VISION_CLASSIFIER="$PWD\vision\artifacts\classifier\classifier_best.pt"
# $env:CUEMASTER_VISION_DETECTOR="$PWD\vision\artifacts\detector\detector\weights\best.pt"
```

配置完成后按首次部署的方式启动服务。默认使用 Hough 圆检测，有 YOLO 权重时可以设置 `CUEMASTER_VISION_DETECTOR`。`CUEMASTER_VISION_CONFIG` 默认指向 `vision/configs/default.yaml`。模型在第一次识别请求时加载并缓存。识别请求缺少依赖或权重时，网页会显示具体的配置提示。

### 3. 使用与训练

上传照片后应点击台呢可打区域的内沿，不要点击木质外框或袋口中心。单张照片上限为 12 MB、8192 像素边长和 3200 万像素；服务一次只执行一个识别任务，繁忙时会提示稍后重试。识别坐标先以左下角为原点归一化，再由后端转换为 CueMaster 的米制屏幕坐标。导入后仍可在虚拟球桌上拖动修正，确认无误再点「应用球形」。

完整的合成数据生成、CNN/YOLO 训练、单图推理、Gradio 独立演示、真实照片标注规范和独立测试集评估都位于 [`vision/`](vision/README.md)。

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
| 当前进球优先 | 中杆，1.05 m/s | 3 / 3 进球 | 16.3° | 1 / 3 进球 |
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
| `POST /api/vision/recognize` | PNG、JPEG 或 WebP 照片的 Base64 data URL `image`，以及按左上、右上、右下、左下排列的图像像素坐标 `corners` | 可导入球位 `balls`、识别置信度、警告及耗时。缺少模型配置时返回 `503`。 |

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
