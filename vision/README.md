# CueMaster Vision：实物台球球形识别

[正式权重和校验清单](models/v3/) 随 Git 提供。第三版在主网页中自动定位四角、中袋和球体，可人工复核球号和调整球位。安装、训练、评估和本地模型发布见 [V3 使用说明](V3.md)。下文介绍旧版手动标定流程和 Gradio 工具。

本目录是 CueMaster 主仓库中的照片输入模块：用户上传一张九球球桌照片，依次点击台呢可打区域的四个角，系统校正透视、检测球、用轻量 CNN 识别母球与 1–9 号球，最后输出可供策略模型和 PoolTool 使用的标准化坐标。主网页通过 `backend/vision_api.py` 延迟加载本包，因此没有安装视觉依赖时也不影响物理仿真和策略功能。

小组已交付 `real-v2` 实物球号分类器。将 ZIP 中的 `classifier_best.pt` 放至本目录的 `artifacts/classifier/`，并设置 `CUEMASTER_VISION_CLASSIFIER` 指向该文件以启用旧版流程。模型卡记录了安装方式、权重哈希和裁剪图评估。课堂演示前仍需用独立整桌照片检验检球、球号和球心定位。 [real-v2 模型卡](MODEL_CARD.md)

## 1. 功能与边界

- 输入：一张静态照片；建议不低于 1280×720，球桌短边至少占画面短边的 60%。
- 规则：九球，类别固定为 `cue, 1, 2, ..., 9, unknown`。
- 标定：人工依次点击台呢可打区域的 TL、TR、BR、BL 四角。
- 识别：单类球检测器（Hough 基线或 YOLO）+ MobileNetV3-Small 分类器。
- 输出：左下角为原点的 `[0,1]` 球心坐标、置信度、原图检测框与警告。
- 产品：Gradio 页面支持识别后增、删、移动和改号，并分别保存原始预测与人工校正结果。
- 旧版工具不支持视频实时跟踪、自动找球桌四角、完整 15 球规则和旋转/杆法识别。

## 2. 安装

建议使用 Python 3.10–3.12。Apple M 系列会在可用时自动选择 MPS，也可传入 `--device cpu`。集成到主应用时，在 CueMaster 仓库根目录执行：

```bash
uv pip install --python .venv/bin/python -r requirements-vision.txt
```

如需把视觉模块作为独立工程开发，则进入本目录安装：

```bash
cd CueMaster/vision
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[ml,demo,eval,dev]'
```

只运行核心测试时可安装 `.[dev]`；训练需要 `.[ml]`，网页需要 `.[demo]`，评估图需要 `.[eval]`。

## 3. 四角点击约定

必须点击**台呢可打区域的内沿**，不要点木质外框或袋口中心，顺序固定：

```text
  1 TL  ─────────────────────  2 TR
        │                      │
        │      playable        │
        │       surface        │
  4 BL  ─────────────────────  3 BR
```

透视校正后的图像横轴是球桌长轴，纵轴是短轴；导出的 `x,y` 均为标准化坐标，原点位于左下角。

## 4. 生成合成数据与训练

先生成一份可复现的合成数据，用于接口联调和预训练：

```bash
python scripts/generate_synthetic.py \
  --output data/generated \
  --classifier-per-class 200 \
  --train-scenes 1000 --val-scenes 200 --test-scenes 200
```

训练 11 类 MobileNetV3-Small 分类器：

```bash
python scripts/train_classifier.py \
  --data data/generated/classifier \
  --output artifacts/classifier \
  --epochs 20 --freeze-epochs 3 --pretrained --device auto
```

训练单类 YOLO 球检测器：

```bash
python scripts/train_detector.py \
  --data data/generated/detector/data.yaml \
  --output artifacts/detector \
  --epochs 50 --device auto
```

合成冒烟数据没有真实拍摄分组时可省略 `--group-manifest`；真实训练应提供该文件。训练脚本会拒绝跨集合重复的组，并把完整参数、依赖版本、数据统计、数据清单哈希与权重 SHA-256 写入 `run_manifest.json`。

真实项目应把合成图与真实照片混合训练，并严格按拍摄者/拍摄批次分组切分，具体见 [data/README.md](data/README.md)。

## 5. 单张照片识别

四角既可以直接写成 JSON 数组，也可以保存为 JSON 文件：

```bash
python scripts/predict_photo.py \
  --image samples/table.jpg \
  --corners '[[156,92],[1128,110],[1190,654],[102,638]]' \
  --detector hough \
  --classifier-checkpoint artifacts/classifier/classifier_best.pt \
  --output artifacts/prediction
```

使用训练后的 YOLO 时增加：

```bash
--detector yolo --detector-weights artifacts/detector/detector/weights/best.pt
```

每张输入图会生成：

- `<name>.json`：可集成的结构化结果；
- `<name>_rectified.png`：透视校正后的台面；
- `<name>_annotated.png`：带球号和球心的检查图。

## 6. 网页演示

```bash
python scripts/run_demo.py \
  --classifier-checkpoint artifacts/classifier/classifier_best.pt \
  --detector hough --device auto --port 7860
```

打开终端给出的本地地址，上传照片后依次点四角，执行识别；如有错误可在页面中增删球、改球号或修改坐标，再导出 JSON。

## 7. JSON 合同与原始/校正隔离

顶层格式版本为 `1.0`，关键结构如下：

```json
{
  "schema_version": "1.0",
  "coordinate_system": "normalized_bottom_left",
  "image_size": {"width": 1280, "height": 720},
  "table_corners": {
    "top_left": {"x": 156.0, "y": 92.0},
    "top_right": {"x": 1128.0, "y": 110.0},
    "bottom_right": {"x": 1190.0, "y": 654.0},
    "bottom_left": {"x": 102.0, "y": 638.0}
  },
  "raw_prediction": {
    "balls": [{
      "id": "cue", "x": 0.24, "y": 0.58,
      "detection_confidence": 0.96,
      "classification_confidence": 0.93,
      "bbox": {"x_min": 280, "y_min": 215, "x_max": 324, "y_max": 259}
    }],
    "warnings": []
  },
  "corrected_layout": null,
  "metadata": {}
}
```

- `raw_prediction` 是模型原始输出，生成后不得被界面编辑覆盖。
- `corrected_layout` 只保存用户修正后的产品输入，可以为空。
- 课程实验指标**只能读取 `raw_prediction`**；评估模块会拒绝把校正结果当原始预测评分。
- 策略模块应明确选择数据源：现场产品演示通常优先校正值，模型对比实验必须用原始值。

Python 集成示例：

```python
from cuemaster_vision.export import select_layout, to_pooltool_positions

layout = select_layout(result, prefer_corrected=True)  # 产品模式
positions = to_pooltool_positions(layout, table_width_m=1.27, table_length_m=2.54)
```

照片校正图的 `x` 沿长轴、`y` 沿短轴，而直接调用 PoolTool 时其 `x` 沿桌宽、`y` 沿桌长，因此独立包的 PoolTool 适配器使用：

```text
x_pool = y_normalized × table_width_m
y_pool = x_normalized × table_length_m
```

`apply_to_pooltool_system` 默认要求现有系统与识别出的可读球集合完全一致，并把当前球的线速度和角速度清零；如系统仍有其他球会直接报错，避免残留“幽灵球”。只有调用方明确处理了缺失球时，才应使用 `allow_extra_balls=True`。

主网页采用另一套显示坐标：`x` 沿长边向右、`y` 沿短边向下。`backend/vision_api.py` 因而使用：

```text
x_web = x_normalized × table_length_m
y_web = (1 - y_normalized) × table_width_m
```

不要把独立 PoolTool 适配器的轴交换直接复制到网页球位，否则会导致照片球形旋转和翻转。

## 8. 独立测试集评估

先把 [data/README.md](data/README.md) 中的原图像素标注转换为评估格式。转换会利用每张图的四角单应变换，输出左下原点的标准化球心，以及校正图像素坐标的检测框：

```bash
python scripts/prepare_ground_truth.py \
  --annotations data/annotations \
  --output data/evaluation/ground_truth \
  --width 1280 --height 640
```

随后准备两个目录，文件名一一对应：

```text
data/evaluation/ground_truth/scene_001.json
data/evaluation/predictions/scene_001.json
```

标注 JSON 可以直接包含 `balls`；预测 JSON 应是识别程序导出的完整文件。执行：

```bash
python scripts/evaluate.py \
  --ground-truth data/evaluation/ground_truth \
  --predictions data/evaluation/predictions \
  --output artifacts/evaluation \
  --match-radius 0.08 --ball-radius 0.02 --table-aspect-ratio 2.0
```

输出：

- `evaluation.json`：检测 Precision/Recall/AP@0.5、固定 10 类 macro-F1、Top-1、检测中 unknown 比例、球心误差、球数/球号集合/整局完全正确率、推理耗时与低置信告警率，以及每个指标的分母；
- `per_scene.csv`：逐照片的漏检、误检、定位误差和完全成功标记；
- `confusion_matrix.png`：类别混淆矩阵。

缺失/已落袋球不应出现在该照片的真实标注中，也不会被要求预测；预测出一个标注中不存在的球会记为误检。评估器只按球心几何关系求最大匹配数、最小总距离的一对一匹配，再比较球号；匹配过程不读取预测球号，避免相邻球互换时虚高分类成绩。距离先按球桌长宽比换算为桌长比例，不能把标准化长轴和短轴误当成等物理尺度。

建议课程目标：检测 recall ≥95%，可读球分类 macro-F1 ≥90%，平均球心误差 ≤0.5 个球半径，本机单张推理 <3 秒。未达到时应原样报告，并展示失败案例。

## 9. 测试与已执行的离线冒烟流程

```bash
python -m pytest -q
```

本项目的离线端到端验收会完成：微型合成数据生成 → Hough/假分类器识别 → JSON 与标注图导出 → 固定样例评估 → JSON 格式校验。该流程验证软件链路，不代表真实照片准确率。

2026-12-10 的本机离线验收结果：生成 33 张分类裁剪与 4 张检测场景；Hough 在三球合成照片中检出 3/3 个球；成功写出识别 JSON、标注 PNG、`evaluation.json`、`per_scene.csv` 和混淆矩阵，两个 JSON 均通过 `python -m json.tool`。分类器在该流程中是固定假实现，所以这里只验证集成，不把 100% 样例结果当作模型成绩。

## 10. 目录结构

```text
configs/                      默认阈值和校正分辨率
data/README.md                实拍采集、分组切分与标注规范
scripts/                      生成、训练、推理、演示、评估入口
src/cuemaster_vision/
  calibration.py              四角校验与透视校正
  annotations.py              原图标注到评估格式的单应转换
  detectors/                  Hough 基线与 YOLO 适配器
  classification/             MobileNetV3-Small 与数据集
  pipeline.py                 端到端识别
  demo/                       Gradio 交互状态与页面
  evaluation/                 匹配、指标与报告
  reproducibility.py          数据/依赖/权重哈希清单
  export.py                   策略/PoolTool 适配
tests/                        无网络自动测试
```
