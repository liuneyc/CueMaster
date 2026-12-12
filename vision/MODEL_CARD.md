# CueMaster 实物球号分类器 real-v2

区豪燊于 2026 年 12 月 12 日交付的训练版本。模型使用 MobileNetV3-Small，输入为单球 RGB 裁剪图，推理时缩放为 96 × 96。输出类别依次为 `cue, 1, 2, 3, 4, 5, 6, 7, 8, 9, unknown`。

## 安装

在项目根目录按主项目说明安装视觉依赖。将小组 ZIP 中的 `CueMaster/vision/artifacts/classifier/classifier_best.pt` 提取到本仓库的 `vision/artifacts/classifier/classifier_best.pt`。默认使用 Hough 圆检测定位球，再用该模型判号。

- 权重文件大小为 6,249,319 字节。
- SHA-256 为 `d9e200370fbd48f7d1b33d4c92ef31475db8854a69c42b12be58c693fafe8a4a`。
- macOS 和 Linux 可用 `shasum -a 256 vision/artifacts/classifier/classifier_best.pt` 核对，PowerShell 可用 `Get-FileHash vision/artifacts/classifier/classifier_best.pt -Algorithm SHA256`。

打开「摆球设置 → 图像识别」，上传照片并点选四角。核对导入草稿里的球号和位置后，再点「应用球形」。 [主项目安装与使用说明](../README.md#实物照片识别)

## 数据与成绩

交付记录包含 15 张独立实拍照片和 71 个经人工复核的球实例，涉及 10 个训练场景、3 个验证场景和 2 个诊断场景。训练集有 772 个裁剪，验证集有 58 个裁剪。实拍裁剪经过图像增强，合成裁剪用于补足稀缺类别和 `unknown`。

| 交付评估 | 结果 | 覆盖 |
| --- | --- | --- |
| 选模验证集 macro-F1 | 95.03% | 11 类 |
| 混合测试 Top-1 和 macro-F1 | 52/55（94.55%）和 94.81% | 11 类，包含 11 个实拍裁剪 |
| 独立实拍保留集 Top-1 | 43/43 | 来自未参与训练的拼图，共 10 个场景，仅覆盖 `cue, 2, 4, 7, 8, 9` |
| 实拍小样本诊断 Top-1 | 8/11（72.73%） | 10 类，曾用于分析第一版 |

以上指标均在球已经裁出的条件下计算。混合测试出现过把 1 号判成 9 号、置信度约 99.99% 的错误。整桌流程还包含人工标定、Hough 检球和球位换算。课堂演示前应使用未参与训练的整桌照片，逐张记录漏检、误检、错号和球心偏差。 [采集与标注规范](data/README.md)
