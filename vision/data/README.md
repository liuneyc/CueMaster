# 真实照片采集与标注规范

## 采集目标

由小组 8 人分别拍摄，首轮建议每人至少 30 张，共不少于 240 张。不要让一个人只拍一种球形；每位同学都要覆盖简单、中等和困难场景。

建议覆盖以下变化：

- 2–5 颗目标球为主，额外加入部分 6–9 球场景；
- 正上方、两侧斜上方、高低机位和轻微旋转；
- 白天/夜晚、不同色温、正常曝光/轻微欠曝；
- 不同手机、横竖屏与不同焦段；
- 球靠库、两球相贴、球靠近袋口、数字背向镜头、反光和局部遮挡；
- 至少 10% 的球裁剪作为 `unknown`，包括严重反光、遮挡或号码不可辨认的球。

建议原始照片不低于 1280×720，台球桌短边至少占画面短边 60%，全部球与台呢内沿四角应可见。

## 隐私与存储

入库前先裁掉台球桌外区域，避免保存人脸、聊天记录、门牌、定位信息和其他私人画面；清除 EXIF/GPS。课程共享目录只放脱敏后的图片。若照片无法安全裁剪，应删除而不是上传。

请勿把照片、生成数据或模型权重直接提交到代码仓库；使用小组共享盘，并在本地通过忽略的 `data/real/` 和 `artifacts/` 目录引用。

## 防止数据泄漏的分组切分

不能随机把同一次连拍拆到训练集和测试集。给每张照片记录 `group_id`，格式可用 `摄影者_设备_日期_球局批次`。同一 `group_id` 必须整体进入同一个集合。

推荐比例：

- 训练集 70%：约 6 人/多数拍摄批次；
- 验证集 15%：用于阈值、早停和模型选择；
- 测试集 15%：只在最终报告时运行，禁止调参。

样本较少时，可按摄影者做分组交叉验证；最终仍保留至少一位摄影者作为完全独立测试组。报告中给出每个集合的照片数、球实例数、摄影者数和各类别分布。

把各集合的 `group_id` 另存为训练脚本可检查的 `groups.json`：

```json
{
  "train": ["person_a_phone_day1_session1"],
  "val": ["person_g_phone_day2_session1"],
  "test": ["person_h_phone_day3_session1"]
}
```

真实训练时传入 `--group-manifest data/groups.json`；任何组同时出现在两个集合都会中止训练。

## 标注内容

每张照片保存一个同名 JSON。四角均指台呢可打区域的内沿，顺序 TL/TR/BR/BL；采集标注里的 `center` 与 `bbox` 都使用**原照片像素坐标**。

```json
{
  "scene_id": "hs_iphone_20261210_001_03",
  "group_id": "hs_iphone_20261210_001",
  "image": "images/hs_iphone_20261210_001_03.jpg",
  "image_size": {"width": 4032, "height": 3024},
  "table_corners": {
    "top_left": {"x": 620, "y": 410},
    "top_right": {"x": 3440, "y": 455},
    "bottom_right": {"x": 3715, "y": 2630},
    "bottom_left": {"x": 330, "y": 2580}
  },
  "balls": [
    {
      "id": "cue",
      "center": {"x": 1410, "y": 1560},
      "bbox": {"x_min": 1368, "y_min": 1518, "x_max": 1452, "y_max": 1602},
      "occluded": false,
      "readable": true
    }
  ]
}
```

类别必须是 `cue`、`1`–`9` 或 `unknown`。只有确实无法从图像判断身份时才标 `unknown`；不要因为标注者不确定就猜号。已落袋或不在画面中的球不写占位符。

每批标注完成后，第二位同学复查四角顺序、球数、球号、框和球心。抽取至少 10% 双人独立标注，报告一致率；有争议的样本由第三人裁决。

评估前执行转换：

```bash
python scripts/prepare_ground_truth.py \
  --annotations data/annotations \
  --output data/evaluation/ground_truth \
  --width 1280 --height 640
```

转换结果中的顶层 `x,y` 是左下原点的标准化球心，`bbox` 是 1280×640 透视校正图上的像素框；该格式才是 `scripts/evaluate.py` 的真实标注输入。不要把原图像素标注直接交给评估器。

## 训练目录

检测器使用单类 `ball` 的 YOLO 数据：

```text
detector/
  data.yaml
  images/{train,val,test}/...
  labels/{train,val,test}/...txt
```

分类器使用 ImageFolder 结构，球框向外扩 15% 后裁剪：

```text
classifier/{train,val,test}/{cue,1,2,3,4,5,6,7,8,9,unknown}/...png
```

必须先按 `group_id` 切分照片，再派生检测标注和分类裁剪，不能先裁球再随机分组。

## 合成数据的用途与限制

`scripts/generate_synthetic.py` 可快速生成规则球纹、干净台呢和无隐私数据，适合：

- 测试文件格式与训练脚本；
- 预训练基础颜色/号码外观；
- 制造类别均衡的极端球形。

它不能覆盖真实相机噪声、球面高光、号码旋转、遮挡、库边/袋口纹理、镜头畸变和不同球具，因此不能用合成测试分数代替真实照片测试分数。最终报告必须单列 synthetic-only、synthetic+real 和真实独立测试集结果。
