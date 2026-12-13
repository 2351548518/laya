# 本地单框定位

[English](../docs/grounding.md) · **简体中文**

用 Box 问题定位指定图片中被指代的物体。`single-v1` 定位头读取共享基座模型中最后一个有效 token 的
隐藏状态，预测四项边界坐标和一个定位质量 logit。[定位头架构](project-readme/architecture.md)

<a name="prediction-contract"></a>

## 推理格式

这里使用已发布的 Qwen3.5-4B 检查点，以及随仓库提供的 600 × 400 照片。`target` 题根据
描述定位盛着咖啡的杯子。右图的青色框直接用下面 Python 实测响应的坐标绘制。
[下载检查点](multimodal-release.md) · [原始 PNG](../docs/project-readme/assets/recorded-examples/coffee.png)

| 原始输入 | 原生预测 |
| --- | --- |
| ![600 × 400 的咖啡杯照片。](../docs/project-readme/assets/recorded-examples/coffee.png) | ![原图上叠加了模型预测的青色咖啡杯定位框。](../docs/project-readme/assets/recorded-examples/coffee-box.png) |

从仓库根目录执行。这里读取保存的 `content` 和 `target` 两道题，复用实测请求的完整提示。

```python
import json
from pathlib import Path

from laya_multimodal import MultimodalAgent

samples = Path("docs/project-readme/assets/recorded-examples")
case = json.loads((samples / "requests.json").read_text(encoding="utf-8"))["coffee"]
state = {**case["state"], "image": str(samples / case["state"]["image"])}
agent = MultimodalAgent("models/jev-multimodal-qwen3.5-4b", device="cpu")
result = agent.predict(state, case["questions"])
target = result["answers"]["target"]
print(json.dumps(target, indent=2))
```

本次实测的 `target` 答案如下。

```json
{
  "type": "box",
  "box": {
    "left": 0.2928767800331116,
    "top": 0.04761476442217827,
    "right": 0.7095880508422852,
    "bottom": 0.7472249865531921
  },
  "confidence": 0.8823270797729492
}
```

原生定位题传入一张图像，以及 `type` 和 `instructions`。定位视频中的物体时先选取一帧图像。
`left`、`top`、`right` 和 `bottom` 全部归一化到原图的 `[0, 1]` 范围，框的宽高为正。
原图左上角为坐标原点，横坐标乘宽 600，纵坐标乘高 400 即可复现图中的位置。

| 角点 | 像素换算 | 约等于 |
| --- | --- | --- |
| 左上 | `(left × 600, top × 400)` | `(176, 19)` |
| 右下 | `(right × 600, bottom × 400)` | `(426, 299)` |

原始分数估计预测框与标注框的交并比（IoU）。应用 Box 校准后，该字段估计图像有标注目标时
IoU 达到 0.5 的概率。 [Box 校准](benchmarks.md#calibrate-confidence) ·
[全部实测响应](../docs/project-readme/assets/recorded-examples/responses.json)

每道定位题执行一次骨干前向，生成 token 数为零。

<a name="training-records"></a>

## 训练记录

单框正例把一道题与一个归一化的 `xyxy` 目标配对。教程为杯体和杯把单独画了人工参考框，
像素边界为 `[172, 18, 412, 310]`。训练行使用同一原图和提示，并把这四条边换算到归一化坐标。
[可直接读取的 JSONL](../docs/project-readme/assets/recorded-examples/coffee-label.jsonl)

```json
{
  "id": "docs-coffee-box",
  "group": "docs-coffee-photo",
  "source": "scikit-image/coffee",
  "state": {"image": "coffee.png", "text": "Review this tabletop photo."},
  "questions": {"target": {"type": "box", "instructions": "the white cup filled with coffee"}},
  "grounding": {"task": "single", "boxes": [[0.2866666666666667, 0.045, 0.6866666666666666, 0.775]]}
}
```

媒体路径可用绝对路径。相对路径从该 JSONL 文件的目录解析。按图片及来源分组划分训练、开发、
校准和测试。含多张命名图片的 `request` 记录，可在 Box 指令中用反引号指定搜索图路径，如
`state.frames[1].photo`。坐标需有限，位于图像内，并满足左小于右、上小于下。`task: "single"` 每题选择一个
被指代的物体。空 `boxes` 以 0 监督质量头，并跳过坐标损失。

`train_multimodal` 可将定位行与 `choice`、`noul`、`score` 混合训练。框损失包含坐标 L1、
广义 IoU（GIoU）和以实测 IoU 为监督的质量损失。对于整批单框正例，训练器将每个预测框与本条记录的
标注框配对，一次计算 IoU 和 GIoU。用作质量标签的 IoU 会从计算图中分离，质量损失不会通过该标签
向坐标反向传播。评测和校准沿用相同的逐条配对方式。开发集选模可以组合框命中率与按模态宏平均的决策准确率。
[联合训练](finetune.md) · [张量维度](project-readme/architecture.md)

<a name="evaluation-and-scope"></a>

## 评测口径

对单框正例报告平均 IoU，以及 IoU ≥ 0.5 和 ≥ 0.75 的命中率。上面记录的咖啡杯预测框与
人工标注框的交集面积占整张图片的 0.275499，并集面积占 0.308036。两者相除得到
**IoU ≈ 0.8944**，在两个阈值下都命中。模型另行估计的定位质量为 `confidence`（0.8823）。
使用不同的数值精度或推理后端复跑时，预测坐标可能略有变化。

比较不同实现时，记录数据分片、输入预算、基座与标注转换。 [原生评测](benchmarks.md)
