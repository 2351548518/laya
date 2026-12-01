# 决策原语与置信度

[English](../docs/questions-and-answers.md) · **简体中文**

一个请求包含输入 `state` 和一组有 ID 的问题。每道题的 `type` 决定答案字段，可从
`result["answers"][question_id]` 读取结果。下例针对同一条工单询问处理部门、退款意图和紧急程度。

```python
from laya_multimodal import MultimodalAgent

agent = MultimodalAgent("models/jev-multimodal-qwen3.5-4b", device="cpu")
questions = {
    "queue": {
        "type": "choice",
        "instructions": "Which team should handle the request?",
        "criteria": {"billing": "invoices or refunds", "support": "product help"},
    },
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "urgency": {"type": "score", "instructions": "How urgent is the request?",
                "criteria": ["routine", "soon", "immediate"]},
}
result = agent.predict("I was billed twice. Please refund the duplicate charge.", questions)
print(result["answers"], result["usage"])
```

<a name="the-three-candidate-based-types"></a>

## 三种候选型决策

| 题型 | 怎样定义 | 怎样读取 |
| --- | --- | --- |
| `choice` | 按顺序给出候选键及说明 | `choice` 是最高概率候选，`probabilities` 使用原候选键。 |
| `noul` | 给出待判断的条件，可用 `true` 和 `false` 描述正反两种结果 | `noul` 是模型估计的条件成立概率。 |
| `score` | 用 `criteria` 从低到高列出等级 | `score` 是等级索引的期望值，`probabilities` 和 `legend` 以从 0 开始的等级索引为键。 |

为候选写简短、可区分的说明。`choice` 的说明为 `null` 时只渲染标签。原生 Python 接口可用
包含 `false` 和 `true` 的 `labels` 重命名是非选项，返回值仍为 `true` 的概率。词义变动后用
复核过的数据对比效果。

当 Score 的概率分布为 `[0.1, 0.2, 0.7]` 时，期望等级为 `1.6`，最可能等级为 `2`，其含义
见 `legend["2"]`。Noul 返回 `0.8` 时，条件成立和不成立的概率分别为 `0.8` 和 `0.2`。
结合业务标注数据选择判定阈值。
[TypeSafe Choice](https://docs.typesafe.ai/primitives/choice) · [Noul](https://docs.typesafe.ai/primitives/noul) ·
[Score](https://docs.typesafe.ai/primitives/score) · [结构化描述](https://docs.typesafe.ai/primitives/advanced)

## 用 Box 定位一个物体

Box 问题指定一张待定位图片，并在 `instructions` 中给出目标的指代描述，例如 `the red cup`。
答案包括归一化的 `left`、`top`、`right`、`bottom` 坐标，以及定位置信度。
[本地预测与坐标](grounding.md#prediction-contract) · [TypeSafe Box](https://docs.typesafe.ai/primitives/box)

<a name="probability-precision"></a>

## 概率精度

原生 `choice` 和 `score` 逐项保留四位小数。三个等概率候选可能各为 `0.3333`，合计
`0.9999`。下游需要单位概率质量时，可以使用随候选数变化的容差，或对分布的副本重新归一化。

<a name="reading-confidence"></a>

## 读取置信度

| 字段 | 原生本地接口的含义 |
| --- | --- |
| `answer_confidence` | 最大候选概率。`noul` 为 `max(p_true, 1 - p_true)`。 |
| `choice` 和 `score` 的 `confidence` | 反映整个分布的集中度，`k ≥ 2` 时为 `1 - H(p) / log(k)`。 |
| `noul` 的 `confidence` | 与 `answer_confidence` 相同，均为概率较大的那一侧。 |
| `box` 的 `confidence` | `[0, 1]` 范围内的[定位置信度](grounding.md#prediction-contract)。 |

用相同检查点、模态和选项数的独立数据验证阈值，再用 `min_confidence` 标记低于阈值的决策。
同时核对覆盖率和通过阈值的样本准确率。System One HTTP 使用对应的字段与置信度公式。
[置信度校准](benchmarks.md#calibrate-confidence) · [HTTP 置信度字段](http-api.md#confidence-fields)

<a name="presets"></a>

## 预设题目

`triage_questions`、`email_questions`、`guard_questions`、`moderation_questions` 和
`router_questions` 返回题目映射。查阅其中的指令和选项，再用业务样本验证。

<a name="reading-the-options-back"></a>

## 查看渲染后的选项

`render_options` 接收短字段名的内部结构。`crit` 的顺序决定提示中的选项顺序，调整顺序或说明
都会改变模型输入。

```python
from laya_multimodal import render_options

render_options({"t": "choice", "crit": {"billing": None, "support": "product help"}})
render_options({"t": "score", "crit": ["routine", "soon", "immediate"]})
```

候选项很多时，可使用候选缩减或分组淘汰。评估最后的决策准确率时也要统计正确选项的保留率。
[大候选集](reference/helpers.md#large-candidate-sets) · [原生评测](benchmarks.md)

<a name="terminology"></a>

## 术语

| 术语 | 在本项目中的含义 |
| --- | --- |
| System 1 决策模型 | 通过读取基座模型的隐藏状态，直接返回结构化答案的本地模型。 |
| System One HTTP | 兼容接口所采用的 TypeSafe 请求与响应格式。 |
| 决策原语（decision primitive） | 一种问题与答案类型，例如候选选择（Choice，`choice`）或二元判断（Noul，`noul`）。 |
| 基座模型（backbone）与模型头（head） | 基座模型编码输入，模型头从隐藏状态读取候选得分或预测框。 |
| 单框定位（single-box grounding） | 根据问题中的目标描述，在指定图片上输出一个边界框。 |
| Logit 与概率 | Logit 是转换为概率之前的分数。对候选 logits 应用 softmax 得到概率分布。 |
| 检查点与优化器快照 | 检查点提供模型权重和配置。优化器快照还保留恢复训练所需的状态。 |
| SFT 与 LoRA | 监督微调（SFT）用带标注的样本更新模型。LoRA 冻结被适配层的原权重，用低秩适配器学习参数更新。 |
