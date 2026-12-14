# 评测多模态检查点

[English](../docs/benchmarks.md) · **简体中文**

先用开发集选取检查点，再用独立标注数据拟合概率校准，最后冻结模型并在留出测试集上运行。
比较检查点时固定请求、标注、视频采样方式和上下文预算。每次评测记录检查点版本和数据校验值。
[训练数据划分](finetune.md#prepare-jsonl)

<a name="accuracy-and-calibration"></a>

## 准确率与校准

使用 `scripts/multimodal/evaluate.py` 运行测试。`--suite-manifest` 读取 `prepare_dataset.py`
生成的清单。评测器核对所选 JSONL 的 SHA-256 及已声明的数量。`records` 统计 JSONL 记录数，
`decisions` 统计实际评分的全部题目数，包含 Box。直接评测已有文件时，可用 `--decisions`
指定决策记录，用 `--grounding` 指定定位记录。报告会记录这些文件的 SHA-256。输入 JSONL
在评测期间发生变化时，评测会报错，避免发布与输入版本不符的报告。

```bash
model=models/jev-multimodal-qwen3.5-4b
data=multimodal-data/example/native

python scripts/multimodal/evaluate.py --model "$model" --dev "$data/dev.jsonl" \
  --device cuda:0 --out multimodal-runs/eval/dev.json

python scripts/multimodal/evaluate.py --model "$model" \
  --suite-manifest "$data/manifest.json" --suite test \
  --device cuda:0 --out multimodal-runs/eval/test.json
```

`--dev` 会评测混合开发集的所有题目，按题型分别计算决策和定位指标。训练选模只评测
[固定定位子集](finetune.md#development-sampling)，两种结果应分开报告。开发集参与选模，
对外报告泛化表现时请使用独立测试集。

上下文上限依次取命令行 `--max-len`、分片的 `max_len`、检查点配置中第一个已设置的值。
`--micro-batch` 和 `--grounding-micro-batch` 分别限制决策与定位微批的最大条数，默认均为 1。
`--max-micro-tokens` 限制合批补齐后的 token 数，默认 4,096。符合上下文上限的单条输入即使
超过合批预算，也可以单独评测。

运行完整清单时，将 `--suite test` 换成 `--all-suites`。`--out` 此时是输出目录，保存
`summary.json`、`evaluation.log` 和各分片报告。`torchrun` 多进程评测必须使用 `--all-suites`，
并省略 `--device`，让各 rank 使用分配到的显卡。rank 0 核对清单并发布报告。决策指标用各 rank
汇总后的预测计算。Box 指标合并计数，各细分指标按样本量加权。

| 输出 | 报告中查看的指标 |
| --- | --- |
| `choice` 和 `noul` | 按最高概率标签计算的准确率，以及负对数似然（NLL）、Brier 分数和期望校准误差（ECE）。 |
| `score` | 按最高概率等级计算的准确率。MAE 衡量期望等级的误差，排序概率分数（RPS）比较累积分布。 |
| 有目标标注的 `box` | 平均交并比（IoU），以及 IoU ≥ 0.5 和 ≥ 0.75 的比例。分母为标注目标框数。 |

面积按标注框占原图的比例划分。小目标低于 2%，中目标从 2% 到不足 10%，大目标从 10% 起。

查看按模态、题型、来源和任务划分的指标时，同时核对样本数。引用命名图片的问题，按该问题实际送入
模型的媒体划分模态。
原生评测的 Brier 分数比较完整的预测与目标分布。文本评测器的二元 Brier 分数使用置信度和是否答对。
横向比较时使用同一种计算方式。[文本评测指标](evals.md#metrics)

下列两项分数都计算调和平均 `2 × A × B / (A + B)`，其中 `B` 是单框 Acc@IoU ≥ 0.5。
比较分数时，注明 `A` 的统计口径。

| 分数 | 决策准确率 `A` |
| --- | --- |
| 训练时的 `selection_metric: "harmonic"` | 各模态准确率的宏平均，每种参与评测的输入模态权重相同。 |
| 离线评测的 `harmonic_accuracy` | 全体决策样本的准确率，每条决策权重相同。只有同时评测决策和正例框时才输出。 |

[文本评测器](evals.md) · [同开发集结果](project-readme/multimodal-current.md#matched-development)

<a name="public-benchmark-protocols"></a>

## 公开评测协议

在评测清单的分片条目中设置 `protocol`，就能从同一批预测中计算附加指标。单分片 `--suite`
和全量 `--all-suites` 都会将附加指标写入分片报告的 `decisions.diagnostics`。
全量评测的输出目录还包含 `summary.json`，汇总各分片的主要指标。

| 评测集 | `protocol` | 附加指标 |
| --- | --- | --- |
| ProcessBench | `processbench` | 各子集分别计算首错定位准确率和全对解答的识别准确率。两者的调和平均是该基准的 F1，再计算各子集的平均 F1。转换后的选项键 `0` 表示全对。 |
| AgentProcessBench | `agent_process` | 步骤质量各类别的召回率、混淆计数和宏平均 F1，首错步骤准确率，以及分上下文长度的准确率。 |
| HelpSteer3 偏好强度 | `preference_strength` | 精确档位、相差至多一档和偏好方向准确率。方向按偏好回复一、持平、偏好回复二的三组概率质量比较。 |
| Who&When | `failure_attribution` | 责任 Agent 准确率和关键错误步骤准确率，另记录允许相差一步的准确率。 |

每个分片使用单一公开来源。若受数据转换或上下文上限影响而筛除样本，记录原始规模与实际覆盖。
横向比较固定候选决策和公开的生成式结果时，注明提示词与候选项。
[ProcessBench 评分代码](https://github.com/QwenLM/ProcessBench/blob/main/code/run_eval.py) · [HelpSteer3 标注](https://huggingface.co/datasets/nvidia/HelpSteer3) · [Who&When 论文](https://proceedings.mlr.press/v267/zhang25cq.html)

<a name="calibrate-confidence"></a>

## 校准置信度

在标注校准集上拟合决策概率，并用另一份验证数据检查拟合效果。把结果保存到新的检查点目录，
在 `calibration_report.json` 中查看验收结果和指标。

```bash
python scripts/multimodal/calibrate.py --model "$model" \
  --calibration "$data/calibration.jsonl" --validation "$data/dev.jsonl" \
  --out multimodal-runs/eval/calibrated
```

默认只用混合开发集中的决策题验证概率校准。若未通过检查，保留原始概率。校准定位置信度时，
指定 `--kind box`，将 `--calibration` 指向独立的单框校准文件。此时只用开发集的定位题验证。
拟合目标是有标注框的样本达到 IoU ≥ 0.5 的概率，验证集 Brier 分数
改善时才保存拟合参数。GGUF 运行时读取原始定位质量分，导出时使用 Box 校准前的检查点。
[单框置信度语义](grounding.md#prediction-contract)

<a name="latency"></a>

## 延迟

在支持所选输入的硬件上分别测量文本、图像、视频和音频。用 `python benchmarks/bench_multimodal.py --help`
查看延迟测试选项。记录设备、数值精度、检查点、输入长度、各用例首轮调用耗时、中位数和 P95。
模型只加载一次，加载耗时单独记录。注明请求数以及是否缓存重复视频。比较不同运行时时，固定媒体和题目。
[延迟命令](https://github.com/2351548518/laya/blob/main/benchmarks/README.md) · [已发布的对比](https://github.com/2351548518/laya/blob/main/BENCHMARKS.md)
