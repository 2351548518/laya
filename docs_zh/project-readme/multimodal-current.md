# v6 数据集与开发集结果

[English](../../docs/project-readme/multimodal-current.md) · **简体中文**

本页记录 Qwen3.5-4B v6 的训练数据构成、质量修复和同集评测结果。训练从原始基座开始，先用 30,720 条
记录预热头部，再用 1,500,000 条记录联合微调。复现资料对应 2026 年 11 月 27 日的数据和启动配置，
源码版本为 `4f7e0457`。

[教程首页](index.md) · [模型架构与张量维度](architecture.md) · [两阶段训练与损失](training-method.md) ·
[完整训练样例](multimodal-current-examples.md)

## v6 训练数据

| 输入模态 | Choice 候选选择 | Noul 二元判断 | Score 等级评分 | Box 单框定位 | 训练记录 | 全量占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 文本 | 352,000 | 140,777 | 169,884 | 0 | 662,661 | 44.18% |
| 图像 | 138,643 | 113,357 | 93,213 | 141,562 | 486,775 | 32.45% |
| 视频 | 111,212 | 97,087 | 142,265 | 0 | 350,564 | 23.37% |
| 音频 | 0 | 0 | 0 | 0 | 0 | 0.00% |
| 合计 | 601,855 | 351,221 | 405,362 | 141,562 | 1,500,000 | 100% |

数据集包含 64 个模态与任务组合，对应 62 个不同的任务 ID。组合包括 31 个文本组、21 个图片组和
12 个视频组，最小组有 1,039 条记录。`source` 字段有 826 种取值。预热集从全量训练集抽取，共 30,720 条。

读表时先分清三个层级。输入模态描述模型读到的材料，`choice` 等输出类型描述回答方式，`task` 描述本样本要学的场景。图像计数和图像空间关系都可以是 `choice`，也可以来自不同来源。表中的图像比例以全量为分母，`486,775 ÷ 1,500,000 ≈ 32.45%`。细任务附录用各自模态为分母。 [按题型看请求](multimodal-current-io-examples.md) · [按任务看完整 JSON 和媒体](multimodal-current-examples.md)

### 本版数据质量变更

- **概率和时态标签**。将 11 个来源的 3,285 道比例题改写为对随机抽取的一位标注者做二元判断，并保留来源标签。按 SentEval 原始任务定义纠正 3 条时态标注，另替换 1 条歧义样本。
- **Agent 动作**。重整 When2Call 的官方训练样本，将本组调用和不调用分别设为 2,798 条，移除 666 条空工具列表负例。其余补充的非调用轨迹保留上下文、可用工具与参考动作，来自 Nemotron、ToolACE 和 UltraData 的训练来源。
- **视频评分**。加入 5,606 条 LIVE-LSVQ 和 3,385 条 DIVIDE-MaxWell 的原始训练视频与人工 MOS。视频评分的唯一媒体数从 57,420 增至 66,411。
- **单框定位**。以 Flickr30K Entities 和 DocLayNet 的原始短语或布局标注替换高冗余框。定位的唯一媒体数从 74,953 增至 94,953。

全量训练文件核验了记录数、重复 ID、相同请求以及媒体引用。发布清单的分层审核涵盖 826 个来源和 16,303 条记录。运行前的显存复查另扫描了全部准入长度和媒体头，并实际复跑 6,767 条长输入和多媒体样本。在空闲 RTX 4090 上按本轮 SFT 配置做短压测，最高采样显存为 21,738 MiB。

本地数据根目录为 `multimodal-data/open-jev-omni-qwen-filtered-v6/`。其中 `manifest.json` 固定分片哈希，`SOURCE_TOTALS.csv`、`MODALITY_TYPE_DISTRIBUTION.csv` 和 `TASK_DISTRIBUTION.csv` 保存计数，`provenance/` 保存原始来源、变更和审核记录。训练读取该目录的 `native/`。

### 与 v1 的配比差异

| 统计 | v1 | v6 |
| --- | ---: | ---: |
| 训练记录 | 1,337,263 | 1,500,000 |
| 图像和视频占比 | 33.56% | 55.82% |
| 评分占比 | 6.27% | 27.02% |
| `source` 字段不同取值数 | 772 | 826 |
| 模态与任务组合数 | 42 | 64 |

两版前 500 步均处理 32,000 条记录。v6 的文本单选从 15,241 条减到 7,553 条，评分从 1,978 条增到 8,697 条。训练步数相同的比较还需对齐任务曝光、初始头部和学习率进程。

## 输入、监督目标与模型输出

v6 的训练行使用 TypeSafe System One 风格的 `request`，并把监督目标置于同一 JSONL 行的 `expected` 或 `gold`。每个训练行有一道问题。图像通过 `request.assets` 引用本地文件，视频通过 `request.video` 和 `media_files` 对接原生视频扩展。 [加载器源码](https://github.com/2351548518/laya/blob/4f7e045725adf8c7c7067dfc404de1e54f68b05b/laya/multimodal_data.py#L42)

| 类型 | 问题字段 | 训练监督 | 模型输出 |
| --- | --- | --- | --- |
| `choice` | `instructions` 和命名的 `criteria` | 候选键或来源提供的分布 | `choice` 和 `probabilities` |
| `noul` | 是非判断指令，允许描述两个条件 | 布尔值或 `false/true` 分布 | `noul` 为真值概率 |
| `score` | 由低到高的 `criteria` | 零起始的等级、实数等级或原始分布 | 等级期望 `score`、`probabilities` 与 `legend` |
| `box` | 一张图及指代目标 | 归一化 `left/top/right/bottom`，监督置信度为 `null` | 单框与 IoU 质量估计 |

如果两者都存在，`gold[qid]` 的软分布优先。四类共同用题目 ID 把输入、目标和输出关联起来。分数 `2.4` 位于档位索引 2 和 3 之间，训练目标分别给这两个档位 0.6 和 0.4 的概率。规范标签顺序来自 `criteria`，`option_orders` 记录显示位置与规范索引的映射。 [监督目标转换](https://github.com/2351548518/laya/blob/4f7e045725adf8c7c7067dfc404de1e54f68b05b/laya/train.py#L196)

<a name="input-to-model"></a>

### 追踪一条真实记录

打开 VQAv2 图像样例。其题目 ID 为 `decision`，题目是 `Is this a toy?`，监督目标为
`expected.decision = false`。在 **完整 JSON** 中从 `state` 里的 `__laya_media_image_0__` 找到
`assets` 中的 part，再沿 `media_files` 找到实际输入图片。Noul 候选按 false、true 排列，因此这一行的目标
概率为 `[1, 0]`。[图像、来源和完整 JSON](multimodal-current-examples.md#row-1321141)

把同一行送入 v6 处理器，输入的 `input_ids` 为 `[1, 369]`。其中 300 个位置是视觉 token，
两个候选标记落在位置 334 和 347。架构页说明怎样从这两个位置的隐藏状态得到 `P(true)`。
[从请求到模型张量](architecture.md#request-to-tensors)

<a name="architecture"></a>

## 模型架构

查看 Qwen 视觉编码器和语言骨干的张量维度、候选打分公式及单框坐标读出。
[模型图与逐层说明](architecture.md)

<a name="training"></a>
<a name="worked-losses"></a>
<a name="optimizer-step"></a>

## 训练方式

查看头部预热和联合 LoRA SFT 的权重更新范围、四卡微批分配与检查点逻辑。
[训练流程](training-method.md) · [损失算例](training-method.md#worked-losses) · [一次参数更新](training-method.md#optimizer-step)

## 选模、评测与续训

- `decision_dev.jsonl` 包含 1,624 条决策，报告总体、按模态和按类型的准确率，以及 NLL、Brier 和 ECE。`dev.jsonl` 共有 23,269 条定位验证记录。SFT 在线评测固定抽取 512 条，其中 449 条是正框，用于计算平均 IoU 和 Acc@IoU≥0.5。
- 预热按决策模态宏平均与定位指标的联合分选模。SFT 对单框 Acc@IoU≥0.5 与决策模态宏平均取调和平均，从 `sft/initial` 的评测起比较。保存 `best` 还要求各模态决策相对基线退化不超过 3 个百分点，定位退化不超过 5 个百分点。
- `checkpoint_latest.json` 指向最近的可恢复快照。`training/checkpoint.py` 保存训练权重、优化器、采样顺序、各 rank 随机状态、历史评测和运行标识。训练器保留最近两个完整快照。续训使用原模型、数据、配置和 rank 数。 [本地启动和续训](multimodal.md#resume)

<a name="matched-development"></a>

### 已核验的同集结果

表中各检查点使用同一 v6 开发集的 1,624 条决策和 449 个标注目标框。选模 H 使用模态宏平均决策准确率与
单框 Acc@IoU ≥ 0.5 的调和平均。决策准确率一列按所有决策记录统计。[指标定义](../benchmarks.md#accuracy-and-calibration)

| 检查点 | 决策准确率 | 单框 Acc@IoU ≥ 0.5 | 选模 H |
| --- | ---: | ---: | ---: |
| v6 SFT 起点 | 61.95% | 24.28% | 34.92% |
| v6 SFT 第 500 步 | 75.92% | 39.64% | 52.06% |
| v6 SFT 第 10,000 步 | 82.45% | 68.15% | 74.59% |
| v6 SFT 第 17,500 步 | 85.84% | 75.28% | 80.19% |
| v6 SFT 第 18,000 步 | 85.59% | 73.50% | 79.04% |
| v1 final 同集复测 | 86.15% | 76.39% | 80.95% |

v1 已完成 20,895 次优化器更新。表格比较各检查点在同一开发集上的表现。要单独验证数据配比的效果，
需要固定初始化方式、更新步数预算和学习率进程。后续 v6 评测可查看归档 `train.log` 中的 `GROUNDING DEV`，
新版训练日志使用带时间戳的 `DEV` 事件。

v6 冻结评测资产共有 23 个文件，其中 22 个 JSONL 共 130,608 条。评测包含 MMLU-Pro、MMMU 选择题、
RefCOCO 和 Agent 决策等。`calibration.jsonl` 的 2,971 条记录用于训练后的概率校准。
[校准与评测命令](multimodal.md#evaluate)
