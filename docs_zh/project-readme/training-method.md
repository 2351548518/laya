# 联合训练与参数更新

[English](../../docs/project-readme/training-method.md) · **简体中文**

本页的数值与流程图对应已发布模型的训练记录。新实验使用[当前学习率与定位头 EMA](../finetune.md#learning-rates)
和[统一开发集](../finetune.md#development-sampling)。

两个监督训练阶段统一使用 `python -m laya_multimodal.train`。头部预热从原始 Qwen3.5-4B 权重
开始，联合 LoRA 监督微调（SFT）从预热选中的检查点开始。每条 JSONL 记录根据题型计算决策或单框损失，
两个分支的梯度在 `train_multimodal` 的优化器循环中汇总。
[联合训练接口](../reference/train.md#training-and-validation) · [复现命令](multimodal.md#reproduce)

[![联合训练流程图，展示头部预热、LoRA、四卡微批、损失和参数更新](../../docs/project-readme/assets/training.svg)](../../docs/project-readme/assets/training.svg)

从上往下读训练图，先确认两个阶段各更新哪些权重，再看 LoRA 的张量形状，最后沿四张 GPU 走完一次优化器更新。
[SVG 矢量图](../../docs/project-readme/assets/training.svg) · [PNG 高清图](../../docs/project-readme/assets/training.png)

<a name="stages"></a>

## 两阶段分别训练哪些权重

实验启动时使用物理 GPU 2、3、4、5，在构建头部之前设置 seed 105，源码版本为 `4f7e0457`。下表对应
该次实验。各参数模块在前向过程中的形状见[模型架构](architecture.md)。

| 设置 | 头部预热 | 联合 LoRA SFT |
| --- | --- | --- |
| 起点 | 原始 Qwen3.5-4B，新建两个任务头 | `head/best`，新建 LoRA 和优化器 |
| 数据，各 1 个 epoch | `warmup.jsonl` 的 30,720 条 | `train.jsonl` 的 1,500,000 条 |
| 优化器更新次数 | 480 | 23,438 |
| 更新权重 | 候选打分头、单框定位头 | 两个头、语言 LoRA、视觉 merger |
| 全局批次和每卡最大微批 | 64 条，每次最多 4 条 | 64 条，每次最多 2 条 |
| 单条上下文与微批补齐后的 token 预算 | 均为 16,384 | 均为 16,384 |
| 决策损失 | 软标签交叉熵 + 0.1 RPS + 0.5 Brier | 软标签交叉熵 |
| 单框损失 | 坐标 L1、GIoU、IoU 质量损失 | 同一目标 |
| 峰值学习率 | 两个头 `3e-4` | 语言 LoRA `5e-5`，头部 `2e-4`，merger `2e-5` |
| 开发集评测与单框抽样上限 | 每 160 步，256 条 | 每 500 步，512 条 |
| 续训快照 | 每 160 步 | 每 250 步、评测时及结束时 |

头部预热冻结整个原始基座。SFT 冻结原始语言权重和视觉编码器，更新语言 LoRA 适配器，以及把视觉特征映射
到语言隐空间的 merger，并继续微调两个已预热的头。SFT 重新初始化优化器。
[头部预热配置](../../docs/project-readme/assets/head-config.json) · [SFT 配置](../../docs/project-readme/assets/sft-config.json)

两个阶段都使用 fused AdamW。每个参数组在本阶段最初 5% 的更新步内将学习率线性升到峰值，再按余弦曲线
降到峰值的 10%。这个学习率预热在两个阶段各执行一次。例如头部阶段共 480 步，第 24 步达到峰值，最后一步
头部学习率为 `3e-5`。[优化器分组与学习率进程](https://github.com/2351548518/laya/blob/main/laya_multimodal/training/objectives.py)

## LoRA 如何更新一个线性层

SFT 使用 rank 32、alpha 64 和语言层的 `all-linear` 范围。该范围包括语言骨干的注意力、MLP 投影，
以及 Gated DeltaNet 的融合投影。以全注意力的输出投影为例，冻结矩阵 `W₀ [2560, 4096]` 的输入是
`x [B, L, 4096]`。LoRA 矩阵 `A [32, 4096]` 先得到 `[B, L, 32]`，再经过
`B_L [2560, 32]` 回到 `[B, L, 2560]`。该层的输出为
`x W₀ᵀ + (64 / 32) × (x Aᵀ) B_Lᵀ`。在这一层，反向传播更新 212,992 个适配器参数，
原始投影的 10,485,760 个参数被冻结。
[LoRA 目标匹配与配置](https://github.com/2351548518/laya/blob/main/laya_multimodal/training/objectives.py)

<a name="worked-losses"></a>

## 一条记录如何计算损失

加载器按题目 ID 查找标签，保留候选项的规范顺序。Choice 的硬标签转为 one-hot 向量，Noul 的 `false` 在
false/true 顺序下转为 `[1, 0]`。KoNViD-1k 样例的 Score 标签为 2.3，给索引为 2 的档位 0.7，
给索引为 3 的档位 0.3。存在同题的 `gold` 分布时直接使用该分布。训练打乱显示顺序后，先把 logits
映射回规范顺序再计算损失。
[标签转换](../reference/train.md#decision-labels) · [KoNViD-1k 输入与标签](multimodal-current-examples.md#row-1108835)

候选头的 logits、目标概率和掩码为 `[B, K]`。单框样本给出一组有序的归一化坐标
`[left, top, right, bottom]`。模型预测框坐标的形状为 `[B, 1, 4]`，质量 logit 的形状为 `[B, 1]`。
下表的数字可用 CPU 练习复算。

| 样例 | 计算 | 结果 |
| --- | --- | --- |
| Choice，标签 `[0, 1, 0]`，预测 `[0.1, 0.7, 0.2]` | CE 为 `−ln(0.7)`。Brier 为 `0.1² + (0.7−1)² + 0.2²`。 | CE ≈ 0.3567，预热损失 ≈ 0.4267 |
| Score，标签 `[0, 0.6, 0.4]`，预测 `[0.1, 0.5, 0.4]` | CE 为 `−0.6 ln(0.5) − 0.4 ln(0.4)`。前两个累计概率差为 0.1 和 0，RPS 为 `(0.1² + 0²) / 2`。 | CE ≈ 0.7824，RPS = 0.005，Brier = 0.02 |
| Box，标签 `[0.1, 0.2, 0.6, 0.8]`，预测 `[0.2, 0.2, 0.7, 0.8]` | `5 × L1 + 2 × (1 − GIoU) + 0.5 × BCE`。L1 为 0.2，IoU 和 GIoU 均为 2/3，质量 logit 为 0 时 BCE 为 `ln(2)`。 | 单框损失 ≈ 2.0132 |

RPS（ranked probability score）比较有序等级的累计概率。该项只在 Score 行计算，求均值时分母为整个决策
微批的记录数。Brier 为合法候选项的概率平方误差之和。SFT 的决策分支使用表中的 CE。

单框质量头使用**当前预测框与标注框实算的 IoU** 作为监督。计算二元交叉熵（BCE）前对该 IoU 停止梯度，
梯度经质量 logit 更新头部。有空框标签的记录只监督质量分为 0。
[决策损失实现](https://github.com/2351548518/laya/blob/main/laya_multimodal/training/objectives.py#L12) · [单框损失实现](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/grounding.py#L146) · [CPU 练习](multimodal.md#cpu-walkthrough)

<a name="optimizer-step"></a>

## 四张 GPU 如何完成一次更新

1. **确定全局批次。** 大 JSONL 使用已校验的记录偏移索引。训练器每步取最多 64 条，根据模态和预估长度
   将记录分到四个 rank。
2. **按实际长度组微批。** 每张卡先运行处理器得到长度。两条长 8,178 和 8,150 的记录可以拼成
   `[2, 8178]`，共 16,356 个补齐后的 token 位置。长度为 5,000 和 10,000 的两条若同批需 20,000
   个位置，训练器会分批。决策和单框分别经对应头部前向。
3. **按样本数量累加梯度。** 微批有 `b` 条，全局批次有 `N` 条，该微批以平均损失乘 `b/N` 后
   反向传播。满批时两条的微批权重为 `2/64`，SFT 最后一批中为 `2/32`。不同卡上的微批大小变化时，
   每条记录仍按全局批次的大小加权。
4. **同步并更新。** 用 FP32 对各 rank 累加的梯度求和，按 1.0 裁剪梯度范数，设置本步学习率后执行一次
   AdamW 更新。SFT 使用激活检查点，补齐后达到 3,072 token 的微批会把保存的张量卸载到 CPU。

日志中的步数按优化器更新计数。头部预热为 `30,720 / 64 = 480` 步。SFT 共
`ceil(1,500,000 / 64) = 23,438` 步，最后一步处理 32 条。
[联合训练接口](../reference/train.md#training-and-validation) · [多卡梯度求和](https://github.com/2351548518/laya/blob/main/laya_multimodal/training/distributed.py)

## 选模、续训和评测

开发集含 1,624 条决策记录。SFT 在线单框评测从定位开发集固定取 512 条，其中 449 个正框用于平均 IoU
和 Acc@IoU ≥ 0.5。用 `D` 表示文本、图像、视频决策准确率的模态宏平均，`G` 表示正框
Acc@IoU ≥ 0.5。头部预热按 `(D + G) / 2` 选模。SFT 按调和平均 `2DG / (D + G)` 选模，
并检查各决策模态相对 SFT 初始结果的下降不超过 3 个百分点，单框准确率的下降不超过 5 个百分点。
[同集评测结果](multimodal-current.md#matched-development)

评测或导出时读取 `training_report.json` 中选中的模型路径。本次运行选中 `best/`，末步权重保存在
`last/`。启用快照保存后，阶段目录中的 `checkpoint_latest.json` 指向最近的快照，包含优化器状态、
样本顺序和各 rank 随机状态。最终报告使用独立的校准集和留出评测集。
[续训命令](multimodal.md#resume) · [评测口径](multimodal.md#evaluate) · [检查点用途](multimodal-release.md)
