# 联合训练接口

[English](../../docs/reference/train.md) · **简体中文**

`TrainingConfig` 定义决策和单框定位的训练配方。`load_training_rows` 读取并校验单题 JSONL
记录，`train_multimodal` 在同一个主干和优化器上联合训练两个模型头。以上名称均从
`laya_multimodal.train` 导入。[运行联合训练](../finetune.md#run-the-joint-trainer)

<a name="implementation"></a>

## 代码分工

| 模块 | 职责 |
| --- | --- |
| `train.py` | 解析 CLI 参数，确定可训练参数，执行优化器循环和开发集评测，并选取检查点。 |
| `data.py` | 规范化 JSONL 记录，将决策标签转换成目标概率。 |
| `training/config.py` | 定义并校验训练配置。 |
| `training/dataset.py` | 校验单题监督和加载训练数据，支持内存加载和共享字节偏移索引。 |
| `training/objectives.py` | 计算决策损失，配置 LoRA，划分参数组并调度学习率。 |
| `training/distributed.py` | 在各 rank 同步可训练参数和累加后的梯度。 |
| `training/checkpoint.py` | 发布优化器快照并恢复续训所需的状态。 |
| `training/reporting.py` | 写入带时间戳的训练事件，并在启用时向 SwanLab 上报指标。 |

`grounding_metrics` 评估 Box 定位结果。`models.modality_calibration` 在留出的标注数据上
拟合决策校准参数。命令行通过基准评测器对选中的权重进行评测。
[运行留出集基准评测](../finetune.md#run-held-out-benchmarks)

<a name="training-and-validation"></a>

## 训练和验证

::: laya_multimodal.train.TrainingConfig

::: laya_multimodal.train.train_multimodal

::: laya_multimodal.train.load_training_rows

::: laya_multimodal.train.grounding_metrics

`GroundingTrainConfig`、`finetune_grounding` 和 `load_grounding_rows` 分别是
`TrainingConfig`、`train_multimodal` 和 `load_training_rows` 的 Python 别名。

<a name="decision-labels"></a>

## 决策标签

::: laya_multimodal.train.decision_target

::: laya_multimodal.train.target_from_gold

::: laya_multimodal.train.target_from_expected
