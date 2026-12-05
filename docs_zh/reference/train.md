# 联合训练接口

[English](../../docs/reference/train.md) · **简体中文**

`TrainingConfig` 定义决策和单框定位的训练配方。`load_training_rows` 读取并校验单题 JSONL
记录，`train_multimodal` 在同一个主干和优化器上联合训练两个模型头。`training` 包负责损失计算、
跨卡更新、优化器快照和 SwanLab 上报。[运行联合训练](../finetune.md#run-the-joint-trainer)

训练和独立评测共用媒体加载、合批限制和决策指标。`grounding_metrics` 评估定位结果，
`models.modality_calibration` 在留出的标注数据上拟合决策校准参数。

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
