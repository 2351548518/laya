# Fine-tuning

**English** · [简体中文](../../docs_zh/reference/train.md)

`TrainingConfig` defines the recipe for typed decisions and single-box grounding. Use
`load_training_rows` to validate single-question JSONL records and `train_multimodal` to train
both heads with one backbone and optimizer. The `training` package handles losses, distributed
updates, optimizer snapshots and SwanLab reporting. [Fine-tuning guide](../finetune.md#run-the-joint-trainer)

The trainer and standalone evaluator share media loading, batch limits and decision metrics.
`grounding_metrics` scores box targets, and `models.modality_calibration` fits decision
calibration on held-out data.

## Training and validation

::: laya_multimodal.train.TrainingConfig

::: laya_multimodal.train.train_multimodal

::: laya_multimodal.train.load_training_rows

::: laya_multimodal.train.grounding_metrics

`GroundingTrainConfig`, `finetune_grounding` and `load_grounding_rows` are Python aliases for
`TrainingConfig`, `train_multimodal` and `load_training_rows`.

## Decision labels

::: laya_multimodal.train.decision_target

::: laya_multimodal.train.target_from_gold

::: laya_multimodal.train.target_from_expected
