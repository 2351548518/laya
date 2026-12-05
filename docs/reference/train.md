# Fine-tuning

**English** · [简体中文](../../docs_zh/reference/train.md)

`TrainingConfig` defines the recipe for typed decisions and single-box grounding. Use
`load_training_rows` to validate single-question JSONL records and `train_multimodal` to train
both heads with one backbone and optimizer. Import these names from `laya_multimodal.train`.
[Fine-tuning guide](../finetune.md#run-the-joint-trainer)

## Implementation

| Module | Responsibility |
| --- | --- |
| `train.py` | CLI setup, trainable parameter selection, optimizer loop, development evaluation and checkpoint selection. |
| `data.py` | Normalize JSONL records and convert decision labels to target probabilities. |
| `training/config.py` | Define and validate the training recipe. |
| `training/dataset.py` | Validate single-question supervision and load training rows in memory or through a shared byte-offset index. |
| `training/objectives.py` | Calculate decision losses, configure LoRA, build parameter groups and schedule learning rates. |
| `training/distributed.py` | Synchronize trainable parameters and accumulated gradients across ranks. |
| `training/checkpoint.py` | Publish optimizer snapshots and restore the state required to resume. |
| `training/reporting.py` | Write timestamped training events and report metrics to SwanLab when enabled. |

`grounding_metrics` scores Box targets. `models.modality_calibration` fits decision calibration
on held-out data. The CLI uses the benchmark evaluator to score the selected saved weights.
[Run held-out benchmarks](../finetune.md#run-held-out-benchmarks)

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
