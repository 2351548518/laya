# Train a multimodal decision model

**English** · [简体中文](../docs_zh/finetune.md)

Use `laya-multimodal train` to train a decision head and a single-box localization head on one
backbone. First fit the heads with the backbone frozen. Then start joint LoRA fine-tuning from the
selected warmup checkpoint with a new optimizer. The examples here use the repository's starter
recipes. The reproduction guide records the settings and data of that specific experiment.
[Model architecture and training objectives](project-readme/training-method.md)

![The recorded training run warms up the readout heads, adds LoRA adapters, then selects a checkpoint using separate decision and box development data.](project-readme/assets/training.en.png)

The diagram follows the recorded training run. The commands below read their batch sizes, learning
rates and evaluation intervals from `configs/head.json` and `configs/train.json`.

## Prepare JSONL

Use one question per row for joint training. Keep related records in the same split by group
and media identity. Resolve each relative media path from the JSONL file's directory.

| File | Role |
| --- | --- |
| `warmup.jsonl` | Examples for head warmup. This split can be drawn from the training data. |
| `train.jsonl` | Decision and single-box examples for joint fine-tuning. |
| `dev.jsonl` | Single-box development data for checkpoint selection. |
| `decision_dev.jsonl` | Decision development data for checkpoint selection. |
| `calibration.jsonl` | Separate labeled data to fit decision probabilities. |
| `test.jsonl` | Held-out decisions and boxes for the final evaluation. |

A prepared text or image row has a System One-shaped `request` and its supervision beside it.
The example binds the `scene` asset in `request.state` to a local file using the `picture` part.
The same question ID `action` identifies the question and its expected answer.

```json
{"id":"scene-1","group":"episode-1","request":{"model":"multimodal","state":["scene","Current scene"],"assets":{"scene":{"type":"image","part":"picture"}},"questions":{"action":{"type":"choice","instructions":"Choose the next action.","criteria":{"continue":"continue normally","inspect":"inspect the situation"}}}},"media_files":{"picture":"images/scene.jpg"},"expected":{"action":"inspect"}}
```

`multimodal` labels a local record. Use the deployed model alias when sending the request to an
HTTP service. `expected` accepts a Choice key, a Noul Boolean, a zero-based Score level or a typed
Box target. Put annotated distributions in `gold[question_id].probabilities`. A Box target uses
normalized edges and `confidence: null`. The loader also accepts flat native records and
Kev text questions with a `label`. Audio and video rows use the local media fields in `state`.
[Annotated examples](project-readme/multimodal-current-io-examples.md) · [Box target format](grounding.md#training-records)

Run the converter from the checkout root after installing `.[multimodal]`. Supply the input files
that you prepared for each split. Choose a new output directory.

```bash
data=multimodal-data/example/native
python scripts/multimodal/prepare_dataset.py --training \
  --split train=path/to/train.jsonl --split warmup=path/to/warmup.jsonl \
  --split dev=path/to/box-dev.jsonl --split decision_dev=path/to/decision-dev.jsonl \
  --split calibration=path/to/calibration.jsonl --split test=path/to/test.jsonl \
  --out "$data"
```

Prepared rows can include `option_orders` to preserve the intended option order. Qwen training
can also validate an existing `training_admission` receipt against the run's processor and `max_len`.
Use the native record format for audio, video and Score rubrics with more than ten levels. Use
`prepare_systemone.py` to export text and image requests for System One HTTP evaluation.
The converter writes the prepared split files and a manifest for later evaluation.
[Dataset command reference](https://github.com/2351548518/laya/tree/main/scripts/multimodal) ·
[Published dataset and provenance](https://huggingface.co/datasets/ZeeoRe/open-jev-omni-public)

<a name="run-the-joint-trainer"></a>

## Run both stages

Run both commands from the checkout root. The second command reads the selected warmup checkpoint
from the training report. Set `base` to the original backbone and `data` to the prepared directory.

```bash
base=models/pretrained/Qwen3.5-4B
data=multimodal-data/example/native
run=multimodal-runs/example

hf download Qwen/Qwen3.5-4B --local-dir "$base"

laya-multimodal train --model "$base" --data "$data" --train-split warmup \
  --out "$run/head" --config configs/head.json \
  --visual-only --require-original-base --allow-unadmitted

warmup_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/head/training_report.json")
laya-multimodal train --model "$warmup_checkpoint" --data "$data" \
  --out "$run/sft" --config configs/train.json --visual-only --allow-unadmitted
```

`--allow-unadmitted` accepts ordinary Qwen JSONL without a saved processor receipt. Input checks
still enforce the modality and context budget. Use Qwen with `--visual-only` and use the Gemma 4
recipe for waveform audio. Select GPUs through `CUDA_VISIBLE_DEVICES`. For four processes,
replace `laya-multimodal train` in each command with
`torchrun --standalone --nproc_per_node=4 --module laya_multimodal.train` or follow the
recorded launch example. [Two-stage training example](project-readme/multimodal.md#reproduce)

`--require-original-base` checks for fresh initialization in the warmup command. A separate
fine-tuning run can start from a compatible trained checkpoint. Head-only and LoRA checkpoints
reference the original backbone weights.

## Targets and losses

The coffee example includes a manually labelled single-box JSONL row and its source image.
Run the converter on that row to inspect how the native `grounding.boxes` target becomes
`expected.target.box` alongside the named image request. [Original photo, label and prediction](grounding.md#training-records)

```bash
samples=docs/project-readme/assets/recorded-examples
mkdir -p build
work=$(mktemp -d build/coffee-label.XXXXXX)
python scripts/multimodal/prepare_dataset.py --training \
  --split test="$samples/coffee-label.jsonl" --out "$work/native"
python -m json.tool "$work/native/test.jsonl"
```

The output links `request.assets` to the local picture via `media_files`. The target's
`confidence` is null. The geometry loss uses the annotated edges, and the quality loss uses
the IoU computed from the model's current box and that annotation.

A hard `expected` label `"inspect"` becomes `[0, 1]` for the candidate order
`continue, inspect`. A soft `gold[question_id].probabilities` mapping such as
`{"continue": 0.2, "inspect": 0.8}` becomes `[0.2, 0.8]` in that order and takes precedence over
`expected`. These two values weight the cross-entropy terms. In the head recipe, Brier
loss helps shape probabilities, and ranked probability score (RPS) supervises ordinal
questions. For a box, use coordinate L1, generalized IoU (GIoU) and the quality loss, which
uses the model's observed IoU against the target.
[Worked losses](project-readme/training-method.md#worked-losses) · [Box target](grounding.md#training-records)

## Batch and memory settings

| Setting | Effect |
| --- | --- |
| `global_batch_size` | Records per optimizer step across all ranks. The starter value is 64. |
| `micro_batch`, `max_micro_tokens` | Limit sample count and padded tokens when grouping compatible examples. Starter values are 4 and 16,384. |
| `max_len` | Context limit for one processed request, including media tokens. The starter value is 16,384. |
| `length_bucketing`, `balance_ranks` | Group similar lengths and spread admitted work across ranks. |
| `video_cache_dir`, `video_cache_size`, `prefetch_video` | Control disk cache, in-memory clips per rank and CPU decode overlap. |
| `activation_offload_min_tokens` | Offload saved activations to CPU for sufficiently large training microbatches. |
| `fused_adamw`, `--qwen-training-delta` | Reduce temporary optimizer or Qwen gradient allocations when supported. |
| `shuffle_options` | Permute order-safe choices and realign targets to the original keys. |
| `distributed_decision_eval` | Shard decision evaluation across the training ranks and restore the original order before reporting. |

The padded workload is the longest processed input length multiplied by the number of records
in the microbatch. For example, with `max_micro_tokens` set to 8,192, two compatible
4,000-token records fit together. With that same packing budget and `max_len` at 16,384,
a valid 12,000-token record runs on its own.
Each microbatch's loss is weighted by its share of the global batch before gradients are summed
across ranks. A short final batch uses its actual record count as the denominator.

For Qwen LoRA, the visual encoder stays frozen. The default recipe trains language adapters,
the visual merger and both readouts. Gradient checkpointing, group learning rates and cosine
decay after warmup are available through the recipe.

Set `box_small_scale` above 1 to try full-image enlargement for targets below 2% of the image
area. After the first third of the run, seeded sampling selects roughly half of eligible Box
examples. Normalized edges still describe the enlarged image. The processor falls back to its
usual image input when enlargement exceeds the context budget. Evaluation uses the usual
processor settings.

## Resume and monitor

For export and final evaluation, read `checkpoint` from `training_report.json`. It points to
`best/` when a checkpoint qualifies for selection and falls back to `initial/` otherwise.
The `after` field reports metrics for the final weights in `last/`. The starter LoRA recipe
applies the regression limits, then ranks eligible checkpoints by the harmonic mean of single-box
Acc@IoU ≥ 0.5 and modality-macro decision accuracy. The trainer also writes a final `DEV` event
when periodic evaluation is disabled with `eval_every: 0`. [Checkpoint selection and test metrics](benchmarks.md)

Set `checkpoint_every` to a positive number of optimizer updates to save optimizer snapshots.
Both starter recipes use the default of zero, which disables snapshot creation.
When enabled, `checkpoint_latest.json` points to the latest saved snapshot. Resume with
`--resume STAGE_DIRECTORY`, using the same directory for `--out` and keeping the original
model, data, recipe, GPU count and deterministic settings. The snapshot restores the optimizer,
sample order and rank RNG state at the saved step.
To compare a resumed run with an uninterrupted run, pass `--deterministic` at the start and again
on resume. Use the same GPU layout and software versions for both runs.
[Resume tutorial](project-readme/multimodal.md#resume)

Install `.[multimodal,swanlab]` and set `--swanlab local` for runs under `OUT/swanlog`,
or authenticate and use `--swanlab online --swanlab-project PROJECT`. Rank zero records optimizer
steps, losses, gradient norms, learning rates and development metrics.
[SwanLab](project-readme/multimodal.md#swanlab)

For Python calls use `TrainingConfig` and `train_multimodal` in `laya_multimodal.train`.
Replay uses the same group keys as the training split and excludes rows that overlap either development split.
Both the command and the Python API use this trainer. Run held-out evaluation and calibration
on its saved checkpoints. [Training API](reference/train.md)
