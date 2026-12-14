# Train a multimodal decision model

**English** · [简体中文](../docs_zh/finetune.md)

Both stages use `laya-multimodal train` to train a decision head and a single-box localization
head on one backbone. Head warmup fits the heads with the backbone frozen. Joint LoRA
fine-tuning loads the selected warmup checkpoint and creates a new optimizer. The commands
below use the starter recipes. The [training walkthrough](project-readme/training-method.md)
shows tensor shapes, worked losses and the settings for the recorded release run.

The training commands use `configs/head.json` and `configs/train.json` from the repository.

## Prepare JSONL

Use one question per row for joint training. Keep related records in the same split by group
and media identity. Resolve each relative media path from the JSONL file's directory.

| Path relative to the dataset root | Purpose |
| --- | --- |
| `native/train.jsonl` | Joint decision and Box training, 1,820,000 rows |
| `native/warmup.jsonl` | Head warmup, 30,718 rows already counted in the training split |
| `native/dev.jsonl` | Decisions and Box rows for [checkpoint selection](#development-sampling) |
| `native/calibration.jsonl` | Independent decision calibration, 2,971 rows |
| `evaluation/manifest.json` | [Default and optional suites](benchmarks.md#suite-selection) with direct references to dev and calibration |
| `manifest.json` | Resolve `native_splits` filenames from `native/` and `evaluation.file` from the dataset root |

The dataset groups media under `media/{images,videos,development,evaluation}/`.
Check shared files in `../media/` when moving the package. `statistics/` holds distribution
and length counts. `provenance/` records checks and corrections. The root manifest's
`training_configs` identifies the repository paths, revision and SHA-256 of both recipes.

A prepared text or image row has a System One-shaped `request` and its supervision beside it.
The example binds the `scene` asset in `request.state` to a local file using the `picture` part.
The same question ID `action` identifies the question and its expected answer.

```json
{"id":"scene-1","group":"episode-1","request":{"model":"multimodal","state":["scene","Current scene"],"assets":{"scene":{"type":"image","part":"picture"}},"questions":{"action":{"type":"choice","instructions":"Choose the next action.","criteria":{"continue":"continue normally","inspect":"inspect the situation"}}}},"media_files":{"picture":"../media/images/scene.jpg"},"expected":{"action":"inspect"}}
```

`multimodal` labels a local record. Use the deployed model alias when sending the request to an
HTTP service. `expected` accepts a Choice key, a Noul Boolean, a zero-based Score level or a typed
Box target. Put annotated distributions in `gold[question_id].probabilities`. A Box target uses
normalized edges and `confidence: null`. The loader also accepts flat native records and
Kev text questions with a `label`. The converter maps local audio and video fields in `state`
to file parts in `request.audio` and `request.video`. Re-exporting a prepared request preserves
its assets, option order and model unless you override the model with `--model`. The converter
rewrites relative media paths for the new directory.
[Annotated examples](project-readme/multimodal-current-io-examples.md) · [Box target format](grounding.md#training-records)

Run the converter from the checkout root after installing `.[multimodal]`. Supply the input files
that you prepared for each split. Choose a new output directory.

```bash
dataset=multimodal-data/example
python scripts/multimodal/prepare_dataset.py \
  --split train=path/to/train.jsonl --split warmup=path/to/warmup.jsonl \
  --split dev=path/to/dev.jsonl \
  --split calibration=path/to/calibration.jsonl \
  --suite decision/test=path/to/test.jsonl --out "$dataset"
```

`--out` names a new dataset root. `--split` checks the single-question contract automatically.
`--suite GROUP/NAME=FILE` accepts multi-question decisions. This example writes
`evaluation/decision/test.jsonl`, selected with `--suite test`. Use `--optional-suite` for opt-in data.
The converter writes JSONL files and their manifests and references existing media. Source audits,
distribution reports and processor admission metadata come from the data provider. Skip conversion
for an existing dataset and set `dataset` to its root, for example `dataset=multimodal-data/qwen`.
If the training records include processor receipts, omit `--allow-unadmitted` in both commands.
[Dataset command reference](https://github.com/2351548518/laya/tree/main/scripts/multimodal) ·
[Published dataset and provenance](https://huggingface.co/datasets/ZeeoRe/open-jev-omni-public)

<a name="run-the-joint-trainer"></a>

## Run both stages

Run both commands from the checkout root. The second command reads the selected warmup checkpoint
from the training report. Set `base` to the original backbone and `data` to the prepared directory.

```bash
base=models/pretrained/Qwen3.5-4B
data="$dataset/native"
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

`--allow-unadmitted` permits training rows without a saved processor receipt. The trainer
still checks any receipt that is present, and the processor enforces the context limit. Qwen
requires `--visual-only` and a prepared visual-only split. Video records in that split must
explicitly set `request.video_audio` to `false`. Use Gemma 4 for waveform audio. Select GPUs
through `CUDA_VISIBLE_DEVICES`. For four processes,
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
python scripts/multimodal/prepare_dataset.py \
  --split dev="$samples/coffee-label.jsonl" --out "$work/coffee"
python -m json.tool "$work/coffee/native/dev.jsonl"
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
| `stratify_box_batches` | Spread Box examples, including small positive boxes, across updates in proportion to their counts in the training split. |
| `micro_batch`, `max_micro_tokens` | Limit sample count and padded tokens when grouping compatible examples. Warmup uses 4 and 16,384. LoRA uses 2 and 8,192. |
| `max_len` | Context limit for one processed request, including media tokens. The starter value is 16,384. |
| `length_bucketing`, `balance_ranks` | Group decision inputs by token count and distribute work across ranks. If a batch lacks reliable lengths, rank assignment falls back to round-robin. |
| `rank_assignment` | With `balance_ranks` and token estimates for the window, `rotating` cycles its shards across ranks. The default is `fixed`. |
| `rank_metrics_every` | Profile each rank every 100 LoRA updates. Warmup disables profiling (0). |
| `video_cache_dir`, `video_cache_size`, `prefetch_video` | Warmup caches on disk. LoRA prefetches video and keeps up to 24 clips in memory per rank with disk caching disabled. |
| `activation_offload_min_tokens` | LoRA offloads saved activations to CPU at 4,096 padded tokens or more. |
| `fused_adamw`, `--qwen-training-delta` | LoRA enables fused AdamW. The CLI flag independently enables the local Qwen gated-delta scan. |
| `shuffle_options` | Permute order-safe choices and realign targets to the original keys. |
| `distributed_decision_eval` | Shard decision evaluation with `decision_eval_micro_batch=1` and restore the original order for reporting. |
| `distributed_grounding_eval` | Sample the same Box development rows, then shard them across ranks and combine counts and IoU sums. |

For large training JSONL files, rank zero validates the file and builds an index of
byte offsets, admitted lengths, modalities and Box task types. Each rank uses the
index to assign samples within the global batch, then parses the JSONL records it
needs. Batches that mix in replay records are assembled before rank assignment.
Keep the indexed file fixed through training and resume. Video prefetch uses one
worker per rank. Head warmup skips lookahead before development evaluation and
when replay is active. LoRA and full training prefetch within the current batch.

The LoRA recipe enables `stratify_box_batches`, `balance_ranks` and both distributed
evaluation settings. The sampler shuffles within each
group and uses every record once per full epoch, with quotas rounded per batch. Small boxes
cover less than 2% of the image area. Set `replay_fraction` to 0 when using this sampling
mode with a replay set.

The padded workload is the longest processed input length multiplied by the number of records
in the microbatch. For example, with `max_micro_tokens` set to 8,192, two compatible
4,000-token records fit together. With that same packing budget and `max_len` at 16,384,
a valid 12,000-token record runs on its own.
Each microbatch's loss is weighted by its share of the global batch before gradients are summed
across ranks. A short final batch uses its actual record count as the denominator.

Distributed Box evaluation retains the same sampled rows but can change which rows
share a microbatch. Floating-point results near an IoU threshold may change slightly.
Use the same settings when comparing checkpoints.

## Learning rates

The current Qwen LoRA recipe (E) freezes the vision encoder and uses four peak learning rates.
Head warmup freezes the backbone and trains the two heads together at `3e-4` with no EMA.

| Trainable component in `configs/train.json` | Setting | Peak |
| --- | --- | ---: |
| Language LoRA adapters | `learning_rate` | `5e-5` |
| Visual merger | `projector_learning_rate` | `2e-5` |
| Decision head | `head_learning_rate` | `2e-4` |
| Box head | `box_learning_rate` | `1e-4` |

Each stage ramps up over the first 5% of its own optimizer updates, then applies cosine decay
toward 10% of each peak. Omit `box_learning_rate` to share the decision head's optimizer group.
[Worked update for the published checkpoint](project-readme/training-method.md#optimizer-step)

After each optimizer step, `box_ema_decay=0.99` updates only the Box head's exponential moving
average (EMA). The average starts at the initial weights and retains about 37% of their contribution
after 100 updates. Training gradients use the live parameters. Development evaluation, selection
and the exported `best/` and `last/` use the averaged Box head. Recovery snapshots store the live
weights alongside `box_ema.safetensors`. Omit `box_ema_decay` to disable EMA. Start a new run if
the optimizer groups, EMA, development data or selected view changes.

## Small Box targets

Set `box_small_scale` above 1 to try full-image enlargement for targets below 2% of the image
area. After the first third of the run, seeded sampling selects roughly half of eligible Box
examples. Normalized edges still describe the enlarged image. The processor falls back to its
usual image input when enlargement exceeds the context budget. Evaluation uses the usual
processor settings.

## Read the stage outputs

Each stage writes its own artifacts under `--out`. The starter LoRA recipe applies the
development regression limits, then ranks eligible checkpoints by the harmonic mean of
single-box Acc@IoU ≥ 0.5 and modality-macro decision accuracy.
[Checkpoint selection and test metrics](benchmarks.md)

| Path | What to read |
| --- | --- |
| `initialization.json` | Starting model or checkpoint, seed, readout, rank count and execution settings. |
| `train.log` | Timestamped rank-zero events. `TRAIN` counts optimizer updates. `DEV` records the development metrics and the checkpoint selection result. The final `DEV` is written even with `eval_every` set to zero. |
| `training_report.json` | `checkpoint` gives the path to export or score. `selected_step` identifies the update that produced those weights. `steps` counts completed updates and `after` describes `last/`. |
| `initial/`, `best/`, `last/` | Starting weights, highest-ranked eligible weights and final weights. With `include_initial_selection`, the starting weights can stay in `best/`. If no weights qualify for selection, the report points to `initial/`. |
| `checkpoint_latest.json` | Pointer to the latest optimizer snapshot, when snapshots are enabled. Use it for resuming the stage. |

For example, if `steps` is 1,500 and `selected_step` is 1,000, find step 1,000 in
`selection_history` for the selected model's development scores. Step 0 refers to `before`,
the weights at the start of this stage. Automatic benchmark runs record the same pair as
`training_steps` and `selected_step` in `evaluation/summary.json`.

## Development sampling

Use one `dev.jsonl` for decisions and Box targets. The loader identifies Box supervision after
normalizing each request. It checks the entire development set for group overlap with training
before applying Box sampling. The decision metrics always use all decision questions.

For reproducible sampling, add `dev_views` beside the request. Its values are one-based positions
in named samples. For example, `"dev_views": {"joint": 669, "balanced": 669, "probe": 167}`
places the same record at position 669 in `joint` and `balanced`, and 167 in `probe`. Other rows remain available for full
evaluation. Set `box_dev_view` in the recipe. On a marked dataset, an unknown name,
a duplicate or missing position, or a view larger than `eval_limit` stops the run. If the file has
no views or the recipe omits the name, the trainer samples up to `eval_limit` Box rows with seed 0.

| Fixed sample in the prepared Qwen data | Box rows | What it measures |
| --- | ---: | --- |
| `joint` | 1,536 | 512 original English queries and 512 English–Chinese pairs on 1,024 distinct images |
| `balanced` | 1,024 | All pairs in `joint`, half referring expressions and half open vocabulary |
| `probe` | 256 | A fixed subset of 128 pairs for frequent checks |

Head warmup and LoRA use the same `joint` sample and all 1,624 decisions. Both stages score
the same 3,160 requests at each evaluation. The full development file contains 25,679 rows, including 24,055 Box questions.
Run `scripts/multimodal/evaluate.py --dev` for [full-file evaluation](benchmarks.md#accuracy-and-calibration).

Use the same `pair_id`, image and target box in both languages. Label the paired rows with
`box_dev_slice` values `reference_en`, `reference_zh`, `open_en` and `open_zh`. Each contributes
256 rows to `joint`. The other 512 rows include `anchor_tiny` (area below 0.5%) and `anchor_other`.
Each positive question has the same weight. Compare languages within the same domain and count
independent images when estimating uncertainty. Open vocabulary can include familiar categories.

The `DEV_DATA` log entry records the selected view and counts. Check `dev_sha256`, `box_dev_view`
and `config.eval_limit` before comparing curves.
Tagged samples report counts, Acc@0.5, Acc@0.75 and mIoU by slice, source and area.
SwanLab logs slices under `dev/box/slice/` and areas under `dev/box/area/`.

## Resume and monitor

LoRA sets `checkpoint_every=250` and evaluates development data every 500 updates.
Warmup evaluates every 250 updates and disables recovery snapshots unless you set a positive
`checkpoint_every`. When enabled, the trainer publishes snapshots at that interval, after
periodic development evaluation and at the last update. It keeps the newest
snapshot and its immediate predecessor. The latest logged step can be ahead of the saved step.
For resume, use the stage directory or a published snapshot under `optimizer-checkpoints/`.

Resume with `--resume STAGE_DIRECTORY`, keeping the same `--out`, starting model, data,
rank count and training settings, including `rank_assignment` and the evaluation settings.
Older snapshots use `fixed` allocation. The snapshot restores trainable weights,
optimizer state, data order and cursor, and per-rank random state. Training continues from the
next optimizer update and uses the original stage's learning-rate schedule.
To compare a resumed run with an uninterrupted run, pass `--deterministic` at the start and again
on resume. Use the same GPU layout and software versions for both runs.
[Resume tutorial](project-readme/multimodal.md#resume)

You can change `rank_metrics_every` on resume. With CLI profiling enabled,
`train.log` gets a `RANK_UPDATE` JSON event at the first
update of the invocation, each configured interval and the final update. It includes
token counts before and after padding, microbatch sizes, and timing for input preparation
and gradient reduction plus optimizer work. Preparation includes data loading and input transfers.
CUDA also reports current and peak allocator usage and model stream time, which includes
kernel launch gaps. CUDA profiling synchronizes the device on sampled updates.

Install `.[multimodal,swanlab]` and set `--swanlab local` for runs under `OUT/swanlog`,
or authenticate and use `--swanlab online --swanlab-project PROJECT`. Rank zero records optimizer
steps, losses, gradient norms, learning rates and development metrics.
[SwanLab](project-readme/multimodal.md#swanlab)

To stop active distributed training, send `SIGTERM` to the `torchrun` launcher
and let its workers exit. Rank zero records `TRAIN_STOPPED` and closes the SwanLab run as
interrupted. Resume from the last saved optimizer checkpoint. If a forced kill
or network outage leaves the dashboard marked as running, use the experiment's
stop control to close its online record.

## Run held-out benchmarks

The CLI loads the selected checkpoint after the final development evaluation when you pass
`--evaluation-manifest PATH`. For `--train-split train`, it can also discover
`evaluation/manifest.json` in the dataset release beside `native/`. Use `--skip-evaluation` to
skip that benchmark run and still write the development results. The trainer runs only the
[default suites](benchmarks.md#suite-selection). Run optional diagnostics separately.

When a benchmark run is configured, read `evaluation.status` in `training_report.json` for
its status. The top-level `status` reports completion of training and final development
evaluation. `evaluation/summary.json` links to the per-suite reports. The `BENCHMARK_*` events
also appear in `train.log`. [Evaluation guide](benchmarks.md)

## Use the Python training API

For Python calls use `TrainingConfig` and `train_multimodal` in `laya_multimodal.train`.
Replay excludes groups that overlap any decision or Box row in development. Each remaining replay record must
contain one labelled question and pass the same training input checks as the main split.
Both the command and the Python API use this trainer. Run held-out evaluation and calibration
on its saved checkpoints. [Training API](reference/train.md)
