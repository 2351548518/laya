# Reproduce training and evaluation

**English** · [简体中文](../../docs_zh/project-readme/multimodal.md)

Run these commands from the repository root. If you already have `.venv-mm`, activate it with
`source .venv-mm/bin/activate`. Video inputs need FFmpeg and ffprobe. Install the `serve` extra
for the HTTP examples.

```bash
python -m pip install -e '.[multimodal]'
python -c 'import torch, laya_multimodal; print(torch.__version__); print(laya_multimodal.__file__)'
```

The import check prints the PyTorch version and the current checkout's Python package path.
Start with the CPU exercise, then try Python and HTTP with a real checkpoint.
[Tutorial home](index.md) · [Supported inputs](../multimodal.md#backbones-and-input-types) ·
[Recorded requests with media and responses](recorded-inference.md)

<a name="cpu-walkthrough"></a>

## Exercise both heads on CPU

The script constructs synthetic hidden states, then runs the model heads, loss functions and
backpropagation from the repository code.

```bash
CUDA_VISIBLE_DEVICES='' python docs/project-readme/assets/walkthrough.py
```

| Output field | Expected | Meaning |
| --- | --- | --- |
| `heads.logits_shape` | `[3, 3]` | Three decisions with up to three candidates each |
| `heads.box_shape` | `[1, 1, 4]` | One image, one box, four normalized coordinates |
| `worked_calculations.choice_warmup_loss` | About `0.4267` | Soft cross-entropy and weighted Brier loss |
| `worked_calculations.score_parts.ordinal_rps` | About `0.005` | Cumulative probability error across levels |
| `worked_calculations.single_box_loss` | About `2.0132` | Weighted coordinate, GIoU and quality loss |

With the same local training corpus used for the published model, add `--data` to verify both
sample indexes. Expect `verified_training_examples = {"io": 30, "tasks": 192}`. The script seeks
to each row and checks its ID, question type, target and media references.

```bash
CUDA_VISIBLE_DEVICES='' python docs/project-readme/assets/walkthrough.py \
  --data multimodal-data/qwen-training/native
```

[Follow a row](multimodal-current.md#input-to-model) · [Tensor shapes](architecture.md) · [Worked losses](training-method.md#worked-losses)

## Check inference before training

<a name="python-inference"></a>

Run the stored text and photo requests with the published checkpoint. The replay page includes
the original photo, its recorded prediction and the full response.
[Run local inference](../multimodal.md#local-prediction) · [Recorded requests and responses](recorded-inference.md)

<a name="systemone-http"></a>

To check a service, use the same named requests with the local System One endpoint. Follow the
HTTP guide for the startup command, text payload and named image upload.
[HTTP quickstart](../http-api.md#start-the-service) · [Single-box response](../http-api.md#image-assets-and-single-box-questions)

<a name="audio-and-video"></a>

Use Qwen3.5 with sampled video frames. Use a trained audio-capable Gemma checkpoint for waveform
audio. The replay guide identifies the checkpoint and preprocessing for each recording.
[Video and audio examples](recorded-inference.md#video-decision) · [Client media requests](../multimodal-clients.md)

<a name="reproduce"></a>

## Reproduce the two training stages

This example reproduces the published model with its recorded corpus and recipes. The packaged
`laya-multimodal train` and the repository training script use `laya_multimodal/train.py`.
For general-purpose starter recipes, see [Train a multimodal decision model](../finetune.md).
[Training API](../reference/train.md)

### Prepare the original backbone, data and four GPUs

```bash
base="$PWD/models/pretrained/Qwen3.5-4B"
data="$PWD/multimodal-data/qwen-training/native"
recipes="$PWD/docs/project-readme/assets"
run="$PWD/multimodal-runs/qwen4b-reproduction"

ls -lh "$base/config.json" "$data/"{warmup,train,dev,decision_dev,calibration}.jsonl
nvidia-smi
```

`warmup.jsonl` contains 30,720 rows. `train.jsonl` has 1,500,000. Use `dev.jsonl` and
`decision_dev.jsonl` for selection and a separate `calibration.jsonl` after training. The
parent manifest records counts and checksums. The admitted Qwen rows use the original
processor and the 16,384-token context budget.

Set `training_devices` to four free physical GPU indices. The recorded run used 2, 3, 4, 5.
Use a fresh output directory for a new run and the original one for a continuation.

```bash
training_devices=2,3,4,5  # Select four free physical GPUs.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$training_devices"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$run"
set -o pipefail
```

### Stage A · Warm up both heads

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module laya_multimodal.train --visual-only --require-original-base \
  --model "$base" --data "$data" --train-split warmup \
  --config "$recipes/head-config.json" --out "$run/head"
```

The original backbone stays frozen. A global batch of 64 makes 480 optimizer updates.
Check `head/initialization.json` for `original_base: true` and `world_size: 4`.
Read the selected checkpoint from `head/training_report.json` after warmup finishes.
The recorded run selected `head/best`.
[Warmup recipe](assets/head-config.json) · [Training diagram](training-method.md)

### Stage B · Joint LoRA fine-tuning

Start this after the warmup report is available. The planned training budget is 23,438 updates.
Four ranks accumulate together over each global window.

```bash
warmup_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/head/training_report.json")
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module laya_multimodal.train --visual-only --qwen-training-delta \
  --model "$warmup_checkpoint" --data "$data" \
  --config "$recipes/sft-config.json" --out "$run/sft"
```

The optimizer updates language adapters, the visual merger and both heads.
`sft/initialization.json` records the warmup source. `checkpoint_latest.json` points to
recoverable training state. After the final development evaluation, use the `checkpoint`
field in `sft/training_report.json` to identify the selected weights. `sft/last` holds the
weights from the final update.
[SFT recipe](assets/sft-config.json) · [One update](training-method.md#optimizer-step)

<a name="resume"></a>

## Read a run and resume training

Set `stage` to the exact directory passed to `--out`. The Stage B example above uses `"$run/sft"`.

```bash
stage="$run/sft"
train_log="$stage/train.log"
rg '^(grounding|[^ ]+ TRAIN) step=' "$train_log" | tail -5
if [ -f "$stage/checkpoint_latest.json" ]; then
  cat "$stage/checkpoint_latest.json"
fi
```

The archived release run uses `multimodal-runs/qwen4b-training/sft` as its SFT stage directory.
To read that archive, set `train_log` to the console capture at
`multimodal-runs/qwen4b-training/train.log`. The following lines come from a four-GPU smoke run
and use ISO 8601 timestamps with the machine's UTC offset.

```text
2026-12-03T16:28:06+08:00 TRAIN step=3 loss=3.15271 elapsed=6.5s ranks=4
2026-12-03T16:28:07+08:00 DEV_START step=3 phase=final
```

- `step` counts completed optimizer updates. The planned total depends on the dataset size,
  `global_batch_size`, `epochs` and any `max_steps` cap. The recorded SFT recipe used 23,438
  updates. Estimate the rate from two `elapsed` values in the same launch because the timer
  starts again when resuming. The interval includes checkpoint saves and development runs.
- `loss` averages the examples in that optimizer update. The trainer logs the first update of
  each launch, every tenth step and the final update. Longer trends are easier to see by
  smoothing several logged points.
- `DEV` holds development metrics as JSON. `EVAL` shows the decision evaluation progress
  for the current worker. The recorded SFT recipe sets `eval_every` to 500.
- The recorded SFT recipe sets `checkpoint_every` to 250, which also saves snapshots after
  periodic evaluations and at the final update. The recoverable step can trail the most recent log entry.

```bash
python - "$train_log" <<'PY'
import json
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text()
records = re.findall(r"^(?:GROUNDING DEV|(\d{4}-\S+) DEV) (\{.*\})$", text, re.MULTILINE)
if not records:
    print("The run has not logged a development evaluation yet.")
else:
    timestamp, payload = records[-1]
    metrics = json.loads(payload)
    if timestamp:
        print("Time:", timestamp)
    print("Step:", metrics["step"])
    print("Decision accuracy:", metrics["decisions"]["overall"]["accuracy"])
    print("Box Acc@IoU>=0.5:", metrics["acc_iou50"])
PY
```

To continue a stopped run, use the original launch command with the same model, data, recipe,
device layout and output directory, and add `--resume "$stage"`. The example below continues
Stage B, using the same `data` and `recipes` variables. The snapshot restores the optimizer
step, trainable weights, optimizer state, sample order and RNG states.

```bash
resume_model=$(python -c 'import json, sys; print(json.load(sys.stdin)["model"])' \
  < "$stage/initialization.json")
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module laya_multimodal.train --visual-only --qwen-training-delta \
  --model "$resume_model" --data "$data" \
  --config "$recipes/sft-config.json" --out "$stage" --resume "$stage"
```

Look for the timestamped `RESUME step=...` record. Use a selected checkpoint for
prediction or export, and a snapshot for continuation.
[Checkpoint roles](multimodal-release.md) · [Matched dev results](multimodal-current.md#matched-development)

<a name="swanlab"></a>

### Record metrics from the training process

Install the optional extra in the training environment and sign in from the repository root.
`swanlab login --local` saves the credentials for that checkout.
[SwanLab login reference](https://docs.swanlab.cn/en/api/cli-swanlab-login.html)

```bash
python -m pip install -e '.[multimodal,swanlab]'
swanlab login --local
```

Add `--swanlab online --swanlab-project laya-multimodal` when launching either stage.
The command below starts stage B with reporting enabled after warmup. To enable reporting for a
continuation, add the same flags to the resume command above. `--swanlab-name` sets a display name.

```bash
warmup_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/head/training_report.json")
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module laya_multimodal.train --visual-only --qwen-training-delta \
  --model "$warmup_checkpoint" --data "$data" \
  --config "$recipes/sft-config.json" --out "$run/sft" \
  --swanlab online --swanlab-project laya-multimodal
```

Open the experiment link printed in the terminal. Rank zero reports `train/loss` and
`train/gradient_norm` at the same steps as the training log. `train/window_size` counts
records across all ranks for that update. The `lr` charts show each optimizer group's learning rate.

After two logged updates, `train/examples_per_second` divides the actual record count between
log points by elapsed time, including partial batches at epoch boundaries. It uses the same
rolling interval as `train/seconds_per_step_500`, roughly the last 500 updates once enough
history is available. Development evaluations and snapshot saves count toward elapsed time.
`train/estimated_hours_left` projects this average step time over the remaining updates.
Evaluations after the last update are outside that estimate.
Resuming starts a fresh timing window in a new experiment while preserving optimizer step numbers.
The `dev` charts show periodic evaluations and `final` shows the final weights.

`--swanlab local` writes to the run's `swanlog/` directory. Open the dashboard with
`swanlab watch "$run/sft/swanlog"`. The offline records can also be synchronized after
network recovery. [Local dashboard](https://docs.swanlab.cn/en/api/cli-swanlab-watch.html) · [Sync](https://docs.swanlab.cn/en/api/cli-swanlab-sync.html)

<a name="evaluate"></a>

## Evaluate and read results

In `sft/train.log`, `DEV_START step=… phase=final` marks the start of the final evaluation.
Look for the following `DEV` event with `"phase": "final"` to find the metrics for the final
weights. Check `selected_step` in `training_report.json` to see which update was chosen.
If a benchmark manifest is provided or discovered, the same ranks then
score the selected checkpoint on that manifest. Follow progress in
`sft/evaluation/evaluation.log` and read per-suite metrics through
`sft/evaluation/summary.json`. The `evaluation.status` field in the training report tracks
benchmark completion separately from training.
[Benchmark configuration](../finetune.md#run-held-out-benchmarks)

To score specific development files separately, use the same `data` and `run` paths and load
the checkpoint selected in the training report. This command evaluates the decision
development split and all 23,269 records in the box development split.

```bash
selected_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/sft/training_report.json")
python scripts/multimodal/evaluate.py \
  --model "$selected_checkpoint" --device cpu \
  --decisions "$data/decision_dev.jsonl" --grounding "$data/dev.jsonl" \
  --max-len 16384 --max-micro-tokens 16384 --micro-batch 1 --grounding-micro-batch 4 \
  --out "$run/dev-metrics.json"
```

| Report field | Meaning |
| --- | --- |
| `decisions.overall.accuracy` | Decision accuracy pooled across rows |
| `decisions.by_modality` and `decisions.by_type` | Per-input and per-output slices, with counts |
| `grounding.single_n`, `grounding.miou` and `grounding.acc_iou50` | Number of positive boxes, mean IoU and the fraction with IoU ≥ 0.5 |
| `harmonic_accuracy` | Harmonic mean of pooled decision accuracy and box Acc@IoU≥0.5 |
| `datasets`, `max_len` and `video_audio` | Split hashes and inference conditions |

For decision accuracy, the predicted argmax must be among the highest-probability target
levels or options. Score MAE compares expected indexes. A prediction `[0.1, 0.5, 0.4]` and
target `[0, 0.6, 0.4]` both peak at 1, and their expected indexes 1.3 and 1.4 differ by 0.1.
Check NLL, Brier and ECE alongside accuracy.

In the recorded SFT run, checkpoint selection uses a fixed 512-record grounding subset and
modality-macro decision accuracy. The command above evaluates the full development files.
For final testing, keep the rows, sampling, budget and aggregation fixed for all models.
The frozen evaluation suites are listed in the dataset root's `evaluation/manifest.json`.
[Matched measurements](multimodal-current.md#matched-development) · [Benchmark protocol](../benchmarks.md)

### Fit probability calibration on a separate split

```bash
python scripts/multimodal/calibrate.py \
  --model "$selected_checkpoint" \
  --calibration "$data/calibration.jsonl" --validation "$data/decision_dev.jsonl" \
  --out "$run/final" --device cpu
```

Read `final/calibration_report.json`. Inspect `accepted` and `failures`, then compare
`before` and `candidate` on NLL, ECE and Score error. When `accepted` is false,
the saved model retains its previous calibration. [Export and deployment](multimodal-release.md)

## Troubleshooting

| Symptom | Where to look |
| --- | --- |
| Import or service command fails | Activate the correct Python environment. Install the `serve` extra for HTTP. |
| LoRA checkpoint cannot find its backbone | Check `backbone` in `multimodal_config.json`. Export merged weights to move the model. |
| Image request returns 422 | Inspect `detail`, header, state reference, asset `part`, file name and dimensions. |
| A clip fails or misses an event | Use `ffprobe` and inspect `frame_times`. Use the visual-only path for Qwen. |
| Processor or context mismatch while training | Compare the admission records with the actual processor path and `max_len`. |
| Training log pauses near an evaluation | Compare `eval_every` and `checkpoint_every` with the latest optimizer log and snapshot. |
