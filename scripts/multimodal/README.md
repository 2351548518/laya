# Native multimodal commands

These are reusable local commands. Source-specific collection, data preparation and historical
experiments belong in the ignored `_local/` workbench.

| Command | Purpose |
| --- | --- |
| `train.py` | Checkout entry point for `laya-multimodal train`, from head warmup through joint adaptation |
| `calibrate.py` | Fit held-out calibration and check it on independent development records |
| `prepare_dataset.py` | Convert native and Kev records or rebase the local media paths in existing requests |
| `evaluate.py` | Evaluate native decisions and single-box geometry |
| `prepare_systemone.py` | Export frozen text and image benchmarks for System One and Kev |
| `export.py` | Safely merge native LoRA, save all heads/projectors, and reload-check synthetic fixtures |
| `export_gguf.py` | Use a compatible local llama.cpp-jev converter and preserve decision tensors in FP32 |
| `quantize_gguf.py` | Create smaller language GGUFs and a Q8 visual projector; optionally test Q8 head matrices |

Install the native dependencies with `python -m pip install -e '.[multimodal]'`. The runtime
and training implementation live in `laya_multimodal/`. Store local checkpoints in `models/` or
`multimodal-runs/`. Use a compatible `llama.cpp-jev` checkout built in `build-laya/` for GGUF
conversion and quantization. [Runtime setup](../../docs/multimodal-release.md#run-the-decision-server)

For new runs, `train.py --swanlab local` records metrics directly from the training loop. Use
`--swanlab online --swanlab-project PROJECT` from an authenticated SwanLab environment for an
account dashboard.
[SwanLab tutorial](../../docs/project-readme/multimodal.md#swanlab)

## Prepare and evaluate local splits

Use `--out` for a new dataset root. `--split` checks each native row for one supervised question.
Use `--suite GROUP/NAME=FILE` for held-out data or `--optional-suite` for opt-in suites.

```sh
dataset=multimodal-data/example
python scripts/multimodal/prepare_dataset.py \
  --split train=path/to/train.jsonl --split warmup=path/to/warmup.jsonl \
  --split dev=path/to/dev.jsonl --split calibration=path/to/calibration.jsonl \
  --suite grounding/test=path/to/test.jsonl --out "$dataset"

python scripts/multimodal/evaluate.py --model path/to/checkpoint --device cuda:0 \
  --suite-manifest "$dataset/evaluation/manifest.json" --suite test \
  --out multimodal-runs/example/test.json
```

Pass `--data "$dataset/native"` to training. For an existing dataset, skip conversion
and set `dataset` to its root, for example `dataset=multimodal-data/qwen`. Use `--suite refcoco_val`
for a grounding benchmark. The manifest points directly to the native development and
calibration files under the names `native_dev` and `native_calibration`.
For direct evaluation use `--dev "$dataset/native/dev.jsonl"` in place of both suite flags.
Training scores all decisions and a fixed Box sample. [Development sampling](../../docs/finetune.md#development-sampling)

The root manifest records the native splits and the evaluation manifest's checksum.
Evaluation paths resolve from `evaluation/manifest.json`. Media paths resolve from the
containing JSONL. The converter reuses media at their original locations.

### Export for System One or Kev

```sh
python scripts/multimodal/prepare_systemone.py \
  --source "$dataset/evaluation" --out multimodal-runs/example/systemone-export
```

The exporter verifies default suites from the same manifest. Use `--include-optional`
to add opt-in suites. It preserves named image references in state, questions and options.
`systemone/` contains labelled request envelopes. Send the contained `request` as the JSON
body for text or the first multipart part for images. `media_files` supplies the image
parts from local storage. Resolve relative paths from the JSONL file's directory. Labels
and provenance stay in the envelope. Box targets are
remapped for images that need padding. The export manifest counts skipped requests, including
audio, video and Score questions with more than ten levels. Use the native evaluator for these rows.

The `kev/` JSONL files use Kev's `--data` format. For native Qwen text decisions, set
`LAYA_MULTIMODAL_MODEL` when serving and pass `--remote-model jev-mm-latest` to the local Kev
evaluator. [Image request contract](../../docs/http-api.md#image-assets-and-single-box-questions)

### Run and inspect evaluation

Use a positive `max_len` in a suite’s manifest entry to set its evaluation context limit in
tokens. The evaluator uses the checkpoint’s limit when the entry omits this field. An explicit
`--max-len` takes precedence. For long-context suites on a 24 GiB GPU, run with `--micro-batch 1`
and validate memory usage with your checkpoint before increasing the batch size.

Single-file and named-suite reports have one writer. Use `--all-suites` under `torchrun`
to divide suites across ranks and merge their predictions before writing scores. Raw JSONL
evaluation verifies that the input files still match the revisions used for the report.

The trainer writes the following files relative to the stage directory passed to `--out`.

| Path | Contents |
| --- | --- |
| `train.log` | `DEV_START step=… phase=final` announces the final evaluation. The following `DEV` event includes `"phase": "final"` and its metrics. |
| `training_report.json` | Total updates (`steps`), selected checkpoint and `selected_step`, split digests, development metrics and benchmark status. |
| `evaluation/evaluation.log` | Start, progress, results and failures for benchmark suites. |
| `evaluation/summary.json` | Benchmark status, `training_steps`, `selected_step` and links to the reports in `evaluation/reports/`. |

When training on the `train` split, the trainer looks for `evaluation/manifest.json`
beside the `native/` directory supplied as `--data`.
Use `--evaluation-manifest` to select another manifest or `--skip-evaluation` to end the run
after development evaluation. Warmup runs benchmarks when given an explicit manifest.

After checkpoint selection, all torchrun ranks score their portion of each suite using the
saved checkpoint.
If a suite fails, its error is recorded, the remaining suites are attempted, and the command
exits unsuccessfully after preserving the training report and checkpoint.

Training and `--all-suites` select entries with `enabled_by_default` set to `true` or omitted.
Add `--include-optional` to the command below to include every suite. To run a single diagnostic,
replace `--all-suites` with `--suite NAME`, run with `python` on one device and give `--out` a JSON filename.
Suite files resolve relative to the manifest. Each row's media paths resolve relative to its JSONL file.

To evaluate or retry the default suites from a saved checkpoint, use the same evaluator.

~~~bash
torchrun --standalone --nproc_per_node=4 scripts/multimodal/evaluate.py \
  --model path/to/checkpoint --suite-manifest "$dataset/evaluation/manifest.json" \
  --all-suites --out multimodal-runs/example/evaluation-retry
~~~

## Export checkpoints

Read the selected checkpoint from the training report and export the merged weights.

```bash
run=multimodal-runs/example
checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/sft/training_report.json")
release="$run/export"
python scripts/multimodal/export.py --checkpoint "$checkpoint" \
  --out "$release/merged" --base-id Qwen/Qwen3.5-4B --device cuda:0
```

For prediction checks, add `--fixtures path/to/synthetic-fixtures.json`. Supply a JSON list of
`{id, state, questions}` cases using synthetic inputs. The exporter checks probability, choice,
box-coordinate and quality drift before publishing the merged directory.

Example GGUF export after merging:

```bash
python scripts/multimodal/export_gguf.py --checkpoint "$release/merged" \
  --llama-cpp /path/to/llama.cpp-jev --out "$release/gguf" \
  --name jev-multimodal-qwen3.5-4b --quantize Q8_0
```

The GGUF command writes BF16, optional quantized language weights, and the required visual
`mmproj-BF16.gguf`. It checks all decision/localization tensors stay FP32. Inference parity is
a separate release check: a structurally valid GGUF alone does not prove behavioral equivalence.

Mobile quantization starts from the floating-point export, without converting or merging again:

```bash
python scripts/multimodal/quantize_gguf.py \
  --model "$release/gguf/jev-multimodal-qwen3.5-4b-BF16.gguf" \
  --mmproj "$release/gguf/mmproj-BF16.gguf" \
  --llama-cpp /path/to/llama.cpp-jev --out "$release/mobile-gguf" \
  --variants Q4_K_M Q4_0 Q3_K_M
```

The default keeps all seven decision/localization tensors bitwise unchanged in FP32.
`--head-quantization` supports Q8_0, Q4_0, Q2_0 and Q1_0 for the three head matrices; normalization and
bias tensors remain FP32. These options create separately named experimental files and require
a fresh behavioral comparison. The command rejects already quantized inputs rather than
requantizing them. Phone compatibility and memory must be checked with the matching runtime.

For the minimum-size compatibility experiment:

```bash
python scripts/multimodal/quantize_gguf.py \
  --model "$release/gguf/jev-multimodal-qwen3.5-4b-BF16.gguf" \
  --mmproj "$release/gguf/mmproj-BF16.gguf" \
  --llama-cpp /path/to/llama.cpp-jev --out "$release/minimum" \
  --variants Q1_0 --pure --head-quantization Q1_0 --mmproj-quantization Q1_0
```

This produces about 639 MiB including vision for this model, but the measured decision accuracy
falls to 28.67% and box Acc@IoU >= 0.5 to 1.56%. It is an extreme experiment with severe capability loss.

IQ formats require an actually measured `--imatrix`; pure IQ also requires an explicit
`--token-embedding-type`, since text-only imatrix collection omits embedding-lookup data.
`--tensor-type 'REGEX=type'` permits higher-precision sensitive backbone tensors; the explicit
head precision rules take precedence. For example, the IQ3 recipe uses IQ3_XXS with Q8 heads,
`ssm_out.weight=q8_0`, `ssm_beta_alpha.weight=q8_0` and the measured training-only imatrix.
The release guide lists the exact published model pairs and development comparisons.
[Models and GGUF deployment](../../docs/multimodal-release.md)
