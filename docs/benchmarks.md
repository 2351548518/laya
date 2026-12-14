# Evaluate a multimodal checkpoint

**English** · [简体中文](../docs_zh/benchmarks.md)

Choose the checkpoint on development data, fit any calibration on separate labelled data, then
freeze the model for the held-out test. Compare checkpoints on the same requests, annotations,
frame sampling and context budget. Record the checkpoint revision and dataset checksums with
each result. [Training data splits](finetune.md#prepare-jsonl)

## Accuracy and calibration

Use `--dev` for the entire development file or select a named suite in `evaluation/manifest.json`.
The evaluator verifies the suite's SHA-256 and declared counts. `records` counts rows and
`decisions` counts all questions, including Box. Evaluation fails if the input changes during scoring.

```bash
model=models/jev-multimodal-qwen3.5-4b
dataset=multimodal-data/qwen
data="$dataset/native"

python scripts/multimodal/evaluate.py --model "$model" --dev "$data/dev.jsonl" \
  --device cuda:0 --out multimodal-runs/eval/dev.json

python scripts/multimodal/evaluate.py --model "$model" \
  --suite-manifest "$dataset/evaluation/manifest.json" --suite refcoco_val \
  --device cuda:0 --out multimodal-runs/eval/refcoco_val.json
```

`--dev` scores the entire mixed development file and reports decision and Box metrics separately.
Training uses all decisions and a [fixed Box sample](finetune.md#development-sampling) for selection.
Report those scores separately. Use an independent test set to report generalization.

The context limit comes from `--max-len` when passed, then the suite's `max_len` if set,
then the checkpoint. `--micro-batch` and `--grounding-micro-batch` set the maximum group
sizes for decisions and boxes respectively. Both default to one. `--max-micro-tokens`
limits padded tokens when packing rows together and defaults to 4,096. A request within the
context limit can run alone even if longer than that packing budget.

### Suite selection

The default evaluation includes 26 benchmarks, three diagnostics, `native_dev` and `native_calibration`,
for 31 suites, 135,011 records and 135,194 questions. `ssv2_temporal` adds 400 video questions.
The files are grouped under `agent/`, `reasoning/`, `decision/`, `grounding/`, `safety/`,
`chinese/` and `diagnostics/`. The development and calibration entries point into `native/`.

A release keeps one `evaluation/manifest.json`. Each `splits` entry names a `file` relative
to that manifest, for example `grounding/refcoco_val.jsonl` or `../native/dev.jsonl`.
Select a suite by its key. When relocating files, check the media paths relative to each JSONL
and refresh the file and manifest checksums. The trainer and `--all-suites`
run the default entries. Set `enabled_by_default` to the JSON boolean `false` to opt out.
Omitting it keeps the suite enabled. Each report records the suite's `role`.

| Scope | Arguments after `--suite-manifest PATH` | Output |
| --- | --- | --- |
| Default suites | `--all-suites` | Directory |
| One named suite, including an optional one | `--suite ssv2_temporal` | JSON file |
| Every suite | `--all-suites --include-optional` | Directory |

Compare `benchmark` scores across models under matched conditions. Report `development`,
`calibration` and `diagnostic` separately. A diagnostic may reuse development images with
different questions. Check media overlap before treating it as independent evidence.

With `--all-suites`, `--out` names a directory for `summary.json`, `evaluation.log` and the per-suite reports.
Multi-process evaluation under `torchrun` requires `--all-suites`. Omit `--device` so each rank
uses its assigned GPU. Rank zero checks the manifest and publishes the reports. Decision metrics
use predictions pooled across the ranks. Box metrics merge counts and weight breakdowns by their
sample sizes.

| Output | Read in the report |
| --- | --- |
| `choice` and `noul` | Accuracy from the most probable label, plus negative log-likelihood (NLL), Brier score and expected calibration error (ECE). |
| `score` | Exact-level accuracy from the most probable level. MAE measures error in expected level, and the ranked probability score (RPS) compares cumulative distributions. |
| Positive `box` | Mean intersection over union (IoU) and fractions at IoU ≥ 0.5 and ≥ 0.75. The denominator is the number of annotated target boxes. |

The area slices use the target box's share of the full image. Small is below 2%, medium is 2%
to below 10%, and large is 10% or more.

Read sample counts alongside the modality, type, source and task breakdowns. A question that
references a named image is grouped using the media actually passed to that question.
The native Brier score compares the full predicted and target distributions. The text harness's
binary Brier metric uses confidence and correctness. Use the same estimator for comparisons.
[Text metrics](evals.md#metrics)

Both of these scores take the harmonic mean `2 × A × B / (A + B)`, with `B` equal to
single-box Acc@IoU ≥ 0.5. Record the definition of `A` when comparing scores.

| Score | Decision accuracy `A` |
| --- | --- |
| `selection_metric: "harmonic"` during training | Modality-macro accuracy, giving each evaluated input modality equal weight. |
| Offline evaluator's `harmonic_accuracy` | Overall accuracy, giving each evaluated decision equal weight. This field appears when both decisions and positive boxes are present. |

[Text evaluator](evals.md) · [Matched development results](project-readme/multimodal-current.md#matched-development)

## Public benchmark protocols

Set `protocol` in a suite's manifest entry to compute additional metrics from the same
predictions. Both `--suite` and `--all-suites` write these metrics under `decisions.diagnostics`
in the suite report. The `--all-suites` output directory also contains `summary.json` with
selected metrics for each suite.

| Suite | Manifest protocol | Additional metrics |
| --- | --- | --- |
| ProcessBench | `processbench` | Per-subset first-error and all-correct accuracies, their harmonic mean (the benchmark's F1), and mean F1 across subsets. The conversion uses choice key `0` for all-correct solutions. |
| AgentProcessBench | `agent_process` | Per-label recall, confusion counts and macro F1 for step quality, exact first-error localization, and accuracy by context length. |
| HelpSteer3 preference | `preference_strength` | Exact-level accuracy, within-one-level accuracy and preference direction accuracy. Direction compares the total probability for response 1, a tie and response 2. |
| Who&When | `failure_attribution` | Responsible-agent accuracy and decisive-step accuracy, with a separate result allowing one step of tolerance. |

Keep each public source in a separate suite. Record the original size and the retained
coverage if conversion or context limits exclude examples. Report the exact prompt and
candidate set when comparing fixed-choice predictions with published generative results.
[ProcessBench scorer](https://github.com/QwenLM/ProcessBench/blob/main/code/run_eval.py) · [HelpSteer3 annotations](https://huggingface.co/datasets/nvidia/HelpSteer3) · [Who&When paper](https://proceedings.mlr.press/v267/zhang25cq.html)

## Calibrate confidence

Use a labelled calibration split to fit decision probabilities and a separate validation split to
check the fit. Save the result to a new checkpoint directory and read `calibration_report.json`
for the acceptance decision and metrics.

```bash
python scripts/multimodal/calibrate.py --model "$model" \
  --calibration "$data/calibration.jsonl" --validation "$data/dev.jsonl" \
  --out multimodal-runs/eval/calibrated
```

By default only decisions in the mixed development file validate the fit. A failed validation
keeps the original probabilities. For Box confidence, use `--kind box` with an independent
single-box calibration file. The validator then uses the Box rows in the same development file. The fit estimates the
probability of IoU ≥ 0.5 on positive targets and is kept when the validation Brier score improves.
Export GGUF from the checkpoint before Box calibration, since the GGUF runtime reads the raw
quality score. [Box confidence semantics](grounding.md#prediction-contract)

## Latency

Measure text, image, video and audio separately on hardware capable of the selected inputs.
Run `python benchmarks/bench_multimodal.py --help` for the latency options.
Report device, precision, checkpoint, input length, first call per case, median and P95.
The benchmark loads the model once and times its load separately.
Record request counts and whether the decoder caches repeated clips. Use fixed media and
questions when comparing runtimes.
[Latency commands](https://github.com/2351548518/laya/blob/main/benchmarks/README.md) · [Published comparisons](https://github.com/2351548518/laya/blob/main/BENCHMARKS.md)
