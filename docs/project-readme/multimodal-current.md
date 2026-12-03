# v6 dataset and development results

**English** · [简体中文](../../docs_zh/project-readme/multimodal-current.md)

This page records the Qwen3.5-4B v6 mixture, data repairs and matched development results.
The experiment starts from the original pretrained backbone, warms up both heads on 30,720 rows
and jointly fine-tunes on 1,500,000 rows. The reproduction uses the November 27, 2026 data and
launch configuration at source revision `4f7e0457`.

[Tutorial home](index.md) · [Architecture and tensor shapes](architecture.md) ·
[Training stages and losses](training-method.md) · [Complete training samples](multimodal-current-examples.md)

## v6 training data

| Input | Choice | Noul | Score | Box | Training rows | Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | 352,000 | 140,777 | 169,884 | 0 | 662,661 | 44.18% |
| Image | 138,643 | 113,357 | 93,213 | 141,562 | 486,775 | 32.45% |
| Video | 111,212 | 97,087 | 142,265 | 0 | 350,564 | 23.37% |
| Audio | 0 | 0 | 0 | 0 | 0 | 0.00% |
| Total | 601,855 | 351,221 | 405,362 | 141,562 | 1,500,000 | 100% |

The 64 modality–task pairs contain 62 distinct task IDs. The pairs include 31 text, 21 image and
12 video groups. The smallest group has 1,039 rows. The `source` column has 826 distinct values.
The 30,720 warmup rows are sampled from the training set. The modality identifies what the model
reads, the primitive identifies how it answers, and the task describes what it decides. For image rows the overall
share is `486,775 / 1,500,000 ≈ 32.45%`, while the task appendix uses the image count as
its denominator. [Complete request examples](multimodal-current-io-examples.md) · [Complete rows and media by task](multimodal-current-examples.md)

### Data quality changes

- **Probability and tense labels.** Reworded 3,285 questions across 11 sources as judgments
  about a random annotator, preserving the original distributions. Corrected three SentEval
  tense labels and replaced one ambiguous row.
- **Agent actions.** Rebalanced the When2Call subset to 2,798 calls and 2,798 non-calls,
  excluding 666 negatives with empty tool lists. Other non-call trajectories retain context,
  tools and reference actions from training data from Nemotron, ToolACE and UltraData.
- **Video ratings.** Added 5,606 LIVE-LSVQ and 3,385 DIVIDE-MaxWell videos with human MOS
  ratings. Unique video rating media increased from 57,420 to 66,411.
- **Single boxes.** Replaced highly redundant boxes with Flickr30K Entities and DocLayNet
  phrase or layout annotations. Unique localization media increased from 74,953 to 94,953.

The audit checked row counts, duplicate IDs, exact requests and media references across the
training file. Its stratified review covered 826 sources and 16,303 rows. A memory preflight
scanned admitted lengths and media headers and reran 6,767 long or media inputs. The short SFT
load test recorded up to 21,738 MiB on an idle RTX 4090.

The local dataset directory is `multimodal-data/open-jev-omni-qwen-filtered-v6/`.
`manifest.json` pins split digests. `SOURCE_TOTALS.csv`, `MODALITY_TYPE_DISTRIBUTION.csv`
and `TASK_DISTRIBUTION.csv` store counts. `provenance/` stores sources and audit records.
The trainer reads `native/`.

### Compare the v1 and v6 mixtures

| Statistic | v1 | v6 |
| --- | ---: | ---: |
| Training rows | 1,337,263 | 1,500,000 |
| Image and video share | 33.56% | 55.82% |
| Score share | 6.27% | 27.02% |
| Distinct `source` values | 772 | 826 |
| Modality/task pairs | 42 | 64 |

Both runs processed 32,000 rows in their first 500 updates. Text choice exposure went from
15,241 to 7,553, while Score rose from 1,978 to 8,697. To isolate mixture effects, align
task exposure, starting heads and the learning-rate schedule.

## Inputs, targets and model outputs

Each v6 JSONL row contains a System One-style `request` with one question. `expected`
or `gold` provides supervision. Image references resolve through `request.assets` and video
through `request.video` and `media_files`. [Pinned loader source](https://github.com/2351548518/laya/blob/4f7e045725adf8c7c7067dfc404de1e54f68b05b/laya/multimodal_data.py#L42)

| Type | Question | Training target | Output |
| --- | --- | --- | --- |
| `choice` | `instructions` and named `criteria` | Candidate key or distribution | `choice` and `probabilities` |
| `noul` | Test a condition | Boolean or `false`/`true` distribution | `noul` as P(true) |
| `score` | Ordered `criteria` | Level index, fractional level or source distribution | Expected level `score`, `probabilities` and `legend` |
| `box` | One image and a referring phrase | Normalized `left/top/right/bottom` with `confidence: null` | One box and estimated IoU |

`gold[qid]` takes precedence. For a fractional level of 2.4 the target puts 0.6 on level 2
and 0.4 on level 3. `criteria` defines the canonical order and `option_orders` maps display
positions to canonical indices.

<a name="input-to-model"></a>

### Follow one original record

Open the VQAv2 image sample. The question ID `decision` asks `Is this a toy?`, with
`expected.decision = false`. In **Complete JSON**, follow `__laya_media_image_0__` in
`state` to its part in `assets`, then to the file in `media_files`. Noul uses false/true
order and this target becomes `[1, 0]`. [Image, provenance and full JSON](multimodal-current-examples.md#row-1321141)

In the measured v6 processor trace, this row has `input_ids [1, 369]` with 300 visual tokens
and candidate markers at positions 334 and 347. Follow those positions into the scorer to see
how it computes `P(true)`. [From the request to model tensors](architecture.md#request-to-tensors)

<a name="architecture"></a>

## Architecture

Follow the tensor dimensions through Qwen's vision and language backbone to candidate scores
or single-box coordinates. [Architecture diagram and walkthrough](architecture.md)

<a name="training"></a>
<a name="worked-losses"></a>
<a name="optimizer-step"></a>

## Two supervised stages

Follow the trainable weights, microbatch allocation and checkpoint logic through head warmup and
joint LoRA SFT. [Training method](training-method.md) · [Worked losses](training-method.md#worked-losses) ·
[One parameter update](training-method.md#optimizer-step)

## Selection, evaluation and resume

`decision_dev.jsonl` has 1,624 decisions. The box split holds 23,269 records, and the
online development subset fixes 512 rows with 449 positive boxes. Report both counts with
IoU metrics. Warmup selects by a joint metric. The SFT selector takes the harmonic mean
of modality-macro decision accuracy and box Acc@IoU≥0.5. Relative to the initial SFT
checkpoint, a best model can lose at most 3 points in each decision modality and 5 points
in box accuracy.

`checkpoint_latest.json` identifies a recoverable optimizer snapshot with model state,
optimizer, sample order, per-rank RNG state, evaluation history and run identity. The
trainer keeps the last two complete snapshots. [Resume](multimodal.md#resume)

<a name="matched-development"></a>

### Matched development results

These recorded checkpoints use the same 1,624 decision records and 449 annotated boxes from
the v6 development splits. H uses the training selector's modality-macro decision accuracy
and single-box Acc@IoU ≥ 0.5. The decision column gives overall accuracy across records.
[Metric definitions](../benchmarks.md#accuracy-and-calibration)

| Checkpoint | Decision accuracy | Box Acc@IoU ≥ 0.5 | Selection H |
| --- | ---: | ---: | ---: |
| v6 SFT start | 61.95% | 24.28% | 34.92% |
| v6 SFT step 500 | 75.92% | 39.64% | 52.06% |
| v6 SFT step 10,000 | 82.45% | 68.15% | 74.59% |
| v6 SFT step 17,500 | 85.84% | 75.28% | 80.19% |
| v6 SFT step 18,000 | 85.59% | 73.50% | 79.04% |
| v1 final replay | 86.15% | 76.39% | 80.95% |

The v1 run completed 20,895 updates. This table compares checkpoint performance on shared
development data. For an experiment that isolates the effect of data composition, fix the
initialization, update budget and learning-rate schedule. Later v6 results are in the archived `train.log`
under `GROUNDING DEV`. New runs use the timestamped `DEV` event.

The frozen evaluation inventory has 23 files, with 130,608 rows across 22 JSONL files.
It includes MMLU-Pro, MMMU multiple choice, RefCOCO and agent decisions. The 2,971
calibration rows serve probability fitting after training.
[Evaluation commands](multimodal.md#evaluate)
