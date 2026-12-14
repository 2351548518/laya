# Joint training and optimizer updates

**English** · [简体中文](../../docs_zh/project-readme/training-method.md)

The settings and diagram below describe the published checkpoint. For new runs, see the
[current learning rates and Box EMA](../finetune.md#learning-rates) and
[combined development file](../finetune.md#development-sampling).

Training uses two supervised stages through `python -m laya_multimodal.train`. Head warmup starts
from the original Qwen3.5-4B weights. Joint LoRA supervised fine-tuning (SFT) starts from the
selected warmup checkpoint. In both stages, each JSONL row contributes its own decision or Box
loss to the optimizer loop in `train_multimodal`. [Joint training API](../reference/train.md#training-and-validation) · [Reproduce the run](multimodal.md#reproduce)

[![Training from head warmup and LoRA through microbatches, losses and parameter updates](assets/training.en.svg)](assets/training.en.svg)

Read down from the two stages to the LoRA shapes and the four-rank optimizer update.
[SVG](assets/training.en.svg) · [PNG](assets/training.en.png)

<a name="stages"></a>

## The two stages and their trainable weights

The recorded launch uses GPUs 2–5, seed 105 before head construction, and source revision
`4f7e0457`. The tables and worked examples describe that run. The model architecture page
describes which parts of the backbone and heads each row uses. [Tensor shapes](architecture.md)

| Setting | Head warmup | Joint LoRA SFT |
| --- | --- | --- |
| Starting point | Original Qwen3.5-4B and newly initialized heads | `head/best`, fresh LoRA adapters and optimizer |
| Input, one epoch | 30,720 rows from `warmup.jsonl` | 1,500,000 rows from `train.jsonl` |
| Optimizer updates | 480 | 23,438 |
| Trainable weights | Candidate scorer and single-box head | Both heads, language LoRA and visual merger |
| Global batch and maximum microbatch per rank | 64 rows, up to 4 at a time | 64 rows, up to 2 at a time |
| Single-request and padded microbatch token limits | 16,384 each | 16,384 each |
| Decision loss | Soft cross-entropy + 0.1 RPS + 0.5 Brier | Soft cross-entropy |
| Box loss | Coordinate L1 + GIoU + IoU quality | Same objective |
| Peak learning rates | Heads `3e-4` | Language LoRA `5e-5`, heads `2e-4`, visual merger `2e-5` |
| Development evaluation and Box sample limit | Every 160 updates, 256 rows | Every 500 updates, 512 rows |
| Resume snapshots | Every 160 updates | Every 250 updates, at development evaluation and at the end |

During head warmup the entire pretrained backbone is frozen. SFT freezes the original language
weights and the vision encoder, and updates the language adapters and the merger that maps visual
features into the language hidden space. It also fine-tunes the warmed heads. The post-warmup
SFT optimizer is initialized from scratch. [Warmup configuration](assets/head-config.json) · [SFT configuration](assets/sft-config.json)

Both stages use fused AdamW. Each parameter group's learning rate ramps linearly to its peak
over the first 5% of its optimizer updates, then follows a cosine decay to 10% of peak.
This learning-rate warmup is part of each stage. For the 480-update head stage, the peak is
reached at update 24 and the final head rate is `3e-5`. [Optimizer groups and schedule](https://github.com/2351548518/laya/blob/main/laya_multimodal/training/objectives.py)

## What a LoRA layer learns

The SFT configuration uses rank 32, alpha 64 and the `all-linear` language scope. That scope
targets language attention and MLP projections, including fused projections in Gated DeltaNet.
For the full-attention output projection, the frozen weight has shape `W₀ [2560, 4096]`.
With input `x [B, L, 4096]`, the trainable path applies `A [32, 4096]` then
`B_L [2560, 32]`, with intermediate shape `[B, L, 32]`. The layer computes
`x W₀ᵀ + (64 / 32) × (x Aᵀ) B_Lᵀ`, producing `[B, L, 2560]`. For that layer
backpropagation updates 212,992 adapter weights alongside a frozen 10,485,760-weight base
projection. [LoRA target matching and configuration](https://github.com/2351548518/laya/blob/main/laya_multimodal/training/objectives.py)

<a name="worked-losses"></a>

## How a record becomes a loss

The loader keeps the question's canonical candidate order and looks up its target by ID. A
Choice label becomes a one-hot vector. A Noul label `false` becomes `[1, 0]` in
false/true order. The KoNViD-1k example stores a zero-based Score of 2.3, assigning 0.7 to
level index 2 and 0.3 to index 3.
When present for the question, a `gold` distribution supplies the target directly.
If training permutes options, it restores the logits to canonical order before applying the loss.
[Target conversion](../reference/train.md#decision-labels) · [KoNViD-1k input and label](multimodal-current-examples.md#row-1108835)

For the candidate head, logits, targets and masks have shape `[B, K]`. For the Box head, one
record supplies an ordered, normalized `[left, top, right, bottom]` target. Predictions have
shape `[B, 1, 4]`, with a separate `[B, 1]` quality logit. The following numbers are worked
inputs provided by the CPU exercise.

| Example | Calculation | Result |
| --- | --- | --- |
| Choice with target `[0, 1, 0]` and prediction `[0.1, 0.7, 0.2]` | Soft CE is `−ln(0.7)`. Brier is `0.1² + (0.7−1)² + 0.2²`. | CE ≈ 0.3567, warmup loss ≈ 0.4267 |
| Score with target `[0, 0.6, 0.4]` and prediction `[0.1, 0.5, 0.4]` | CE is `−0.6 ln(0.5) − 0.4 ln(0.4)`. The first two cumulative differences, 0.1 and 0, give RPS `(0.1² + 0²) / 2`. | CE ≈ 0.7824, RPS = 0.005, Brier = 0.02 |
| Box with target `[0.1, 0.2, 0.6, 0.8]` and prediction `[0.2, 0.2, 0.7, 0.8]` | `5 × L1 + 2 × (1 − GIoU) + 0.5 × BCE`. Here L1 is 0.2 and both IoU and GIoU are 2/3. For a zero quality logit, BCE is `ln(2)`. | Box loss ≈ 2.0132 |

RPS is the ranked probability score. It penalizes differences in cumulative probabilities
across ordered Score levels. It contributes zero on Choice and Noul rows, and is averaged
over the full decision microbatch. The Brier term is squared error summed over the valid
candidates. SFT uses the CE column for decisions.

The Box quality target is the **measured IoU of the predicted and labeled boxes**. The
trainer detaches the computed IoU before using it as the target for binary cross-entropy
(BCE) on the quality logit. Empty targets contribute only a quality loss supervised at zero.
[Decision loss](https://github.com/2351548518/laya/blob/main/laya_multimodal/training/objectives.py#L12) · [Box loss](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/grounding.py#L146) · [CPU walkthrough](multimodal.md#cpu-walkthrough)

<a name="optimizer-step"></a>

## One update across four GPUs

1. **Choose the global window.** The loader builds a validated index for large JSONL files. The
   trainer takes the next window of up to 64 rows and assigns them to four ranks with modality
   and estimated length as balancing signals.
2. **Pack compatible microbatches.** Each rank prepares inputs and measures actual lengths.
   Sequences of length 8,178 and 8,150 pack into `[2, 8178]`, using 16,356 padded token
   positions. Lengths 5,000 and 10,000 require 20,000 positions if packed together, so the
   trainer splits them. It runs decision and Box groups through their respective readouts.
3. **Accumulate by sample count.** For a microbatch of size `b` in a global window of size
   `N`, backpropagate its mean loss times `b/N`. A two-row microbatch weighs `2/64` in a full
   window and `2/32` in the final SFT window. This gives every row its intended weight when
   ranks process differently sized microbatches.
4. **Update synchronized parameters.** Sum accumulated gradients across ranks in FP32,
   clip their norm at 1.0, apply the scheduled learning rates and take one AdamW step.
   The SFT recipe uses activation checkpointing and CPU offload of saved tensors for
   microbatches at or above 3,072 padded tokens.

The run counts optimizer updates. Warmup takes `30,720 / 64 = 480` updates. SFT takes
`ceil(1,500,000 / 64) = 23,438`, with the last 32 rows in the final update.
[Joint training API](../reference/train.md#training-and-validation) · [Distributed gradient sum](https://github.com/2351548518/laya/blob/main/laya_multimodal/training/distributed.py)

## Select, resume and evaluate

The decision development split has 1,624 decisions. The SFT online evaluation uses 512 fixed rows
from the Box development split, including 449 positive targets for mean IoU and Acc@IoU ≥ 0.5.
Let `D` be the mean of decision accuracy across text, image and video, and `G` be positive
Box Acc@IoU ≥ 0.5. Warmup ranks evaluated checkpoints by `(D + G) / 2`. SFT uses
`2DG / (D + G)` and checks that all decision modalities retain accuracy within three
percentage points of the SFT starting evaluation and that Box accuracy stays within five.
[Matched development results](multimodal-current.md#matched-development)

For evaluation or export, use the selected model path in `training_report.json`. This launch
selected `best/`. The trainer saves the final weights under `last/`. When snapshotting is
enabled, `checkpoint_latest.json` in the stage directory identifies the latest snapshot with
optimizer state, sample order and per-rank RNG state. Use separate calibration and held-out
benchmark splits for the final report.
[Resume a run](multimodal.md#resume) · [Evaluation protocol](multimodal.md#evaluate) · [Checkpoint roles](multimodal-release.md)
