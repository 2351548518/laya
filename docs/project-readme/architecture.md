# Model architecture and tensor shapes

**English** · [简体中文](../../docs_zh/project-readme/architecture.md)

The released model uses a pretrained **Qwen3.5-4B** backbone and two task heads. A request supplies
the state, a question and any referenced media. The backbone produces a single sequence of hidden
states. The candidate scorer reads that sequence for Choice, Noul and Score. The Box head reads
the same kind of hidden states to predict one bounding box. Both paths return a typed answer
directly, with `usage.output_tokens = 0`. [Qwen3.5-4B configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)

[![Model architecture from visual patches and text tokens to candidate scores and a single box](assets/architecture.en.svg)](assets/architecture.en.svg)

Read the diagram from bottom to top. First follow an input through the processor and language
backbone. Then choose one of the two heads at the top. Here `B` is batch size, `L` is padded
sequence length, `K` is padded candidate count, and `H = 2560` is the language hidden size.
[SVG](assets/architecture.en.svg) · [PNG](assets/architecture.en.png)

<a name="request-to-tensors"></a>

## From the request to model tensors

Use the VQAv2 Noul row that asks **“Is this a toy?”**. The asset name in `request.state`
points to `request.assets[name].part`, and that part name points to a local image in
`media_files`. The key `decision` connects the question to `expected.decision = false`.
At inference the caller supplies the state, image and question. The training loader also reads
the target. [Open the image and complete JSON](multimodal-current-examples.md#row-1321141)

1. **Bind media at their referenced positions.** `normalize_record` resolves paths relative
   to the JSONL directory. `record_input` builds the model request for the target question.
   Images can appear in the state, question or criteria. A Box question selects a single search
   image. [Loader and input binding](https://github.com/2351548518/laya/blob/main/laya_multimodal/data.py)
2. **Build a template for the selected head.** `models/prompts.py` renders decision
   prompts with markers such as `Candidate 1: … ->`. `MultimodalAgent._prepare` builds the
   Box prompt from the target description and passes typed media to the processor. The processor
   expands media placeholders and returns token IDs, an attention mask, and the pixels and grids.
   Candidate positions are then resolved from the tokenizer offsets. Images inline in options
   shift only the candidate markers after them.
   [Prompt formatting](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/prompts.py) · [Media preparation](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/multimodal.py)
3. **Form the backbone sequence.** Visual embeddings occupy the expanded placeholder positions.
   Other positions contain text and template embeddings. `collate_multimodal_inputs` left-pads
   sequences to the longest request in their microbatch and shifts candidate positions by the
   same amount. The starter recipes use a 16,384-token context limit.
   [Batch and memory settings](../finetune.md#batch-and-memory-settings)

The Qwen checkpoint reads text, images and video frames. Its video requests supply four, eight or sixteen
frames depending on the row and use `video_audio: false`. Waveform input uses a trained
audio-capable Gemma checkpoint. [Audio and video inference](multimodal.md#audio-and-video)

| Measured input | `input_ids` | Visual grid `[Tg, Hg, Wg]` | Candidate positions |
| --- | --- | --- | --- |
| [Text Choice](multimodal-current-examples.md#row-1425303) | `[1, 60]` | — | `[31, 38]` |
| [Image Noul](multimodal-current-examples.md#row-1321141) | `[1, 369]` | `[1, 40, 30]` | `[334, 347]` |
| [16-frame video Score](multimodal-current-examples.md#row-259275) | `[1, 4049]` | `[8, 40, 48]` | `[3983, 3997, 4011, 4027]` |
| [Image Box](multimodal-current-examples.md#row-928181) | `[1, 293]` | `[1, 26, 40]` | — |

These are unpadded measurements from the recorded processor exercise.
[All 30 processor traces](assets/processor-trace.json)

<a name="vision-tensors"></a>

## Vision encoder and spatial merger

The processor arranges the input into `P = Tg × Hg × Wg` flattened patches per media item,
then concatenates patches across items. Each patch has three channels, two temporal slices and
`16 × 16` pixels, giving a row width of `3 × 2 × 16 × 16 = 1536`. A still image supplies
both temporal slices by repetition. A 16-frame clip has eight temporal grid cells.

| Stage | General shape | Image Noul example |
| --- | --- | --- |
| Processor pixels | `[P, 1536]` | `[1200, 1536]` from `1 × 40 × 30` patches |
| Conv3d input | `[P, 3, 2, 16, 16]` | `[1200, 3, 2, 16, 16]` |
| Conv3d with kernel and stride `(2, 16, 16)` | `[P, 1024, 1, 1, 1]` | `[1200, 1024, 1, 1, 1]` |
| Flatten and run 24 vision blocks | `[P, 1024]` | `[1200, 1024]` |
| Group each spatial `2 × 2` neighborhood | `[P / 4, 4096]` | `[300, 4096]` |
| Merger MLP `4096 → 4096 → 2560` | `[P / 4, 2560]` | `[300, 2560]` |
| Replace visual placeholders in token embeddings | `[B, L, 2560]` | `[1, 369, 2560]` |

The image example inserts 300 visual vectors and has 69 other token positions. For the video
example, `8 × 40 × 48 = 15,360` patches produce 3,840 visual tokens. The other 209 positions
include text, timestamps and template tokens. Absolute candidate positions therefore depend on the
processed input. [Qwen3.5-4B backbone](https://huggingface.co/Qwen/Qwen3.5-4B) · [Measured grids](assets/processor-trace.json)

## Shared language backbone

The 32 language layers repeat **three Gated DeltaNet layers followed by one gated full-attention
layer**, eight times. Both variants receive and return a residual stream of shape `[B, L, 2560]`.

| Block | Head dimensions | Shape before output projection |
| --- | --- | --- |
| Gated DeltaNet | Q and K each have 16 × 128 features. V has 32 × 128 features. The fused QKV projection has width 8192. | `[B, L, 4096]` |
| Gated full attention | 16 query heads and 4 key/value heads, with head dimension 256. | `[B, L, 4096]` |
| Gated MLP | Up and gate branches each project to 9216. SiLU gates the up branch. | `[B, L, 9216]` before the down projection |

The attention output projection and the MLP down projection restore width 2560 for their residual
additions. The final RMSNorm preserves `last_hidden_state [B, L, 2560]`. The candidate and Box
paths use the same backbone call with `use_cache=False`.
[Backbone and readout implementation](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/multimodal.py)

<a name="candidate-scorer"></a>

## Candidate scorer for Choice, Noul and Score

The last token of each left-padded sequence summarizes the prompt, including all candidate text.
`CandidateScorer` compares that query with the contextual state at each candidate marker.
It has two bias-free projections, individual L2 normalization and a learned positive dot-product
scale initialized to 10 and capped at 100. The projection and comparison run in FP32.
[CandidateScorer and offset lookup](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/readout.py)

```text
last_hidden_state         [B, L, 2560]
last position             [B, 2560]     → query projection     → [B, 1, 256]
gather candidate states   [B, K, 2560]  → candidate projection → [B, K, 256]
scaled dot products      [B, K]         → mask padding and decode
```

For the image Noul example, the query has shape `[1, 2560]`. Gathering positions 334 and 347
gives `[1, 2, 2560]`. The head produces two logits of shape `[1, 2]`. A candidate position of
`-1` marks padding in a batch, and its logit is masked to `-1e4`. The readout supports up to
256 candidates per question.

The decoder restores canonical candidate order and applies the available probability calibration.
Choice returns the most probable candidate key. Noul returns `P(true)`. Score returns the expected
level index `Σ i × p[i]`, with levels starting at zero. For probabilities `[0.2, 0.5, 0.3]`
on levels 0–2 the reported score is 1.1. The modal level for accuracy calculations is 1.
[Confidence fields](../http-api.md#confidence-three-numbers-not-interchangeable)

<a name="single-box-head"></a>

## Single-box head

The `single-v1` Box head uses one prediction slot. It reads the final valid token using the
attention mask. The head applies LayerNorm, `Linear(2560, 256)`, GELU and `Linear(256, 5)`
in FP32. The five outputs are four raw coordinate values and one quality logit.

```text
last_hidden_state [B, L, 2560] → final valid state [B, 2560] → [B, 256] → [B, 1, 5]
first four values → sigmoid + order x and y pairs → boxes          [B, 1, 4]
remaining value   → quality logit                  quality_logits [B, 1]
```

The resulting `left/top/right/bottom` values are fractions of the original image width and
height. On a 640 × 480 image, `[0.1, 0.2, 0.6, 0.8]` corresponds to
`[64, 96, 384, 384]` pixels. Sigmoid on the quality logit estimates IoU. A fitted Box
calibrator maps the logit to the probability of IoU ≥ 0.5 on examples with a labeled box.
[Box head and coordinate conversion](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/grounding.py) · [Box API and rendered prediction](../grounding.md#prediction-contract)

Use the RefCOCO+ row to match the search image, the phrase `black turban` and
`expected.ground.box`. The label is attached to the question ID `ground`. The model
returns its prediction under `answers.ground`. [Source image and unchanged row](multimodal-current-examples.md#row-928181)

Continue with [how each head is trained](training-method.md) or [run an actual prediction](recorded-inference.md).
