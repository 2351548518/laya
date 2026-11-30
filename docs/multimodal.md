# Native multimodal decisions

**English** · [简体中文](../docs_zh/multimodal.md)

`MultimodalAgent` turns text and native media into typed answers. The backbone processes the
input, and the candidate scorer or single-box head reads its hidden states. Each question has
its own prompt and returns zero generated tokens.

The released Qwen3.5-4B checkpoint is available as merged safetensors and typed-decision GGUF.
[Models and GGUF deployment](multimodal-release.md)

Install the optional runtime and training dependencies from the repository root.

```bash
pip install -e '.[multimodal]'
```

## Backbones and input types

| Backbone family | Text | Images | Audio | Video |
| --- | --- | --- | --- | --- |
| Gemma 4 E2B | yes | yes | native waveform | ordered frames, with optional soundtrack |
| Qwen3.5 | yes | yes | unsupported | native frames and timestamps; visual-only |

The local aliases include `gemma4`, `qwen3.5-4b` and `qwen3.5-9b`. A local model directory or
trained checkpoint can be supplied directly. The starter recipes target the tested Qwen3.5-4B
profile; resource requirements depend on the backbone and native input length.

A fresh candidate scorer and box head are untrained. Train them before relying on their outputs.
LoRA checkpoints also require the original backbone weights at the location recorded in the
checkpoint. Training data, model weights and local run outputs are not shipped in the source tree.

## Local prediction

Run from the checkout root with the downloaded checkpoint. The bundled 600 × 400 photo is
used for both a classification decision and a referring-object Box question.

```python
import laya_multimodal

agent = laya_multimodal.MultimodalAgent("models/jev-multimodal-qwen3.5-4b", device="cpu")
state = {
    "image": "docs/project-readme/assets/recorded-examples/coffee.png",
    "text": "Review this tabletop photo.",
}
questions = {
    "content": {
        "type": "choice", "instructions": "Which main object is in the photo?",
        "criteria": {"cup": "a cup with a drink", "laptop": "a laptop computer"},
    },
    "target": {"type": "box", "instructions": "the white cup filled with coffee"},
}
result = agent.predict(state, questions)
print(result["answers"]["content"]["choice"])
print(result["answers"]["target"]["box"])
print(result["usage"])
```

The recorded CPU run picked `cup` and returned a box from approximately `(174, 20)` to
`(420, 307)` in original image pixels. The two questions used 569 input tokens and generated
zero tokens. [Input photo and box drawing](grounding.md#prediction-contract) ·
[Replay and compare text, video and audio](project-readme/recorded-inference.md)

`choice` returns the selected candidate and a distribution over the supplied candidates. `noul`
returns the probability of true. `score` returns a distribution over ordered levels and the
expected level index. A `box` question localizes one referred object in an image.
[Single-box grounding](grounding.md)

For an audio-capable backbone, pass an audio path or a waveform with `sampling_rate`. Use
visual-only video with Qwen3.5. In the state object, set `video_audio` to `False` in Python or
`false` in JSON. Inputs that exceed the `max_len` token budget raise an error after processing.

The existing hooks, `predict_batch`, `Router(multimodal=...)` and inline-media HTTP endpoint can
use the same runtime. All questions about one state share its decoded images, audio and sampled
video frames. The Qwen3.5 runtime can also reuse identical visual features across questions
about that state during inference.

For runnable file-based examples and a checkpoint smoke test, use the examples and verification
commands from the repository root. [Native example](https://github.com/2351548518/laya/blob/main/examples/README.md) ·
[Checkpoint smoke test](https://github.com/2351548518/laya/blob/main/verify/README.md) ·
[Native CLI](cli-mcp.md) · [Python API](reference/multimodal.md)

## From input to answer

![The multimodal processor and backbone feed either the candidate scorer or the single-box head.](project-readme/assets/recorded-examples/model-flow.en.png)

`MultimodalAgent` in `laya_multimodal/models/multimodal.py` passes the rendered question and its input to the
backbone's processor. For `choice`, `noul` and `score`, `candidate_positions` identifies the
candidate marker tokens after the processor inserts media tokens. `CandidateScorer` in
`laya_multimodal/models/readout.py` projects and compares each marker's hidden state with the final
question state. A softmax turns the resulting logits into probabilities. In the recorded text
example, the three urgency probabilities give `0 × 0.5110 + 1 × 0.3342 + 2 × 0.1548 = 0.6438`.
[Original text request and answers](project-readme/recorded-inference.md#text-decision)

For a `box` question, `GroundingHead` in `laya_multimodal/models/grounding.py` projects the final valid hidden
state to one normalized box and one quality logit. The raw confidence estimates intersection
over union (IoU). If the checkpoint has a fitted Box calibration, the same field estimates the
probability of IoU ≥ 0.5 on positive targets. [Box confidence](grounding.md#prediction-contract) ·
[v6 tensor shapes](project-readme/multimodal-current.md#architecture)

## Router and HTTP

Pass the trained checkpoint to `Router` to enable the native inference path.

```python
router = laya_multimodal.Router(multimodal="models/jev-multimodal-qwen3.5-4b", device="cpu")
result = router.predict(state, questions, model="multimodal")
```

For the HTTP server, install `.[multimodal,serve]`, set `LAYA_MULTIMODAL_MODEL` to the same
checkpoint and start `laya-multimodal-serve`. Use `POST /v1/systemone` for text and image questions.
The `assets` map places pictures in the state, instructions or criteria. Set
`"model": "jev-mm-latest"` to select the default checkpoint. Use `POST /v1/multimodal` for inline audio
and video file bytes. The configured backbone determines which modalities and video audio
the service can process. [HTTP API](http-api.md) · [Media examples](multimodal-clients.md)

For Qwen3.5 candidate checkpoints, pass `batch_size=4` to `agent.predict_batch(states, questions)`
or `/v1/systemone/batch`. The runtime packs independent text prompts across questions and consecutive
states, in input order. Each forward uses up to four rows and a padded budget up to 8,192 tokens.
A longer valid prompt runs by itself. Extended results count the forwards that included each state.

## Local JSONL data loading

`load_rows` accepts local JSONL with a System One `request` and labels stored next to it.
The joint trainer accepts the same envelope with one question per row. Both readers resolve
local media relative to the JSONL file. Request-shaped records use the same default instructions
and keep the same Score level indices as the HTTP API when descriptions are omitted. Existing
flat native JSONL and Kev text records with a `label` on each question also load directly.

Image placeholders in `request.state` reference `request.assets`. The `media_files` map resolves
each named part on disk. An array of image placeholders followed by a text string uses the
same image-first prompt layout as the original native dataset. For HTTP multipart calls,
attach those files as the named parts and send the image header.

```json
{"id":"scene-1","group":"episode-1","request":{"model":"multimodal","state":["scene","Current scene"],"assets":{"scene":{"type":"image","part":"picture"}},"questions":{"action":{"type":"choice","instructions":"Choose the next action.","criteria":{"continue":"continue normally","inspect":"inspect the situation"}}}},"media_files":{"picture":"images/scene.jpg"},"expected":{"action":"inspect"}}
```

Use `expected` for a choice label, a Boolean answer, a zero-based score, or a typed Box target.
Use `gold` when the source supplies a probability distribution, which takes precedence for
that question. Keep a Box target's `confidence` null because localization quality is learned.

```json
{"gold":{"action":{"probabilities":{"continue":0.2,"inspect":0.8}}}}
```

```json
{"expected":{"target":{"type":"box","box":{"left":0.1,"top":0.2,"right":0.5,"bottom":0.6},"confidence":null}}}
```

The converter stores fixed option orders in `option_orders` outside the HTTP request. A
Choice's criteria appear in the same display order on the wire. Noul and Score keep their
official ordering on the wire and recover the original order when loaded for native training.
Audio, video and rubrics exceeding 10 levels use the local format, which preserves the
annotation and media controls. Prepare a text and image benchmark for external HTTP calls
with `prepare_systemone.py`. The local `"model":"multimodal"` label can be replaced with a
deployed alias such as `jev-mm-latest` when preparing HTTP requests.
[Dataset commands](https://github.com/2351548518/laya/tree/main/scripts/multimodal)

Preserve the original source and group identifiers. Use distinct training, validation, calibration
and test groups, including their media identities. Store dataset preparation in `_local/`.
The public dataset provides a separate, source-attributed export. See its card for its contents
and how the media are stored. [Open JEV Omni public data](https://huggingface.co/datasets/ZeeoRe/open-jev-omni-public)

For joint training, each data directory contains `train.jsonl`, `dev.jsonl` for single-box
validation, and `decision_dev.jsonl` for decision validation. Choose `--train-split warmup` to
use `warmup.jsonl` with the same development files.

Prepared Qwen exports can record the processor, native token count and context budget in
`training_admission`. Match the processor and budget to the run configuration. For local
JSONL without these records, the standalone trainer accepts `--allow-unadmitted` and still
checks the input modality and `max_len`. The `max_micro_tokens` setting limits packing multiple
records into a padded micro-batch. A single input can run independently up to `max_len`.

## Head warmup and LoRA training

The joint training command is `laya-multimodal train`. The head stage freezes the original
backbone and fits the decision and single-box readouts. LoRA starts from the warmup selection
with a new optimizer and adapters. Use `training_report.json` to find the selected checkpoint.
[Two-stage commands, losses and memory settings](finetune.md) · [v6 recipe](project-readme/multimodal.md#reproduce)

Training configs can set `"box_small_scale": 1.5` to mix original and enlarged images for
targets below 2% of the image area. After the first third of optimizer updates, a seeded
sample of about half the eligible examples is selected for enlargement. The existing normalized
labels apply to full-image resizing. If the enlarged request exceeds the configured context
budget, the processor retries with the original image. Evaluation and serving use original images
with the checkpoint's normal processor settings.

### SwanLab reporting

The joint trainer can record metrics locally or online from rank zero.
[Installation and monitoring](finetune.md#resume-and-monitor) · [SwanLab tutorial](project-readme/multimodal.md#swanlab)

## Calibration and evaluation

Fit decision temperatures on calibration data and check them on a separate development set.
Read the selected checkpoint from the training report. Prepare a separate `calibration` split
using the same JSONL format as development.

```bash
checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < multimodal-runs/example/sft/training_report.json)
python scripts/multimodal/calibrate.py --model "$checkpoint" \
  --calibration multimodal-data/example/native/calibration.jsonl \
  --validation multimodal-data/example/native/decision_dev.jsonl \
  --out multimodal-runs/example/final
```

The acceptance guard checks overall calibration and per-modality regressions. A rejected fit
keeps the original model probabilities. Calibration never consumes the final test labels.
When ordinal channels are enabled, a score uses the channel for its modality and number of
levels. If the channel is missing, the score uses the modality's fitted temperature or the raw
distribution when the modality has no score fit.

For Box confidence, run the same script with `--kind box` and two disjoint single-box JSONL
splits. The fit estimates the chance of IoU ≥ 0.5 on examples with a target box. It is saved
when the validation Brier score improves. The native runtime uses the fitted probability in
the Box answer's `confidence` field. Export to GGUF from the checkpoint saved before the
Box calibration step, since the GGUF runtime supports only the raw quality score.

Evaluate the frozen checkpoint on local typed decisions and single-box targets. The benchmark
guide gives the commands, metric denominators and latency protocol. Native evaluation supports a
named suite from a checked manifest. It reports accuracy and calibration by modality, question type,
source and task when provided, and includes normalized score MAE and RPS.
For requests with named images, the modality is determined from each question's processed input.
Set `--video-cache-size 24` to reuse decoded clips during serial evaluation. Requests sharing the
same frame selection are evaluated together, with their results returned in the dataset's order.
[Native accuracy and latency](benchmarks.md)

## Source and local workspace layout

Core runtime and training modules live in `laya_multimodal/`. Find the portable commands in
`scripts/multimodal/` and starter settings in `configs/`. The native multimodal CI
lane runs the relevant suites on CPU using small local fixtures.

The ignored `_local/` directory holds dataset-specific preparation code, private research
configs, comparison experiments, logs and their source/processing records. Local datasets,
model weights and training outputs go in `multimodal-data/`, `models/` and `multimodal-runs/`.
