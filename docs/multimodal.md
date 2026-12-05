# Local multimodal inference

**English** · [简体中文](../docs_zh/multimodal.md)

Run `MultimodalAgent` in Python to answer named questions about text, images, video or audio.
Each question builds a prompt from the shared input, and the model reads the answer from its
hidden states. For the supported question types, see [Question types and confidence](questions-and-answers.md).

Use Python 3.11 or newer. From the checkout root, install the native runtime and download the
published Qwen3.5-4B checkpoint in safetensors format. Install `ffmpeg` and `ffprobe` to
decode video files. [GGUF runtime and model files](multimodal-release.md)

```bash
python -m pip install -e '.[multimodal]'
hf download ZeeoRe/jev-multimodal-qwen3.5-4b --local-dir models/jev-multimodal-qwen3.5-4b
```

## Backbones and input types

| Backbone family | Text | Images | Audio | Video |
| --- | --- | --- | --- | --- |
| Qwen3.5 | Yes | Yes | — | Sampled frames and their timestamps |
| Gemma 4 E2B | Yes | Yes | Waveform | Sampled frames and optional audio track |

For inference, supply a checkpoint with the required heads already trained. A head-only or
LoRA checkpoint also needs the original backbone weights at the recorded location. The
aliases `gemma4`, `qwen3.5-4b` and `qwen3.5-9b` select base models for initialization.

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

The recorded run picked `cup` and returned a box from approximately `(176, 19)` to
`(426, 299)` in original image pixels. The two questions used 569 input tokens and generated
zero tokens. [Input photo and box drawing](grounding.md#prediction-contract) ·
[Replay and compare text, video and audio](project-readme/recorded-inference.md)

For visual video with Qwen3.5, use a state such as `{"video": "clip.mp4", "video_audio": False}`.
Use `false` for the flag in JSON. Set `video_frames` to control the number of sampled frames and
inspect `result["media"]["video"]["frame_times"]` for the actual timestamps. For waveform audio,
load a trained audio-capable checkpoint and pass `audio="clip.wav"` or a waveform with
`sampling_rate`. The processor counts text and media tokens together. Requests beyond the
checkpoint's effective `max_len` raise an error.
[Recorded video example](project-readme/recorded-inference.md#video-decision)

Questions that use the same state can share media decoding. For Qwen3.5, the runtime can also
reuse matching visual features across questions during inference.

CPU inference uses FP32 by default. With explicit `dtype=torch.bfloat16`, the backbone and
visual feature extraction use CPU autocast so they can run the FP32 visual merger. The
candidate scorer and Box head still compute in FP32.

For runnable file-based examples and a checkpoint smoke test, use the examples and verification
commands from the repository root. [Native example](https://github.com/2351548518/laya/blob/main/examples/README.md) ·
[Checkpoint smoke test](https://github.com/2351548518/laya/blob/main/verify/README.md) ·
[Native CLI](cli-mcp.md) · [Python API](reference/multimodal.md)

## From input to answer

![The multimodal processor and backbone feed either the candidate scorer or the single-box head.](project-readme/assets/recorded-examples/model-flow.en.png)

`MultimodalAgent` renders the question and gives the input to the backbone processor. For
`choice`, `noul` and `score`, `candidate_positions` locates each candidate marker after the
processor inserts media tokens. `CandidateScorer` compares the markers' hidden states with
the final valid token state. A softmax converts the candidate logits to probabilities.
[Original request and scored levels](project-readme/recorded-inference.md#text-decision)

For a `box` question, `GroundingHead` reads the final valid token state. It predicts one box with
normalized edges and a localization quality logit. Both heads read the backbone directly, which
accounts for the zero generated answer tokens reported in `usage`. [Box coordinates and confidence](grounding.md#prediction-contract) ·
[Model tensor shapes](project-readme/architecture.md)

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

## Train, calibrate or evaluate

<a name="local-jsonl-data-loading"></a>
<a name="head-warmup-and-lora-training"></a>
<a name="swanlab-reporting"></a>

Prepare your own records, run both supervised stages, resume or enable SwanLab from the
[training guide](finetune.md#prepare-jsonl).

<a name="calibration-and-evaluation"></a>

For confidence calibration, held-out accuracy and latency, see [Model evaluation](benchmarks.md).

<a name="source-and-local-workspace-layout"></a>

For code and workspace paths, see the repository's [directory structure](https://github.com/2351548518/laya#directory-structure).
