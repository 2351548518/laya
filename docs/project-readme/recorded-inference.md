# Recorded multimodal requests and responses

**English** · [简体中文](../../docs_zh/project-readme/recorded-inference.md)

The examples pair input files with responses recorded on CPU on November 30, 2026. Text, photos
and video use the published merged Qwen3.5-4B v1. Audio uses a local Gemma 4 E2B LoRA checkpoint.
The bundle includes the exact question text, input checksums, native answer objects and
System One responses. [Requests](assets/recorded-examples/requests.json) ·
[Responses and capture settings](assets/recorded-examples/responses.json)

| Case | Input | What to inspect |
| --- | --- | --- |
| [Billing](#text-decision) | Text | Candidate probabilities, probability of yes and an expected score |
| [Coffee cup](#photo-and-box) | Photo and text | Photo classification and a single-box prediction on the same state |
| [Moving square](#video-decision) | Two-second MP4 | The sampled frames, their timestamps and the selected direction |
| [Refund request](#audio-decision) | Mono WAV | A correct yes/no judgement alongside an incorrect, close routing choice |
| [System One](#systemone-response) | JSON or multipart image | Question IDs, public model alias and wire fields |

## Replay from the repository root

Install the runtime, download the merged checkpoint and run the three Qwen cases. Use an
existing local copy of the same checkpoint if available. Video decoding uses FFmpeg on PATH.

```bash
python -m pip install -e '.[multimodal]'
checkpoint=models/jev-multimodal-qwen3.5-4b
samples=docs/project-readme/assets/recorded-examples
hf download ZeeoRe/jev-multimodal-qwen3.5-4b --local-dir "$checkpoint"
CUDA_VISIBLE_DEVICES='' python "$samples/replay.py" \
  --model "$checkpoint" --device cpu billing coffee video
```

`replay.py` resolves media paths relative to `requests.json` and calls `MultimodalAgent.predict`.
Its output contains each case's `answers`, `usage` and modality. The video case adds the sampled
times. The captured values below use CPU float32 with Transformers 5.23.0.
[Replay source](assets/recorded-examples/replay.py)

<a name="text-decision"></a>

## Text decision

The state is `I was charged twice for invoice 481 and would like a refund.` The request asks
which team should handle it, whether the customer wants a refund, and how urgent the issue is
on the ordered scale `routine`, `time-sensitive`, `critical`.

| Question ID | Type | Recorded answer |
| --- | --- | --- |
| `route` | `choice` | `billing` with probabilities `{"billing": 0.9998, "technical": 0.0002}` |
| `refund` | `noul` | `0.9976` for yes |
| `urgency` | `score` | `0.6438` from levels 0, 1 and 2 with probabilities 0.5110, 0.3342 and 0.1548 |

For `urgency`, multiply each level index by its probability and add the terms. The largest
probability belongs to level 0, while the expected score incorporates the mass on levels 1
and 2. The three prompts total 255 input tokens and emit zero generated tokens.
[Question types and confidence](../questions-and-answers.md)

<a name="photo-and-box"></a>

## Photo classification and single-box localization

The input is a 600 × 400 PNG. The `content` question selects `cup` over `laptop`. The `target`
instruction is `the white cup filled with coffee`. Both answers use the same photo and state,
`Review this tabletop photo.`

![The actual box drawn on the coffee photo using the native Qwen v1 response.](assets/recorded-examples/coffee-box.png)

From the Python output, `answers.target.box` gives normalized image coordinates. The corners
are approximately `(174, 20)` and `(420, 307)` in the original image. `answers.target.confidence`
is `0.8757568001747131` in this run. The single-box guide shows the original photo, the exact
response and the independent tutorial annotation. [Original photo and coordinates](../grounding.md#prediction-contract)

<a name="video-decision"></a>

## Video decision

The input is a generated 320 × 192 clip with a blue square moving from left to right.
`video_audio: false` selects the visual input path. The request asks which direction the square
moves over the clip, with candidates `right` and `left`.

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input clip for motion direction" src="assets/recorded-examples/moving-square.mp4"></video>

![The four frames from moving-square.mp4 at 0.25, 0.75, 1.25 and 1.75 seconds.](assets/recorded-examples/video-frames.png)

| Field | Recorded value |
| --- | --- |
| `video.duration_seconds` | 2.0 |
| `video.frame_times` | `[0.25, 0.75, 1.25, 1.75]` |
| `answers.direction.choice` | `right` |
| `answers.direction.probabilities` | `{"right": 0.9992, "left": 0.0008}` |
| `usage` | 207 input tokens, 0 output tokens, 1 forward pass |

The frames in the figure are decoded from the MP4 at the returned times. The Qwen backbone
receives frames with timing metadata. [Input clip](assets/recorded-examples/moving-square.mp4)

<a name="audio-decision"></a>

## Audio decision

The 2.605-second WAV contains synthetic speech at 16 kHz mono. It says
“I was charged twice and would like a refund.” The request passes the audio file and asks
which team should handle the spoken request and whether it asks for a refund.

![Waveform of the exact WAV passed to the Gemma model.](assets/recorded-examples/audio-waveform.png)

The recorded local Gemma checkpoint returned `refund.noul=0.6278`. On routing it selected
`technical` at 0.5261 and gave `billing` 0.4739. The expected team for this sample is `billing`,
so the routing decision was wrong. The model processed two prompts totalling 264 input tokens.
[Input WAV](assets/recorded-examples/refund.wav)

Set `gemma` to the directory of an audio-capable native checkpoint with trained heads. A LoRA
checkpoint also needs the backbone recorded in its configuration.

```bash
samples=docs/project-readme/assets/recorded-examples
gemma=multimodal-runs/paired-decision-v5/full/gemma/sft/best
CUDA_VISIBLE_DEVICES='' python "$samples/replay.py" \
  --model "$gemma" --device cpu audio
```

<a name="systemone-response"></a>

## System One responses

The HTTP capture registered the Qwen checkpoint as `jev-mm-qwen-4b` and requested it through
`jev-mm-latest`. The text call used the billing state and questions above. The multipart call
bound the same photo to `assets["coffee-ref"].part` and sent one Box question. Its structured
state differs from the plain-text context in the native call. [Multipart request](assets/recorded-examples/systemone-box-request.json) ·
[Run the curl example](../http-api.md#image-assets-and-single-box-questions)

Both calls returned HTTP 200. The strict response keeps `model`, `answers` and `usage`. The
wire billing answer has `route.confidence=0.9996`, whereas the Python answer includes
`route.answer_confidence=0.9998` with its native confidence fields. Read each field according
to its endpoint. [HTTP confidence](../http-api.md#confidence-three-numbers-not-interchangeable)

The coffee photo is by Rachel Michetti, provided through scikit-image under CC0. The bundled
PNG is the original scikit-image v0.25.2 sample. The video and WAV were generated for this guide.
[Photo credit and license](https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.coffee)
