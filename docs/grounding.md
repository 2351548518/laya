# Local single-box grounding

**English** · [简体中文](../docs_zh/grounding.md)

Use a Box question to localize one referred object in one image. The `single-v1` head reads the
final valid token state from the shared backbone and predicts four box coordinates plus a
localization quality logit. [Head architecture](project-readme/architecture.md)

## Prediction contract

Load a checkpoint trained with single-box supervision. This example uses the published
Qwen3.5-4B checkpoint and the bundled 600 × 400 photo. The `target` instruction refers to the cup
filled with coffee. The cyan frame is drawn from the actual Python response below.
[Download the checkpoint](multimodal-release.md) · [Original PNG](project-readme/assets/recorded-examples/coffee.png)

| Input photo | Native prediction |
| --- | --- |
| ![Coffee cup on a saucer, 600 by 400 pixels.](project-readme/assets/recorded-examples/coffee.png) | ![The same photo with the model's predicted cyan box around the cup.](project-readme/assets/recorded-examples/coffee-box.png) |

Run from the repository root. The stored request contains both `content` and `target`
questions, so this command uses the same prompts as the captured run.

```python
import json
from pathlib import Path

from laya_multimodal import MultimodalAgent

samples = Path("docs/project-readme/assets/recorded-examples")
case = json.loads((samples / "requests.json").read_text(encoding="utf-8"))["coffee"]
state = {**case["state"], "image": str(samples / case["state"]["image"])}
agent = MultimodalAgent("models/jev-multimodal-qwen3.5-4b", device="cpu")
result = agent.predict(state, case["questions"])
target = result["answers"]["target"]
print(json.dumps(target, indent=2))
```

The recorded `target` answer was

```json
{
  "type": "box",
  "box": {
    "left": 0.2928767800331116,
    "top": 0.04761476442217827,
    "right": 0.7095880508422852,
    "bottom": 0.7472249865531921
  },
  "confidence": 0.8823270797729492
}
```

A native box question takes one image, `type` and `instructions`. For a video, select an image
frame first. `left`, `top`, `right` and `bottom` lie in `[0, 1]` and describe a positive-area box
relative to the original image. The top-left corner is the pixel origin. Multiply horizontal
coordinates by 600 and vertical ones by 400 to reproduce the figure.

| Corner | Pixel calculation | Approximate pixels |
| --- | --- | --- |
| Top left | `(left × 600, top × 400)` | `(176, 19)` |
| Bottom right | `(right × 600, bottom × 400)` | `(426, 299)` |

The raw `confidence` is an estimate of intersection over union (IoU) with the target. With
a fitted Box calibration, this field estimates the probability that IoU reaches 0.5 on images
with a labelled target. [Box calibration](benchmarks.md#calibrate-confidence) ·
[All captured answers](project-readme/assets/recorded-examples/responses.json)

Each box question uses one backbone pass and returns zero generated tokens.

## Training records

A positive grounding row pairs one Box question with one normalized `xyxy` target. The
tutorial's manually drawn reference encloses the visible cup and handle using pixel edges
`[172, 18, 412, 310]`. The stored label normalizes those four edges. This row keeps the same
original photo and prompt. [Runnable JSONL file](project-readme/assets/recorded-examples/coffee-label.jsonl)

```json
{
  "id": "docs-coffee-box",
  "group": "docs-coffee-photo",
  "source": "scikit-image/coffee",
  "state": {"image": "coffee.png", "text": "Review this tabletop photo."},
  "questions": {"target": {"type": "box", "instructions": "the white cup filled with coffee"}},
  "grounding": {"task": "single", "boxes": [[0.2866666666666667, 0.045, 0.6866666666666666, 0.775]]}
}
```

Keep images and source groups separate across training, development, calibration and test data.
Use absolute image paths or paths relative to the JSONL file.
For request-shaped records with several named images, put the search image's state path in
backticks in the Box instructions, as in `state.frames[1].photo`.
Each box needs finite, ordered coordinates within the image. For `task: "single"`, select a
distinct referred object for each question. An empty `boxes` list gives the quality head a target
of zero and skips the coordinate losses.

`train_multimodal` can mix these rows with `choice`, `noul` and `score` decisions. The box loss
combines L1 coordinate error, generalized IoU (GIoU) and quality supervision from the observed
IoU. For a batch of positive single-box examples, each prediction is paired with its own target.
The trainer computes IoU and GIoU together. The quality target is detached so its loss does
not change the coordinate gradients through IoU. Evaluation and calibration use the same
one-to-one pairing. During development, joint selection can combine box accuracy with macro
decision accuracy across modalities.

[Joint fine-tuning](finetune.md) · [Architecture with tensor dimensions](project-readme/architecture.md)

## Evaluation and scope

For positive single-box examples, the local evaluator reports mean IoU and accuracy at
IoU ≥ 0.5 and ≥ 0.75. For the recorded coffee cup prediction and the manual reference above,
the intersection covers 0.275499 of the image and the union covers 0.308036. Their ratio
gives **IoU ≈ 0.8944**, a hit at both thresholds. The model estimates localization quality
separately as `confidence` (0.8823). Rerunning inference with a different precision or
backend can shift the predicted coordinates slightly.

Report the source split, input budget, backbone and annotation
conversion alongside these metrics when comparing with other implementations. [Native benchmarks](benchmarks.md)
