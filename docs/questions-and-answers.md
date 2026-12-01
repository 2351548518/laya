# Decision primitives and confidence

**English** · [简体中文](../docs_zh/questions-and-answers.md)

A request has an input (`state`) and questions keyed by ID. Each question's `type` determines
the answer fields. Find the result at `result["answers"][question_id]`. The example asks for a
route, a yes/no probability and an urgency rating for the same ticket.

```python
from laya_multimodal import MultimodalAgent

agent = MultimodalAgent("models/jev-multimodal-qwen3.5-4b", device="cpu")
questions = {
    "queue": {
        "type": "choice",
        "instructions": "Which team should handle the request?",
        "criteria": {"billing": "invoices or refunds", "support": "product help"},
    },
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "urgency": {"type": "score", "instructions": "How urgent is the request?",
                "criteria": ["routine", "soon", "immediate"]},
}
result = agent.predict("I was billed twice. Please refund the duplicate charge.", questions)
print(result["answers"], result["usage"])
```

## The three candidate-based types

| Question | Define | Read |
| --- | --- | --- |
| `choice` | An ordered map of candidate keys to descriptions | `choice` is the top candidate. `probabilities` uses the original keys. |
| `noul` | A condition to test, with optional `true` and `false` descriptions | `noul` is the estimated probability that the condition holds. |
| `score` | An ordered `criteria` list, from low to high | `score` is the expected level index. `probabilities` and `legend` use zero-based level indexes as keys. |

Use short, distinct option descriptions. A `null` choice description renders the label alone.
Native Python supports relabelling `noul` with a `labels` mapping containing `false` and `true`.
The latter still supplies the answer probability. Compare wording changes on reviewed examples.

A Score distribution of `[0.1, 0.2, 0.7]` has an expected level of `1.6`. The most likely
level is `2`, whose description is in `legend["2"]`. A Noul value of `0.8` gives probabilities
of `0.8` for true and `0.2` for false. Choose the application threshold on labelled examples.
[TypeSafe Choice](https://docs.typesafe.ai/primitives/choice) · [Noul](https://docs.typesafe.ai/primitives/noul) ·
[Score](https://docs.typesafe.ai/primitives/score) · [Structured descriptions](https://docs.typesafe.ai/primitives/advanced)

## Locate an object with Box

A Box question uses one search image and a referring phrase in `instructions`, such as
`the red cup`. The output contains normalized `left`, `top`, `right` and `bottom` coordinates
and localization confidence. [Local prediction and coordinates](grounding.md#prediction-contract) ·
[TypeSafe Box](https://docs.typesafe.ai/primitives/box)

## Probability precision

Native `choice` and `score` probabilities are rounded individually to four decimal places. Three
equal candidates can return `0.3333` each, summing to `0.9999`. Use a tolerance proportional to
the option count or normalize a copy if a downstream calculation requires unit mass.

## Reading confidence

| Field | Native local meaning |
| --- | --- |
| `answer_confidence` | Largest candidate probability. For `noul` this is `max(p_true, 1 - p_true)`. |
| `confidence` for `choice` and `score` | Concentration of the full distribution, `1 - H(p) / log(k)` for `k ≥ 2`. |
| `confidence` for `noul` | The same top-side probability as `answer_confidence`. |
| `confidence` for `box` | A [localization confidence score](grounding.md#prediction-contract) in `[0, 1]`. |

For decisions, use `min_confidence` to flag answers below a threshold validated for the same
checkpoint, modality and number of options. Review accuracy at the resulting coverage.
System One HTTP uses its own field set and confidence formulas.
[Confidence calibration](benchmarks.md#calibrate-confidence) · [HTTP confidence fields](http-api.md#confidence-fields)

## Presets

`triage_questions`, `email_questions`, `guard_questions`, `moderation_questions` and
`router_questions` return question maps. Read the supplied instructions and criteria, then
validate the preset on examples from your workflow.

## Reading the options back

`render_options` accepts the short-key representation. The order of `crit` is the display
order in the prompt. A change to that order or to a description changes the input to the model.

```python
from laya_multimodal import render_options

render_options({"t": "choice", "crit": {"billing": None, "support": "product help"}})
render_options({"t": "score", "crit": ["routine", "soon", "immediate"]})
```

Use a shortlist or a tournament when an application needs to choose among many candidates.
Evaluate the retained-candidate recall alongside final decision accuracy.
[Large choices](reference/helpers.md#large-candidate-sets) · [Benchmarks](benchmarks.md)

## Terminology

| Term | Meaning in this project |
| --- | --- |
| System 1 decision model | The local model that produces a structured answer by reading backbone hidden states. |
| System One HTTP | The TypeSafe request and response contract implemented by the compatible endpoint. |
| Decision primitive | A question and answer type, such as Choice (`choice`) or Noul (`noul`). |
| Backbone and head | The backbone encodes the input. A trained head reads those hidden states to score candidates or predict a box. |
| Single-box grounding | Localizing an object referred to by the question, with one output box for that image. |
| Logit and probability | A logit is a model score before probability conversion. Softmax converts candidate logits into a distribution. |
| Checkpoint and optimizer snapshot | A checkpoint provides model weights and configuration. An optimizer snapshot also stores the state required to resume a training run. |
| SFT and LoRA | Supervised fine-tuning uses labelled examples to update a model. LoRA learns low-rank updates while keeping the original weights of the adapted layers frozen. |
