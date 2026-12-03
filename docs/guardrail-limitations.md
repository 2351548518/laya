# Guardrail evaluation

**English** · [简体中文](../docs_zh/guardrail-limitations.md)

The published Qwen checkpoint was evaluated on text and image safety decisions in the frozen
Nemotron Safety splits. Both splits use `noul` questions.
[Native evaluation report](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b/blob/main/evaluation/native-v8.2.json)

<a name="what-was-measured"></a>

## Accuracy by input modality

| Split | Decisions | Overall accuracy | Text accuracy | Image accuracy |
| --- | ---: | ---: | ---: | ---: |
| Validation | 5,743 | 87.52% | 92.71% | 77.59% |
| Test | 5,469 | 85.54% | 92.61% | 71.26% |

For a deployment policy, evaluate the exact rubric and thresholds used by the guardrail.
Measure recall and the false-positive rate on reviewed inputs from each served modality.

<a name="what-this-does-and-does-not-say"></a>

## Read scores in their own units

`prompt_injection.noul` is a probability. The four-level `harm_severity.score` is an expected
index on the 0–3 scale. The guard uses the probability mass of the upper half of the rubric
when that distribution is available. A score of 0.82 bounds that mass by 0.41 since each upper
level contributes at least two units to the expected index.

Choose application thresholds from held-out data and review uncertain or high-impact requests
at the point of action. [Probability and confidence](questions-and-answers.md#reading-confidence) · [Staged adoption](staged-adoption.md)
