# MultimodalAgent

**English** · [简体中文](../../docs_zh/reference/multimodal.md)

Load a trained native checkpoint with `laya_multimodal.MultimodalAgent(path, device="cpu")`. Use
`predict(state, questions)` for one input or `predict_batch(states, questions)` to apply
the same question definitions to each state in order. Each question has its own prompt.
Compatible Qwen3.5 candidate text prompts can share a forward pass with `batch_size > 1`.
Results contain `answers`, `usage`, the input `modality` and decoded media metadata.

Pass local media paths in the state object or as keyword arguments to `predict`.
Video requests can set `video_frames` and `video_audio` in the state object. Native waveform
input needs an audio-capable backbone. [Formats and input budgets](../multimodal.md#local-prediction)

| Question | Fields used to read the result |
| --- | --- |
| `choice` | `choice` and `probabilities` keyed by the supplied candidate labels |
| `score` | `score`, `probabilities` and `legend` keyed by level index |
| `noul` | `noul` with the probability of yes |
| `box` | `box` with normalized `left`, `top`, `right`, `bottom`, and [localization confidence](../grounding.md#prediction-contract) |

`usage.input_tokens` sums the processed input tokens across executed questions.
`usage.forward_passes` counts the backbone calls that included the current state.
`usage.output_tokens` is zero.
[Single-box contract](../grounding.md#prediction-contract)

::: laya_multimodal.models.multimodal.MultimodalAgent
    options:
      members:
        - predict
        - predict_batch
        - save
