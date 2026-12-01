# Reproduce the v6 experiment

**English** · [简体中文](../../docs_zh/project-readme/index.md)

This tutorial follows the Qwen3.5-4B v6 experiment from 1.5 million training records to the
checkpoint selection procedure. The v6 data includes text, images and video frames. The
recorded inference examples use the published v1 checkpoint for text and vision, and a trained
Gemma checkpoint for audio. [Recorded requests and responses](recorded-inference.md)

## Start with one example

1. Trace one image example from the asset reference in `state` to the label under its question ID.
   [Follow a training record](multimodal-current.md#input-to-model)
2. Read the architecture diagram from the inputs to the two model heads. Match patch counts,
   vision tokens and hidden-state dimensions to the worked example.
   [Architecture and tensor shapes](architecture.md)
3. Run the CPU exercise. It verifies both heads and loss calculations with synthetic hidden states.
   [CPU walkthrough](multimodal.md#cpu-walkthrough)
4. Follow one optimizer step to see how a 64-record global batch is distributed over four GPUs.
   [Two training stages](training-method.md) · [One optimizer update](training-method.md#optimizer-step)

## Choose a workflow

| Goal | Guide | What to prepare |
| --- | --- | --- |
| Replay a prediction or draw a box | [Recorded inference](recorded-inference.md) | A trained checkpoint and the bundled media files |
| Inspect the request and supervision of a dataset row | [Examples by modality and primitive](multimodal-current-io-examples.md) | Input and target fields for Choice, Noul, Score and Box |
| Read full training rows and play their media | [192 original rows across 64 modality–task groups](multimodal-current-examples.md) | Expand a sample for its source, image or video, and complete JSON |
| Reproduce training or continue a run | [Four-GPU training](multimodal.md#reproduce) · [Resume](multimodal.md#resume) · [SwanLab](multimodal.md#swanlab) | The original Qwen backbone, v6 data and free GPUs, or the original run's snapshots |
| Compare checkpoints | [Evaluation and calibration](multimodal.md#evaluate) · [Matched development results](multimodal-current.md#matched-development) | The same rows, input budgets and metric definitions |
| Merge LoRA or export GGUF | [Export and deployment](multimodal-release.md) | A trained checkpoint or the published v1 files |

## Read the tutorial locally

Open this file in your editor's Markdown preview, or run the local docs site from the checkout.
The diagram links open larger SVG or PNG versions. Run commands from the directory containing
`laya_multimodal/` and `pyproject.toml`.

```bash
python -m pip install -r requirements-docs.txt
python scripts/docs_site.py serve --dev-addr 127.0.0.1:8001
```

[Open the tutorial in your browser](http://127.0.0.1:8001/project-readme/)

Restart the preview to load edits from `docs/` and `docs_zh/`.

## Workspace paths

| Path | Contents |
| --- | --- |
| `docs/project-readme/assets/` | Diagrams, original sample rows and media, processor traces, training recipes and the CPU exercise |
| `multimodal-data/open-jev-omni-qwen-filtered-v6/native/` | Local training, warmup, development and calibration rows |
| `models/pretrained/Qwen3.5-4B/` | Original backbone for training |
| `multimodal-runs/qwen4b-v6-fresh/` | Run logs, checkpoints and optimizer snapshots |

The download commands use the published v1 weights. The tutorial identifies which tasks use a
local v6 checkpoint. [Checkpoints and releases](multimodal-release.md)
