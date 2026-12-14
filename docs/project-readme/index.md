# Model and training tutorial

**English** · [简体中文](../../docs_zh/project-readme/index.md)

[Training and evaluation](multimodal.md#reproduce) uses the local dataset and repository recipes.
The [published Qwen3.5-4B run](multimodal-current.md) supplies the sample records and measured results.
Inference examples use the published Qwen checkpoint for text and vision and a Gemma checkpoint for audio.
[Recorded requests and responses](recorded-inference.md)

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
| Compare input modalities and answer types | [39 training examples by modality and answer type](multimodal-current-io-examples.md) | Qwen text, images and video, plus Gemma audio |
| Browse the training tasks | [192 training examples by task](multimodal-current-examples.md) | Source data and complete JSON across 64 modality–task groups |
| Train or continue a run | [Four-GPU training](multimodal.md#reproduce) · [Resume](multimodal.md#resume) · [SwanLab](multimodal.md#swanlab) | The original Qwen backbone, training data and free GPUs, or the original run's snapshots |
| Compare checkpoints | [Evaluation and calibration](multimodal.md#evaluate) · [Matched development results](multimodal-current.md#matched-development) | The same rows, input budgets and metric definitions |
| Merge LoRA or export GGUF | [Export and deployment](multimodal-release.md) | A trained checkpoint or the published files |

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
| `multimodal-data/qwen/` | Current dataset. Train from `native/` and evaluate with `evaluation/manifest.json` |
| `configs/head.json` and `configs/train.json` | Warmup and LoRA recipes |
| `models/pretrained/Qwen3.5-4B/` | Original backbone for training |
| `multimodal-runs/example/` | Logs, checkpoints and optimizer snapshots for the example run |

On another machine, point the training commands to your local JSONL splits and media. The
download commands load the published weights for inference.
[Checkpoints and release files](multimodal-release.md)
