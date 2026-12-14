<h1 align="center">laya-multimodal</h1>

**English** · [简体中文](README_zh.md)

<img src="assets/laya-multimodal-banner.svg" alt="laya-multimodal makes local System 1 decisions from text, images, video and audio" width="100%">

A local System 1 decision runtime for routing, action selection, binary judgments, ratings and
single-box localization. Each named question returns a structured answer from a trained head,
with zero generated answer tokens.

[Install](#installation) · [Inference](#local-inference) · [Model architecture](#model-architecture) · [Directory structure](#directory-structure) · [Training](#training) · [Evaluation and tests](#evaluation-and-tests) · [Deployment](#deployment)

[Online documentation](https://2351548518.github.io/laya/) · [Release blog (中文)](https://2351548518.github.io/laya/blog/) · [Repository docs](docs/index.md)

| Decision primitive | What it returns |
| --- | --- |
| `choice` | The selected candidate and a probability distribution over the options |
| `noul` | The probability that the condition is true |
| `score` | Probabilities over ordered levels and the expected level index, starting from zero |
| `box` | One image box with normalized `left`, `top`, `right` and `bottom` coordinates and localization confidence |

| Backbone | Supported inputs | Checkpoint |
| --- | --- | --- |
| Qwen3.5-4B | Text, images and video frames without audio | [Merged native checkpoint](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b) · [GGUF](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b-GGUF) |
| Gemma 4 E2B | Text, images, waveform audio and video with optional audio | Use a local Gemma 4 checkpoint with trained heads |

## Installation

Use Python 3.11 or newer. Install `ffmpeg` and `ffprobe` for video input.

```bash
git clone https://github.com/2351548518/laya.git laya-multimodal
cd laya-multimodal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[multimodal]'
```

Import `laya_multimodal` in Python and run `laya-multimodal` from a terminal.
The same command provides the `train` and `eval` subcommands. On Linux and Apple silicon,
`./setup_laya.sh` creates `.venv-mm` and downloads the merged checkpoint.
Pass `--skip-models` to use an existing checkpoint. [Host setup](LOCAL_SETUP.md)

## Local inference

Download the published native decision checkpoint.

```bash
hf download ZeeoRe/jev-multimodal-qwen3.5-4b --local-dir models/jev-multimodal-qwen3.5-4b
```

Run a text decision and localize the cup in the bundled photo with the same agent. Run the
example from the repository root.

```python
from laya_multimodal import MultimodalAgent

agent = MultimodalAgent("models/jev-multimodal-qwen3.5-4b", device="cpu")
result = agent.predict(
    "I was charged twice for the same invoice.",
    {"team": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {"billing": "invoices and refunds", "support": "product help"},
    }},
)
print(result["answers"]["team"])

location = agent.predict(
    image="docs/project-readme/assets/recorded-examples/coffee.png",
    questions={"target": {"type": "box", "instructions": "the white cup filled with coffee"}},
)
print(location["answers"]["target"]["box"])
```

Select `device="cuda:0"` for GPU inference. Pass a local video as
`{"text": "Inspect the clip", "video": "clip.mp4", "video_audio": False}` for visual-only Qwen input.
With a trained audio-capable Gemma checkpoint, pass `audio="clip.wav"` or a waveform and
`sampling_rate`. [Input formats and budgets](docs/multimodal.md#local-prediction)

The first command inspects routing. The second runs a decision against the selected checkpoint.

```bash
laya-multimodal --explain --json "I was charged twice."
laya-multimodal --multimodal models/jev-multimodal-qwen3.5-4b \
  --preset triage --json "I was charged twice."
```

[Recorded requests, predictions and images](docs/project-readme/recorded-inference.md) ·
[Runnable examples](examples/README.md) · [Notebook](notebooks/laya_native_multimodal.ipynb)

## Model architecture

![A state and question enter the multimodal backbone. Its hidden states feed either the candidate scorer or the single-box head.](assets/model-architecture.en.svg)

The published Qwen3.5-4B checkpoint uses the v2 candidate prompt, the candidate scorer
and the `single-v1` box head. A question selects one head. `B` is the batch
size, `L` the processed sequence length, `H` the backbone width (2,560 for Qwen3.5-4B), and
`K` the candidate count.

1. `MultimodalAgent` renders each question and runs the backbone processor. Qwen3.5 uses video
   frames without audio. A trained Gemma 4 checkpoint can also process waveforms. [Input preparation](laya_multimodal/models/multimodal.py)
2. `CandidateScorer` compares the final valid token state with the states at option markers. Two
   256-dimensional projections and a scaled normalized dot product yield one logit per candidate.
   Decoding restores the original option order. A `score` is the expected zero-based level index.
   [Candidate readout](laya_multimodal/models/readout.py)
3. `GroundingHead` reads the final valid token state for one search image. It orders four normalized coordinates
   and returns a localization confidence. The raw confidence estimates IoU. A fitted Box
   calibration estimates the probability of IoU ≥ 0.5 on positive targets.
   [Box readout](laya_multimodal/models/grounding.py) · [Confidence semantics](docs/grounding.md#prediction-contract)

The detailed architecture diagram shows how image patches and video frames enter the language backbone.
[Architecture and tensor dimensions](docs/project-readme/architecture.md)

## Directory structure

```text
laya-multimodal/
├── laya_multimodal/          Python package
│   ├── models/               Native inference, versioned prompts and task heads
│   ├── decisions/            Question schemas, routing and System One request validation
│   ├── data.py               JSONL loading, supervision and batch collation
│   ├── train.py, training/   Joint training, recipes, indexed data and snapshots
│   ├── evaluation/           Prediction metrics and regression gates
│   ├── cli.py, serve.py      Command line and HTTP entry points
│   └── integrations/, mcp/   Framework adapters and MCP tools
├── configs/                  Head warmup, LoRA and service configuration
├── scripts/multimodal/        Dataset conversion, evaluation, calibration and export
├── benchmarks/, verify/      Latency benchmarks and checkpoint smoke checks
├── research/                 Evaluation fixtures and experiment records
├── sdk/                      Python and TypeScript HTTP clients
├── examples/, notebooks/    Runnable predictions and walkthroughs
├── docs/, docs_zh/, assets/   English and Chinese guides and diagrams
├── blog/                     Chinese release article and recorded demos
├── docker/, compose*.yaml    Container deployment and platform overrides
└── tests/                    Runtime, API, training and packaging checks
```

The checkout stores local weights in `models/`, prepared datasets in `multimodal-data/`,
checkpoints and reports in `multimodal-runs/`, and temporary experiments in `_local/`.
Git ignores these top-level directories.

## Training

### Dataset layout

Set `dataset` to the directory containing `native/` and `evaluation/`. The examples use
`multimodal-data/qwen`, which can be a directory or a symlink to your local dataset.
[Prepare your own dataset](docs/finetune.md#prepare-jsonl)

| Relative path | Contents |
| --- | --- |
| `native/train.jsonl` and `native/warmup.jsonl` | 1,820,000 training records, including the 30,718 used for warmup |
| `native/dev.jsonl` | 1,624 decisions and 24,055 Box rows. Both stages select checkpoints on all decisions and the same 1,536 Box rows |
| `native/calibration.jsonl` | 2,971 separate decision records for calibration |
| `evaluation/manifest.json` | Named evaluation suites, 31 enabled by default and one opt-in |
| `media/`, `statistics/` and `provenance/` | Packaged media, counts and verification records. Some files live in the shared `../media/` directory |

### Warm up the heads and fine-tune

The first stage freezes the original backbone and trains the decision and single-box heads.
The second stage starts from the selected warmup checkpoint with a new optimizer and LoRA adapters.
The Qwen LoRA recipe (E) freezes the vision encoder. Peak learning rates are `5e-5` for language
adapters, `2e-5` for the visual merger, `2e-4` for the decision head and `1e-4` for the Box head.
Development evaluation and exported checkpoints use an exponential moving average (EMA) of
the Box head with decay `0.99`. [Learning rates and EMA](docs/finetune.md#learning-rates) The joint objective combines supervised decision losses
with coordinate L1, GIoU and box quality losses.
[Trainable weights, batch shapes and worked losses](docs/project-readme/training-method.md) ·
[Original JSONL rows and media](docs/project-readme/multimodal-current-examples.md) ·
[Training code and Python API](docs/reference/train.md)

The following example uses four available NVIDIA GPUs and the splits prepared above. Select the
four GPUs with `CUDA_VISIBLE_DEVICES`. Download the original Qwen backbone once. The starter recipes
use up to 64 records per optimizer update across all ranks. Both stages accept individual inputs up to
16,384 tokens. Warmup packs up to four records within 16,384 padded tokens. LoRA packs up to two
within 8,192. Longer valid inputs run alone.
Each stage writes the selected checkpoint path to `training_report.json`.

```bash
base=models/pretrained/Qwen3.5-4B
dataset=multimodal-data/qwen
data="$dataset/native"
run=multimodal-runs/example

hf download Qwen/Qwen3.5-4B --local-dir "$base"

torchrun --standalone --nproc_per_node=4 --module laya_multimodal.train \
  --model "$base" --data "$data" --train-split warmup --out "$run/head" \
  --config configs/head.json --visual-only --require-original-base

warmup_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/head/training_report.json")
torchrun --standalone --nproc_per_node=4 --module laya_multimodal.train \
  --model "$warmup_checkpoint" --data "$data" --out "$run/sft" \
  --config configs/train.json --visual-only
```

Use `--allow-unadmitted` for local examples prepared without processor admission records. The release training
recipe uses admitted rows checked against the original Qwen processor. For audio-capable training,
use a Gemma 4 backbone and an audio-capable dataset without the `--visual-only` flag.
[Training and resume walkthrough](docs/project-readme/multimodal.md)

Run `laya-multimodal train --help` for settings. LoRA saves a recovery snapshot every 250 updates.
Warmup leaves recovery snapshots disabled. Use `--resume` with the original data and settings.
Start a new run when changing the optimizer groups, EMA or development split. In the stage's `train.log`, look for the `DEV` event with `"phase": "final"` to
see how the final weights performed. In `training_report.json`, `steps` counts all optimizer
updates and `selected_step` identifies the weights chosen for evaluation.

For the `train` split, the trainer scores the selected checkpoint on the default suites in
`evaluation/manifest.json` when available. Run [optional diagnostics](docs/benchmarks.md#suite-selection)
separately with `evaluate.py --suite NAME`. Use `--evaluation-manifest` to choose
another manifest or `--skip-evaluation` to stop after the final development evaluation.
The run stores benchmark logs and JSON reports under
`evaluation/`. [Full-manifest evaluation and retries](scripts/multimodal/README.md#prepare-and-evaluate-local-splits)

Install `.[multimodal,swanlab]` and set `--swanlab local` for local metrics. After authenticating
with SwanLab, use `--swanlab online --swanlab-project PROJECT` for an online dashboard.
[Detailed training guide](docs/finetune.md)

## Evaluation and tests

Use the same `dataset` and `run` to re-evaluate the selected checkpoint on the RefCOCO validation split.
The evaluator checks the file digest before writing the JSON report.

```bash
checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/sft/training_report.json")
python scripts/multimodal/evaluate.py --model "$checkpoint" \
  --suite-manifest "$dataset/evaluation/manifest.json" --suite refcoco_val \
  --device cuda:0 --out "$run/refcoco_val.json"
```

Decision reports include accuracy by modality and question type, NLL, Brier and ECE. Ordinal
decisions also report error across levels. Localization reports include mean IoU and accuracy
at IoU ≥ 0.5. Compare checkpoints on identical labelled rows and input budgets. Fit probability
calibration on separate calibration data before running the final test.
The offline report's `harmonic_accuracy` combines overall decision accuracy with single-box
Acc@IoU≥0.5. The SFT recipe's checkpoint selection uses modality-macro decision accuracy,
giving each input modality equal weight.
[Evaluation protocol and calibration](docs/benchmarks.md) · [Release metrics](BENCHMARKS.md) ·
[Text evaluation and baseline comparison](docs/evals.md)

Use the latency benchmark to record the first call, median and P95 on fixed requests. Use the
smoke checker to verify the local checkpoint's answer structure and token accounting.
[Latency commands](benchmarks/README.md) · [Smoke checks](verify/README.md)

Run the repository checks from the root.

```bash
python -m pip install -e '.[multimodal,serve,mcp,langchain]' pytest httpx ruff
ruff check laya_multimodal/ --select=E9,F63,F7,F82,F401,F811 --line-length=120
python -m compileall -q laya_multimodal/ tests/
python scripts/test_suites.py
python -m pytest -q tests/test_evals.py tests/test_evals_shortlist.py
```

[Contribution and documentation checks](CONTRIBUTING.md)

## Deployment

### Local HTTP service

Install the server extra and start the service.

```bash
python -m pip install -e '.[multimodal,serve]'
export LAYA_MULTIMODAL_MODEL="$PWD/models/jev-multimodal-qwen3.5-4b"
LAYA_HOST=127.0.0.1 LAYA_DEVICE=cpu LAYA_PRELOAD=0 laya-multimodal-serve
```

Send a health check and a text request from another terminal.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @examples/docker/request.json
```

| Endpoint | Use |
| --- | --- |
| `GET /v1/models` | List deployed model names and the default alias |
| `POST /v1/systemone` | Text decisions and named PNG or JPEG assets, including a single box |
| `POST /v1/systemone/batch` | Multiple states with shared questions |
| `POST /v1/multimodal` | One inline image, audio file or video with optional text context |
| `POST /v1/route` | Inspect checkpoint routing |
| `GET /health` | Check service liveness |

Use `jev-mm-latest` to select the default checkpoint. TypeSafe clients can also use
`jev-latest`. Set `LAYA_SERVE_CONFIG=configs/serve.json` to serve the Qwen checkpoint downloaded
above as `jev-mm-qwen-4b`. Add model aliases with their trained checkpoint paths as needed.
Named images use the System One asset format and
`TypeSafe-Danger-Zone-Images: true`. Set `LAYA_API_KEY` to require bearer authentication.
The Python and TypeScript SDKs handle request encoding and response validation.
Install `.[multimodal,mcp]` and run `laya-multimodal-mcp-server` for an MCP client.
On Windows, `start.bat` launches the native HTTP service.
[Wire format and limits](docs/http-api.md) · [SDK examples](docs/multimodal-clients.md) · [MCP setup](docs/cli-mcp.md)

### Docker

Mount an existing merged checkpoint read-only and serve it offline.

```bash
export LAYA_MULTIMODAL_MODEL_DIR="$PWD/models/jev-multimodal-qwen3.5-4b"
docker compose -f compose.yaml -f compose.http.yaml -f compose.multimodal.yaml \
  up --build laya-multimodal-serve
```

The base configuration uses CPU wheels. Add `-f compose.cuda.yaml` for NVIDIA CUDA or
`-f compose.spark.yaml` for DGX Spark. Set `LAYA_GPU_ID` to choose a GPU and
`LAYA_PORT` to change the service port. The one-shot service is named `laya-multimodal`.
[Platform and driver requirements](docs/docker.md)

### GGUF on a local runtime

Use the llama.cpp-jev fork with a language GGUF and its matching `mmproj` for visual inputs.
The release guide includes the tested runtime revision, build commands, the exact file pairs
and sample requests.

| Configuration | Total size | Decision accuracy | Box Acc@IoU ≥ 0.5 | Harmonic accuracy H |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M + Q8_0 projector | 3.021 GiB | 81.10% | 88.30% | 84.55% |
| IQ2_XS + Q4_0 projector | 1.844 GiB | 75.54% | 85.42% | 80.18% |

Both pairs were evaluated on the same 2,386-record confirmation fold across 27 suites.
The size includes the language weights and visual projector.
[Model files, conversion and runtime setup](docs/multimodal-release.md)

## Credits and license

The project builds on [Laya by Convai Innovations](https://github.com/NandhaKishorM/laya).
An optional local Vega reader is available through the `vega` extra and
`laya_multimodal.load(vegaml=True)`. [From Laya to Vega](https://doi.org/10.20944/preprints202611.0781.v1)

The source uses the [Apache 2.0 license](LICENSE). Base models and datasets retain their
respective licenses.
