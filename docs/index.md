# laya-multimodal documentation

**English** · [简体中文](../docs_zh/index.md)

laya-multimodal is a local System 1 decision model runtime. Give it an input (`state`) and
named questions. Read each structured answer under its question ID. The model reads its
hidden states through a decision head or a single-box head, so the runtime reports zero
generated answer tokens. [Question types and confidence](questions-and-answers.md)

## Start in the repository root

Use the published Qwen3.5-4B checkpoint to run the Python examples on a text request, a photo
and a short video. The replay guide includes the original requests, media, recorded responses
and device settings. For waveform audio, use a trained Gemma 4 checkpoint with audio support.
[Local inference quickstart](multimodal.md) · [Replay recorded predictions](project-readme/recorded-inference.md)

## Read by task

| Task | Start here |
| --- | --- |
| Write a question or draw a predicted box | [Question types](questions-and-answers.md) · [Single-box grounding](grounding.md) |
| Prepare JSONL, train or resume | [Joint training](finetune.md) · [Model and training tutorial](project-readme/index.md) |
| Compare checkpoints or measure latency | [Model evaluation](benchmarks.md) · [Text decision evaluation](evals.md) |
| Call a local model over HTTP | [HTTP quickstart and request contract](http-api.md) · [Python and TypeScript clients](multimodal-clients.md) |
| Deploy a checkpoint | [Docker](docker.md) · [GGUF with llama.cpp-jev](multimodal-release.md) · [Checkpoint integrity](security.md) |
| Integrate decisions into an application | [Decision workflows](use-cases.md) · [Routing](routing.md) · [Prediction hooks](hooks/index.md) |
| Look up a command or signature | [CLI and MCP](cli-mcp.md) · [Python API](reference/index.md) |
| Trace an implementation | [Prompt to tensor](project-readme/architecture.md#request-to-tensors) · [Training modules](reference/train.md#implementation) |

The training tutorial traces a record through the processor, backbone, head and loss. Its
diagrams label tensor dimensions, and its evaluation tables name the checkpoint and data split
for every result. [Model architecture](project-readme/architecture.md) · [Training method](project-readme/training-method.md)
