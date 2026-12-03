# Models and GGUF deployment

**English** · [简体中文](../docs_zh/multimodal-release.md)

The published Qwen3.5-4B checkpoint comes from training step 23,438. It handles text,
images and visual video. The native release includes merged LoRA, the trained visual
merger, the candidate scorer and the single-box head. Load it with `laya_multimodal.MultimodalAgent`.
[Native model and runtime requirements](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b)

## Select a GGUF pair

Use the language GGUF for text inference. For images and video, pair it with the matching
`mmproj` file, which contains the visual encoder and trained merger. The table reports the
combined size on disk.

| GGUF | Visual projector | Combined size | Control H | Published H |
| --- | --- | ---: | ---: | ---: |
| Q8_0 | `mmproj-Q8_0.gguf` | 4.747 GiB | 84.21% | 84.31% |
| Q4_K_M | `mmproj-Q8_0.gguf` | 3.021 GiB | 83.89% | 84.55% |
| Q4_0 | `mmproj-Q8_0.gguf` | 2.843 GiB | 84.16% | 84.28% |
| Q3_K_M | `mmproj-BF16.gguf` | 2.927 GiB | 83.33% | 84.33% |
| IQ3_XXS | `mmproj-BF16.gguf` | 2.452 GiB | 83.58% | 83.61% |
| IQ2_XS | `mmproj-Q4_0.gguf` | 1.844 GiB | 79.11% | 80.18% |
| Q1_0, mixed precision | `mmproj-Q4_0.gguf` | 1.641 GiB | 4.73% | 15.05% |

H is the harmonic mean of decision accuracy and single-box Acc@IoU ≥ 0.5. The table uses
the original 2,386 records from 27 v8.2 evaluation suites. The Q4_K_M release uses a
layer-wise backbone QAT pilot on three feed-forward down projections and a supervised
head update. IQ2_XS was updated after a separate 3,702-record evaluation, where expanded
head distillation raised H from 78.90% to 79.76%.
[GGUF model card](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b-GGUF) ·
[Runtime evaluation](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b-GGUF/blob/main/evaluation/gguf-comparison.json)

## Run the decision server

Build the local llama.cpp-jev fork at the tested revision.
Install a C++ compiler and CMake. For video decoding, put `ffmpeg` and `ffprobe` on PATH.

```bash
git clone https://github.com/2351548518/llama.cpp-jev.git
git -C llama.cpp-jev checkout --detach f4f439f1679239e87c44a93b7d9b5ce74864b92a
cmake -S llama.cpp-jev -B llama.cpp-jev/build-laya -DCMAKE_BUILD_TYPE=Release -DMTMD_VIDEO=ON
cmake --build llama.cpp-jev/build-laya --target llama-server llama-quantize -j 4
```

Download the IQ2_XS pair below and start the server on localhost. For Q4_K_M, use
`jev-multimodal-qwen3.5-4b-Q4_K_M.gguf` with `mmproj-Q8_0.gguf`.

```bash
hf download ZeeoRe/jev-multimodal-qwen3.5-4b-GGUF \
  jev-multimodal-qwen3.5-4b-IQ2_XS.gguf \
  mmproj-Q4_0.gguf --local-dir models/jev-compact

llama.cpp-jev/build-laya/bin/llama-server \
  -m models/jev-compact/jev-multimodal-qwen3.5-4b-IQ2_XS.gguf \
  --mmproj models/jev-compact/mmproj-Q4_0.gguf \
  --host 127.0.0.1 --port 8080 -ngl 0 -c 32768 -b 1024 -ub 512 -np 1
```

```bash
curl -fsS http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "I was charged twice for the same invoice.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Which team should handle this request?",
      "criteria": {"billing": "invoices and refunds", "technical": "software issues"}
    }
  }
}'
```

For still images, send `assets` and their state references to `/v1/systemone`. For video,
use `/v1/multimodal`. Choose a context size that fits the processed input and the device
memory budget. [llama.cpp-jev API guide](https://github.com/2351548518/llama.cpp-jev/blob/f4f439f1679239e87c44a93b7d9b5ce74864b92a/tools/server/README.md#post-v1systemone-typesafe-compatible-system-one-api)

## Export a local checkpoint

Merge a native LoRA checkpoint with `export.py`, convert the merged Qwen checkpoint with
`export_gguf.py`, and use `quantize_gguf.py` to create smaller profiles. The commands include
structure and checksum checks. Use evaluation fixtures and the target runtime to measure
behavior after conversion. [Export and quantization commands](https://github.com/2351548518/laya/tree/main/scripts/multimodal)
