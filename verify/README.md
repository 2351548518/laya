# Check a native checkpoint

Run the smoke check from the repository root. It exercises the local processor and verifies
typed text, image, video and single-box answers from the published checkpoint.

```bash
python verify/multimodal_smoke_test.py models/jev-multimodal-qwen3.5-4b \
  --device cpu --video docs/project-readme/assets/recorded-examples/moving-square.mp4
```

On CUDA, choose `--device cuda:0` for the first visible GPU. To check audio, select a trained
audio-capable checkpoint and pass `--audio` with a local recording.

For a running authenticated service, verify one native HTTP decision and inspect the loaded
checkpoint's device and revision.

```bash
python scripts/http_inference_smoke.py --api-key-file /path/to/bearer-key \
  --checkpoint-revision local --device cpu
```

The default request exercises the three text decision types. To validate a box, pass `--request`
with a JSON System One request whose image asset has `format` and `data_base64` fields.
Use `--route multimodal` with a native JSON request for inline image, audio or video.
Use the exact Hub revision in place of `local` for a pinned downloaded checkpoint.
[HTTP request formats](../docs/http-api.md)
