# Native benchmarks

Use `benchmarks/bench_multimodal.py` to measure local latency on a trained checkpoint.
Use `benchmarks/plot_results.py` to plot the resulting per-request timings.
Use `scripts/multimodal/evaluate.py` to score decision accuracy and single-box geometry.
[Latency benchmark commands](benchmarks/README.md) · [Quality benchmarks](docs/benchmarks.md)

For checkpoint selection, compare the same examples and input budgets. The public Qwen
quantization comparison reports both decision and grounding accuracy, plus their harmonic
mean. [Qwen quantization results](docs/multimodal-release.md)
