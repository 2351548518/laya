# Native inference benchmark

Use the same checkpoint, device, prompts and media for comparisons.

`requests.json` is a list of objects with an `id`, a `state`, and a `questions` map.
For example:

```json
[
  {
    "id": "billing",
    "state": "I was charged twice for the same invoice.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {"billing": "Invoices and refunds", "support": "Product help"}
      }
    }
  }
]
```

Write the latency report, then render it with matplotlib installed.

```bash
python benchmarks/bench_multimodal.py --model models/jev-multimodal-qwen3.5-4b \
  --requests requests.json --device cpu --out _local/native-latency.json
python benchmarks/plot_results.py _local/native-latency.json --out _local/native-latency.png
```

The report records checkpoint load time and each request's first call, timed samples,
median and P95. All cases share the same loaded model. Warmup calls run after the first
timed call and are excluded from the sample distribution.

报告记录检查点加载耗时及各请求的首轮调用、计时样本、中位数和 P95。所有用例共用一次
模型加载。预热调用在首轮计时之后进行，采样统计使用后续的正式计时结果。

[Evaluation and model comparison](../BENCHMARKS.md)
