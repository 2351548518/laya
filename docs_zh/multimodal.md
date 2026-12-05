# 本地多模态推理

[English](../docs/multimodal.md) · **简体中文**

在 Python 中使用 `MultimodalAgent`，针对文本、图片、视频或音频回答有 ID 的问题。每道题根据
共享输入构造提示，模型从隐藏状态读取答案。[决策原语与置信度](questions-and-answers.md)

使用 Python 3.11 或更新版本。从仓库根目录安装多模态运行依赖并下载已发布的 Qwen3.5-4B
safetensors 检查点。解码视频需要 `ffmpeg` 和 `ffprobe`。[GGUF 运行时与模型文件](multimodal-release.md)

```bash
python -m pip install -e '.[multimodal]'
hf download ZeeoRe/jev-multimodal-qwen3.5-4b --local-dir models/jev-multimodal-qwen3.5-4b
```

<a name="backbones-and-input-types"></a>

## 基座与输入类型

| 基座 | 文本 | 图片 | 音频 | 视频 |
| --- | --- | --- | --- | --- |
| Qwen3.5 | 支持 | 支持 | — | 采样帧及时间戳 |
| Gemma 4 E2B | 支持 | 支持 | 波形 | 采样帧和可选音轨 |

推理时使用已经训练好对应模型头的检查点。只保存模型头或 LoRA 适配器的检查点还需要读取配置中
记录的原始基座权重。初始化基座模型时可用 `gemma4`、`qwen3.5-4b` 或 `qwen3.5-9b` 别名。

<a name="local-prediction"></a>

## 本地推理

从仓库根目录运行。用下载的检查点对同一张 600 × 400 照片做两项决策，先选出图里的主要物体，
再用自然语言指令做单框定位。

```python
import laya_multimodal

agent = laya_multimodal.MultimodalAgent("models/jev-multimodal-qwen3.5-4b", device="cpu")
state = {
    "image": "docs/project-readme/assets/recorded-examples/coffee.png",
    "text": "Review this tabletop photo.",
}
questions = {
    "content": {
        "type": "choice", "instructions": "Which main object is in the photo?",
        "criteria": {"cup": "a cup with a drink", "laptop": "a laptop computer"},
    },
    "target": {"type": "box", "instructions": "the white cup filled with coffee"},
}
result = agent.predict(state, questions)
print(result["answers"]["content"]["choice"])
print(result["answers"]["target"]["box"])
print(result["usage"])
```

实测选中 `cup`，预测框在原图上的两个角约为 `(176, 19)` 和 `(426, 299)`。
两道题处理了 569 个输入 token，生成 token 数为零。 [输入照片与预测框](grounding.md#prediction-contract) ·
[复跑文本、视频和音频样例](project-readme/recorded-inference.md)

用 Qwen3.5 处理视频画面时，可以使用 `{"video": "clip.mp4", "video_audio": False}` 作为 `state`。
JSON 中的布尔值写作 `false`。用 `video_frames` 设置采样帧数，并在
`result["media"]["video"]["frame_times"]` 查看实际时间戳。处理音频时，加载已训练且支持音频的
检查点，传入 `audio="clip.wav"` 或波形和 `sampling_rate`。处理器合计文本和媒体 token，超过
检查点有效 `max_len` 的请求会报错。[视频实测](project-readme/recorded-inference.md#video-decision)

同一输入下的多道题可共享解码后的媒体。Qwen3.5 在推理时还可以在多道题之间复用符合条件的视觉特征。

CPU 推理默认使用 FP32。显式指定 `dtype=torch.bfloat16` 时，骨干前向和视觉特征提取通过 CPU
autocast 执行，以便处理保留 FP32 权重的视觉合并层。候选打分头和单框定位头仍使用 FP32 计算。
[可运行示例](https://github.com/2351548518/laya/blob/main/examples/README.md) · [检查点冒烟测试](https://github.com/2351548518/laya/blob/main/verify/README.md) · [CLI](cli-mcp.md) · [Python API](reference/multimodal.md)

<a name="from-input-to-answer"></a>

## 从输入到答案

![多模态输入经过处理器和基座，按题型进入候选评分头或单框定位头。](../docs/project-readme/assets/recorded-examples/model-flow.zh.png)

`MultimodalAgent` 把题目和输入交给基座处理器。对 `choice`、`noul`、`score`，
`candidate_positions` 找到插入媒体 token 后的各候选标记。`CandidateScorer` 比较候选标记与
最后一个有效 token 的隐藏状态，再用 softmax 把候选 logit 转成概率。
[原始文本请求和评分响应](project-readme/recorded-inference.md#text-decision)

对 `box`，`GroundingHead` 读取最后一个有效 token 的隐藏状态，输出归一化单框和定位质量 logit。
两个模型头都直接读取基座的隐藏状态，所以 `usage` 报告的生成 token 数为 0。
[单框坐标与置信度](grounding.md#prediction-contract) · [模型架构与张量维度](project-readme/architecture.md)

<a name="router-and-http"></a>

## 路由与 HTTP

把训练好的检查点交给 `Router`。以下代码接续上面的示例。

```python
router = laya_multimodal.Router(multimodal="models/jev-multimodal-qwen3.5-4b", device="cpu")
result = router.predict(state, questions, model="multimodal")
```

HTTP 服务安装 `.[multimodal,serve]`，设置 `LAYA_MULTIMODAL_MODEL`，
运行 `laya-multimodal-serve`。文本和命名图片使用 `POST /v1/systemone`。`assets`
可在状态、题目指令或候选说明中绑定图片。指定 `"model": "jev-mm-latest"` 选择默认检查点。
内联音频、视频字节用 `POST /v1/multimodal`，可用模态和音轨行为由加载的检查点决定。
[HTTP API](http-api.md) · [媒体客户端](multimodal-clients.md)

使用 Qwen3.5 候选评分检查点时，可在 `agent.predict_batch(states, questions)` 或
`/v1/systemone/batch` 中设置 `batch_size=4`。运行时按输入顺序把连续文本状态和题目的独立提示合批。
每次前向最多 4 条，补齐后最多 8,192 token。更长但仍符合上下文限制的提示独立执行。
扩展响应按状态记录它参与的前向次数。

## 训练、校准与评测

<a name="local-jsonl-data-loading"></a>
<a name="head-warmup-and-lora-training"></a>
<a name="swanlab-reporting"></a>

[训练指南](finetune.md#prepare-jsonl)介绍 JSONL 准备、两阶段训练、续训和 SwanLab 日志。

<a name="calibration-and-evaluation"></a>

[模型评测](benchmarks.md)介绍概率校准、留出集评测和延迟测试。

<a name="source-and-local-workspace-layout"></a>

源码和本地数据路径见[仓库目录结构](https://github.com/2351548518/laya/blob/main/README_zh.md#目录结构)。
