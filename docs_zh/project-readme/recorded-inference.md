# 多模态请求与实测响应

[English](../../docs/project-readme/recorded-inference.md) · **简体中文**

本页将输入文件与 2026 年 11 月 30 日在 CPU 上采集的实际响应配对。文本、照片和视频使用
已发布的合并版 Qwen3.5-4B v1，音频使用本地 Gemma 4 E2B LoRA 检查点。附件保留完整题目、
输入校验值、Python 原生答案和 System One 响应。 [请求 JSON](../../docs/project-readme/assets/recorded-examples/requests.json) ·
[响应与运行配置](../../docs/project-readme/assets/recorded-examples/responses.json)

| 样例 | 输入 | 阅读重点 |
| --- | --- | --- |
| [账单决策](#text-decision) | 文本 | 选项概率、回答「是」的概率和评分期望 |
| [咖啡杯](#photo-and-box) | 照片和文字 | 对同一个状态做图像分类和单框定位 |
| [移动方块](#video-decision) | 两秒 MP4 | 采样帧、时间戳和模型选中的方向 |
| [退款语音](#audio-decision) | 单声道 WAV | 回答正确的是非题和选错的路由题 |
| [System One](#systemone-response) | JSON 或 multipart 图片 | 题目 ID、服务模型别名和响应字段 |

## 在仓库根目录复跑

安装运行环境，下载合并后的检查点，再运行三个 Qwen 样例。已有检查点时直接使用本地路径。
视频解码需要 PATH 中的 FFmpeg。

```bash
python -m pip install -e '.[multimodal]'
checkpoint=models/jev-multimodal-qwen3.5-4b
samples=docs/project-readme/assets/recorded-examples
hf download ZeeoRe/jev-multimodal-qwen3.5-4b --local-dir "$checkpoint"
CUDA_VISIBLE_DEVICES='' python "$samples/replay.py" \
  --model "$checkpoint" --device cpu billing coffee video
```

`replay.py` 相对 `requests.json` 解析媒体文件，再调用 `MultimodalAgent.predict`。程序打印每个样例的
`answers`、`usage` 与模态，视频样例还输出采样时间。本页数值来自 CPU float32 推理，使用
Transformers 5.23.0。 [复跑脚本源码](../../docs/project-readme/assets/recorded-examples/replay.py)

<a name="text-decision"></a>

## 文本决策

输入是 `I was charged twice for invoice 481 and would like a refund.`。请求查询负责团队、
是否要求退款，以及紧急程度。评分的三个有序档位为 `routine`、`time-sensitive`、`critical`。

| 题目 ID | 类型 | 实测返回 |
| --- | --- | --- |
| `route` | `choice` | 选中 `billing`，概率为 `{"billing": 0.9998, "technical": 0.0002}` |
| `refund` | `noul` | 回答「是」的概率为 `0.9976` |
| `urgency` | `score` | 期望分 `0.6438`，0、1、2 档概率分别为 0.5110、0.3342、0.1548 |

评分用档位索引乘各自概率再求和。概率最大的档位是 0，期望值还计入分配给 1 和 2 档的概率。
三道题共处理 255 个输入 token，生成 token 数为零。 [题型与置信度](../questions-and-answers.md)

<a name="photo-and-box"></a>

## 照片分类与单框定位

输入照片是 600 × 400 的 PNG，文字上下文为 `Review this tabletop photo.`。`content` 题在
`cup` 与 `laptop` 中选中了 `cup`，`target` 题按 `the white cup filled with coffee`
定位带白色内壁的咖啡杯。两道题共用这张图。

![根据 Qwen v1 原生响应的坐标绘制在咖啡照片上的预测框。](../../docs/project-readme/assets/recorded-examples/coffee-box.png)

Python 输出的 `answers.target.box` 是相对原图归一化的坐标。换算到原图后，左上角约为
`(174, 20)`，右下角约为 `(420, 307)`。本次的 `answers.target.confidence` 为
`0.8757568001747131`。单框指南提供原图、完整响应和单独制作的教程标注。 [原图与坐标换算](../grounding.md#prediction-contract)

<a name="video-decision"></a>

## 视频决策

输入是一段 320 × 192 的生成视频，蓝色方块从左向右移动。请求设 `video_audio: false`，
把画面交给模型，请它在 `right` 和 `left` 中选择整个片段里的移动方向。

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="移动方向题的输入视频" src="../../docs/project-readme/assets/recorded-examples/moving-square.mp4"></video>

![从 moving-square.mp4 在 0.25、0.75、1.25 和 1.75 秒采样的四张帧。](../../docs/project-readme/assets/recorded-examples/video-frames.png)

| 字段 | 实测值 |
| --- | --- |
| `video.duration_seconds` | 2.0 |
| `video.frame_times` | `[0.25, 0.75, 1.25, 1.75]` |
| `answers.direction.choice` | `right` |
| `answers.direction.probabilities` | `{"right": 0.9992, "left": 0.0008}` |
| `usage` | 输入 207 token，输出 0 token，前向 1 次 |

图上的帧从实际 MP4 按返回的时间点解码。Qwen 接收有时间信息的视频帧。
[下载或播放输入视频](../../docs/project-readme/assets/recorded-examples/moving-square.mp4)

<a name="audio-decision"></a>

## 音频决策

2.605 秒的 WAV 是 16 kHz 单声道合成语音，内容为 “I was charged twice and would like a refund.”。
请求传入音频文件，分别询问负责团队和说话者是否希望退款。

![实际输入 Gemma 的 WAV 波形。](../../docs/project-readme/assets/recorded-examples/audio-waveform.png)

本地 Gemma 返回 `refund.noul=0.6278`。路由题选了 `technical`（0.5261），`billing` 的概率为
0.4739。该样例应由 `billing` 处理，因此路由选错了。两道题共处理 264 个输入 token。
[下载或播放输入音频](../../docs/project-readme/assets/recorded-examples/refund.wav)

把 `gemma` 改为具备音频能力、已训练头部的原生检查点目录。LoRA 检查点还需要配置中记录的基座。

```bash
samples=docs/project-readme/assets/recorded-examples
gemma=multimodal-runs/paired-decision-v5/full/gemma/sft/best
CUDA_VISIBLE_DEVICES='' python "$samples/replay.py" \
  --model "$gemma" --device cpu audio
```

<a name="systemone-response"></a>

## System One 响应

采集 HTTP 响应时，将 Qwen 注册为 `jev-mm-qwen-4b`，请求用 `jev-mm-latest` 指向它。
文本请求沿用账单样例的状态和三道题。multipart 请求用 `assets["coffee-ref"].part` 绑定同一张
咖啡照片，只发送一道 Box 题，并使用结构化状态。 [multipart 请求 JSON](../../docs/project-readme/assets/recorded-examples/systemone-box-request.json) ·
[运行 curl 样例](../http-api.md#image-assets-and-single-box-questions)

两次请求均返回 HTTP 200。兼容响应保留 `model`、`answers` 和 `usage`。
账单 HTTP 响应的 `route.confidence` 为 0.9996，Python 原生答案附带的
`route.answer_confidence` 为 0.9998。阅读置信度时先确认调用入口。 [HTTP 置信度](../http-api.md#confidence-three-numbers-not-interchangeable)

咖啡照片由 Rachel Michetti 拍摄，scikit-image 以 CC0 提供。附件是 scikit-image v0.25.2 中的
原始 PNG。短视频和 WAV 为本教程生成。 [照片署名与许可](https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.coffee)
