# 模型架构与张量维度

[English](../../docs/project-readme/architecture.md) · **简体中文**

正式模型在预训练的 **Qwen3.5-4B** 基座上加两个任务头。输入由状态、问题和引用的媒体组成，基座把它们编码为
一条隐藏状态序列。Choice、Noul、Score 由共享候选打分头读取，Box 由单框定位头读取。两个分支都直接返回
结构化答案，`usage.output_tokens = 0`。[Qwen3.5-4B 配置](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)

[![模型架构图，展示从图像和视频 patch、文本 token 到候选打分和单框定位的张量维度](../../docs/project-readme/assets/architecture.svg)](../../docs/project-readme/assets/architecture.svg)

模型图从下往上读。先沿输入穿过处理器和语言骨干，再根据题型选一个顶部任务头。下文用 `B` 表示批次大小，
`L` 表示补齐后的序列长度，`K` 表示补齐后的候选项数，`H = 2560` 表示语言模型的隐藏维度。
[SVG 矢量图](../../docs/project-readme/assets/architecture.svg) · [PNG 高清图](../../docs/project-readme/assets/architecture.png)

<a name="request-to-tensors"></a>

## 从训练请求到模型张量

以 VQAv2 的 **“Is this a toy?”** 图像 Noul 样例为例。`request.state` 中的资产名指向
`request.assets[name].part`，该 part 再指向 `media_files` 中的本地图片。`decision` 是题目 ID，
对应监督目标 `expected.decision = false`。推理时提供状态、图片和题目。训练时加载器还会读取标签。
[查看原图和完整 JSON](multimodal-current-examples.md#row-1321141)

1. **把媒体绑定到引用位置。** `normalize_record` 以 JSONL 所在目录为基准解析相对路径。
   `record_input` 为该题构造请求。图片可以位于状态、题目或选项内。Box 题选择一张搜索图。
   [加载和输入绑定](https://github.com/2351548518/laya/blob/main/laya_multimodal/data.py)
2. **构造对应的输入模板。** `models/prompts.py` 用 `Candidate 1: … ->` 一类的标记渲染决策提示词。
   `MultimodalAgent._prepare` 用目标描述构造 Box 提示词，并把有明确类型的媒体交给处理器。
   处理器展开媒体占位符，返回 token ID、注意力掩码、像素张量和网格。候选标记的位置根据 tokenizer
   偏移量计算。选项中内嵌的图片只改变它之后的标记位置。
   [提示词格式](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/prompts.py) · [媒体预处理](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/multimodal.py)
3. **形成骨干模型序列。** 视觉向量填入展开的媒体占位位置，其余位置使用文本或模板的嵌入。
   `collate_multimodal_inputs` 将微批中的各序列左填充至同一长度，候选位置同步后移等量。
   入门配置的单条上下文上限为 16,384 token。[批次与显存设置](../finetune.md#batch-and-memory-settings)

该 Qwen 检查点处理文本、图片和视频画面。样例对视频设置 `video_audio: false`，根据记录抽取 4、8 或 16 帧。
音频波形由具备音频能力且已训练的 Gemma 检查点处理。[音频与视频推理](multimodal.md#audio-and-video)

| 实测输入 | `input_ids` | 视觉网格 `[Tg, Hg, Wg]` | 候选标记位置 |
| --- | --- | --- | --- |
| [文本 Choice](multimodal-current-examples.md#row-1425303) | `[1, 60]` | — | `[31, 38]` |
| [图像 Noul](multimodal-current-examples.md#row-1321141) | `[1, 369]` | `[1, 40, 30]` | `[334, 347]` |
| [16 帧视频 Score](multimodal-current-examples.md#row-259275) | `[1, 4049]` | `[8, 40, 48]` | `[3983, 3997, 4011, 4027]` |
| [图像 Box](multimodal-current-examples.md#row-928181) | `[1, 293]` | `[1, 26, 40]` | — |

上表记录处理器输出、微批填充前的形状。[全部 30 条处理器记录](../../docs/project-readme/assets/processor-trace.json)

<a name="vision-tensors"></a>

## 视觉编码器和空间合并层

处理器按视觉网格拆分图像或视频。单个媒体项的 patch 数为 `P = Tg × Hg × Wg`。每个 patch 的扁平维度
为 `3 × 2 × 16 × 16 = 1536`，对应 3 个颜色通道、2 个时间切片和 `16 × 16` 像素。静态图像重复填充
两个时间切片。16 帧视频使用 8 个时间网格单元。多张媒体的 patch 顺序拼接。

| 阶段 | 通用形状 | 图像 Noul 实测样例 |
| --- | --- | --- |
| 处理器像素张量 | `[P, 1536]` | `[1200, 1536]`，网格为 `1 × 40 × 30` |
| Conv3d 输入 | `[P, 3, 2, 16, 16]` | `[1200, 3, 2, 16, 16]` |
| Conv3d，卷积核和步长均为 `(2, 16, 16)` | `[P, 1024, 1, 1, 1]` | `[1200, 1024, 1, 1, 1]` |
| 展平并通过 24 层视觉块 | `[P, 1024]` | `[1200, 1024]` |
| 将每个空间 `2 × 2` 邻域拼接 | `[P / 4, 4096]` | `[300, 4096]` |
| Merger MLP `4096 → 4096 → 2560` | `[P / 4, 2560]` | `[300, 2560]` |
| 用视觉向量替换序列中的占位符 | `[B, L, 2560]` | `[1, 369, 2560]` |

图像样例有 300 个视觉位置和 69 个文本、模板等位置。视频样例由 `8 × 40 × 48 = 15,360` 个 patch
生成 3,840 个视觉 token，另外 209 个位置来自文本、时间戳和模板。媒体展开的长度决定候选标记的绝对位置。
[Qwen3.5-4B 基座](https://huggingface.co/Qwen/Qwen3.5-4B) · [网格实测值](../../docs/project-readme/assets/processor-trace.json)

## 共享语言骨干

语言骨干共 32 层，按 **三层 Gated DeltaNet、一层门控全注意力** 的顺序重复八组。两类层都接收并输出
`[B, L, 2560]` 的残差流。

| 子层 | 内部维度 | 输出投影前 |
| --- | --- | --- |
| Gated DeltaNet | Q、K 各 16 × 128 维，V 为 32 × 128 维，融合 QKV 投影宽度为 8192。 | `[B, L, 4096]` |
| 门控全注意力 | 16 个查询头，4 个键值头，每头 256 维。 | `[B, L, 4096]` |
| 门控 MLP | 上投影和门投影均为 9216 维，门投影经 SiLU 后与上投影逐元素相乘。 | 下投影前 `[B, L, 9216]` |

注意力输出投影和 MLP 下投影恢复 2560 维，以完成残差相加。末层 RMSNorm 保留
`last_hidden_state [B, L, 2560]`。候选打分和 Box 分支共用同一骨干前向调用，并设置 `use_cache=False`。
[骨干与读出源码](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/multimodal.py)

<a name="candidate-scorer"></a>

## Choice、Noul、Score 的共享候选打分头

左填充后，每条序列的末尾状态包含完整问题和候选上下文。`CandidateScorer` 把这个状态作为查询，与每个
候选标记处的状态比较。头部在 FP32 下用两套无偏置线性层投影，再分别做 L2 归一化，最后乘可学习的正缩放
系数。缩放系数初始为 10，上限为 100。[候选打分和位置查找源码](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/readout.py)

```text
语言骨干隐藏状态       [B, L, 2560]
取末尾状态             [B, 2560]     → 查询投影     → [B, 1, 256]
取候选标记处的状态     [B, K, 2560]  → 候选投影     → [B, K, 256]
沿投影维度算点积       [B, K]        → 屏蔽占位候选并解码
```

在图像 Noul 样例中，查询的形状为 `[1, 2560]`。从位置 334 和 347 取出候选向量，组成形状为 `[1, 2, 2560]` 的张量，最终输出
`[1, 2]` 的 logits。批处理用 `-1` 表示占位候选，计算时将其 logit 设置为 `-1e4`。每题最多读取 256 个候选项。

解码时恢复选项的规范顺序并应用可用的概率校准。Choice 取概率最大的选项键，Noul 取 `P(true)`，Score 返回
等级索引的期望 `Σ i × p[i]`，索引从 0 开始。例如三个档位的概率为 `[0.2, 0.5, 0.3]`，期望为 1.1，
而准确率评测中使用的最大概率档位是 1。
[HTTP 置信度字段](../http-api.md#confidence-three-numbers-not-interchangeable)

<a name="single-box-head"></a>

## 单框定位头

`single-v1` 只预测一个框。单框头用注意力掩码定位最后一个有效 token，取出对应的隐藏状态。在 FP32 下
依次经过 LayerNorm、`Linear(2560, 256)`、GELU 和 `Linear(256, 5)`。末层输出四个坐标值和一个质量 logit。

```text
隐藏状态 [B, L, 2560] → 末有效状态 [B, 2560] → [B, 256] → [B, 1, 5]
前四个值 → sigmoid 后分别对 x、y 排序 → 坐标张量 [B, 1, 4]
最后一个值                          → 质量 logit [B, 1]
```

`left/top/right/bottom` 分别是坐标相对原图宽或高的比例。一张 640 × 480 的图像上，
`[0.1, 0.2, 0.6, 0.8]` 对应像素框 `[64, 96, 384, 384]`。质量 logit 经 sigmoid 得到 IoU 估计。
拟合 Box 校准后，可用校准映射估计有标注框时 IoU ≥ 0.5 的概率。
[定位头和坐标转换](https://github.com/2351548518/laya/blob/main/laya_multimodal/models/grounding.py) · [单框 API 与实测预测图](../grounding.md#prediction-contract)

打开 RefCOCO+ 样例，对照搜索图、短语 `black turban` 和 `expected.ground.box`。这里 `ground` 是题目 ID，
推理返回值放在 `answers.ground`。[原图与完整训练行](multimodal-current-examples.md#row-928181)

接着阅读[两个头部怎样训练](training-method.md)，或[运行实测推理样例](recorded-inference.md)。
