# 已发布模型与 GGUF 部署

[English](../docs/multimodal-release.md) · **简体中文**

发布的原生检查点来自 Qwen3.5-4B 联合训练的第 23,438 步，支持文本、图像及视频画面。
权重已合并 LoRA，并包含训练后的视觉 merger、候选评分头及单框定位头。通过
`laya_multimodal.MultimodalAgent` 加载。 [原生模型与依赖](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b)

<a name="select-a-gguf-pair"></a>

## 选择 GGUF 文件

使用语言 GGUF 处理文本。处理图片或视频时，配套加载含视觉编码器及训练后 merger 的 `mmproj`。
下表的大小是配对文件合计。

| GGUF | 视觉投影器 | 合计大小 | 对照 H | 发布 H |
| --- | --- | ---: | ---: | ---: |
| Q8_0 | `mmproj-Q8_0.gguf` | 4.747 GiB | 84.21% | 84.31% |
| Q4_K_M | `mmproj-Q8_0.gguf` | 3.021 GiB | 83.89% | 84.55% |
| Q4_0 | `mmproj-Q8_0.gguf` | 2.843 GiB | 84.16% | 84.28% |
| Q3_K_M | `mmproj-BF16.gguf` | 2.927 GiB | 83.33% | 84.33% |
| IQ3_XXS | `mmproj-BF16.gguf` | 2.452 GiB | 83.58% | 83.61% |
| IQ2_XS | `mmproj-Q4_0.gguf` | 1.844 GiB | 79.11% | 80.18% |
| Q1_0，混合精度 | `mmproj-Q4_0.gguf` | 1.641 GiB | 4.73% | 15.05% |

H 是决策准确率和单框 Acc@IoU ≥ 0.5 的调和平均。表格使用 v8.2 原复核集的 2,386 条记录，
覆盖 27 个评测分片。Q4_K_M 发布版采用决策头监督微调和三层 FFN 下投影的主干 QAT。
IQ2_XS 在独立的 3,702 条记录上比较扩量头部蒸馏，H 从 78.90% 提升至 79.76% 后更新。
[GGUF 模型卡](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b-GGUF) · [运行时评测](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b-GGUF/blob/main/evaluation/gguf-comparison.json)

<a name="run-the-decision-server"></a>

## 启动本地决策服务

使用复测时的 llama.cpp-jev 版本。安装 C++ 编译器及 CMake。视频解码还需要
在 PATH 中安装 `ffmpeg` 和 `ffprobe`。

```bash
git clone https://github.com/2351548518/llama.cpp-jev.git
git -C llama.cpp-jev checkout --detach f4f439f1679239e87c44a93b7d9b5ce74864b92a
cmake -S llama.cpp-jev -B llama.cpp-jev/build-laya -DCMAKE_BUILD_TYPE=Release -DMTMD_VIDEO=ON
cmake --build llama.cpp-jev/build-laya --target llama-server llama-quantize -j 4
```

以下示例下载 IQ2_XS 文件并在本地启动服务。Q4_K_M 可使用
`jev-multimodal-qwen3.5-4b-Q4_K_M.gguf` 配 `mmproj-Q8_0.gguf`。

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

静态图像使用 `/v1/systemone`，在 `assets` 中提供文件，并在 `state` 中引用。视频使用
`/v1/multimodal`。根据输入处理后的长度和设备内存选择上下文大小。
[llama.cpp-jev 接口指南](https://github.com/2351548518/llama.cpp-jev/blob/f4f439f1679239e87c44a93b7d9b5ce74864b92a/tools/server/README.md#post-v1systemone-typesafe-compatible-system-one-api)

<a name="export-a-local-checkpoint"></a>

## 导出本地检查点

用 `export.py` 合并原生 LoRA，用 `export_gguf.py` 转换合并的 Qwen 检查点，用
`quantize_gguf.py` 生成较小的量化档位。脚本检查文件结构和校验值。转换后在目标运行时上用固定样本
核验行为。 [导出步骤](project-readme/multimodal-release.md) · [命令目录](https://github.com/2351548518/laya/tree/main/scripts/multimodal)
