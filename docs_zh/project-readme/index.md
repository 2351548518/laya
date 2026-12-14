# 模型与训练教程

[English](../../docs/project-readme/index.md) · **简体中文**

[训练与评测](multimodal.md#reproduce)使用本地数据集和仓库中的训练配置。
[语料、样例与同集结果](multimodal-current.md)记录已发布 Qwen3.5-4B 的实验，方便核对原始标注和指标。
文本与视觉推理使用已发布的 Qwen 检查点，音频推理使用 Gemma 检查点。[实测请求与响应](recorded-inference.md)

## 第一次怎么读

1. 看一条图像样本，从 `state` 中的资产引用找到媒体文件，再用问题 ID 找到对应的标签。
   [追踪一条训练记录](multimodal-current.md#input-to-model)
2. 沿架构图从输入读到两个模型头，对照示例核对图像 patch 数、视觉 token 数和隐藏状态维度。
   [模型架构与张量维度](architecture.md)
3. 在 CPU 上运行练习，用合成隐藏状态验证两种模型头和损失计算。[CPU 练习](multimodal.md#cpu-walkthrough)
4. 阅读一次优化器更新，了解 64 条记录组成的全局批次如何分配到四张 GPU。
   [两阶段训练](training-method.md) · [一次参数更新](training-method.md#optimizer-step)

## 按任务跳转

| 想做什么 | 从这里开始 | 需要准备 |
| --- | --- | --- |
| 复跑推理或画出预测框 | [实测推理](recorded-inference.md) | 已训练的检查点和仓库提供的媒体文件。 |
| 对照不同输入模态与题型 | [按模态与题型查看 39 条训练样例](multimodal-current-io-examples.md) | Qwen 文本、图像和视频，以及 Gemma 音频。 |
| 浏览训练任务 | [按任务查看 192 条训练样例](multimodal-current-examples.md) | 64 个模态与任务组合的来源、媒体与完整 JSON。 |
| 启动四卡训练或查看已有训练 | [两阶段训练](multimodal.md#reproduce) · [读日志与续训](multimodal.md#resume) · [SwanLab 实时曲线](multimodal.md#swanlab) | 原始 Qwen3.5-4B、训练语料和可用 GPU。查看已有训练时使用对应日志。 |
| 解释指标、比较检查点 | [评测与校准](multimodal.md#evaluate) · [同集结果](multimodal-current.md#matched-development) | 相同的分片、样本范围和指标定义。 |
| 合并 LoRA、转 GGUF、选择量化版本 | [导出与部署](multimodal-release.md) | 本地训练检查点或已发布权重。 |

## 在哪里查看

在 VS Code 中打开本页的 Markdown 预览，可以点击表格中的小节链接。查看架构图或训练图时，点击图片本身可打开 SVG，图下也提供 PNG。执行代码块时，以包含 `laya_multimodal/` 和 `pyproject.toml` 的仓库根目录作为工作目录。

喜欢用浏览器阅读时，可在安装文档依赖后从仓库根目录启动预览。已有 `zensical` 的环境可直接执行第二条命令。

```bash
python -m pip install -r requirements-docs.txt
python scripts/docs_site.py serve --dev-addr 127.0.0.1:8001
```

打开浏览器中的教程首页，从侧栏进入架构、样例、训练评测或导出章节。[本地教程预览](http://127.0.0.1:8001/zh-CN/project-readme/)

编辑 `docs/` 或 `docs_zh/` 后，重新启动预览以加载更新。

## 先辨认本地文件的用途

| 路径 | 用途 |
| --- | --- |
| `docs/project-readme/assets/` | 教程图、真实样例索引、处理器形状记录、两阶段配置和 CPU 演示。 |
| `multimodal-data/qwen/` | 本地数据集，训练读取 `native/`，评测读取 `evaluation/manifest.json` |
| `configs/head.json`、`configs/train.json` | 预热和联合微调配方 |
| `models/pretrained/Qwen3.5-4B/` | 从头训练时的原始基座。 |
| `multimodal-runs/example/` | 示例运行的日志、检查点和优化器快照 |

在其他机器上复现训练时，将命令中的数据路径改为本地的 JSONL 分片及媒体目录。通过公开链接下载的正式权重可直接推理。 [训练检查点与发布模型](multimodal-release.md)
