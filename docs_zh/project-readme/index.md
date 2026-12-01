# 复现 v6 实验

[English](../../docs/project-readme/index.md) · **简体中文**

教程以 Qwen3.5-4B v6 实验为例，说明如何组织 150 万条训练记录、运行联合训练并选择检查点。
v6 数据包含文本、图片和视频帧。文本与视觉的实测推理使用已发布的 v1 检查点，音频实测使用
已训练的 Gemma 检查点。[实测请求与响应](recorded-inference.md)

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
| 对照数据集中的请求与监督标签 | [按模态与题型查看样本](multimodal-current-io-examples.md) | 对照 Choice、Noul、Score 和 Box 的输入与标签字段。 |
| 查看任务来源、原始记录及媒体 | [64 个模态与任务组合的 192 条完整记录](multimodal-current-examples.md) | 展开样例即可查看来源、图像或视频和完整 JSON。 |
| 启动四卡训练或查看已有训练 | [复现两阶段训练](multimodal.md#reproduce) · [读日志与续训](multimodal.md#resume) · [SwanLab 实时曲线](multimodal.md#swanlab) | 原始 Qwen3.5-4B、v6 数据和可用 GPU。查看已有训练时使用它的日志。 |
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
| `multimodal-data/open-jev-omni-qwen-filtered-v6/native/` | 本地 v6 的训练、预热、验证、校准 JSONL 和对应的媒体引用。 |
| `models/pretrained/Qwen3.5-4B/` | 从头训练时的原始基座。 |
| `multimodal-runs/qwen4b-v6-fresh/` | v6 本地训练的日志、配置、可推理检查点和优化器快照。 |

目前教程中的公开下载链接对应 v1 已发布权重，本地 v6 检查点的位置及用途列在发布章节。 [检查点与版本](multimodal-release.md)
