# laya-multimodal 文档

[English](../docs/index.md) · **简体中文**

laya-multimodal 在本地运行 System 1 决策模型。请求包含输入 `state` 和一组有 ID 的问题，
响应按相同 ID 返回结构化答案。模型通过决策头或单框定位头读取隐藏状态，生成的答案 token 数为 0。
[决策原语与置信度](questions-and-answers.md)

## 从仓库根目录开始

使用已发布的 Qwen3.5-4B v1 检查点运行 Python 示例，先处理文本，再在附带的照片上做决策和
单框定位。实测样例提供原始请求、媒体和 CPU 推理响应。处理音频波形时，使用具备音频能力的
Gemma 4 检查点。[本地推理快速入门](multimodal.md) · [复现实测推理](project-readme/recorded-inference.md)

## 按任务查阅

| 任务 | 推荐入口 |
| --- | --- |
| 编写问题或绘制预测框 | [决策原语](questions-and-answers.md) · [单框定位](grounding.md) |
| 准备 JSONL、训练或续训 | [联合训练](finetune.md) · [复现 v6 实验](project-readme/index.md) |
| 比较检查点或测量延迟 | [模型评测](benchmarks.md) · [文本决策评测](evals.md) |
| 通过 HTTP 调用本地模型 | [HTTP 入门与请求格式](http-api.md) · [Python 和 TypeScript 客户端](multimodal-clients.md) |
| 部署检查点 | [Docker](docker.md) · [用 llama.cpp-jev 运行 GGUF](multimodal-release.md) · [检查点完整性](security.md) |
| 接入应用流程 | [决策工作流](use-cases.md) · [路由](routing.md) · [预测钩子](hooks/index.md) |
| 查询命令或函数签名 | [CLI 与 MCP](cli-mcp.md) · [Python API](reference/index.md) |

v6 案例从单条训练记录讲起，沿处理器、基座模型、模型头和损失函数解释数据流。流程图标出张量维度，
评测结果注明所用检查点和数据划分。[模型架构](project-readme/architecture.md) · [训练方式](project-readme/training-method.md)
