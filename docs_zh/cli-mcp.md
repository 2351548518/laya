# CLI 与 MCP

[English](../docs/cli-mcp.md) · **简体中文**

将 `LAYA_MULTIMODAL_MODEL` 指向训练好的原生检查点目录，CLI 和 MCP 都可以加载它。
项目的安装脚本默认下载合并后的 Qwen3.5 模型。
[本机安装](https://github.com/2351548518/laya/blob/main/LOCAL_SETUP.md)

```bash
laya-multimodal --preset triage --json "I was charged twice."
laya-multimodal --json --explain "请帮我退款"
laya-multimodal --multimodal models/jev-multimodal-qwen3.5-4b --help
laya-multimodal train --help
laya-multimodal eval --help
```

用 `--questions` 读取 JSON 题目定义，用 `--image`、`--audio` 或 `--video` 传入本地文件。
用 `--max-len` 设置单个请求的 token 预算。
[原生输入](multimodal.md) · [微调](finetune.md#run-the-joint-trainer) · [评测](evals.md)

<a name="mcp-server"></a>

## MCP 服务

为本地推理安装 `.[multimodal,mcp]`，在 MCP 客户端中以 stdio 方式启动
`laya-multimodal-mcp-server`。通过该进程的环境变量选择检查点与设备。

```bash
LAYA_MULTIMODAL_MODEL=/path/to/checkpoint LAYA_DEVICE=cpu laya-multimodal-mcp-server
```

设置 `LAYA_BASE_URL=http://127.0.0.1:8000` 后，MCP 进程把推理请求发给本机 Laya HTTP 服务，
由该服务加载模型。访问 `127.0.0.1`、`localhost` 或 `[::1]` 时直接连接。访问其他服务器时，
根据 `HTTP_PROXY`、`HTTPS_PROXY` 和 `NO_PROXY` 等环境变量决定是否通过代理。服务启用 Bearer
认证时，填写无需重定向的服务地址并设置 `LAYA_API_KEY`。
[HTTP API](http-api.md)

`LAYA_REMOTE_TIMEOUT` 设置单次 HTTP 调用的超时秒数，默认 300 秒。
`LAYA_USER_AGENT` 可覆盖默认的 `laya-multimodal/<version>` 客户端标识。

远程模式下，`laya_route` 仍由 MCP 进程本地计算。两端应使用一致的模型注册表和默认检查点，
实际预测由 HTTP 服务自行选择模型。`laya_predict_batch` 逐项发送请求，每项可携带独立的问题
和推理参数。候选缩减、分组淘汰和滑窗预测需要兼容的本地后端。音频和视频通过 HTTP 媒体扩展提交。
[批量与媒体请求](http-api.md#batch-and-media-requests)

`LAYA_EXTRA_MODELS` 使用与 HTTP 服务相同的检查点注册格式。`LAYA_PRELOAD=0`
将加载时机延迟到第一次预测。原生请求以 `max_len` 控制 token 预算。`head_max_len`
用于支持独立候选项预算的后端。

| 工具 | 返回 | 参数 |
| --- | --- | --- |
| `laya_status` | 已加载检查点与运行设备 | 无 |
| `laya_route` | 检查点路由结果 | `state`、`questions`、`model`、`task`、`lang`、`lang_guess`、`explain` |
| `laya_predict` | 类型化决策 | `state`、`questions`、`model`、`task`、`lang`、`lang_guess`、`max_len`、`head_max_len`、`min_confidence` |
| `laya_predict_batch` | 按请求顺序返回的答案 | `requests` 中的 `{state, questions, model?, task?, lang?, lang_guess?, max_len?, head_max_len?}`，以及 `batch_size`、`hooks_timeout`、`min_confidence`、`sort_by_length` |
| `laya_route_batch` | 按请求顺序返回的路由 | `requests` 中的 `{state, questions, model?, task?, lang?, lang_guess?}`，以及 `hooks_timeout`、`explain` |
| `laya_shortlist` | 缩小候选集合后的决策 | `state`、`questions`、`model`、`k`、`task`、`lang`、`lang_guess`、`max_len`、`head_max_len`、`min_confidence` |
| `laya_tournament` | 分组淘汰后的决策 | `state`、`questions`、`model`、`group_size`、`task`、`lang`、`lang_guess`、`max_len`、`head_max_len`、`min_confidence` |
| `laya_preset` | 用内置题目集所得的答案 | `preset`、`state`、`task`、`lang`、`lang_guess`、`max_len`、`head_max_len`、`min_confidence` |
| `laya_decide` | 按决策 schema 返回的值 | `state`、`schema`、`model`、`min_confidence` |
| `laya_predict_long` | 兼容后端上的滑窗决策 | `state`、`questions`、`model`、`window`、`stride`、`task`、`lang` |

候选缩减结果包含保留项标签 `labels`、筛选分数 `scores`、保留数 `k`、原始选项数
`n` 和是否保留全部选项的 `passthrough`。
