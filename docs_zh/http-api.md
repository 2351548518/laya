# HTTP API

[English](../docs/http-api.md) · **简体中文**

本地 HTTP 服务支持 TypeSafe System One 格式的文本与图像决策。内联音频和视频使用本地媒体扩展。
具体支持哪些输入取决于加载的检查点。[TypeSafe System One](https://docs.typesafe.ai/api/system-one) ·
[本地模型支持的输入](multimodal.md#backbones-and-input-types)

<a name="start-the-service"></a>

## 启动服务

在仓库根目录安装服务依赖，并指定已训练的原生检查点。下面以已发布的 Qwen3.5-4B 为例，
服务收到首个请求时在 CPU 上加载模型。

```bash
python -m pip install -e '.[multimodal,serve]'
LAYA_MULTIMODAL_MODEL="$PWD/models/jev-multimodal-qwen3.5-4b" \
LAYA_HOST=127.0.0.1 LAYA_DEVICE=cpu LAYA_PRELOAD=0 laya-multimodal-serve
```

在另一个终端发送请求。运行 `curl -fsS http://127.0.0.1:8000/health` 检查服务是否响应。
在 ASGI 服务中嵌入 FastAPI 应用时可调用 `create_app()`，也可用 `create_app(router)` 传入
已配置的路由器。[下载检查点](multimodal.md) · [使用 SDK](multimodal-clients.md)

Python 框架适配器共用发往 `POST /v1/systemone` 的客户端。`base_url` 接受服务根地址或完整接口地址。
客户端仅跟随协议、主机名和有效端口均与原请求一致的重定向。
[通过 HTTP 选择工具](tools.md#6-remote-http-mode-laya-multimodal-serve) · [MCP 客户端](cli-mcp.md#mcp-server)

<a name="endpoints"></a>

## 接口

| 接口 | 用途 |
| --- | --- |
| `POST /v1/systemone` | 以共享文本或命名 PNG/JPEG 资产为输入回答多道题，每道 Box 题返回一个框。 |
| `POST /v1/systemone/batch` | 本地批量扩展，对多个输入应用同一组问题。 |
| `POST /v1/multimodal` | 发送内联图片、音频或视频，可带上下文。 |
| `GET /v1/models` | 查看服务配置中的模型名称和别名。 |
| `GET /health` | 检查服务是否存活，获授权时可查看已加载检查点。 |
| `POST /v1/route` | 查看检查点路由结果。 |

### `POST /v1/systemone`

在 `model` 中填写公开模型名，所有问题共用输入 `state`。`questions` 的键是问题 ID，响应沿用
相同的键。要对多个独立输入应用同一组题，使用批量接口的 `states` 数组。

```bash
curl -fsS http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "jev-mm-latest",
  "state": "I was charged twice this month, I want my money back",
  "questions": {
    "queue":   {"type": "choice", "instructions": "Which team?",
                "criteria": {"billing": "billing and refunds", "tech": "login and app issues",
                             "other": "everything else"}},
    "urgency": {"type": "score", "instructions": "How quickly should the team respond?",
                "criteria": ["routine", "same-day response", "immediate intervention"]}
  }
}'
```

| 字段 | 必需 | 含义 |
| --- | --- | --- |
| `state` | 是 | 题目共用的文本、JSON 对象或数组 |
| `questions` | 是 | 以问题 ID 为键的非空映射，可包含 Choice、Noul、Score 和 Box。Box 需要上传图片。 |
| `model` | System One 请求必填 | `GET /v1/models` 返回的名称。`jev-mm-latest` 和 `jev-latest` 均选择服务的默认检查点。 |
| `assets` | 否 | 内联 PNG/JPEG 或 multipart 图片的引用映射 |
| `task` | 否 | 省略 `model` 时指定已注册名称 |
| `lang` | 否 | 后端使用的语言信息 |
| `lang_guess` | 否 | 路由诊断的语言提示 |
| `max_len` | 否 | 覆盖每个处理后提示的 token 上限，受 `LAYA_MAX_TOKEN_BUDGET` 约束。System One 的请求总量上限仍适用。 |
| `head_max_len` | 否 | 支持单独候选预算的后端使用。原生检查点使用 `max_len` |
| `min_confidence` | 否 | `[0, 1]` 的阈值，或按候选数桶的映射，例如 `{"choice:3-5": 0.9, "default": 0.4}` |

`model`、`task`、`lang`、`lang_guess`、`max_len`、`head_max_len` 和 `min_confidence` 用于
控制路由和推理。省略时沿用服务配置。预测钩子在服务进程中配置。在 HTTP 请求中发送 `hooks`、
`on_predict_start`、`on_predict_end`、`hooks_raise` 或 `hooks_timeout` 会返回 `422`。
System One 图片使用 `assets`，内联媒体文件使用 `/v1/multimodal`。

System One 校验接受 1–255 个 Choice 选项和 1–10 个有序 Score 等级。Noul 支持可选的
`true` 和 `false` 条件。Box 用 `instructions` 指定定位目标。指令和各项描述可以是字符串、
对象、数组或 `null`。省略指令或传 `null` 时使用该题型的默认指令。Score 等级描述为 `null`
时保留索引，`legend` 对应项为空字符串。本地文本扩展可以省略 `model` 以自动路由。本地 SDK
还可传入 Choice 标签数组、决策题的 `option_order` 或 Noul 的 `labels`。
[TypeSafe Advanced](https://docs.typesafe.ai/primitives/advanced) · [OpenAPI](https://api.typesafe.ai/openapi.json)

<a name="image-assets-and-single-box-questions"></a>

### 命名图像与单框

发送 `TypeSafe-Danger-Zone-Images: true`，把 PNG 或 JPEG 图片绑定到 `assets`。
在 `state`、`instructions` 或 `criteria` 的字符串值中引用名字。图像边长均须为
280–1,568 像素。数组中先列图片引用再放文本，可让原生提示按此顺序放入图像和文字。
每道 Box 题选择一张搜索图。状态中有多张图时，在指令中用反引号指定图片路径，例如
`frames[1].photo`。指令还可引用一张视觉示例图。搜索图不明确时返回错误，可以补充路径。
响应包含 0 到 1 的四条边坐标和定位质量。

下面上传随仓库提供的咖啡照片。`state.photo` 的字符串 `coffee-ref` 指向同名资产，
资产的 `part` 指定 multipart 的 `photo` 文件字段。
[请求 JSON](../docs/project-readme/assets/recorded-examples/systemone-box-request.json) ·
[原图与原生预测](grounding.md#prediction-contract)

```bash
samples=docs/project-readme/assets/recorded-examples
curl -fsS http://127.0.0.1:8000/v1/systemone \
  -H 'TypeSafe-Danger-Zone-Images: true' \
  -F "request=<$samples/systemone-box-request.json;type=application/json" \
  -F "photo=@$samples/coffee.png;type=image/png"
```

实测 HTTP 请求处理了 269 个输入 token，生成 token 数为零。这个结构化状态只包含一道 Box 题，
下面是响应的 `answers.target`。

```json
{
  "type": "box",
  "box": {
    "left": 0.28951215744018555,
    "top": 0.05619452893733978,
    "right": 0.6514711976051331,
    "bottom": 0.6091340780258179
  },
  "confidence": 0.8449451923370361
}
```

JSON 上传使用 `format` 和 `data_base64`。multipart 上传含 `part` 时，优先使用它指定的文件。
第一个 part 是 JSON 请求，后续文件按资产引用对应。单文件最大 16 MiB，上传总大小和展开后 RGB
缓冲均受 32 MiB 限制。检查点的 token 预算同时生效。
[TypeSafe 图像说明](https://docs.typesafe.ai/images) · [SDK 示例](multimodal-clients.md#system-one-image-assets)

<a name="response"></a>

### 响应

单条请求返回 `model`、`answers` 和 `usage`。下面是把 `jev-mm-latest` 指向
`jev-mm-qwen-4b` 时实测的账单文本响应。
[原始账单输入](../docs/project-readme/assets/recorded-examples/requests.json) ·
[完整 HTTP 实测响应](../docs/project-readme/assets/recorded-examples/responses.json)

在仓库根目录取出 `billing` 样例，加上服务模型别名，即可发送相同的输入。

```bash
python - <<'PY' | curl -fsS http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @-
import json
from pathlib import Path

samples = Path("docs/project-readme/assets/recorded-examples/requests.json")
case = json.loads(samples.read_text(encoding="utf-8"))["billing"]
print(json.dumps({"model": "jev-mm-latest", **case}))
PY
```

```json
{
  "model": "jev-mm-qwen-4b",
  "answers": {
    "route": {
      "type": "choice",
      "choice": "billing",
      "confidence": 0.999,
      "probabilities": {
        "billing": 0.9995,
        "technical": 0.0005
      }
    },
    "refund": {
      "type": "noul",
      "noul": 0.9975
    },
    "urgency": {
      "type": "score",
      "score": 0.7404999999999999,
      "confidence": 0.0,
      "probabilities": {
        "0": 0.444,
        "1": 0.3715,
        "2": 0.1845
      },
      "legend": {
        "0": "routine",
        "1": "time-sensitive",
        "2": "critical"
      }
    }
  },
  "usage": {
    "input_tokens": 255,
    "output_tokens": 0
  }
}
```

答案使用原题目 ID。`choice` 给出选项和分布，`score` 给出期望档位和含义映射，
`noul` 是肯定概率，`box` 给出归一化框与定位质量。单条 System One 请求指定公开模型名称时，
`choice` 和 `score` 的概率会重新归一化，小数位数可能超过四位。原生和扩展响应逐项四舍五入至四位小数。
`input_tokens` 汇总实际准备的提示长度，`output_tokens` 为 0。扩展响应的
`usage.forward_passes` 统计当前状态参与的骨干前向次数，`routing` 记录实际回答的检查点。
[概率精度](questions-and-answers.md#probability-precision)

启用 `min_confidence` 后，扩展字段包括 `gate`、`abstention_threshold`，
`abstention` 为 `passed`、`abstained` 或 `unevaluated`。低于阈值的答案保留原值并
标记 `low_confidence: true`。

<a name="confidence-three-numbers-not-interchangeable"></a>
<a name="confidence-fields"></a>

### 置信度字段

| 字段 | 含义 |
| --- | --- |
| 扩展响应的 `answer_confidence` | 最大候选概率，Score 也按此计算。决策阈值与 ECE 使用这个值。 |
| 扩展响应的 `confidence` | Choice 和 Score 为基于归一化熵的集中度，Noul 为条件成立与不成立概率中的较大值。 |
| System One 的 `confidence` 或扩展响应的 `x_jev_confidence` | 按 TypeSafe 语义计算的 Choice 和 Score 置信度。 |
| Box 的 `confidence` | 定位质量分或校准后的 IoU ≥ 0.5 概率。 |

对于有 `k` 个选项的 Choice，置信度为 `(p_max − 1/k) / (1 − 1/k)`。Score 先求各等级到
最可能等级的概率加权距离，用均匀分布到其中心的平均距离归一化，再用 1 减去该值。实现会将
结果的下限限制为 0，单等级时返回 1。

进程内可用 `laya_multimodal.jev_confidence(answer)` 读取舍入前的值。验证阈值时，应采用业务实际
读取的字段和检查点。[本地置信度字段](questions-and-answers.md#reading-confidence) · [校准](benchmarks.md#calibrate-confidence)

<a name="strict-jev-contract-laya_jev_strict"></a>

### System One 响应字段

默认单条请求返回 `model`、`answers` 和 `usage`。`usage` 包含 `input_tokens` 和 `output_tokens`。

- `choice` 保留 `type`、`choice`、`probabilities`、`confidence`。
- `score` 保留 `type`、`score`、`probabilities`、`confidence`、`legend`。
- `noul` 保留 `type`、`noul`。
- `box` 保留 `type`、`box`、`confidence`。

单条请求的字段投影使用 TypeSafe 语义的 Choice 和 Score 置信度。System One 请求还会归一化
候选概率，并用同一分布计算期望等级 `score`。`legend` 保留结构化描述和图片引用。对自动路由的
本地文本请求，可用 `LAYA_JEV_STRICT=0` 在响应中获取路由和截断信息。指定公开模型名或使用
TypeSafe 图片或上下文头的请求仍返回 System One 格式。批量接口默认返回扩展字段，启用严格
字段投影时继续使用批量接口的置信度语义。

成功响应带 `Server-Timing: inference;dur=<ms>` 和 `X-Inference-Time-Ms`。

<a name="large-choices-with-laya_tournament_group"></a>

### 大候选集的分组淘汰

`LAYA_TOURNAMENT_GROUP` 接收 2 到 100 的分组大小，每轮胜者进入下一轮。扩展响应有
`x_tournament.finalists` 和 `x_tournament.rounds`，已淘汰候选概率为 0。批量中分别对每条
状态执行，累计各轮 token。若淘汰流程需要移除调用方给出的顺序，返回 `option_order_dropped`。
[分组评测](evals.md#attributing-tournament-errors)

### `GET /v1/models`

服务配置了 `LAYA_API_KEY` 时，使用与推理相同的 Bearer 密钥。响应的 `models` 为每个
已部署名称返回 `name`、`description` 和部署发布日期 `release_date`。默认名称为
`jev-mm-qwen-4b`，公开别名 `jev-mm-latest` 指向部署的默认模型。已有 TypeSafe 客户端接入
本地服务时可以沿用 `jev-latest`。`POST /v1/systemone` 响应中的 `model` 给出实际处理请求的模型名。

下载正式 Qwen 检查点后，设置 `LAYA_SERVE_CONFIG=configs/serve.json`，以 `jev-mm-qwen-4b` 提供服务。
需要处理音频时，把具备音频能力且已训练的 Gemma 检查点加入 `models`，并填写它的实际目录。

```json
{
  "default": "jev-mm-qwen-4b",
  "models": {
    "jev-mm-qwen-4b": "models/jev-multimodal-qwen3.5-4b",
    "jev-mm-gemma-e2b": "/path/to/trained-gemma-checkpoint"
  }
}
```

检查点来源可填写 Hub ID、绝对路径或相对于服务工作目录的路径。直接启动服务时默认预加载 Qwen。
用 `LAYA_MODELS` 指定预加载的检查点，或用 `LAYA_PRELOAD=0` 在收到请求时再加载。
省略服务配置时，可用 `LAYA_MULTIMODAL_MODEL`
选择单个检查点。音频请求在 `/v1/multimodal` 中指定 `"model": "jev-mm-gemma-e2b"`。
[TypeSafe 模型列表](https://docs.typesafe.ai/models#listing-models)

### `GET /health`

存活检查在推理时仍可访问。配置 Bearer 密钥时，未认证的探针收到 200 与 `{"status": "ok"}`，
通过认证可读到完整信息。未配置认证时，所有调用者都可读到下面的结构。

```json
{"status": "ok", "loaded": ["multimodal"], "revisions": {"multimodal": "..."},
 "device": "cuda", "device_is_preference": false,
 "checkpoint_devices": {"multimodal": "cuda"},
 "cpu_fallbacks": {"multimodal": {"count": 0, "last_reason": null}}}
```

每次探测只读取一次常驻检查点列表。即使读取详情期间模型发生变化，`revisions`、
`checkpoint_devices` 和 `cpu_fallbacks` 中的检查点名仍来自这份列表。

- `status` 值为 `ok` 时表示进程能应答。
- `loaded` 列出常驻检查点，惰性加载前或空闲卸载后可为空。
- `revisions` 对应每个常驻检查点的修订号。
- `device` 返回常驻检查点的实际设备，未加载时返回配置偏好。
- `device_is_preference` 为 `true` 表示当前返回的是设备偏好。
- `checkpoint_devices` 按模型名给出实际设备。顶层 `device` 使用列表中的第一个可用值。
- `cpu_fallbacks` 是后端的回退次数和最后原因。原生多模态后端报告 0 与 `null`。

空闲卸载开启时，详情还包含 `idle_unload_seconds` 与 `idle_seconds`。健康检查和路由快照
都不会重新开始推理空闲计时。

### `POST /v1/route`

查看服务器当前的检查点选择，无需执行模型前向或加载检查点。

```bash
curl -s localhost:8000/v1/route -H 'content-type: application/json' -d '{
  "state": {"message": "Turn lights off"},
  "questions": {},
  "explain": true
}'
```

```json
{"model": "multimodal", "repo": "ZeeoRe/jev-multimodal-qwen3.5-4b",
 "reason": "default native checkpoint",
 "diagnostic": {"stage": "whole_state", "reason": "insufficient_words", "source": null}}
```

请求需要 `state`、`questions`，题目可以为空对象。可选 `model`、`task`、`lang`、
`lang_guess` 遵循预测接口的规则。`explain` 默认 `false`，显式提供时须为 JSON 布尔值。
路由接口拒绝 token 预算、置信度、批量控制和钩子参数，返回 `422`。这些控制有各自的预测接口
或部署配置。

默认返回 `model`、`repo` 与 `reason`。`explain: true` 还返回最终 `on_route`
结果的 `diagnostic`，其中 `stage`、`reason` 和 `source` 描述定位。没有诊断时为 `null`。
`source.path` 可能含调用方的字段名，路由理由可能包含请求值。应用按实际内容处理日志。
自定义路由器或钩子可改变选择。

认证、并发名额、读取期限和大小上限与预测接口共用。路由可能等待前序推理。路由快照反映执行时
的配置和钩子状态。对于不提供 `explain` 的自定义路由器，显式请求解释时返回 `422`。
预料外的服务错误写入日志并返回 `500`。

<a name="try-a-configuration-mismatch-locally"></a>

#### 核对客户端和服务器的配置

在仓库根目录执行离线示例。示例比较默认 `multimodal` 与自定义服务器的 `support` 路由，
也检查显式指定检查点的结果。

```bash
python -m pip install -e ".[serve]" httpx
python examples/http_route.py
```

<a name="batch-and-media-requests"></a>

## 批量与内联媒体

`POST /v1/systemone/batch` 接收 `states` 数组和共用的 `questions`，按输入顺序给出
`results`，并在 `total_usage` 汇总 token。设 `batch_size: 4` 可让 Qwen3.5 候选评分检查点
将多个文本状态合批执行。`POST /v1/multimodal` 接收一个媒体文件，
以 `{"base64": "..."}` 放在 `image`、`audio` 或 `video` 字段，可在 `state` 附加文本或 JSON 上下文。
2 MiB 的请求体上限包含 base64 数据。
通过 `model` 选择已部署模型，例如用 `jev-mm-gemma-e2b` 处理音频。命名 PNG 和 JPEG
图片资产使用 `POST /v1/systemone`。 [Python、TypeScript 与 curl 示例](multimodal-clients.md)

<a name="configuration"></a>

## 服务配置

| 环境变量 | 用途 | 默认值 |
| --- | --- | --- |
| `LAYA_HOST` | 监听地址 | `0.0.0.0` |
| `LAYA_PORT` | 监听端口 | `8000` |
| `LAYA_ROOT_PATH` | 反向代理公开的 URL 前缀 | 空 |
| `LAYA_DEVICE` | 检查点的 PyTorch 设备 | `auto` |
| `LAYA_MULTIMODAL_MODEL` | 未加载服务配置时使用的训练后目录或 Hub ID | 已发布的 Qwen3.5-4B |
| `LAYA_SERVE_CONFIG` | 将简短模型名映射到检查点的 JSON 文件 | 空 |
| `LAYA_PRELOAD` | 启动时加载检查点 | `1` |
| `LAYA_MODELS` | 逗号分隔的预加载模型名 | 已注册检查点。指定原生模型时为 `multimodal` |
| `LAYA_THREADS` | CPU 算子线程上限，按物理核心数配置 | PyTorch 默认 |
| `LAYA_IDLE_UNLOAD_SECONDS` | 空闲多少秒后卸载检查点，下次请求重新加载。0 关闭 | `0` |
| `LAYA_MAX_LOADED` | 同时常驻的检查点数，预加载可按所加载的数量提高此上限 | `2` |
| `LAYA_MAX_TOKEN_BUDGET` | 请求中 `max_len` 和 `head_max_len` 的上限。超过返回 `422` | `8192` |
| `LAYA_DEFAULT_MODEL` | 默认检查点名，`default` 解析为 `multimodal` | `multimodal` |
| `LAYA_EXTRA_MODELS` | 从名称到本地目录或 Hub ID 的 JSON 映射 | 空 |
| `LAYA_API_KEY` | 要求预测和路由带 `Authorization: Bearer <key>`，限制健康详情，并关闭 `/docs`、`/redoc` 和 `/openapi.json` | 空 |
| `LAYA_LOG_LEVEL` | Uvicorn 日志级别 | `info` |
| `LAYA_MAX_CONCURRENT` | 同时接入的请求数。System One 超额返回 `529`，其他接口返回 `503` | `16` |
| `LAYA_BODY_READ_TIMEOUT` | 读取请求体的秒数上限，超时返回 `408` 并释放请求名额 | `10` |
| `LAYA_MAX_BATCH_TOKENS` | `/v1/systemone/batch` 单次前向的 token 预算，大批次可拆成多次前向 | `131072` |
| `LAYA_JEV_STRICT` | `0` 为本地扩展文本响应。使用公开模型名或 TypeSafe 请求头时采用 System One 格式 | 单条 `1`，批量 `0` |
| `LAYA_TOURNAMENT_GROUP` | 本地文本和批量扩展的大候选集淘汰分组，有效范围 2–100 | `0` |

经反向代理公开 `/laya` 时，设 `LAYA_ROOT_PATH=/laya` 并让代理在转发前去掉该前缀。
应用内部仍接收 `/health`、`/v1/systemone` 等原始路径。为临时使用配置空闲卸载时，
推理结束会更新空闲计时，下一条请求承担重新加载耗时。释放检查点和设备缓存后，
进程分配器仍可能保留部分内存。 [Docker](docker.md)

<a name="limits"></a>

## 请求上限

| 项目 | 默认上限 |
| --- | --- |
| TypeSafe 请求体 | 压缩前后均为 32 MiB |
| 本地 JSON 扩展 | 2 MiB |
| 单张 System One 图像文件 | 16 MiB |
| 本地扩展的序列化文本状态 | 50,000 字符 |
| 本地扩展的单请求题目 | 64 |
| 每批状态 | 64 |
| 每道选择题候选 | TypeSafe 上限 255，受检查点读出头容量约束。本地文本扩展默认 100 |
| 每道评分题档位 | TypeSafe 10，本地文本扩展 32 |
| 本地扩展的全部答案选项 | 512 |
| 同时接入的请求 | `LAYA_MAX_CONCURRENT`，默认 16 |

TypeSafe 请求使用 UTF-8 JSON，支持一层 `gzip`、`x-gzip` 或 `zstd` 压缩。zstd 窗口
上限 8 MiB。状态、指令和条件支持有限数值和最多 64 层嵌套。

TypeSafe 的协议上限为每题 32,768 token、每次请求 65,536 token。本地按各题实际处理
的 token 计数。`TypeSafe-Danger-Zone-Long-Context: true` 将协议上限提高到 262,144，
并在显式配置时采用 `LAYA_MAX_TOKEN_BUDGET`。两种模式都受本地基座与部署预算约束。
超出预算返回 `400`，其中 `detail.type` 为 `max_tokens_exceeded`。
[TypeSafe 错误](https://docs.typesafe.ai/api/errors) · [TypeSafe 上下文](https://docs.typesafe.ai/models#context-length)

<a name="errors"></a>

## 错误

| 状态码 | 情况 |
| --- | --- |
| `400` | JSON 形状非法、缺少状态或题目、存在未配对的 Unicode 代理码位 |
| `401` | 服务启用认证，Bearer 密钥缺失或错误 |
| `408` | 请求体读取超时 |
| `413` | 超过服务的大小或记录数上限 |
| `415` | 请求使用了不受支持的压缩格式或多层压缩 |
| `422` | 题目、媒体或请求控制无效。TypeSafe 格式返回含 `loc`、`msg` 和 `type` 的错误列表 |
| `500` | 推理或路由异常，详情记入服务日志 |
| `503` | 本地扩展请求名额已满或原生媒体检查点未配置 |
| `529` | System One 请求名额已满，响应包含 `Retry-After` |

<a name="concurrency-model"></a>

## 并发

决策接口在读取请求体前检查接入名额。`LAYA_MAX_CONCURRENT` 限制同时接入的请求数。
`LAYA_BODY_READ_TIMEOUT` 控制请求体的读取时限，默认 10 秒。超时后服务返回 `408`
并释放该名额。

请求体读取完毕后才可进入推理队列。模型前向由单个工作线程执行，事件循环仍可响应健康检查。
客户端取消等待后，已开始的前向计算可以继续完成。
