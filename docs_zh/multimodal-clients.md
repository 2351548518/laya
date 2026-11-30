# 从 Python 与 TypeScript 发送原生媒体

[English](../docs/multimodal-clients.md) · **简体中文**

启动加载了训练后检查点的 `laya-multimodal-serve`。Python 与 TypeScript SDK
通过 `POST /v1/multimodal` 发送文件字节，通过 `POST /v1/systemone` 发送命名图像资产。

<a name="start-the-service"></a>

## 启动服务

下载检查点后，在仓库根目录运行。 [检查点下载](multimodal-release.md)

```sh
python -m pip install -e '.[multimodal,serve]'
LAYA_HOST=127.0.0.1 LAYA_PRELOAD=0 \
  LAYA_MULTIMODAL_MODEL="$PWD/models/jev-multimodal-qwen3.5-4b" laya-multimodal-serve
```

`LAYA_PRELOAD=0` 让第一条请求触发加载。配置 `LAYA_API_KEY` 时，请把同一 Bearer 密钥设置为
SDK 的 `api_key` 或 `apiKey`。 [服务参数](http-api.md)

在 Windows PowerShell 中设置检查点路径后启动服务。

```powershell
$env:LAYA_MULTIMODAL_MODEL = "$PWD\models\jev-multimodal-qwen3.5-4b"
.\start.bat
```

启动器首次运行会使用 `.venv-mm` 并安装 CPU 版 PyTorch。创建环境前可用 `TORCH_INDEX_URL`
选择其他 wheel 索引。通过 `.\start.bat 8080` 可改变端口。

## Python

Python 和 TypeScript 示例从仓库根目录运行，使用附件中的咖啡照片。
[查看照片与预测框](grounding.md#prediction-contract)

在应用的环境中运行 `python -m pip install ./sdk/python`。

```python
from pathlib import Path
from laya_client import LayaClient

client = LayaClient(base_url="http://127.0.0.1:8000")
photo = Path("docs/project-readme/assets/recorded-examples/coffee.png")
prediction = client.predict_multimodal(
    {"target": {"type": "box", "instructions": "the white cup filled with coffee"}},
    image=photo.read_bytes(),
    state="Current tabletop",
)
target = prediction["answers"]["target"]
print(target["box"], target["confidence"])
```

## TypeScript

构建或安装 TypeScript 客户端。 [SDK 安装](https://github.com/2351548518/laya/tree/main/sdk/typescript)

```ts
import { readFile } from "node:fs/promises";
import { Laya } from "laya-client";

const client = new Laya({ baseURL: "http://127.0.0.1:8000" });
const file = "docs/project-readme/assets/recorded-examples/coffee.png";
const prediction = await client.predictMultimodal(
  { image: await readFile(file) },
  { target: { type: "box", instructions: "the white cup filled with coffee" } },
  { state: "Current tabletop" },
);
console.log(prediction.answers.target.box, prediction.answers.target.confidence);
```

每个请求只提交一个非空的 `image`、`audio` 或 `video` 文件。用 `state` 附带文本上下文。
SDK 会把媒体字节编码成 base64。浏览器 `File` 可用 `new Uint8Array(await file.arrayBuffer())`
转为 TypeScript 客户端接受的字节数组。

已发布的 Qwen3.5 模型支持图片和视频画面。音频要选择经过训练的 Gemma 4 E2B 检查点，再传音频
文件字节。服务器用 `ffmpeg` 解码视频，有 `ffprobe` 时优先用它读取元数据。整个 JSON 请求体上限为 2 MiB，
包含 base64 开销。较大的本地文件可以用进程内的 Python 接口。

接口支持 `choice`、`noul`、`score` 与 `box`。Box 题需要图像，返回归一化的
`left`、`top`、`right`、`bottom`。`confidence` 是否经过校准取决于检查点。
`usage.forward_passes` 记录实际前向次数。
纯文本可调用 SDK 的 `predict` 或 `predictBatch`／`predict_batch`。
[单框置信度](grounding.md#prediction-contract) · [进程内推理](multimodal.md#local-prediction)

<a name="system-one-image-assets"></a>

## System One 图像资产

两个 SDK 的图像资产方法都接受结构化 Box 指令，也可以省略指令。文本题需要省略指令时，
Python 指定 `model="jev-mm-latest"`，TypeScript 传入 `{ model: 'jev-mm-latest' }`。

在状态、题目指令或选项说明中引用命名图片时，使用 Python 的 `predict_image_assets` 或
TypeScript 的 `predictImageAssets`。两者都会附上 `TypeSafe-Danger-Zone-Images: true`，
并返回按题目 ID 索引的答案与 token 计数。PNG 或 JPEG 的每条边需在 280 到 1,568 像素之间。
沿用上面的 `client` 和照片路径。

```python
import base64

scene = base64.b64encode(photo.read_bytes()).decode("ascii")
prediction = client.predict_image_assets(
    {"photo": "coffee-ref"},
    {"target": {"type": "box", "instructions": "the white cup filled with coffee"}},
    {"coffee-ref": {"type": "image", "format": "png", "data_base64": scene}},
)
```

```ts
const scene = (await readFile(file)).toString("base64");
const result = await client.predictImageAssets(
  { photo: "coffee-ref" },
  { target: { type: "box", instructions: "the white cup filled with coffee" } },
  { "coffee-ref": { type: "image", format: "png", data_base64: scene } },
);
```

如果服务未提供定位质量，`box` 答案的 `confidence` 可为 `null`。
[System One HTTP 格式](http-api.md)

<a name="http-without-an-sdk"></a>

## 直接发送 HTTP 请求

向 `POST /v1/multimodal` 发送 JSON 对象。下面从仓库根目录读取随附 PNG，直接将文件字节
编码到 `image.base64`。 [查看输入和实测框](grounding.md#prediction-contract)

```sh
python - <<'PY' | curl -fsS http://127.0.0.1:8000/v1/multimodal \
  -H 'Content-Type: application/json' --data-binary @-
import base64
import json
from pathlib import Path

photo = Path("docs/project-readme/assets/recorded-examples/coffee.png")
print(json.dumps({
    "image": {"base64": base64.b64encode(photo.read_bytes()).decode("ascii")},
    "questions": {"target": {"type": "box", "instructions": "the white cup filled with coffee"}},
}))
PY
```

启用认证时带上 `Authorization: Bearer …`。文本决策向 `POST /v1/systemone` 发送 `state`
和 `questions`。 [HTTP API](http-api.md) · [C++、.NET、Go、Java、Rust 示例](https://github.com/2351548518/laya/tree/main/examples/clients)
