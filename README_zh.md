<h1 align="center">laya-multimodal</h1>

[English](README.md) · **简体中文**

<img src="assets/laya-multimodal-banner.svg" alt="laya-multimodal 读取文本、图片、视频和音频，作出本地 System 1 决策" width="100%">

laya-multimodal 是本地 System 1 决策模型运行时，可用于请求路由、动作选择、二元判断、等级评分和单框定位。
每道有 ID 的问题由训练后的模型头返回结构化答案，生成的答案 token 数为 0。

[安装](#安装) · [本地推理](#本地推理) · [模型架构](#模型架构) · [目录结构](#目录结构) · [训练](#训练) · [评测和测试](#评测和测试) · [部署](#部署)

[在线文档](https://2351548518.github.io/laya/zh-CN/) · [发布博客](https://2351548518.github.io/laya/blog/) · [仓库内文档](docs_zh/index.md)

| 决策原语 | 返回值 |
| --- | --- |
| `choice` | 选中的候选项及各候选项的概率 |
| `noul` | 条件成立的概率 |
| `score` | 有序等级上的概率分布，以及从 0 开始的等级索引的期望值 |
| `box` | 一个边界框，包含归一化的 `left`、`top`、`right`、`bottom` 坐标和定位置信度 |

| 基座 | 支持的输入 | 检查点 |
| --- | --- | --- |
| Qwen3.5-4B | 文本、图片、视频画面 | [合并后的原生检查点](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b) · [GGUF](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b-GGUF) |
| Gemma 4 E2B | 文本、图片、音频波形和可带音轨的视频 | 使用模型头已训练的本地 Gemma 4 检查点 |

## 安装

使用 Python 3.11 或更新版本。处理视频需要安装 `ffmpeg` 和 `ffprobe`。

```bash
git clone https://github.com/2351548518/laya.git laya-multimodal
cd laya-multimodal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[multimodal]'
```

Python 导入名为 `laya_multimodal`，终端命令为 `laya-multimodal`，包含 `train` 和
`eval` 子命令。在 Linux 和 Apple 芯片的 macOS 上，`./setup_laya.sh` 会创建 `.venv-mm` 并
下载合并后的检查点。已有检查点时可以传入 `--skip-models`。[本地安装指南](LOCAL_SETUP.md)

## 本地推理

先下载已发布的原生决策检查点。

```bash
hf download ZeeoRe/jev-multimodal-qwen3.5-4b --local-dir models/jev-multimodal-qwen3.5-4b
```

在仓库根目录运行。用同一个 Agent 做文本决策，并定位随仓库提供的照片中的咖啡杯。

```python
from laya_multimodal import MultimodalAgent

agent = MultimodalAgent("models/jev-multimodal-qwen3.5-4b", device="cpu")
result = agent.predict(
    "I was charged twice for the same invoice.",
    {"team": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {"billing": "invoices and refunds", "support": "product help"},
    }},
)
print(result["answers"]["team"])

location = agent.predict(
    image="docs/project-readme/assets/recorded-examples/coffee.png",
    questions={"target": {"type": "box", "instructions": "the white cup filled with coffee"}},
)
print(location["answers"]["target"]["box"])
```

使用 GPU 时可设为 `device="cuda:0"`。Qwen 可传入
`{"text": "Inspect the clip", "video": "clip.mp4", "video_audio": False}` 读取视频画面。
具备音频能力的 Gemma 检查点可接收 `audio="clip.wav"`，也可接收音频波形和 `sampling_rate`。
[输入格式和 token 预算](docs_zh/multimodal.md#local-prediction)

第一条命令查看路由结果。第二条命令使用指定的检查点进行决策。

```bash
laya-multimodal --explain --json "I was charged twice."
laya-multimodal --multimodal models/jev-multimodal-qwen3.5-4b \
  --preset triage --json "I was charged twice."
```

[实测请求、响应和图片](docs_zh/project-readme/recorded-inference.md) ·
[可运行示例](examples/README.md) · [Notebook](notebooks/laya_native_multimodal.ipynb)

## 模型架构

![状态和问题进入同一个多模态基座，按题型由候选打分头或单框定位头读取隐藏状态。](assets/model-architecture.zh.svg)

发布的 Qwen3.5-4B 检查点使用 v2 候选提示、候选评分头和 `single-v1`
单框定位头。每道题按题型使用其中一个模型头。`B` 是批次大小，`L` 是处理后的序列长度，
`H` 是基座模型的隐藏维度（Qwen3.5-4B 为 2,560），`K` 是候选项数。

1. `MultimodalAgent` 渲染问题并运行基座处理器。Qwen3.5 读取视频画面，具备音频能力且
   已训练的 Gemma 4 检查点也能处理音频波形。 [输入处理](laya_multimodal/models/multimodal.py)
2. `CandidateScorer` 比较最后一个有效 token 与选项标记处的隐藏状态。两路 256 维投影和带缩放的
   归一化点积为每个候选生成一个 logit。解码后回到原始选项顺序，`score` 使用从零开始的等级索引
   计算期望值。 [候选打分](laya_multimodal/models/readout.py)
3. `GroundingHead` 读取定位请求的最后一个有效 token 的隐藏状态，预测四个归一化坐标和定位置信度。原始置信度
   估计 IoU。已拟合 Box 校准时，置信度表示有标注目标的样本达到 IoU ≥ 0.5 的概率。
   [单框读出](laya_multimodal/models/grounding.py) · [置信度含义](docs_zh/grounding.md#prediction-contract)

详细架构图展示了图像 patch 与视频帧如何进入语言基座。
[架构图和张量维度](docs_zh/project-readme/architecture.md)

## 目录结构

```text
laya-multimodal/
├── laya_multimodal/          Python 软件包
│   ├── models/               原生推理、版本化提示词与任务头
│   ├── decisions/            问题定义、路由和 System One 请求校验
│   ├── data.py               JSONL 加载、监督标签与批次拼接
│   ├── train.py, training/   联合训练、配方、索引数据与快照
│   ├── evaluation/           预测指标与回归检查
│   ├── cli.py, serve.py      命令行与 HTTP 入口
│   └── integrations/, mcp/   框架适配和 MCP 工具
├── configs/                  头部预热、LoRA 和服务配置
├── scripts/multimodal/        数据转换、评测、校准与模型导出
├── benchmarks/, verify/      延迟基准与检查点冒烟测试
├── research/                 评测样例与实验记录
├── sdk/                      Python 和 TypeScript HTTP 客户端
├── examples/, notebooks/    可运行的推理示例与教程
├── docs/, docs_zh/, assets/   中英文指南与架构图
├── blog/                     中文发布文章与录制演示
├── docker/, compose*.yaml    容器部署及平台配置
└── tests/                    运行时、API、训练和打包检查
```

根目录下的 `models/` 存放本地权重，`multimodal-data/` 存放处理后的数据，
`multimodal-runs/` 存放检查点和训练报告，`_local/` 存放临时实验。
Git 忽略这四个本地目录。

## 训练

### 数据集目录

将 `dataset` 设为包含 `native/` 和 `evaluation/` 的数据集根目录。示例使用 `multimodal-data/qwen`，
可以是实际目录，也可以是指向本地数据集的符号链接。[准备自己的数据集](docs_zh/finetune.md#prepare-jsonl)

| 相对路径 | 内容 |
| --- | --- |
| `native/train.jsonl`、`native/warmup.jsonl` | 1,820,000 条训练记录，含 30,718 条预热样本 |
| `native/dev.jsonl` | 1,624 条决策题和 24,055 条定位题。两个阶段都用全部决策题和固定的 1,536 条定位题选模 |
| `native/calibration.jsonl` | 独立的 2,971 条决策校准记录 |
| `evaluation/manifest.json` | 按名称选择评测分片，默认 31 个，可选 1 个 |
| `media/`、`statistics/`、`provenance/` | 随包媒体、统计与核验记录。部分媒体位于共享的 `../media/` |

### 头部预热与 LoRA 微调

第一阶段冻结原始基座，训练候选打分头和单框定位头。第二阶段从选中的预热检查点出发，
重新建立优化器和 LoRA 适配器。Qwen 联合训练采用 E 方案，视觉编码器保持冻结。
语言适配器、视觉特征合并模块、决策头和定位头的峰值学习率分别为 `5e-5`、`2e-5`、`2e-4` 和 `1e-4`。
开发集评测和导出使用定位头的指数移动平均权重，衰减系数为 `0.99`。[学习率与 EMA](docs_zh/finetune.md#learning-rates)
联合目标包括决策监督损失、框坐标 L1 损失、GIoU 损失和质量损失。
[训练权重、批次维度和损失算例](docs_zh/project-readme/training-method.md) ·
[原始 JSONL 样例与媒体](docs_zh/project-readme/multimodal-current-examples.md) ·
[训练代码与 Python API](docs_zh/reference/train.md)

以下示例使用四张空闲 NVIDIA 显卡和上一步的数据。通过 `CUDA_VISIBLE_DEVICES`
选择四张卡，首次使用时下载原始 Qwen 基座。示例配置每次优化器更新在所有 rank 上合计处理最多 64 条记录。
单条请求的上限均为 16,384 token。预热微批最多合并 4 条，补齐预算为 16,384 token。
LoRA 微批最多合并 2 条，预算为 8,192 token。超过微批预算但符合单条上限的样本单独运行。
每个阶段把选中的检查点路径写入 `training_report.json`。

```bash
base=models/pretrained/Qwen3.5-4B
dataset=multimodal-data/qwen
data="$dataset/native"
run=multimodal-runs/example

hf download Qwen/Qwen3.5-4B --local-dir "$base"

torchrun --standalone --nproc_per_node=4 --module laya_multimodal.train \
  --model "$base" --data "$data" --train-split warmup --out "$run/head" \
  --config configs/head.json --visual-only --require-original-base

warmup_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/head/training_report.json")
torchrun --standalone --nproc_per_node=4 --module laya_multimodal.train \
  --model "$warmup_checkpoint" --data "$data" --out "$run/sft" \
  --config configs/train.json --visual-only
```

没有处理器准入记录的本地示例可使用 `--allow-unadmitted`。正式模型的训练配方使用经原始 Qwen 处理器
核验的训练行。训练包含音频的模型时，可使用具备音频能力的 Gemma 4 基座和对应数据集，
省略 `--visual-only`。[训练与续训](docs_zh/project-readme/multimodal.md)

用 `laya-multimodal train --help` 查看配置参数。LoRA 默认每 250 步保存续训快照，预热默认关闭快照。
续训时沿用原数据和配置并传入 `--resume`。更改优化器分组、EMA 或开发集后需新建实验。在阶段目录的 `train.log` 中查找含 `"phase": "final"` 的
`DEV` 事件，查看末步权重的开发集指标。`training_report.json` 中的 `steps` 是优化器更新总步数，
`selected_step` 是选中检查点对应的步数。

训练 `train` 分片时，训练器会读取数据集提供的 `evaluation/manifest.json`，用选中的检查点运行默认分片。
可用 `evaluate.py --suite 分片名` 单独运行[可选诊断](docs_zh/benchmarks.md#suite-selection)。
用 `--evaluation-manifest` 指定其他清单，或用 `--skip-evaluation` 在最后一次开发集评测后结束运行。基准日志与 JSON
报告保存在运行目录的 `evaluation/` 下。 [全量评测与单独重跑](scripts/multimodal/README.md#prepare-and-evaluate-local-splits)

安装 `.[multimodal,swanlab]` 后，
训练可通过 `--swanlab local` 记录本地指标，或在登录 SwanLab 后用
`--swanlab online --swanlab-project PROJECT` 在网页查看。
[详细训练指南](docs_zh/finetune.md)

## 评测和测试

沿用上面的 `dataset` 和 `run`，在 RefCOCO 验证集上复测选中的检查点。评测器先校验分片摘要，再输出单独的 JSON 报告。

```bash
checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/sft/training_report.json")
python scripts/multimodal/evaluate.py --model "$checkpoint" \
  --suite-manifest "$dataset/evaluation/manifest.json" --suite refcoco_val \
  --device cuda:0 --out "$run/refcoco_val.json"
```

决策报告包括按输入模态和题型的准确率、NLL、Brier 和 ECE，评分题还报告等级误差。
定位报告包括平均 IoU 和 IoU ≥ 0.5 的命中率。比较检查点时使用相同标注样本和输入预算，
概率校准在独立校准数据上完成。离线报告的 `harmonic_accuracy` 对总体决策准确率与
单框 Acc@IoU≥0.5 取调和平均，SFT 选模则先按模态等权平均决策准确率，再计算调和分数。
[评测口径与发布指标](BENCHMARKS.md) · [文本评测和基线比较](docs_zh/evals.md)

延迟基准在固定请求集上记录首次调用延迟、中位数和 P95。冒烟测试核对本地检查点的答案格式和
token 统计。[延迟基准命令](benchmarks/README.md) · [冒烟测试](verify/README.md)

在仓库根目录运行代码检查。

```bash
python -m pip install -e '.[multimodal,serve,mcp,langchain]' pytest httpx ruff
ruff check laya_multimodal/ --select=E9,F63,F7,F82,F401,F811 --line-length=120
python -m compileall -q laya_multimodal/ tests/
python scripts/test_suites.py
python -m pytest -q tests/test_evals.py tests/test_evals_shortlist.py
```

[贡献流程与文档检查](CONTRIBUTING.md)

## 部署

### 本地 HTTP 服务

安装服务依赖并启动本地检查点。

```bash
python -m pip install -e '.[multimodal,serve]'
export LAYA_MULTIMODAL_MODEL="$PWD/models/jev-multimodal-qwen3.5-4b"
LAYA_HOST=127.0.0.1 LAYA_DEVICE=cpu LAYA_PRELOAD=0 laya-multimodal-serve
```

在另一个终端检查服务状态并发送一条文本请求。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @examples/docker/request.json
```

| 接口 | 用途 |
| --- | --- |
| `GET /v1/models` | 列出已部署模型名和默认别名 |
| `POST /v1/systemone` | 文本决策、含命名 PNG 或 JPEG 的决策与单框定位 |
| `POST /v1/systemone/batch` | 多条状态共享问题的批量预测 |
| `POST /v1/multimodal` | 传入一份图片、音频或视频，可附加文本上下文 |
| `POST /v1/route` | 查看检查点路由 |
| `GET /health` | 检查服务存活状态 |

用 `jev-mm-latest` 选择默认检查点，TypeSafe 客户端也可使用 `jev-latest`。
设置 `LAYA_SERVE_CONFIG=configs/serve.json` 后，服务以 `jev-mm-qwen-4b` 加载上文下载的 Qwen 检查点。
需要部署其他模型时，在配置中加入模型别名及对应的训练检查点路径。
命名图片使用 System One 资产格式及 `TypeSafe-Danger-Zone-Images: true` 请求头。
设置 `LAYA_API_KEY` 可启用 Bearer 认证。
Python 和 TypeScript SDK 提供请求编码和响应校验。
如需接入 MCP，安装 `.[multimodal,mcp]` 并运行 `laya-multimodal-mcp-server`。
Windows 可用 `start.bat` 启动同一 HTTP 服务。
[HTTP 格式与限制](docs_zh/http-api.md) · [SDK 示例](docs_zh/multimodal-clients.md) · [MCP 设置](docs_zh/cli-mcp.md)

### Docker

将已有的合并检查点以只读方式挂载，容器使用离线加载。

```bash
export LAYA_MULTIMODAL_MODEL_DIR="$PWD/models/jev-multimodal-qwen3.5-4b"
docker compose -f compose.yaml -f compose.http.yaml -f compose.multimodal.yaml \
  up --build laya-multimodal-serve
```

基础配置使用 CPU 版 PyTorch。NVIDIA CUDA 可加 `-f compose.cuda.yaml`，DGX Spark
使用 `-f compose.spark.yaml`。通过 `LAYA_GPU_ID` 指定显卡，通过 `LAYA_PORT`
修改端口。一次性推理服务名为 `laya-multimodal`。
[平台与驱动要求](docs_zh/docker.md)

### GGUF 本地运行时

使用 llama.cpp-jev 加载语言 GGUF。处理画面时配套加载对应的 `mmproj`。发布说明提供已测运行时版本、
构建命令、具体文件配对和请求示例。

| 配置 | 总大小 | 决策准确率 | 单框 Acc@IoU ≥ 0.5 | 调和准确率 H |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M + Q8_0 视觉投影器 | 3.021 GiB | 81.10% | 88.30% | 84.55% |
| IQ2_XS + Q4_0 视觉投影器 | 1.844 GiB | 75.54% | 85.42% | 80.18% |

两组权重在同一份复核集上评测，覆盖 27 个分片、2,386 条记录。总大小包含语言权重和视觉投影器。
[模型文件、格式转换与运行时配置](docs_zh/multimodal-release.md)

## 致谢与许可证

本项目基于 [Convai Innovations 的 Laya](https://github.com/NandhaKishorM/laya)。
可选的本地 Vega 后端可通过 `vega` 扩展和 `laya_multimodal.load(vegaml=True)` 使用。
[From Laya to Vega](https://doi.org/10.20944/preprints202611.0781.v1)

源码使用 [Apache 2.0 许可证](LICENSE)。基座模型与数据集沿用各自的许可证。
