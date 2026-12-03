# 复现 v6 训练和评测

[English](../../docs/project-readme/multimodal.md) · **简体中文**

从仓库根目录执行 Shell 命令。已有本地 `.venv-mm` 时，可以先用 `source .venv-mm/bin/activate` 激活它。首次配置环境可在激活的 Python 虚拟环境中安装项目。视频需要系统里的 FFmpeg 和 ffprobe，HTTP 示例需要 `serve` 依赖。

```bash
python -m pip install -e '.[multimodal]'
python -c 'import torch, laya_multimodal; print(torch.__version__); print(laya_multimodal.__file__)'
```

第二条命令应打印 PyTorch 版本和当前仓库的 `laya_multimodal/__init__.py` 路径。首次阅读可以依次完成 CPU 演示、Python 推理和 HTTP 调用，理解数据格式后再展开四卡训练。 [教程首页](index.md) · [基座支持矩阵](../multimodal.md#backbones-and-input-types)
[可复跑的媒体与响应样例](recorded-inference.md)

<a name="cpu-walkthrough"></a>

## 在 CPU 上验证两个模型头

脚本生成合成隐藏状态，调用仓库中的候选评分头、单框定位头、损失函数和反向传播代码。

```bash
CUDA_VISIBLE_DEVICES='' python docs/project-readme/assets/walkthrough.py
```

读输出时先找以下字段。

| 字段 | 预期结果 | 含义 |
| --- | --- | --- |
| `heads.logits_shape` | `[3, 3]` | 三条决策请求，每条在批中补齐到三个候选。 |
| `heads.box_shape` | `[1, 1, 4]` | 一条定位请求、一个候选框、四个归一化坐标。 |
| `worked_calculations.choice_warmup_loss` | 约 `0.4267` | 软标签交叉熵与加权 Brier 损失之和。 |
| `worked_calculations.score_parts.ordinal_rps` | 约 `0.005` | 评分档位的累积概率误差。 |
| `worked_calculations.single_box_loss` | 约 `2.0132` | L1、GIoU 和定位质量项的加权和。 |

有本地 v6 数据时，再加一次 `--data`，核对两份附录的样例索引。输出中的 `verified_v6_examples` 应为 `{"io": 30, "tasks": 192}`。脚本按字节位置逐条读取，检查记录 ID、题型、标签和媒体引用。

```bash
CUDA_VISIBLE_DEVICES='' python docs/project-readme/assets/walkthrough.py \
  --data multimodal-data/open-jev-omni-qwen-filtered-v6/native
```

接下来挑一条图像样本，沿图确认每个维度来自哪里，再用三个数字例子复算损失。 [样本进入模型](multimodal-current.md#input-to-model) · [模型架构](architecture.md) · [损失计算](training-method.md#worked-losses)

## 训练前验证推理

<a name="python-inference"></a>

用已发布的 v1 检查点复跑保存的文本和图片请求。样例附带原图、预测框和完整响应。
[运行本地推理](../multimodal.md#local-prediction) · [实测请求与响应](recorded-inference.md)

<a name="systemone-http"></a>

验证服务时，对同一组问题发送本地 System One 请求。HTTP 指南提供启动命令、文本请求与命名图片上传示例。
[HTTP 快速入门](../http-api.md#start-the-service) · [单框响应](../http-api.md#image-assets-and-single-box-questions)

<a name="audio-and-video"></a>

Qwen3.5 读取采样后的画面。处理音频波形时，使用已训练且支持音频的 Gemma 检查点。实测样例注明各次
推理使用的检查点和预处理方式。[视频和音频样例](recorded-inference.md#video-decision) · [媒体请求](../multimodal-clients.md)

<a name="reproduce"></a>

## 复现 v6 两阶段训练

联合训练实现位于 `laya_multimodal/train.py`。仓库训练脚本和
`laya-multimodal train` 共用同一个命令入口。
[训练接口参考](../reference/train.md)

### 准备本地基座、数据和可用 GPU

```bash
base="$PWD/models/pretrained/Qwen3.5-4B"
data="$PWD/multimodal-data/open-jev-omni-qwen-filtered-v6/native"
recipes="$PWD/docs/project-readme/assets"
run="$PWD/multimodal-runs/qwen4b-v6-reproduction"

ls -lh "$base/config.json" "$data/"{warmup,train,dev,decision_dev,calibration}.jsonl
nvidia-smi
```

`warmup.jsonl` 有 30,720 条，用于训练两个头。`train.jsonl` 有 1,500,000 条，用于联合微调。`dev.jsonl` 和 `decision_dev.jsonl` 用于选模。概率校准留到训练完成后使用 `calibration.jsonl`。父目录的 `manifest.json` 保存分片哈希和数量。v6 的准入记录绑定原始 Qwen 处理器路径和 16,384 token 的预算，训练时还会检查实际处理长度。

把下面的 `training_devices` 换成这次复现可用的四张物理卡。v6 正式运行使用的是 2、3、4、5。第一次复现使用尚未占用的 `$run` 目录，续训沿用原目录。

```bash
training_devices=2,3,4,5  # Select four free physical GPUs.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$training_devices"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$run"
set -o pipefail
```

### 阶段 A：从原始 Qwen 初始化并预热头部

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module laya_multimodal.train --visual-only --require-original-base \
  --model "$base" --data "$data" --train-split warmup \
  --config "$recipes/head-config.json" --out "$run/head"
```

这一步从原始基座创建候选评分头和单框头，冻结骨干。全局 batch 为 64，共 480 次更新。开始时查看
`head/initialization.json`，其中 `original_base` 为 `true`，`world_size` 为 4。预热结束后，从
`head/training_report.json` 读取下一阶段的起点。实际运行选中的是 `head/best`。
[预热配置](../../docs/project-readme/assets/head-config.json) · [训练方式](training-method.md)

### 阶段 B：联合 LoRA 微调

在阶段 A 成功完成后运行。全局样本数除以 batch 后向上取整，计划共 23,438 步。四个 rank 负责同一个全局窗口，分别累积本卡微批的梯度。

```bash
warmup_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/head/training_report.json")
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module laya_multimodal.train --visual-only --qwen-training-delta \
  --model "$warmup_checkpoint" --data "$data" \
  --config "$recipes/sft-config.json" --out "$run/sft"
```

此阶段使用新优化器更新语言 LoRA、视觉 merger 和两个头。`sft/initialization.json` 记录预热检查点路径。
训练中通过 `checkpoint_latest.json` 查看恢复点。结束后 `sft/training_report.json` 的 `status` 为
`complete`，其中 `checkpoint` 指向选中的模型，`sft/last` 保存末步模型。
[SFT 配置](../../docs/project-readme/assets/sft-config.json) · [一次参数更新](training-method.md#optimizer-step) · [训练入口](../reference/train.md)

<a name="resume"></a>

## 查看进度与续训

要查看正式 v6 的进度，给 `active_run` 使用以下目录。查看你复现的运行时，将它替换为自己的输出目录。

```bash
active_run="$PWD/multimodal-runs/qwen4b-v6-fresh"
train_log="$active_run/sft/train.log"
test -f "$train_log" || train_log="$active_run/train.log"
rg '^(grounding|[^ ]+ TRAIN) step=' "$train_log" | tail -5
cat "$active_run/sft/checkpoint_latest.json"
```

训练器将事件追加到 `--out` 目录下的 `train.log`。已完成的 v6 运行保留了捕获的终端输出，
位置在运行根目录。下面两行来自四卡冒烟测试，时间戳采用 ISO 8601，包含本地时间及 UTC 偏移。

```text
2026-12-03T16:28:06+08:00 TRAIN step=3 loss=3.15271 elapsed=6.5s ranks=4
2026-12-03T16:28:07+08:00 DEV_START step=3 phase=final
```

- `step` 是已经完成的优化器更新。用 `step / 23438` 得到本轮 SFT 进度。如果只想估算剩余时间，用跨度较大的两行 `elapsed` 之差除以步数差，再乘以剩余步数。跨过开发集评测和保存的窗口会把这些耗时计入估算。
- `loss` 是当前全局窗口的平均训练损失。样本的任务、长度和难度会影响单步数值，趋势可用一段窗口的平均值看。
- `DEV` 以 JSON 记录开发集指标，`EVAL` 显示当前进程的决策评测进度。SFT 每 500 步评测，检查 `decisions.overall.accuracy`、`decisions.by_modality` 和 `acc_iou50`。定位与决策同时用于选模。
- 优化器快照每 250 步保存，在开发集评测和最终步也会保存。最新指针给出可恢复的步数，期间已写到日志的步数可能更多。

查看最后一次开发集评测可只打印主要字段。

```bash
python - "$train_log" <<'PY'
import json
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text()
records = re.findall(r"^(?:GROUNDING DEV|(\d{4}-\S+) DEV) (\{.*\})$", text, re.MULTILINE)
if not records:
    print("当前运行还没有开发集评测记录。")
else:
    timestamp, payload = records[-1]
    metrics = json.loads(payload)
    if timestamp:
        print("时间", timestamp)
    print("步数", metrics["step"])
    print("决策准确率", metrics["decisions"]["overall"]["accuracy"])
    print("单框准确率（IoU ≥ 0.5）", metrics["acc_iou50"])
PY
```

继续已停止的训练时，沿用原运行的模型、数据、配置、设备数量和输出目录。以下命令恢复上面
`active_run` 指定的运行，从 `sft/initialization.json` 读取起始模型，并从快照恢复步数、训练权重、
优化器、采样顺序和随机状态。

```bash
resume_model=$(python -c 'import json, sys; print(json.load(sys.stdin)["model"])' \
  < "$active_run/sft/initialization.json")
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module laya_multimodal.train --visual-only --qwen-training-delta \
  --model "$resume_model" --data "$data" \
  --config "$recipes/sft-config.json" --out "$active_run/sft" \
  --resume "$active_run/sft"
```

开始后查看带时间戳的 `RESUME step=...` 记录。续训使用优化器快照，推理和导出使用训练报告选中的检查点或校准后的模型。
[检查点用途](multimodal-release.md) · [选模与同集结果](multimodal-current.md#matched-development)

<a name="swanlab"></a>

### 启动训练时直接记录到 SwanLab

在训练使用的 Python 环境安装 SwanLab 可选依赖，并在仓库根目录登录。`swanlab login --local` 将登录凭据
保存在当前项目目录。[SwanLab 账号设置](https://swanlab.cn/settings) · [登录命令](https://docs.swanlab.cn/en/api/cli-swanlab-login.html)

```bash
python -m pip install -e '.[multimodal,swanlab]'
swanlab login --local
```

启动任一阶段时，可追加 `--swanlab online --swanlab-project laya-multimodal-v6`。以下命令在预热结束后
启动带在线记录的阶段 B。继续已有训练时，把同样的参数追加到上方续训命令。`--swanlab-name` 可设置实验名称。

```bash
warmup_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/head/training_report.json")
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module laya_multimodal.train --visual-only --qwen-training-delta \
  --model "$warmup_checkpoint" --data "$data" \
  --config "$recipes/sft-config.json" --out "$run/sft" \
  --swanlab online --swanlab-project laya-multimodal-v6
```

在终端打印的 SwanLab 实验链接中打开面板。主进程按优化器步直接记录 `train/loss`、`train/gradient_norm`、实际窗口大小、步速和预计剩余时间。`lr` 区域显示实际使用的学习率。`dev` 区域记录初始及各轮开发集评测，包含模态和题型切片、单框 IoU 和选模分。`final` 单独显示训练结束后的评测。预热和 SFT 按输出目录分组，`--resume` 时在同组创建新的续训实验，曲线沿用原优化器步数。

本地实验数据写到输出目录下的 `swanlog/`。使用 `--swanlab local` 可在自己的机器上记录，再用 `swanlab watch "$run/sft/swanlog"` 打开。在线初始化遇到暂时的网络故障时使用离线记录，连接恢复后可通过 SwanLab 同步。 [本地面板](https://docs.swanlab.cn/en/api/cli-swanlab-watch.html) · [同步离线记录](https://docs.swanlab.cn/en/api/cli-swanlab-sync.html)

<a name="evaluate"></a>

## 评测并解读结果

终点开发集指标写到 `sft/train.log`，对应带时间戳且 `phase=final` 的 `DEV` 事件。
如果数据集版本提供 `evaluation/manifest.json`，SFT 选模后会在同一组 GPU 上加载保存的
检查点并评测。查看 `sft/evaluation/evaluation.log` 跟踪进度，从
`sft/evaluation/summary.json` 找到各分片报告。训练报告也会记录基准评测状态。

SFT 结束后，沿用复现训练时定义的 `data` 和 `run`，从训练报告读取选中的检查点。以下命令同时评测
决策开发集和包含 23,269 条记录的完整单框开发集。

```bash
selected_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/sft/training_report.json")
python scripts/multimodal/evaluate.py \
  --model "$selected_checkpoint" --device cpu \
  --decisions "$data/decision_dev.jsonl" --grounding "$data/dev.jsonl" \
  --max-len 16384 --max-micro-tokens 16384 --micro-batch 1 --grounding-micro-batch 4 \
  --out "$run/dev-metrics.json"
```

| 在 JSON 中查看 | 怎样理解 |
| --- | --- |
| `decisions.overall.accuracy` | 所有决策样本合并后计算的准确率。 |
| `decisions.by_modality` 和 `decisions.by_type` | 展开文本、图像、视频及各决策类型，结合各组样本数寻找短板。 |
| `grounding.single_n`、`grounding.miou`、`grounding.acc_iou50` | 正框数量、平均 IoU 与 IoU 至少达到 0.5 的比例。 |
| `harmonic_accuracy` | 全体决策准确率与单框 `acc_iou50` 的调和平均。SFT 在线选模的决策项用按模态宏平均。 |
| `datasets`、`max_len`、`video_audio` | 保存输入分片哈希和相关推理条件，便于同集横评。 |

决策准确率检查预测概率最大的选项是否属于目标分布的最高概率档。评分题额外查看 `score_mae`，它衡量预测等级期望与目标等级期望的差。比如预测分布 `[0.1, 0.5, 0.4]` 和目标 `[0, 0.6, 0.4]` 都以等级 1 为最高概率档，这一题在准确率中计为正确，期望分数分别为 `1.3` 和 `1.4`，这一题的绝对误差为 `0.1`。概率质量可结合 NLL、Brier 和 ECE 判断。 [评分损失例子](training-method.md#worked-losses)

在线选模的定位分片固定抽取 512 条。完整分片和抽样分片分别报告。若比较两个模型，把上述命令中的 `--model` 和 `--out` 换成另一个检查点及另一个报告路径，保持数据、采样范围、推理预算和聚合方法一致。v6 的冻结测试分片与来源记录在数据根目录的 `evaluation/manifest.json`。 [同集结果](multimodal-current.md#matched-development) · [基准评测](../benchmarks.md)

### 在独立分片上校准概率

```bash
python scripts/multimodal/calibrate.py \
  --model "$selected_checkpoint" \
  --calibration "$data/calibration.jsonl" --validation "$data/decision_dev.jsonl" \
  --out "$run/final" --device cpu
```

打开 `final/calibration_report.json`。先看 `accepted` 和 `failures`，再比较 `before` 与 `candidate` 的 NLL、ECE 和评分误差。报告里的 `candidate` 是候选校准方案，`accepted` 为 `false` 时输出模型保留原校准参数。有了可用的 `final` 检查点后，可导出或与相同分片上的未校准检查点比较。 [导出与部署](multimodal-release.md)

## 定位常见问题

| 看到的现象 | 从哪里查 |
| --- | --- |
| Python 找不到 `laya_multimodal`，或服务命令不可用 | 检查当前虚拟环境，用开头的导入命令定位项目路径。HTTP 需要 `serve` 依赖。 |
| LoRA 检查点无法加载基座 | 打开 `multimodal_config.json`，确认 `backbone` 所指本地基座仍可读。要移动模型，按发布教程导出完整权重。 |
| 图片请求返回 422 | 查看响应的 `detail`，核对图片请求头、`state` 中的引用、`assets` 的 `part`、multipart 字段名和图片大小。 |
| 视频打不开或时间点出乎预期 | 用 `ffprobe` 查看该文件。确认 Qwen 路径使用视觉视频，再根据响应里的 `frame_times` 查看采样位置。 |
| 训练报处理器或 token 预算不匹配 | 对照 v6 准入记录、基座处理器和配置的 `max_len`。复现时使用配套的训练数据和基座。 |
| 最后一条日志停留在评测附近 | 对照 `eval_every` 和 `checkpoint_every`，检查是否还在评测或保存，再结合训练进程与最新快照判断进度。 |

[图片契约](../http-api.md#image-assets-and-single-box-questions) · [复现准备](#reproduce) · [续训读法](#resume)
