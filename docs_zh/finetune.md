# 训练多模态决策模型

[English](../docs/finetune.md) · **简体中文**

使用 `laya-multimodal train` 在同一个基座模型上训练决策头和单框定位头。预热阶段冻结基座模型，
只拟合两个模型头。联合 LoRA 微调从选中的预热检查点开始，并重新初始化优化器。下文使用仓库的
入门配置。训练复现教程提供该次实验的具体数据和参数。[模型架构与训练目标](project-readme/training-method.md)

![正式模型训练时 先预热两个读出头，再用 LoRA 联合微调，最后用分开的决策与单框开发集选模。](../docs/project-readme/assets/training.png)

图中参数来自已归档的训练运行。下文的批次大小、评测间隔和学习率由 `configs/head.json` 和
`configs/train.json` 决定。

<a name="prepare-jsonl"></a>

## 准备 JSONL

联合训练要求每行一道题。按分组和媒体标识划分数据，把相互关联的记录放在同一数据划分中。
相对媒体路径从 JSONL 文件所在目录解析。

| 文件 | 用途 |
| --- | --- |
| `warmup.jsonl` | 预热模型头，可从训练集抽取。 |
| `train.jsonl` | 联合微调用的决策与单框样本。 |
| `dev.jsonl` | 单框定位开发集，用于选取检查点。 |
| `decision_dev.jsonl` | 决策开发集，用于选取检查点。 |
| `calibration.jsonl` | 用于拟合决策概率校准的独立标注数据。 |
| `test.jsonl` | 最终评测的留出集，可包含决策与单框样本。 |

处理后的文本或图片记录包含 System One 格式的 `request` 和同一行外层的监督标签。示例中的
`request.state` 引用 `scene` 资产，通过 `picture` part 对应到本地图片。问题和标注使用相同 ID `action`。

```json
{"id":"scene-1","group":"episode-1","request":{"model":"multimodal","state":["scene","Current scene"],"assets":{"scene":{"type":"image","part":"picture"}},"questions":{"action":{"type":"choice","instructions":"Choose the next action.","criteria":{"continue":"continue normally","inspect":"inspect the situation"}}}},"media_files":{"picture":"images/scene.jpg"},"expected":{"action":"inspect"}}
```

`multimodal` 是本地数据记录中的模型标记。发起 HTTP 请求时使用服务配置中的模型别名。
`expected` 接受 Choice 候选键、Noul 布尔标签、Score 的零基等级索引或 Box 标注。标注者提供的
概率分布写入 `gold[question_id].probabilities`。Box 标注使用归一化边界坐标，并将 `confidence`
设为 `null`。加载器也支持平铺字段的原生记录和问题内有 `label` 的 Kev 文本记录。音频和视频
在 `state` 中使用本地媒体字段。[带标注的样例](project-readme/multimodal-current-io-examples.md) ·
[单框标注格式](grounding.md#training-records)

安装 `.[multimodal]` 后，在仓库根目录运行转换脚本。将各输入路径替换为准备好的文件，输出到新目录。

```bash
data=multimodal-data/example/native
python scripts/multimodal/prepare_dataset.py --training \
  --split train=path/to/train.jsonl --split warmup=path/to/warmup.jsonl \
  --split dev=path/to/box-dev.jsonl --split decision_dev=path/to/decision-dev.jsonl \
  --split calibration=path/to/calibration.jsonl --split test=path/to/test.jsonl \
  --out "$data"
```

转换后的记录可用 `option_orders` 保存选项的呈现次序。Qwen 训练也可核对已有 `training_admission`
记录中的处理器和 `max_len`。音频、视频以及超过 10 个等级的 Score 使用原生记录格式。用
`prepare_systemone.py` 导出文本和图片请求，可通过 System One HTTP 评测。转换脚本输出各数据划分
以及评测用的清单。
[数据处理命令](https://github.com/2351548518/laya/tree/main/scripts/multimodal) ·
[公开数据集及来源记录](https://huggingface.co/datasets/ZeeoRe/open-jev-omni-public)

<a name="run-the-joint-trainer"></a>

## 运行两个训练阶段

在仓库根目录运行以下两条训练命令。第二阶段从训练报告读取选中的预热检查点。`base` 指向原始基座模型，
`data` 指向准备好的数据目录。

```bash
base=models/pretrained/Qwen3.5-4B
data=multimodal-data/example/native
run=multimodal-runs/example

hf download Qwen/Qwen3.5-4B --local-dir "$base"

laya-multimodal train --model "$base" --data "$data" --train-split warmup \
  --out "$run/head" --config configs/head.json \
  --visual-only --require-original-base --allow-unadmitted

warmup_checkpoint=$(python -c 'import json, sys; print(json.load(sys.stdin)["checkpoint"])' \
  < "$run/head/training_report.json")
laya-multimodal train --model "$warmup_checkpoint" --data "$data" \
  --out "$run/sft" --config configs/train.json --visual-only --allow-unadmitted
```

`--allow-unadmitted` 允许 Qwen 读取尚无处理器检查记录的本地 JSONL。训练仍会检查模态和上下文长度。
Qwen 使用 `--visual-only`。处理波形音频时，使用 Gemma 4 的训练配置。通过 `CUDA_VISIBLE_DEVICES`
选择显卡。四卡训练可把两条命令中的 `laya-multimodal train`
替换成 `torchrun --standalone --nproc_per_node=4 --module laya_multimodal.train`，
也可按训练教程的启动示例执行。 [两阶段训练示例](project-readme/multimodal.md#reproduce)

预热命令的 `--require-original-base` 会检查是否从原始基座模型初始化。另起一轮微调时，可以从
兼容的已训练检查点开始。只保存模型头或 LoRA 适配器的检查点仍引用原始基座权重。

<a name="targets-and-losses"></a>

## 训练目标与损失

咖啡杯样例提供人工标注的单框 JSONL 与原图。对这条记录运行转换器，查看
`grounding.boxes` 如何变成 `expected.target.box`，以及命名图片如何写入请求。
[原图、参考框与预测框](grounding.md#training-records)

```bash
samples=docs/project-readme/assets/recorded-examples
mkdir -p build
work=$(mktemp -d build/coffee-label.XXXXXX)
python scripts/multimodal/prepare_dataset.py --training \
  --split test="$samples/coffee-label.jsonl" --out "$work/native"
python -m json.tool "$work/native/test.jsonl"
```

转换结果通过 `media_files` 把 `request.assets` 的引用连接到本地图片。标注里的
`confidence` 为 null。几何损失使用人工标注的边界，质量损失使用模型当前预测与人工框的 IoU。

候选顺序为 `continue, inspect` 时，`expected` 硬标签 `"inspect"` 对应 `[0, 1]`。
`gold[question_id].probabilities` 中的 `{"continue": 0.2, "inspect": 0.8}` 按候选顺序转换为
`[0.2, 0.8]`，优先于 `expected`，为两项交叉熵提供权重。预热配方还加入 Brier 损失，并用
排序概率分数（RPS）监督有序评分。单框定位使用坐标 L1 和广义 IoU（GIoU），并用预测框与标注框
的 IoU 监督质量分数。
[损失计算示例](project-readme/training-method.md#worked-losses) · [单框标签](grounding.md#training-records)

<a name="batch-and-memory-settings"></a>

## 批次与显存设置

| 设置 | 作用 |
| --- | --- |
| `global_batch_size` | 所有 rank 每次优化更新的总样本数，入门配方为 64。 |
| `micro_batch`、`max_micro_tokens` | 组合兼容样本时限制样本数和补齐 token 数，入门配置为 4 和 16,384。 |
| `max_len` | 单条请求经处理后的上下文上限，包含媒体 token。入门配方为 16,384。 |
| `length_bucketing`、`balance_ranks` | 将长度相近的请求分组，平衡每个 rank 的已准入负载。 |
| `video_cache_dir`、`video_cache_size`、`prefetch_video` | 控制磁盘缓存、每个 rank 的内存缓存和 CPU 解码预取。 |
| `activation_offload_min_tokens` | 达到 token 门槛的微批将反向传播所需的激活保存到 CPU。 |
| `fused_adamw`、`--qwen-training-delta` | 支持时减少优化器或 Qwen 梯度的临时内存。 |
| `shuffle_options` | 重排允许换序的选择题，将目标对齐原候选键。 |
| `distributed_decision_eval` | 将决策评测分给训练 rank，汇总指标前恢复原顺序。 |

微批补齐后的 token 数等于其中最长输入的 token 数乘以样本数。例如，`max_micro_tokens` 设为 8,192 时，
两条各 4,000 token 的兼容样本可以合批。在同一微批预算下，若 `max_len` 为 16,384，
一条符合上下文限制的 12,000 token 样本会独立运行。
各 rank 的梯度在求和前，按每个微批占全局批次的样本比例加权。末批样本不足时，分母使用实际样本数。

Qwen LoRA 配置冻结视觉编码器，更新语言模型的 LoRA 适配器、视觉特征合并模块（visual merger）和
两个模型头。可配置梯度检查点、分组学习率以及预热后的余弦衰减。

将 `box_small_scale` 设为大于 1 的值，可以对框面积不足全图 2% 的目标尝试整图放大。完成前
三分之一的更新步后，训练器按种子选择约一半符合条件的 Box 样本进行放大。放大后继续使用原归一化
坐标。超出上下文预算时，处理器回退到常规图片输入。评测使用常规处理器设置。

<a name="resume-and-monitor"></a>

## 续训与监控

导出或最终评测时，从 `training_report.json` 的 `checkpoint` 字段读取选中的检查点。
有检查点满足选模条件时，该字段指向 `best/`，否则回退到 `initial/`。`after` 字段记录 `last/`
中末步模型的开发集指标。入门 LoRA 配置先检查性能退化限制，再按单框 Acc@IoU ≥ 0.5 和模态宏平均
决策准确率的调和平均值给合格检查点排序。将 `eval_every` 设为 0 会关闭周期评测，训练结束时仍会写入最终 `DEV` 事件。
[检查点选择与测试指标](benchmarks.md)

将 `checkpoint_every` 设为正整数可按优化器更新步数保存快照。两份入门配方沿用默认值 0，关闭快照保存。
启用后，`checkpoint_latest.json` 指向最新保存的快照。
续训使用 `--resume STAGE_DIRECTORY`，`--out` 仍指向该阶段原输出目录，并沿用原有模型、数据、配方、
显卡数和确定性设置。
快照恢复对应步数的优化器、抽样顺序和各 rank 的随机状态。需要对比续训与不中断的训练时，
在首次启动和续训时都传入 `--deterministic`，并沿用相同的显卡布局和软件版本。
[续训教程](project-readme/multimodal.md#resume)

安装 `.[multimodal,swanlab]` 后，用 `--swanlab local` 在 `OUT/swanlog` 记录日志，或在
登录后用 `--swanlab online --swanlab-project PROJECT` 在线记录。rank 0 上报优化器步数、
损失、梯度范数、学习率和开发指标。 [SwanLab](project-readme/multimodal.md#swanlab)

Python 调用使用 `laya_multimodal.train` 中的 `TrainingConfig` 和 `train_multimodal`。
回放使用与训练相同的分组键，排除与任一开发集分组重叠的记录。
命令行和 Python API 使用同一训练器。使用保存的检查点进行独立评测和校准。 [训练 API](reference/train.md)
