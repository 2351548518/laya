# 训练多模态决策模型

[English](../docs/finetune.md) · **简体中文**

两个阶段都调用 `laya-multimodal train`，在同一个基座模型上训练决策头和单框定位头。
头部预热冻结基座模型，只拟合两个模型头。联合 LoRA 微调加载预热选出的检查点，并重新初始化优化器。
下文的命令使用仓库的入门配置。[训练原理](project-readme/training-method.md)给出张量形状、
损失计算示例以及正式发布模型的实验配置。

训练命令使用仓库内的 `configs/head.json` 和 `configs/train.json`。

<a name="prepare-jsonl"></a>

## 准备 JSONL

联合训练要求每行一道题。按分组和媒体标识划分数据，把相互关联的记录放在同一数据划分中。
相对媒体路径从 JSONL 文件所在目录解析。

| 相对数据集根目录的路径 | 用途 |
| --- | --- |
| `native/train.jsonl` | 决策与单框联合训练，共 1,820,000 条 |
| `native/warmup.jsonl` | 预热两个模型头，30,718 条记录已计入训练集 |
| `native/dev.jsonl` | 决策与定位共用的开发集，训练时按[固定子集](#development-sampling)选模 |
| `native/calibration.jsonl` | 单独用于决策概率校准，共 2,971 条 |
| `evaluation/manifest.json` | [默认与可选分片](benchmarks.md#suite-selection)，直接引用开发集和校准集，无需复制 |
| `manifest.json` | `native_splits` 中的文件名相对 `native/` 解析。`evaluation.file` 相对数据集根目录解析 |

数据集在 `media/` 下按 `images/`、`videos/`、`development/` 和 `evaluation/` 组织媒体，
部分文件位于数据集上一级的共享 `media/`。移动数据时应一并检查共享文件。
`statistics/` 存放分布和长度统计，`provenance/` 存放核验与修订记录。
根清单的 `training_configs` 记录两份训练配置的仓库路径、提交号和 SHA-256。

处理后的文本或图片记录包含 System One 格式的 `request` 和同一行外层的监督标签。示例中的
`request.state` 引用 `scene` 资产，通过 `picture` part 对应到本地图片。问题和标注使用相同 ID `action`。

```json
{"id":"scene-1","group":"episode-1","request":{"model":"multimodal","state":["scene","Current scene"],"assets":{"scene":{"type":"image","part":"picture"}},"questions":{"action":{"type":"choice","instructions":"Choose the next action.","criteria":{"continue":"continue normally","inspect":"inspect the situation"}}}},"media_files":{"picture":"../media/images/scene.jpg"},"expected":{"action":"inspect"}}
```

`multimodal` 是本地数据记录中的模型标记。发起 HTTP 请求时使用服务配置中的模型别名。
`expected` 接受 Choice 候选键、Noul 布尔标签、Score 的零基等级索引或 Box 标注。标注者提供的
概率分布写入 `gold[question_id].probabilities`。Box 标注使用归一化边界坐标，并将 `confidence`
设为 `null`。加载器也支持平铺字段的原生记录和问题内有 `label` 的 Kev 文本记录。转换脚本将 `state`
中的本地音视频路径映射为 `request.audio` 和 `request.video` 中的文件引用。再次导出已有
`request` 的记录时，脚本会按新目录重算相对媒体路径，保留资源标识、候选顺序和模型名。
可用 `--model` 覆盖模型名。[带标注的样例](project-readme/multimodal-current-io-examples.md) ·
[单框标注格式](grounding.md#training-records)

安装 `.[multimodal]` 后，在仓库根目录运行转换脚本。将各输入路径替换为准备好的文件，输出到新目录。

```bash
dataset=multimodal-data/example
python scripts/multimodal/prepare_dataset.py \
  --split train=path/to/train.jsonl --split warmup=path/to/warmup.jsonl \
  --split dev=path/to/dev.jsonl \
  --split calibration=path/to/calibration.jsonl \
  --suite decision/test=path/to/test.jsonl --out "$dataset"
```

`--out` 指向新的数据集根目录。`--split` 自动校验每行一道题。`--suite 组名/分片名=文件`
允许一行多道决策题，示例生成 `evaluation/decision/test.jsonl`，评测时用 `--suite test`。
`--optional-suite` 添加默认跳过的分片。转换器生成数据文件及相应清单，沿用已有媒体文件。
统计、来源审计和处理器准入记录由数据准备方提供。已有数据集可跳过转换，将 `dataset` 设为数据集根目录，
例如 `dataset=multimodal-data/qwen`。若训练样本已有处理器准入记录，请在下面的两条命令中
去掉 `--allow-unadmitted`，让训练器检查每条样本的准入记录。
[数据处理命令](https://github.com/2351548518/laya/tree/main/scripts/multimodal) ·
[公开数据集及来源记录](https://huggingface.co/datasets/ZeeoRe/open-jev-omni-public)

<a name="run-the-joint-trainer"></a>

## 运行两个训练阶段

在仓库根目录运行以下两条训练命令。第二阶段从训练报告读取选中的预热检查点。`base` 指向原始基座模型，
`data` 指向准备好的数据目录。

```bash
base=models/pretrained/Qwen3.5-4B
data="$dataset/native"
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

`--allow-unadmitted` 允许训练样本缺少处理器检查记录。若样本带有该记录，训练器仍会核对它，
处理器也会检查每条输入的上下文长度。Qwen 需要 `--visual-only` 和相应的数据，视频记录须将
`request.video_audio` 显式设为 `false`。波形音频使用 Gemma 4。通过 `CUDA_VISIBLE_DEVICES`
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
python scripts/multimodal/prepare_dataset.py \
  --split dev="$samples/coffee-label.jsonl" --out "$work/coffee"
python -m json.tool "$work/coffee/native/dev.jsonl"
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
| `stratify_box_batches` | 按训练集中的比例将 Box 和小框样本分配到各步。 |
| `micro_batch`、`max_micro_tokens` | 组合兼容样本时限制样本数和补齐 token 数，预热为 4 条、16,384 token，LoRA 为 2 条、8,192 token。 |
| `max_len` | 单条请求经处理后的上下文上限，包含媒体 token。入门配方为 16,384。 |
| `length_bucketing`、`balance_ranks` | 按 token 数将决策请求分组，并在各 rank 间分配负载。如果批次中有样本缺少可靠的长度记录，则按样本顺序轮流分配给各 rank。 |
| `rank_assignment` | 启用 `balance_ranks` 且批次有 token 数估计时，`rotating` 按步轮换分片对应的 rank。默认是 `fixed`。 |
| `rank_metrics_every` | LoRA 每 100 步记录各 rank 的耗时与负载。预热时关闭（0）。 |
| `video_cache_dir`、`video_cache_size`、`prefetch_video` | 预热使用磁盘缓存。LoRA 开启视频预取，每个 rank 在内存中最多缓存 24 段视频，关闭磁盘缓存。 |
| `activation_offload_min_tokens` | LoRA 微批补齐后达到 4,096 token 时，将反向传播所需的激活保存到 CPU。 |
| `fused_adamw`、`--qwen-training-delta` | LoRA 开启融合版 AdamW。命令行选项单独控制本地 Qwen gated-delta scan。 |
| `shuffle_options` | 重排允许换序的选择题，将目标对齐原候选键。 |
| `distributed_decision_eval` | 在 `decision_eval_micro_batch=1` 时按 rank 分配决策评测，汇总指标前恢复原顺序。 |
| `distributed_grounding_eval` | 先抽取同一组 Box 开发样本，再分给各 rank，汇总计数和 IoU 总和。 |

对较大的训练 JSONL，rank 0 校验文件并记录每条样本的字节偏移、准入长度、模态和 Box 任务类型。
各 rank 根据索引完成全局批次的样本分配，再解析本 rank 所需的 JSONL 记录。混入回放样本时，
先组齐批次，再分配到各 rank。训练和续训期间应保持已索引的文件不变。视频预取每个 rank
使用一个工作线程。头部预热在开发集评测前和使用回放时暂停跨步预取。LoRA 和全参数训练
在当前批次内进行预取。

LoRA 默认启用 `stratify_box_batches`、`balance_ranks` 和两项分布式评测设置。
采样器在每个分层内打乱样本，每个批次的配额会取整，完整一轮中每条样本只使用一次。
小框指面积低于整张图像 2% 的正框。若同时指定回放数据集，请将 `replay_fraction` 设为 0。

微批补齐后的 token 数等于其中最长输入的 token 数乘以样本数。例如，`max_micro_tokens` 设为 8,192 时，
两条各 4,000 token 的兼容样本可以合批。在同一微批预算下，若 `max_len` 为 16,384，
一条符合上下文限制的 12,000 token 样本会独立运行。
各 rank 的梯度在求和前，按每个微批占全局批次的样本比例加权。末批样本不足时，分母使用实际样本数。

Box 分卡评测使用相同的抽样记录，但可能改变微批组合。接近 IoU 阈值的结果可能因浮点舍入发生变化。
对比检查点时应使用相同的评测设置。

<a name="learning-rates"></a>

## 学习率

当前 Qwen 联合训练配置采用 E 方案，冻结视觉编码器，分别指定四组峰值学习率。
预热阶段冻结基座，两个头的峰值学习率均为 `3e-4`，关闭 EMA。

| `configs/train.json` 中的可训练模块 | 配置项 | 峰值学习率 |
| --- | --- | ---: |
| 语言模型 LoRA 适配器 | `learning_rate` | `5e-5` |
| 视觉特征合并模块 | `projector_learning_rate` | `2e-5` |
| 决策头 | `head_learning_rate` | `2e-4` |
| 单框定位头 | `box_learning_rate` | `1e-4` |

每个阶段独立调度，在本阶段前 5% 的更新步内线性升至峰值，随后按余弦曲线衰减至峰值的 10%。
省略 `box_learning_rate` 时，定位头与决策头共用学习率和参数组。
[已发布检查点的更新算例](project-readme/training-method.md#optimizer-step)

`box_ema_decay=0.99` 表示每次更新后，只对定位头做指数移动平均（EMA）。平滑副本从初始权重开始，
每步保留上次平滑值的 99%，加入当前权重的 1%。更新 100 步后，初始权重仍占约 37%。
训练用实时参数计算梯度。开发集评测、选模和导出 `best/`、`last/` 使用平滑后的定位头。
续训快照同时保存实时权重和 `box_ema.safetensors`。省略 `box_ema_decay` 即关闭 EMA。
更改参数组、EMA、开发集或选模子集后，请新建实验。

<a name="small-box-targets"></a>

## 小目标单框训练

将 `box_small_scale` 设为大于 1 的值，可以对框面积不足全图 2% 的目标尝试整图放大。完成前
三分之一的更新步后，训练器按种子选择约一半符合条件的 Box 样本进行放大。放大后继续使用原归一化
坐标。超出上下文预算时，处理器回退到常规图片输入。评测使用常规处理器设置。

<a name="read-the-stage-outputs"></a>

## 查看阶段产物

每个阶段将产物写入各自的 `--out` 目录。入门 LoRA 配置先检查开发集上的性能退化限制，再按
单框 Acc@IoU ≥ 0.5 和模态宏平均决策准确率的调和平均值给合格检查点排序。
[检查点选择与测试指标](benchmarks.md)

| 路径 | 查看内容 |
| --- | --- |
| `initialization.json` | 起始模型或检查点、随机种子、读出方式、rank 数和执行设置。 |
| `train.log` | rank 0 写入的带时间戳事件。`TRAIN` 计数优化器更新，`DEV` 记录开发集指标和选模结果。即使 `eval_every` 为 0，训练结束时也会写最终的 `DEV`。 |
| `training_report.json` | `checkpoint` 是用于导出和评测的模型路径，`selected_step` 是这份权重对应的步数。`steps` 是已完成的优化器更新总步数，`after` 是末步权重 `last/` 的开发集指标。 |
| `initial/`、`best/`、`last/` | 分别保存起始权重、排名最高的合格权重和末步权重。启用 `include_initial_selection` 后，起始权重也可保留为 `best/`。若无合格权重，训练报告指向 `initial/`。 |
| `checkpoint_latest.json` | 启用快照时指向最新的优化器快照，用于恢复该阶段的训练。 |

假设 `steps` 为 1,500，`selected_step` 为 1,000。要查看选中模型的开发集指标，请在
`selection_history` 中找到第 1,000 步。若选中第 0 步，查看 `before`，它记录了本阶段起始权重的表现。
自动基准评测会把这两个步数分别写入 `evaluation/summary.json` 的 `training_steps` 和 `selected_step`。

<a name="development-sampling"></a>

## 开发集抽样

决策题和定位题共用一份 `dev.jsonl`。加载器将请求转换为内部格式后按标注类型分流。
训练集与开发集的分组重叠检查覆盖完整开发集。在线评测对决策题全量计分，只对定位题抽样。

需要固定抽样时，可在记录顶层添加 `dev_views`。例如，`"dev_views": {"joint": 669, "balanced": 669, "probe": 167}`
表示同一道题在 `joint` 和 `balanced` 中排第 669，在 `probe` 中排第 167。每个子集的序号从 1 连续递增，其他题仍可参加全量评测。
在配置中用 `box_dev_view` 选择子集。如果文件已标记子集，名称不存在、序号重复或缺号、题数超过
`eval_limit` 都会报错。若文件完全没有标记，或配置省略子集名，则以种子 0 抽取至多 `eval_limit` 条定位题。

| Qwen 数据中的固定子集 | 定位题数 | 评测内容 |
| --- | ---: | --- |
| `joint` | 1,536 | 512 道原分布英文题和 512 对中英文题，共 1,024 张独立图片 |
| `balanced` | 1,024 | `joint` 中的全部配对题，指代定位与开放词汇定位各半 |
| `probe` | 256 | 固定抽取 128 对，适合高频检查 |

预热和 LoRA 都使用 `joint` 和全部 1,624 条决策题。每次选模评测相同的 3,160 条。完整开发集共 25,679 条，
其中定位题 24,055 条。使用 `scripts/multimodal/evaluate.py --dev` 可[评测完整开发集](benchmarks.md#accuracy-and-calibration)。

每对中英文题共享 `pair_id`、图片和目标框。`box_dev_slice` 标明具体分组。`reference_en`、
`reference_zh`、`open_en` 和 `open_zh` 各有 256 条。另 512 条为原分布英文题，其中 `anchor_tiny`
对应面积低于原图 0.5% 的极小框，其他记为 `anchor_other`。每道正框题等权。
比较语言表现时在同一来源域内配对统计，估计不确定性时按独立图片计数。开放词汇题也可能包含训练中见过的类别。

`DEV_DATA` 日志记录实际子集和题数。比较曲线前核对 `dev_sha256`、`box_dev_view` 和 `config.eval_limit`。
带分组标记的定位子集按分组、来源、框面积统计正框数、
Acc@0.5、Acc@0.75 和 mIoU。SwanLab 的分组和面积指标分别在 `dev/box/slice/` 和 `dev/box/area/` 下。

<a name="resume-and-monitor"></a>

## 续训与监控

LoRA 默认每 250 步保存续训快照，每 500 步评测开发集。预热每 250 步评测一次，默认关闭续训快照。
需要预热快照时，在启动前将 `checkpoint_every` 设为正整数。启用后，周期性开发集评测及最后一次更新也会保存快照。训练器保留
最近两份快照，日志中的最新步数可能领先于快照中的可恢复步数。
可从阶段目录恢复，也可直接选择 `optimizer-checkpoints/` 下已发布的快照。

续训使用 `--resume STAGE_DIRECTORY`，并沿用该阶段的 `--out`、起始模型、数据、rank 数
和训练设置，包括 `rank_assignment` 与评测配置。早期快照使用 `fixed` 分配方式。
快照会恢复可训练权重、优化器状态、样本顺序和位置，以及各 rank 的随机状态。训练从
下一次优化器更新继续，沿用本阶段原有的学习率调度。需要对比续训与不中断的训练时，
在首次启动和续训时都传入 `--deterministic`，并沿用相同的显卡布局和软件版本。
[续训教程](project-readme/multimodal.md#resume)

续训时可以调整 `rank_metrics_every`。通过命令行启用采样后，`train.log` 在本次启动的首步、
每个采样间隔和最后一步写入 `RANK_UPDATE` JSON 事件，记录各 rank 补齐前后的 token 数、微批规模、
输入准备耗时，以及梯度归约与优化器耗时。输入准备包含读取和传输数据。CUDA 还会记录分配器的当前与峰值
显存，以及包含内核启动间隙的模型流耗时。CUDA 采样会同步设备。

安装 `.[multimodal,swanlab]` 后，用 `--swanlab local` 在 `OUT/swanlog` 记录日志，或在
登录后用 `--swanlab online --swanlab-project PROJECT` 在线记录。rank 0 上报优化器步数、
损失、梯度范数、学习率和开发集指标。 [SwanLab](project-readme/multimodal.md#swanlab)

停止正在执行的分布式训练时，向 `torchrun` 启动进程发送 `SIGTERM`，等待各 rank 退出。rank 0 将
`TRAIN_STOPPED` 写入日志，并把 SwanLab 实验结束为「已中断」。续训使用最近一次保存的优化器
检查点。如果强制终止或网络中断导致网页仍显示「运行中」，可用实验页面的停止按钮结束线上记录。

<a name="run-held-out-benchmarks"></a>

## 运行留出集基准评测

传入 `--evaluation-manifest PATH` 后，命令行会在最终开发集评测结束后，加载选中的检查点进行
基准评测。使用 `--train-split train` 时，也可自动发现数据集目录下与 `native/` 同级的
`evaluation/manifest.json`。训练器只运行[默认分片](benchmarks.md#suite-selection)，可选诊断按需单独运行。
`--skip-evaluation` 跳过这一轮基准评测，开发集评测结果仍会写入。

配置了基准评测时，查看 `training_report.json` 的 `evaluation.status` 确认评测状态。该文件
顶层的 `status` 表示训练和最终开发集评测是否完成。`evaluation/summary.json` 提供各分片报告的
路径，`train.log` 也会记录 `BENCHMARK_*` 事件。[评测指南](benchmarks.md)

<a name="use-the-python-training-api"></a>

## 使用 Python 训练接口

Python 调用使用 `laya_multimodal.train` 中的 `TrainingConfig` 和 `train_multimodal`。
回放会排除与开发集决策题或定位题同组的记录。其余回放记录每条只能包含一个有标注的问题，并须通过与训练集相同的输入校验。
命令行和 Python API 使用同一训练器。使用保存的检查点进行独立评测和校准。 [训练 API](reference/train.md)
