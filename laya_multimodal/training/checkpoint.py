"""Atomic local snapshots for resuming the joint decision and Box trainer."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import torch

from .distributed import _atomic_torch_save


_STAGING_PREFIX = ".partial-"


def _selection_directories(progress):
    return ("initial", "best") if progress["best"] >= 0 else ("initial",)


def _atomic_json(path, value):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def resolve_checkpoint(path):
    """Resolve a stage directory or a completed optimizer snapshot."""
    directory = Path(path).resolve()
    snapshot = directory
    if not directory.name.startswith(_STAGING_PREFIX) and not (directory / "progress.json").is_file():
        pointer = json.loads((directory / "checkpoint_latest.json").read_text())
        snapshot = (directory / pointer["path"]).resolve()
        if not snapshot.is_relative_to(directory / "optimizer-checkpoints"):
            raise ValueError("checkpoint pointer must reference this run's optimizer-checkpoints")
    if snapshot.name.startswith(_STAGING_PREFIX):
        raise ValueError("cannot resume from an unpublished optimizer checkpoint")
    return snapshot


def _publish_checkpoint(output, staged, progress):
    root = staged.parent
    _atomic_json(staged / "progress.json", progress)
    snapshot = root / ("step-%08d-%s" % (progress["steps"], staged.name.removeprefix(_STAGING_PREFIX)))
    # Publish the directory before pointing readers to it, then prune older snapshots.
    # 先发布完整目录，再更新续训指针，最后清理更旧的快照。
    staged.replace(snapshot)
    _atomic_json(output / "checkpoint_latest.json", {"path": str(snapshot.relative_to(output))})
    previous = sorted((entry for entry in root.glob("step-*") if entry != snapshot and not entry.is_symlink()
                       and (entry / "progress.json").is_file()),
                      key=lambda entry: entry.stat().st_mtime_ns, reverse=True)
    for expired in previous[1:]:
        shutil.rmtree(expired)


def save_checkpoint(output, agent, ctx, optimizer, progress, order, rng, option_rng, box_ema=None):
    """Collect rank-local state before publishing a shared recovery point."""
    root = output / "optimizer-checkpoints"
    directory = None
    if ctx.main:
        root.mkdir(exist_ok=True)
        directory = tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=root)
    staged = Path(ctx.broadcast(directory))
    _atomic_torch_save(option_rng.getstate() if option_rng is not None else None,
                       staged / ("option_rng_rank%d.pt" % ctx.rank))
    if ctx.main:
        from safetensors.torch import save_file
        weights = {name: p.detach().to("cpu", copy=True).contiguous()
                   for name, p in agent.model.named_parameters() if p.requires_grad}
        save_file(weights, str(staged / "trainable.safetensors"))
        del weights
        if box_ema is not None:
            # Keep the smoothed weights separate from the parameters tied to Adam moments.
            # 平滑副本与 Adam 动量对应的训练权重分开存储，续训时同时恢复。
            save_file({name: p.cpu().contiguous() for name, p in box_ema.shadow.items()},
                      str(staged / "box_ema.safetensors"))
        _atomic_torch_save({"order": torch.tensor(order, dtype=torch.int64), "rng": rng.getstate()},
                           staged / "sampler.pt")
        # Capture the selection at this step, since best/ can change in later evaluations.
        # 保存本步的模型选择结果，后续评测可能更新 best/。
        for name in _selection_directories(progress):
            shutil.copytree(output / name, staged / name)
    ctx.save_training_state(staged, optimizer)
    if ctx.main:
        _publish_checkpoint(output, staged, progress)
    ctx.barrier()


def load_checkpoint(path, output, agent, ctx, optimizer, identity, rng, option_rng, box_ema=None):
    """Validate snapshot compatibility before restoring the optimizer and data cursor."""
    from safetensors.torch import load_file

    directory = resolve_checkpoint(path)
    progress = json.loads((directory / "progress.json").read_text())
    # An unused input may have been recorded as null. Check every actual file digest.
    # 未使用的数据文件可能记为 null，所有实际使用的文件摘要仍须完全一致。
    saved = progress["identity"]
    if isinstance(saved.get("data"), dict):
        saved["data"] = {name: digest for name, digest in saved["data"].items() if digest is not None}
    if saved != identity:
        raise ValueError("resume checkpoint does not match the data, model, ranks or training configuration")
    # Verify the saved selection before moving any existing weights out of the way.
    # 在移动现有权重前，先确认快照包含恢复选模结果所需的目录。
    selections = _selection_directories(progress)
    for name in selections:
        if not (directory / name).is_dir():
            raise ValueError(f"resume checkpoint is missing the {name} model directory")
    sampler = torch.load(directory / "sampler.pt", map_location="cpu", weights_only=True)
    order = sampler["order"]
    if not isinstance(order, torch.Tensor) or order.ndim != 1:
        raise ValueError("resume checkpoint has an invalid sampling order")
    order = order.tolist()
    count = identity["train_records"]
    batch = identity["config"]["global_batch_size"]
    steps, epoch, offset = progress["steps"], progress["epoch"], progress["next_offset"]
    # An uneven tail still consumes one optimizer update.
    # 每轮末尾不足一个全局批次的样本仍对应一次优化器更新。
    expected_step = epoch * math.ceil(count / batch) + math.ceil(offset / batch)
    if (len(order) != count or not 0 < steps <= identity["schedule_steps"]
            or not 0 <= epoch < identity["config"]["epochs"] or not 0 < offset <= count
            or (offset != count and offset % batch) or expected_step != steps):
        raise ValueError("resume checkpoint has an invalid optimizer cursor")
    # A valid epoch visits every training row once. Replay is applied after sampling.
    # 每轮采样顺序应恰好覆盖所有训练行，回放替换发生在取样之后。
    seen = bytearray(count)
    for index in order:
        if type(index) is not int or not 0 <= index < count or seen[index]:
            raise ValueError("resume checkpoint has an invalid sampling order")
        seen[index] = 1
    weights = load_file(str(directory / "trainable.safetensors"))
    params = {name: p for name, p in agent.model.named_parameters() if p.requires_grad}
    if weights.keys() != params.keys() or any(
            tensor.shape != params[name].shape or tensor.dtype != params[name].dtype
            for name, tensor in weights.items()):
        raise ValueError("resume checkpoint does not match the trainable parameters")
    if box_ema is not None:
        ema_path = directory / "box_ema.safetensors"
        if not ema_path.is_file():
            raise ValueError("resume checkpoint is missing Box EMA parameters")
        averages = load_file(str(ema_path))
        if averages.keys() != box_ema.shadow.keys() or any(
                tensor.shape != box_ema.shadow[name].shape or tensor.dtype != box_ema.shadow[name].dtype
                for name, tensor in averages.items()):
            raise ValueError("resume checkpoint does not match Box EMA parameters")
    options = torch.load(directory / ("option_rng_rank%d.pt" % ctx.rank), map_location="cpu", weights_only=True)
    if (options is None) != (option_rng is None):
        raise ValueError("resume checkpoint has different option shuffling")
    if not ctx.restore_training_state(directory, optimizer):
        raise ValueError("resume checkpoint is missing optimizer state")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(weights[name])
        if box_ema is not None:
            for name, param in box_ema.shadow.items():
                param.copy_(averages[name])
    rng.setstate(sampler["rng"])
    if option_rng is not None:
        option_rng.setstate(options)
    agent.grounding_trained = progress["grounding_trained"]
    agent.detection_trained = progress["detection_trained"]
    if ctx.main:
        previous_selection = None
        for name in ("initial", "best"):
            source = directory / name
            destination = output / name
            if destination.exists() or destination.is_symlink():
                if previous_selection is None:
                    previous_selection = Path(tempfile.mkdtemp(prefix=".selection-before-resume-", dir=output))
                destination.replace(previous_selection / name)
            if name in selections:
                shutil.copytree(source, destination)
    ctx.barrier()
    return progress, order
