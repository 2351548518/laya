"""Train native typed decisions and single-box grounding on one shared backbone."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from array import array
from collections import defaultdict
import gc
import hashlib
from importlib.util import find_spec
import json
import math
from numbers import Real
import os
from pathlib import Path
import random
import threading
import time

import torch
from torch import distributed as dist
from torch.nn import functional as F

from .training.checkpoint import _atomic_json, load_checkpoint, save_checkpoint
from .training.distributed import distributed_context
from .training.qwen_gated_delta import use_qwen_training_delta
from .training.reporting import log_training_event, record_training_events
from .decisions.questions import QTYPES
from .evaluation.evaluator import file_fingerprint
from .models.grounding import SMALL_BOX_AREA, box_area, box_iou, crowd_overlap, grounding_loss, validate_boxes
from .models.multimodal import MultimodalAgent, _active_head, _is_adapter_model
from .data import (
    can_shuffle_choice, collate_multimodal_inputs, decision_target, example_hash, load_rows, microbatch_needs_flush,
    normalize_record, read_records, record_input, record_modality,
    target_from_expected as target_from_expected, target_from_gold as target_from_gold,
)
from .evaluation.native_metrics import (
    _evaluation_video_key, collect_records, metrics as decision_metrics, summarize_grounding,
)
from .evaluation.native_benchmarks import (
    BenchmarkSettings, find_benchmark_manifest, load_benchmark_suites, run_benchmarks,
    validate_benchmark_outputs,
)
from .training.objectives import configure_training, decision_loss, learning_rate_factor, optimizer_groups


def _is_finite_number(value):
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass
class TrainingConfig:
    """Configure joint decision and box head warmup, LoRA, or full adaptation."""
    mode: str = "head"
    epochs: int = 1
    max_steps: int | None = None
    global_batch_size: int = 32
    learning_rate: float = 2e-5
    head_learning_rate: float = 2e-4
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_targets: str = "attention"
    slots: int = 1
    max_len: int = 4096
    replay_fraction: float = .2
    replay_kl_weight: float = .1
    train_readout_in_warmup: bool = False
    max_decision_regression: float = .05
    eval_every: int = 500
    eval_limit: int = 256
    decision_eval_micro_batch: int = 1
    grounding_eval_micro_batch: int = 1
    seed: int = 42
    micro_batch: int = 4
    max_micro_tokens: int = 4096
    decision_ordinal_weight: float = 0.0
    decision_brier_weight: float = 0.0
    video_cache_dir: str | None = None
    selection_metric: str = "joint"
    include_initial_selection: bool = False
    quality_matched_only: bool = False
    retention_tagged_only: bool = False
    batch_decisions: bool = False
    max_grounding_regression: float | None = None
    projector_learning_rate: float | None = None
    warmup_ratio: float = .05
    min_lr_ratio: float = .1
    length_bucketing: bool = False
    activation_offload_min_tokens: int | None = None
    video_cache_size: int = 0
    shuffle_options: bool = False
    balance_ranks: bool = False
    prefetch_video: bool = False
    distributed_decision_eval: bool = False
    checkpoint_every: int = 0
    fused_adamw: bool = False
    box_small_scale: float = 1.

    def validate(self):
        """Reject malformed recipe values before loading data or initializing a model."""
        if self.mode not in ("head", "lora", "full"):
            raise ValueError("mode must be head, lora or full")
        if self.lora_targets not in ('qv', 'attention', 'all-linear'):
            raise ValueError('lora_targets must be qv, attention or all-linear')
        if self.selection_metric not in ('joint', 'decision_macro', 'harmonic'):
            raise ValueError('invalid selection_metric')
        if type(self.box_small_scale) not in (int, float) or not 1 <= self.box_small_scale <= 2:
            raise ValueError("box_small_scale must be in [1, 2]")

        for key in ("epochs", "global_batch_size", "micro_batch", "max_micro_tokens", "slots", "max_len",
                    "eval_limit", "lora_rank", "lora_alpha", "decision_eval_micro_batch", "grounding_eval_micro_batch"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(key + " must be a positive integer")
        for key in ("max_steps", "activation_offload_min_tokens"):
            value = getattr(self, key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(key + " must be a positive integer or None")
        for key in ("eval_every", "checkpoint_every", "video_cache_size"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(key + " must be a nonnegative integer")

        for key in ("learning_rate", "head_learning_rate", "projector_learning_rate"):
            value = getattr(self, key)
            if key == "projector_learning_rate" and value is None:
                continue
            if not _is_finite_number(value) or value <= 0:
                raise ValueError(key + " must be finite and positive")
        for key in ("replay_kl_weight", "decision_ordinal_weight", "decision_brier_weight"):
            value = getattr(self, key)
            if not _is_finite_number(value) or value < 0:
                raise ValueError(key + " must be finite and nonnegative")
        for key in ("warmup_ratio", "min_lr_ratio", "max_decision_regression", "max_grounding_regression"):
            value = getattr(self, key)
            if key == "max_grounding_regression" and value is None:
                continue
            if not _is_finite_number(value) or not 0 <= value <= 1:
                raise ValueError(key + " must lie in [0,1]")
        if not _is_finite_number(self.replay_fraction) or not 0 <= self.replay_fraction < 1:
            raise ValueError("replay_fraction must lie in [0,1)")

        for key in ("shuffle_options", "balance_ranks", "prefetch_video", "distributed_decision_eval", "fused_adamw",
                    "include_initial_selection", "quality_matched_only", "retention_tagged_only", "batch_decisions",
                    "length_bucketing", "train_readout_in_warmup"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(key + " must be boolean")
        if self.video_cache_dir is not None and (not isinstance(self.video_cache_dir, str) or not self.video_cache_dir):
            raise ValueError('video_cache_dir must be a nonempty local path or None')


def _validate_training_row(row):
    questions = row.get("questions", {})
    if len(questions) != 1:
        raise ValueError("training rows require exactly one question")
    question_id, question = next(iter(questions.items()))
    MultimodalAgent._check_question(question_id, question)
    if question["type"] != "box":
        decision_target(row, question_id, MultimodalAgent._to_internal(question))
        if "grounding" in row:
            raise ValueError("geometric supervision requires a Box question")
        return
    if "grounding" not in row:
        raise ValueError("Box question needs geometric supervision")
    truth = row["grounding"]
    validate_boxes(truth["boxes"])
    validate_boxes(truth.get("ignored", []))
    if truth["task"] not in {"single", "multiple"}:
        raise ValueError("unknown geometric supervision task")
    if truth["task"] == "single" and len(truth["boxes"]) > 1:
        raise ValueError("an official Box target contains at most one box")


def load_training_rows(path):
    """Load single-question decision and box rows and validate their supervision."""
    rows = list(read_records(path))
    for row in rows:
        _validate_training_row(row)
    if not rows:
        raise ValueError("empty training dataset: " + str(path))
    return rows


class _IndexedTrainingRows:
    """Read validated JSONL rows by byte offset for large training splits."""

    def __init__(self, path, validate_split, *, index=None):
        self.path = Path(path).resolve()
        self.offsets = array('Q')
        if index is None:
            file_signature, self.sha256 = self._build_index(validate_split)
        else:
            file_signature, self.sha256, offsets = index
            self.offsets.frombytes(offsets)
        self.stream = self.path.open('rb')
        self._read_lock = threading.Lock()
        self.file_signature = file_signature
        if self._file_signature(os.fstat(self.stream.fileno())) != self.file_signature:
            self.stream.close()
            raise ValueError("training file changed while building or sharing its index: " + str(self.path))

    @staticmethod
    def _file_signature(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def _build_index(self, validate_split):
        offset = 0
        digest = hashlib.sha256()
        with self.path.open('rb') as stream:
            file_signature = self._file_signature(os.fstat(stream.fileno()))
            for line_number, line in enumerate(stream, 1):
                digest.update(line)
                if line.strip() and not line.lstrip().startswith(b"#"):
                    try:
                        row = normalize_record(json.loads(line), self.path.parent, verify_media=False)
                        _validate_training_row(row)
                        validate_split(row)
                    except (ValueError, KeyError, TypeError) as error:
                        raise ValueError("%s:%d: %s" % (self.path, line_number, error)) from error
                    self.offsets.append(offset)
                offset += len(line)
            if self._file_signature(os.fstat(stream.fileno())) != file_signature:
                raise ValueError("training file changed during validation: " + str(self.path))
        self.offsets.append(offset)
        if len(self.offsets) == 1:
            raise ValueError('empty training dataset: ' + str(self.path))
        return file_signature, digest.hexdigest()

    def share_index(self):
        return self.file_signature, self.sha256, self.offsets.tobytes()

    def check_unchanged(self):
        # The pathname and the open descriptor must still refer to the indexed revision.
        try:
            path_signature = self._file_signature(self.path.stat())
        except FileNotFoundError:
            path_signature = None
        stream_signature = self._file_signature(os.fstat(self.stream.fileno()))
        if path_signature != self.file_signature or stream_signature != self.file_signature:
            raise ValueError("indexed training file changed during training: " + str(self.path))

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = self.offsets[index], self.offsets[index + 1]
        if hasattr(os, "pread"):
            block = os.pread(self.stream.fileno(), end - start, start)
        else:
            with self._read_lock:
                self.stream.seek(start)
                block = self.stream.read(end - start)
        # The interval can include comments or blank lines before the next record.
        return normalize_record(json.loads(block.partition(b"\n")[0]), self.path.parent, verify_media=False)

    def __iter__(self):
        self.check_unchanged()
        for index in range(len(self)):
            yield self[index]


def _load_indexed_training_rows(path, validate_split, ctx):
    if ctx.world_size == 1:
        return _IndexedTrainingRows(path, validate_split)
    payload = rows = None
    if ctx.main:
        try:
            rows = _IndexedTrainingRows(path, validate_split)
        except (OSError, ValueError) as exc:
            # Share rank zero's validation error before the other ranks open their readers.
            payload = str(exc), None
        else:
            payload = None, rows.share_index()
    error, index = ctx.broadcast(payload)
    if error is not None:
        raise ValueError(error)
    return rows if ctx.main else _IndexedTrainingRows(path, validate_split, index=index)


def _load_training_split(path, validate_split, ctx):
    file_probe = None
    if ctx.main:
        try:
            file_probe = None, Path(path).stat().st_size >= 128 * 1024**2
        except OSError as error:
            if ctx.world_size == 1:
                raise
            # All ranks need the outcome before they can choose a loading path.
            file_probe = str(error), False
    error, use_index = ctx.broadcast(file_probe)
    if error is not None:
        raise ValueError(error)
    if use_index:
        # Build the byte-offset index once and share it for large JSONL files.
        return _load_indexed_training_rows(path, validate_split, ctx)
    rows = load_training_rows(path)
    for row in rows:
        validate_split(row)
    return rows


def decision_retained(current, baseline, margin):
    """An improving text score must not hide regression in audio, image or video."""
    return all(mode in current['by_modality'] and current['by_modality'][mode]['accuracy'] >= values['accuracy'] - margin
               for mode, values in baseline['by_modality'].items())


def checkpoint_score(metrics, selection_metric="joint"):
    """Score development geometry and give each decision modality equal weight when combined."""
    geometric = []
    if metrics.get('single_n', 1):
        geometric.append(metrics['acc_iou50'])
    if metrics.get('set_n', 1):
        geometric.append(metrics['set_f1_50'])
    geometry = sum(geometric) / len(geometric) if geometric else 0.

    decisions = metrics.get('decisions')
    if selection_metric in ('decision_macro', 'harmonic') and (not decisions or not decisions['by_modality']):
        raise ValueError(selection_metric + ' selection requires decision development data')
    if selection_metric not in ('joint', 'decision_macro', 'harmonic'):
        raise ValueError('unknown checkpoint selection metric')
    if not decisions:
        return geometry
    modalities = decisions['by_modality']
    macro_accuracy = sum(values['accuracy'] for values in modalities.values()) / len(modalities)
    if selection_metric == 'harmonic':
        if not geometric:
            raise ValueError('harmonic selection requires geometry development data')
        return 2 * geometry * macro_accuracy / (geometry + macro_accuracy) if geometry + macro_accuracy else 0.
    return macro_accuracy if selection_metric == 'decision_macro' else (geometry + macro_accuracy) / 2


def grounding_retained(current, baseline, margin):
    """Check retention on the geometric tasks actually present in development data."""
    keys = []
    if baseline.get('single_n', 1):
        keys.append('acc_iou50')
    if baseline.get('set_n', 1):
        keys.append('set_f1_50')
    return all(current[key] >= baseline[key] - margin for key in keys)


def _decision_development_metrics(rows, records, tagged_only):
    result={'decisions':decision_metrics(records)}
    if tagged_only:
        keys={example_hash(row,qid,qdef) for row in rows if row.get('retention_reference')
              for qid,qdef in row['questions'].items()}
        selected=[record for record in records if record['example_hash'] in keys]
        if not selected:raise ValueError('tagged retention requested without reference development decisions')
        result['retention_decisions']=decision_metrics(selected)
    return result


def _decision_rows_for_eval_rank(agent, rows, rank, world_size):
    """Keep requests for a shared clip together and balance the decoding work."""
    groups = {}
    for index, row in enumerate(rows):
        key = _evaluation_video_key(agent, row)
        groups.setdefault(index if key is None else key, []).append((index, row))

    def work(group):
        return sum(len(row["questions"]) * (3 if record_modality(row) == "video" else 1)
                   for _, row in group)

    shards = [[] for _ in range(world_size)]
    totals = [0] * world_size
    for group in sorted(groups.values(), key=work, reverse=True):
        worker = min(range(world_size), key=totals.__getitem__)
        shards[worker].extend(group)
        totals[worker] += work(group)
    return sorted(shards[rank])


def _decision_development_records(agent, rows, config, ctx, sharded):
    if not sharded:
        return collect_records(agent, rows, config.decision_eval_micro_batch, max_micro_tokens=config.max_micro_tokens)
    shard = _decision_rows_for_eval_rank(agent, rows, ctx.rank, ctx.world_size)
    records = collect_records(agent, [row for _, row in shard], 1, max_micro_tokens=config.max_micro_tokens)
    cursor = 0
    local = []
    for index, row in shard:
        next_cursor = cursor + len(row["questions"])
        local.append((index, records[cursor:next_cursor]))
        cursor = next_cursor
    gathered = [None] * ctx.world_size if ctx.main else None
    dist.gather_object(local, gathered, dst=0)
    if ctx.main:
        ordered = sorted(item for shard_records in gathered for item in shard_records)
        return [record for _, group in ordered for record in group]
    return None


def _development_retained(current,baseline,margin):
    return decision_retained(current.get('retention_decisions',current['decisions']),
        baseline.get('retention_decisions',baseline['decisions']),margin)


def _development_record(metrics, baseline, config, step, phase, best):
    decision_ok = "decisions" not in metrics or _development_retained(
        metrics, baseline, config.max_decision_regression)
    geometry_ok = config.max_grounding_regression is None or grounding_retained(
        metrics, baseline, config.max_grounding_regression)
    score = checkpoint_score(metrics, config.selection_metric)
    return dict(metrics, step=step, phase=phase, selection_score=score,
                checkpoint_selected=decision_ok and geometry_ok and score > best,
                decision_retention_passed=decision_ok, grounding_retention_passed=geometry_ok)


def _training_rows_for_rank(window, rank, world_size, config):
    """Group compatible lengths and distribute estimated work within one optimizer window."""
    if not config.balance_ranks or world_size == 1:
        return window[rank::world_size]
    buckets = {}
    for index, row in enumerate(window):
        admission = row.get("training_admission")
        length = admission.get("tokens") if isinstance(admission, dict) else None
        if type(length) is not int or length < 1:
            return window[rank::world_size]
        modality = record_modality(row)
        task = row.get("grounding", {}).get("task")
        buckets.setdefault((modality, task), []).append((length, index))

    groups = []
    for (modality, task), candidates in buckets.items():
        limit = config.micro_batch if task is not None or config.batch_decisions else 1
        batch = []
        for length, index in sorted(candidates):
            if microbatch_needs_flush(len(batch), length, limit, config.max_micro_tokens):
                groups.append((modality, batch))
                batch = []
            batch.append((length, index))
        groups.append((modality, batch))

    def estimated_work(group):
        modality, batch = group
        length = batch[-1][0]
        # Estimate per-record preparation and sequence compute. The true
        # token limit is checked again after native processing on each rank.
        return len(batch) * (256 + (512 if modality == "video" else 0) + length + length**2 / 8192)

    assigned = [[] for _ in range(world_size)]
    load = [0.] * world_size
    for group in sorted(groups, key=estimated_work, reverse=True):
        worker = min(range(world_size), key=load.__getitem__)
        assigned[worker].extend(window[index] for _, index in group[1])
        load[worker] += estimated_work(group)
    return assigned[rank]


def _box_training_scale(row, config, step, qid, question):
    if step is None or config.box_small_scale == 1:
        return 1.
    spec = row["grounding"]
    if spec["task"] != "single" or not spec["boxes"] or box_area(spec["boxes"][0]) >= SMALL_BOX_AREA:
        return 1.
    identity = row.get("id") or example_hash(row, qid, question)
    key = hashlib.sha256(f"{config.seed}:{step}:{identity}".encode()).digest()
    return config.box_small_scale if key[0] & 1 else 1.


def _box_microbatches(agent, rows, config, *, augmentation_step=None):
    """Batch same-head image requests while preserving every original target and its weight."""
    buckets = {}
    def pack(task, items):
        examples = [item[1] for item in items]
        inputs = examples[0] if len(examples) == 1 else collate_multimodal_inputs(
            examples, getattr(agent.tok, 'pad_token_id', 0) or 0)
        return [item[0] for item in items], inputs, task == 'multiple'
    for row in rows:
        if 'grounding' not in row:
            continue
        qid, qdef = next(iter(row['questions'].items()))
        request, question = record_input(agent, row, qid, qdef)
        scale = _box_training_scale(row, config, augmentation_step, qid, qdef)
        inputs, _, _ = (agent._prepare(request, question, box_image_scale=scale) if scale > 1
                        else agent._prepare(request, question))
        task = row['grounding']['task']
        key = task, tuple(sorted(inputs))
        items = buckets.setdefault(key, [])
        length = inputs['input_ids'].shape[-1]
        longest = max([length] + [entry[1]['input_ids'].shape[-1] for entry in items])
        if microbatch_needs_flush(len(items), longest, config.micro_batch, config.max_micro_tokens):
            buckets[key] = []
            yield pack(task, items)
        buckets[key].append((row, inputs))
    for (task, _fields), items in buckets.items():
        if items:
            yield pack(task, items)


def _training_question(qdef, option_rng):
    if option_rng is None or not can_shuffle_choice(qdef):
        return qdef
    order = list(range(len(qdef["criteria"])))
    option_rng.shuffle(order)
    return {**qdef, "option_order": order}


def _decision_microbatches(agent, rows, config, *, option_rng=None):
    """Pack native decision inputs by media fields and the actual padded token budget."""
    buckets = {}

    def pack(items):
        inputs = items[0][1] if len(items) == 1 else collate_multimodal_inputs(
            [item[1] for item in items], getattr(agent.tok, 'pad_token_id', 0) or 0)
        return [item[0] for item in items], inputs

    if getattr(config, 'length_bucketing', False):
        rows = sorted(rows, key=lambda row: row.get('training_admission', {}).get('tokens', 0))
    with ThreadPoolExecutor(max_workers=1) if config.prefetch_video else nullcontext() as loader:
        videos = {}
        if loader is not None:
            for row in rows:
                state = row["state"]
                if (id(row) not in videos and 'grounding' not in row and not row.get('_image_assets')
                        and isinstance(state, dict) and state.get('video') is not None):
                    videos[id(row)] = loader.submit(agent._media, agent._input(state))
        for row in rows:
            if 'grounding' in row:
                continue
            qid, qdef = next(iter(row['questions'].items()))
            request, question = record_input(agent, row, qid, _training_question(qdef, option_rng))
            future = videos.get(id(row))
            inputs, q, _ = (agent._prepare(request, question, load_media=future.result) if future is not None
                            else agent._prepare(request, question))
            target = decision_target(row, qid, q)
            input_fields = tuple(sorted(inputs))
            items = buckets.setdefault(input_fields, [])
            lengths = [inputs['input_ids'].shape[-1]] + [item[1]['input_ids'].shape[-1] for item in items]
            if microbatch_needs_flush(len(items), max(lengths), config.micro_batch, config.max_micro_tokens):
                buckets[input_fields] = []
                yield pack(items)
            buckets[input_fields].append(((row, qid, qdef, q, target), inputs))
        for items in buckets.values():
            if items:
                yield pack(items)


def _activation_offload_context(inputs, config):
    """Offload saved activations once the padded batch reaches the token threshold."""
    threshold = config.activation_offload_min_tokens
    if threshold is None or not torch.is_grad_enabled() or inputs['input_ids'].numel() < threshold:
        return nullcontext()
    return torch.autograd.graph.save_on_cpu(pin_memory=inputs['input_ids'].device.type == 'cuda')


def _decision_batch_loss(agent, chunk, inputs, config):
    """Use the same per-example CE/RPS/Brier/KL objective as the scalar replay path."""
    width = max(len(item[4]) for item in chunk)
    raw = agent._logits(inputs, width)
    aligned, targets, references, accepted = [], [], [], []
    for index, (row, qid, qdef, q, values) in enumerate(chunk):
        k = len(values)
        logits = raw[index, :k]
        if q.get('option_order') is not None:
            order = torch.as_tensor(q['option_order'], device=agent.device)
            logits = logits[torch.argsort(order)]
        padding = width - k
        aligned.append(F.pad(logits, (0, padding), value=-1e4) if padding else logits)
        targets.append(list(values) + [0.] * padding)
        if not config.replay_kl_weight:
            continue
        reference = row.get('replay_reference')
        valid = False
        if reference is not None:
            if row.get('replay_reference_identity') != example_hash(row, qid, qdef):
                raise ValueError('replay reference input/options changed')
            if len(reference) != k:
                raise ValueError('replay reference option order/size mismatch')
            reference_choice = max(range(k), key=reference.__getitem__)
            target_choice = max(range(k), key=values.__getitem__)
            valid = reference_choice == target_choice and reference[reference_choice] >= .5
        references.append((list(reference) if reference is not None else [0.] * k) + [0.] * padding)
        accepted.append(valid)
    use_reference = any(accepted)
    mask = torch.tensor([[i < len(item[4]) for i in range(width)] for item in chunk], device=agent.device)
    loss, _ = decision_loss(
        torch.stack(aligned), torch.tensor(targets, device=agent.device, dtype=torch.float32), mask,
        torch.tensor([QTYPES[item[3]['t']] for item in chunk], device=agent.device),
        ordinal_weight=config.decision_ordinal_weight, brier_weight=config.decision_brier_weight,
        reference=torch.tensor(references, device=agent.device, dtype=torch.float32) if use_reference else None,
        reference_mask=torch.tensor(accepted, device=agent.device) if use_reference else None,
        kl_weight=config.replay_kl_weight, collect_components=False,
    )
    return loss


def _set_training_mode(agent, config):
    if config.mode == 'head':
        agent.model.eval()
        base = agent.model.get_base_model() if _is_adapter_model(agent.model) else agent.model
        base.grounding_head.train()
    else:
        # Transformer checkpointing requires training mode. Keep the frozen towers in eval mode.
        agent.model.train()
        if config.mode != "full":
            base = agent.model.get_base_model() if _is_adapter_model(agent.model) else agent.model
            for name in ("model.vision_tower", "model.audio_tower"):
                try:
                    module = base.get_submodule(name)
                except AttributeError:
                    continue
                if module is not None:
                    module.eval()


@torch.no_grad()
def grounding_metrics(agent, rows, limit=256, threshold=.25, *, micro_batch=1, max_micro_tokens=4096, slices=False):
    """Held-out single-box accuracy and score-thresholded set precision/recall, not COCO AP."""
    if micro_batch < 1 or max_micro_tokens < 1:
        raise ValueError("grounding batch size and token budget must be positive")
    rng = random.Random(0)
    chosen = rng.sample(rows, min(len(rows), limit)) if limit else rows
    stats = {"single_n": 0, "single_iou": 0., "single_iou50": 0, "single_iou75": 0, "set_tp": 0, "set_pred": 0,
             "set_gold": 0, "set_n": 0, "presence_n": 0, "presence_correct": 0}
    by_area, by_source = defaultdict(list), defaultdict(list)
    agent.model.eval()
    for row in chosen:
        if "grounding" in row:
            continue
        qid, qdef = next(iter(row["questions"].items()))
        request, question = record_input(agent, row, qid, qdef)
        inputs, q, _ = agent._prepare(request, question)
        target = decision_target(row, qid, q)
        logits = agent._logits(inputs, len(target))[0]
        order = q.get('option_order')
        if order is not None:
            logits = logits[torch.argsort(torch.as_tensor(order, device=agent.device))]
        selected = int(logits.argmax())
        stats["presence_n"] += 1
        stats["presence_correct"] += int(target[selected] == max(target))
    config = TrainingConfig(micro_batch=micro_batch, max_micro_tokens=max_micro_tokens)
    for chunk, inputs, multiple in _box_microbatches(agent, chosen, config):
        out = agent._grounding_outputs(inputs, multiple=multiple)
        if not multiple:
            positive = [i for i, row in enumerate(chunk) if row["grounding"]["boxes"]]
            if positive:
                truth = validate_boxes([chunk[i]["grounding"]["boxes"][0] for i in positive]).to(agent.device)
                ious = box_iou(out["boxes"][positive, 0], truth).diag().tolist()
                stats["single_n"] += len(ious)
                stats["single_iou"] += sum(ious)
                stats["single_iou50"] += sum(iou >= .5 for iou in ious)
                stats["single_iou75"] += sum(iou >= .75 for iou in ious)
                if slices:
                    for index, iou in zip(positive, ious, strict=True):
                        row = chunk[index]
                        area = box_area(row["grounding"]["boxes"][0])
                        band = "small" if area < SMALL_BOX_AREA else "medium" if area < .10 else "large"
                        by_area[band].append(iou)
                        by_source[str(row.get("source") or row.get("dataset") or "custom")].append(iou)
            continue
        for index, row in enumerate(chunk):
            spec = row["grounding"]
            truth = validate_boxes(spec["boxes"]).to(agent.device)
            boxes = out["boxes"][index]
            stats['set_n'] += 1
            scores = out["object_logits"][index].sigmoid() * out["quality_logits"][index].sigmoid()
            predicted = boxes[scores >= threshold]
            ignore = validate_boxes(spec.get("ignored", [])).to(agent.device)
            if len(ignore) and len(predicted):
                overlaps = crowd_overlap(predicted, ignore).max(-1).values >= .5
                if len(truth):overlaps &= box_iou(predicted, truth).max(-1).values < .5
                predicted = predicted[~overlaps]
            stats["set_pred"] += len(predicted); stats["set_gold"] += len(truth)
            if len(predicted) and len(truth):
                from scipy.optimize import linear_sum_assignment
                ious = box_iou(predicted, truth)
                reward = (ious >= .5).float() * (min(ious.shape) + 1) + ious
                a, b = linear_sum_assignment(-reward.cpu().numpy())
                stats["set_tp"] += int((ious[a, b] >= .5).sum())
    result = summarize_grounding(dict(stats, evaluated=len(chosen)))
    if slices:
        def summarize(ious):
            count = len(ious)
            return {"n": count, "miou": sum(ious) / count,
                    "acc_iou50": sum(value >= .5 for value in ious) / count,
                    "acc_iou75": sum(value >= .75 for value in ious) / count}
        result["by_area"] = {key: summarize(by_area[key]) for key in ("small", "medium", "large") if key in by_area}
        result["by_source"] = {key: summarize(values) for key, values in sorted(by_source.items())}
    return result


def _evaluate_development(agent, geometry_rows, decision_rows, config, ctx):
    sharded = (config.distributed_decision_eval and bool(decision_rows)
               and ctx.world_size > 1 and config.decision_eval_micro_batch == 1)
    if not ctx.main and not sharded:
        return None
    result = (grounding_metrics(agent, geometry_rows, config.eval_limit,
                               micro_batch=config.grounding_eval_micro_batch,
                               max_micro_tokens=config.max_micro_tokens) if ctx.main else None)
    if decision_rows:
        records = _decision_development_records(agent, decision_rows, config, ctx, sharded)
        if ctx.main:
            result.update(_decision_development_metrics(decision_rows, records, config.retention_tagged_only))
    return result


def _checkpoint_identity(agent, model, cfg, ctx, total, train_records, train_digest, dev, decisions, replay):
    origin = Path(model)
    backbone = Path(getattr(agent, "model_id", model))
    files = []
    if backbone.is_dir():
        for path in sorted(backbone.glob("*.safetensors")):
            stat = path.stat()
            files.append([path.name, stat.st_size, stat.st_mtime_ns])
    config = asdict(cfg)
    config.pop("checkpoint_every")
    if cfg.box_small_scale == 1:
        config.pop("box_small_scale")
    return {"format": 1, "config": config, "world_size": ctx.world_size, "schedule_steps": total,
            "train_records": train_records,
            "origin": str(origin.resolve()) if origin.is_dir() else str(origin),
            "backbone": str(backbone), "backbone_files": files,
            "revision": getattr(agent, "revision", None), "dtype": str(agent.dtype),
            "readout": getattr(agent, "readout", "letter"), "prompt_version": getattr(agent, "prompt_version", "v1"),
            "execution": getattr(agent, "_training_variant", {}),
            "data": {"train": train_digest, "dev": file_fingerprint(str(dev)),
                     "decision_dev": file_fingerprint(str(decisions)) if decisions else None,
                     "replay": file_fingerprint(str(replay)) if replay else None}}


def _decision_group(row):
    group = row.get("group")
    source = None if str(group).startswith(("toolace:", "coco:")) else row.get("source", row.get("dataset"))
    return source, group


def train_multimodal(train_data, dev_data, output, *, model="google/gemma-4-E2B-it", replay_data=None,
                     decision_dev_data=None, config=None, device=None, agent=None, row_validator=None,
                     resume_from=None, reporter=None):
    """Train typed decisions and box grounding with one backbone and optimizer.

    ``dev_data`` supplies box development targets and ``decision_dev_data`` supplies
    decision targets. These two splits govern checkpoint selection.

    An optional rank-zero reporter implements ``start(config, baseline)``,
    ``training_step(step, loss, elapsed, grad_norm, window_size, learning_rates)``,
    and ``evaluation(step, report, *, score, selected, final=False)``. The caller owns its lifecycle.
    """
    cfg = config or TrainingConfig()
    cfg.validate()
    ctx = distributed_context()
    reporter = reporter if ctx.main else None
    if cfg.selection_metric in ('decision_macro', 'harmonic') and not decision_dev_data:
        raise ValueError(cfg.selection_metric + ' selection requires decision_dev_data')
    torch.manual_seed(cfg.seed)
    dev = load_training_rows(dev_data)
    decision_dev = load_rows(decision_dev_data) if decision_dev_data else []
    dev_groups = {row["group"] for row in dev if row.get("group") is not None}
    decision_groups = set()
    for row in decision_dev:
        if row_validator is not None:
            row_validator("decision_dev", row)
        if row.get("group") is not None:
            decision_groups.add(_decision_group(row))

    def check_single_box(row):
        if cfg.slots == 1 and row.get("grounding", {}).get("task") == "multiple":
            raise ValueError("single-box training requires a single-target view; never relabel multi-object annotations as one box")

    def validate_split(row):
        check_single_box(row)
        if row_validator is not None:
            row_validator("train", row)
        group = row.get("group")
        if group in dev_groups:
            raise ValueError("grounding train/dev image groups overlap")
        if _decision_group(row) in decision_groups:
            raise ValueError("grounding train/decision development groups overlap: " + str(group))

    for row in dev:
        check_single_box(row)
        if row_validator is not None:
            row_validator("dev", row)
    rows = _load_training_split(train_data, validate_split, ctx)
    indexed = isinstance(rows, _IndexedTrainingRows)
    agent = agent or MultimodalAgent(model, device=ctx.device if ctx.world_size > 1 else device,
                                     grounding_slots=cfg.slots, max_len=cfg.max_len)
    agent.max_len = cfg.max_len
    agent._video_cache_dir = cfg.video_cache_dir
    agent._video_cache_size = cfg.video_cache_size
    base = agent.model.get_base_model() if _is_adapter_model(agent.model) else agent.model
    if not hasattr(base, "grounding_head"):
        raise ValueError("grounding architecture must be installed before training")
    if cfg.slots == 1 and base.grounding_head.architecture != 'single-v1':
        base.grounding_head = base.grounding_head.to_single()
        agent.detection_trained = False
    if base.grounding_head.slots != cfg.slots:
        raise ValueError('training slots differ from the installed grounding architecture')
    agent.box_confidence_calibration = None
    if cfg.mode == "head":
        agent.model.requires_grad_(False)
        readout = base.decision_scorer if getattr(agent, 'readout', 'letter') == 'candidate' else _active_head(agent.model)
        readout.float().requires_grad_(cfg.train_readout_in_warmup)
    else:
        configure_training(agent, cfg, train_projectors=agent.model_type == 'gemma4')
        base = agent.model.get_base_model() if _is_adapter_model(agent.model) else agent.model
        if agent.model_type.startswith('qwen') and cfg.mode == 'lora':
            mergers = [name for name, _ in base.named_modules() if name.endswith('visual.merger')]
            for name in mergers:
                base.get_submodule(name).float().requires_grad_(True)
            agent.native_trainable_modules = sorted(set(getattr(agent, 'native_trainable_modules', [])) | set(mergers))
    base.grounding_head.float().requires_grad_(True)
    params = [p for p in agent.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optimizer_groups(agent.model, cfg.learning_rate,
        cfg.head_learning_rate, cfg.projector_learning_rate), fused=True if cfg.fused_adamw else None)
    optimizer_summary = [{key: value for key, value in group.items() if key != 'params'} |
        {'parameters': sum(parameter.numel() for parameter in group['params'])} for group in optimizer.param_groups]
    ctx.synchronize_parameters(params)
    replay = []
    if replay_data:
        replay = [row for row in load_rows(replay_data)
                  if row.get("group") not in dev_groups and _decision_group(row) not in decision_groups]
        if agent.model_type not in {"gemma4", "qwen2_5_omni", "qwen2_5_omni_thinker", "gemma3n"}:
            replay = [r for r in replay if not (isinstance(r["state"], dict) and r["state"].get("audio") is not None)]
    rng = random.Random(cfg.seed)
    option_rng = random.Random(cfg.seed + 1009 * (ctx.rank + 1)) if cfg.shuffle_options else None
    order = list(range(len(rows)))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    total = min(cfg.max_steps or 10**12, math.ceil(len(rows) / cfg.global_batch_size) * cfg.epochs)
    steps, best, history = 0, -1., []
    first_epoch, first_offset = 0, 0
    forward_counts = {'geometry': 0, 'decisions': 0}
    execution = {}
    train_decisions = cfg.mode != 'head' or cfg.train_readout_in_warmup
    identity = None
    if cfg.checkpoint_every or resume_from is not None:
        train_digest = rows.sha256 if indexed else file_fingerprint(str(train_data))
        identity = _checkpoint_identity(agent, model, cfg, ctx, total, len(rows), train_digest,
                                        dev_data, decision_dev_data, replay_data)
    if resume_from is None:
        before = _evaluate_development(agent, dev, decision_dev, cfg, ctx)
        if ctx.main:
            agent.save(output / 'initial')
            if cfg.include_initial_selection:
                best = checkpoint_score(before, cfg.selection_metric)
                agent.save(output / 'best')
    else:
        progress, order = load_checkpoint(resume_from, output, agent, ctx, optimizer, identity, rng, option_rng)
        steps, first_epoch, first_offset = progress["steps"], progress["epoch"], progress["next_offset"]
        best, history, before = progress["best"], progress["history"], progress["before"]
        forward_counts, execution = progress["forward_counts"], progress["execution"]
        if ctx.main:
            log_training_event("RESUME", "step=%d" % steps)
    starting_step = steps
    if ctx.main:
        (output / "before.json").write_text(json.dumps(before, indent=2) + "\n")
    if reporter is not None:
        reporter.start(dict(asdict(cfg), starting_step=steps, planned_steps=total, world_size=ctx.world_size,
                            backbone=agent.model_type, train_records=len(rows), box_dev_records=len(dev),
                            decision_dev_records=len(decision_dev), optimizer_groups=optimizer_summary), before)
    ctx.barrier()
    start = time.perf_counter()
    for epoch in range(first_epoch, cfg.epochs):
        if steps >= total:
            break
        if indexed:
            rows.check_unchanged()
        # A resumed epoch already has its shuffled order and next offset in the snapshot.
        if resume_from is None or epoch != first_epoch:
            rng.shuffle(order)
        offset_start = first_offset if epoch == first_epoch else 0
        for offset in range(offset_start, len(order), cfg.global_batch_size):
            window = [rows[i] for i in order[offset:offset + cfg.global_batch_size]]
            window_size = len(window)
            if replay:
                replay_count = int(window_size * cfg.replay_fraction)
                if replay_count:
                    window[-replay_count:] = rng.choices(replay, k=replay_count)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.
            positive_targets = [0, 0]  # Single-box and set targets, in that order.
            geometry_forwards, decision_forwards = 0, 0
            _set_training_mode(agent, cfg)
            if not execution:
                execution = {'training_mode_during_updates': agent.model.training,
                    'checkpointed_training_modules': sum(bool(getattr(module, 'gradient_checkpointing', False)
                        or getattr(module, 'activation_checkpointing', False)) and module.training
                        for module in agent.model.modules())}
            local_rows = _training_rows_for_rank(window, ctx.rank, ctx.world_size, cfg)
            # Weight each microbatch by its share of the global window before summing rank gradients.
            augmentation_step = steps if steps >= total // 3 else None
            for chunk, inputs, multiple in _box_microbatches(agent, local_rows, cfg, augmentation_step=augmentation_step):
                with _activation_offload_context(inputs, cfg):
                    result = agent._grounding_outputs(inputs, multiple=multiple)
                    geometry_forwards += 1
                    loss, _ = grounding_loss(result, [row['grounding']['boxes'] for row in chunk], multiple=multiple,
                        ignored=[row['grounding'].get('ignored', []) for row in chunk],
                        quality_matched_only=cfg.quality_matched_only, collect_components=False)
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise RuntimeError("nonfinite grounding loss")
                (loss * len(chunk) / window_size).backward()
                loss_sum += loss_value * len(chunk)
                positive_targets[int(multiple)] += sum(bool(row['grounding']['boxes']) for row in chunk)
            for row in local_rows:
                if cfg.batch_decisions or not train_decisions or 'grounding' in row:
                    continue
                qid, qdef = next(iter(row["questions"].items()))
                request, question = record_input(agent, row, qid, _training_question(qdef, option_rng))
                inputs, q, _ = agent._prepare(request, question)
                values = decision_target(row, qid, q)
                with _activation_offload_context(inputs, cfg):
                    logits = agent._logits(inputs, len(values))
                    decision_forwards += 1
                if q.get('option_order') is not None:
                    option_order = torch.as_tensor(q['option_order'], device=agent.device)
                    logits = logits[:, torch.argsort(option_order)]
                target = torch.tensor(values, device=agent.device)
                if cfg.decision_ordinal_weight or cfg.decision_brier_weight:
                    loss, _ = decision_loss(
                        logits, target.unsqueeze(0), torch.ones_like(logits, dtype=torch.bool),
                        torch.tensor([QTYPES[q['t']]], device=agent.device),
                        ordinal_weight=cfg.decision_ordinal_weight, brier_weight=cfg.decision_brier_weight,
                        collect_components=False,
                    )
                else:
                    loss = -(target * F.log_softmax(logits[0].float(), -1)).sum()
                if row.get('replay_reference') is not None and cfg.replay_kl_weight:
                    if row.get('replay_reference_identity') != example_hash(row, qid, qdef):
                        raise ValueError('replay reference input/options changed')
                    reference = torch.tensor(row['replay_reference'], device=agent.device, dtype=torch.float32)
                    if reference.shape != target.shape:
                        raise ValueError('replay reference option order/size mismatch')
                    if int(reference.argmax()) == int(target.argmax()) and float(reference.max()) >= .5:
                        loss = loss + cfg.replay_kl_weight * F.kl_div(F.log_softmax(logits[0].float(), -1), reference, reduction='sum')
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise RuntimeError("nonfinite decision loss")
                (loss / window_size).backward()
                loss_sum += loss_value
            if cfg.batch_decisions and train_decisions:
                for chunk, inputs in _decision_microbatches(agent, local_rows, cfg, option_rng=option_rng):
                    with _activation_offload_context(inputs, cfg):
                        loss = _decision_batch_loss(agent, chunk, inputs, cfg)
                        decision_forwards += 1
                    loss_value = float(loss.detach())
                    if not math.isfinite(loss_value):
                        raise RuntimeError('nonfinite decision micro-batch loss')
                    (loss * len(chunk) / window_size).backward()
                    loss_sum += loss_value * len(chunk)
            ctx.sum_gradients(params)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            factor = learning_rate_factor(steps + 1, total, cfg.warmup_ratio, cfg.min_lr_ratio)
            for group in optimizer.param_groups:
                group['lr'] = group['base_lr'] * factor
            optimizer.step()
            steps += 1
            reduced = ctx.sum_values([loss_sum, *positive_targets, geometry_forwards, decision_forwards], agent.device)
            total_loss, single_targets, set_targets, geometry_calls, decision_calls = reduced
            forward_counts['geometry'] += int(geometry_calls)
            forward_counts['decisions'] += int(decision_calls)
            agent.grounding_trained |= bool(single_targets)
            agent.detection_trained |= bool(set_targets)
            # The optimizer updated weights that the fitted probabilities depended on.
            agent.calibrated = False
            agent.modality_calibration = {}
            agent.temperature = [1.] * 3
            agent.temperature_by_options = {}
            agent.ordinal_calibration = {}
            log_step = steps == starting_step + 1 or steps % 10 == 0 or steps == total
            if ctx.main and log_step:
                elapsed = time.perf_counter() - start
                loss = total_loss / window_size
                log_training_event("TRAIN", "step=%d loss=%.5f elapsed=%.1fs ranks=%d" %
                                   (steps, loss, elapsed, ctx.world_size))
                if reporter is not None:
                    rates = {group['name']: group['lr'] for group in optimizer.param_groups}
                    reporter.training_step(steps, loss, elapsed, float(grad_norm.detach()), window_size, rates)
            evaluated = cfg.eval_every and steps < total and steps % cfg.eval_every == 0
            if evaluated:
                metrics = _evaluate_development(agent, dev, decision_dev, cfg, ctx)
                if ctx.main:
                    record = _development_record(metrics, before, cfg, steps, "periodic", best)
                    history.append(record)
                    log_training_event("DEV", json.dumps(record))
                    if record["checkpoint_selected"]:
                        best = record["selection_score"]
                        agent.save(output / 'best')
                    if reporter is not None:
                        reporter.evaluation(steps, record, score=record["selection_score"],
                                            selected=record["checkpoint_selected"])
                ctx.barrier()
            if cfg.checkpoint_every and (steps % cfg.checkpoint_every == 0 or steps == total or evaluated):
                if indexed:
                    rows.check_unchanged()
                progress = {"identity": identity, "steps": steps, "epoch": epoch, "next_offset": offset + window_size,
                            "best": best, "history": history, "before": before, "forward_counts": forward_counts,
                            "execution": execution, "grounding_trained": agent.grounding_trained,
                            "detection_trained": agent.detection_trained}
                save_checkpoint(output, agent, ctx, optimizer, progress, order, rng, option_rng)
            if steps >= total:
                break
        if steps >= total:
            break
    if ctx.main:
        log_training_event("DEV_START", f"step={steps} phase=final")
    after = _evaluate_development(agent, dev, decision_dev, cfg, ctx)
    if ctx.main:
        final_record = _development_record(after, before, cfg, steps, "final", best)
        log_training_event("DEV", json.dumps(final_record))
        agent.save(output / 'last')
        final_score, selected = final_record["selection_score"], final_record["checkpoint_selected"]
        if selected:
            best = final_score
            agent.save(output / 'best')
        if history and history[-1]["step"] == steps:
            history[-1] = final_record
        else:
            history.append(final_record)
        if indexed:
            rows.check_unchanged()
        train_sha256 = identity["data"]["train"] if identity is not None else (
            rows.sha256 if indexed else file_fingerprint(str(train_data)))
        report = {'status': 'complete', 'steps': steps, 'config': asdict(cfg), 'train_records': len(rows),
            'dev_records': len(dev), 'before': before, 'after': after, 'selection_history': history,
            'world_size': ctx.world_size, 'train_sha256': train_sha256,
            'training_data_access': 'indexed_jsonl' if indexed else 'in_memory',
            'forward_passes': forward_counts, 'execution': execution, 'optimizer_groups': optimizer_summary,
            'checkpoint': str(output / ('best' if best >= 0 else 'initial')),
            'final_decision_retention_passed': final_record['decision_retention_passed'],
            'final_grounding_retention_passed': final_record['grounding_retention_passed'],
            'note': 'Development selection uses the best eligible checkpoint and falls back to the initial weights when none qualify.'}
        if cfg.checkpoint_every or resume_from is not None:
            report["resume"] = {"starting_step": starting_step,
                                "latest": str(output / "checkpoint_latest.json") if cfg.checkpoint_every else None}
        _atomic_json(output / "training_report.json", report)
        log_training_event("TRAIN_END", json.dumps(dict(step=steps, checkpoint=report["checkpoint"])))
        if reporter is not None:
            reporter.evaluation(steps, final_record, score=final_score, selected=selected, final=True)
    ctx.barrier()
    return agent


def _visual_row_validator(model, max_len, require_admission):
    # Never silently drop the audio part of a trajectory to make a VLM fit.
    expected_processor = Path(model).resolve()
    verified_processors = set()

    def validate(split, row):
        state = row['state']
        if isinstance(state, dict) and (state.get('audio') is not None or
                (state.get('video') is not None and state.get('video_audio') is not False)):
            raise ValueError('Qwen3.5 requires an admitted visual-only view; audio cannot be discarded: ' + str(row.get('id')))
        admission = row.get('training_admission', {})
        if not isinstance(admission, dict):
            raise ValueError('training_admission must be an object')
        admitted = admission.get('processor')
        if split == 'train' and not admitted and require_admission:
            raise ValueError('Qwen3.5 training requires native processor admission for every training row: '
                             + str(row.get('id')))
        if admitted is not None and (not isinstance(admitted, str) or not admitted):
            raise ValueError('training_admission.processor must be a nonempty path')
        if admitted and admitted not in verified_processors:
            if Path(admitted).resolve() != expected_processor:
                raise ValueError('Training view was admitted using a different backbone processor: ' + str(admitted))
            verified_processors.add(admitted)
        if max_len is not None and admitted and admission.get('max_len') != max_len:
            raise ValueError('Native admission and training context budgets must match')
        if admitted and 'tokens' in admission:
            tokens = admission['tokens']
            if type(tokens) is not int or tokens < 1 or (max_len is not None and tokens > max_len):
                raise ValueError('Native admission token count is outside the training context budget: '
                                 + str(row.get('id')))

    return validate


def validate_visual_training(root, model, max_len=None, require_admission=True, *, train_split='train'):
    validate = _visual_row_validator(model, max_len, require_admission)
    for split in (train_split, 'dev', 'decision_dev'):
        for row in read_records(root / (split + '.jsonl'), verify_media=False):
            validate('train' if split == train_split else split, row)


def _evaluate_selected_checkpoint(output, manifest, suites, config, ctx):
    report_path = output / "training_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if ctx.main else None
    checkpoint, steps = ctx.broadcast((report["checkpoint"], report["steps"]) if ctx.main else None)
    destination = output / "evaluation"
    summary_path = (destination / "summary.json").resolve()
    evaluation = {"status": "running", "report": str(summary_path)}
    if ctx.main:
        report["evaluation"] = evaluation
        _atomic_json(report_path, report)
    settings = BenchmarkSettings(micro_batch=config.decision_eval_micro_batch,
                                grounding_micro_batch=config.grounding_eval_micro_batch,
                                max_micro_tokens=config.max_micro_tokens, video_cache=config.video_cache_dir,
                                video_cache_size=config.video_cache_size)
    summary = run_benchmarks(checkpoint, manifest, suites, destination, ctx=ctx,
                             agent_factory=MultimodalAgent, box_metrics=grounding_metrics,
                             settings=settings, training_steps=steps)
    if ctx.main:
        evaluation["status"] = summary["status"]
        _atomic_json(report_path, report)
    if summary["status"] != "complete":
        raise RuntimeError(f"Benchmark evaluation failed. See {summary_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="laya-multimodal train", description=__doc__)
    parser.add_argument('--model', required=True, help='Local backbone or native checkpoint directory')
    parser.add_argument('--data', required=True, help='Directory with the prepared JSONL splits')
    parser.add_argument('--out', required=True, help='Run and checkpoint directory')
    parser.add_argument('--config', required=True, help='Joint training settings in JSON')
    parser.add_argument('--train-split', choices=['train', 'warmup'], default='train')
    parser.add_argument('--require-original-base', action='store_true')
    parser.add_argument('--visual-only', action='store_true')
    parser.add_argument('--allow-unadmitted', action='store_true',
        help='Allow local JSONL without stored processor receipts; native media and context checks still apply')
    parser.add_argument('--qwen-training-delta', action='store_true',
        help='Use the local PyTorch chunk scan for Qwen3.5 gradient computation')
    parser.add_argument('--resume', help='Run directory or optimizer snapshot to resume with the original model and data')
    parser.add_argument('--deterministic', action='store_true', help='Use deterministic PyTorch training operations')
    parser.add_argument('--text-attention', choices=['sdpa', 'flex_attention'], default='sdpa')
    parser.add_argument('--swanlab', choices=('local', 'online'), help='Record training metrics with SwanLab on rank zero')
    parser.add_argument('--swanlab-project', default='laya-multimodal', help='SwanLab project name')
    parser.add_argument('--swanlab-name', help='Override the SwanLab experiment name derived from --out')
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument('--evaluation-manifest', type=Path,
                            help='Run this frozen benchmark manifest after checkpoint selection')
    evaluation.add_argument('--skip-evaluation', action='store_true',
                            help='Skip post-training benchmarks for this run')
    args = parser.parse_args(argv)
    if args.swanlab and (find_spec('swanlab') is None or (args.swanlab == 'local' and find_spec('swanboard') is None)):
        parser.error("--swanlab requires installing the SwanLab extra: pip install -e '.[multimodal,swanlab]'")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    values = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError('training config must be a JSON object')
    unknown_fields = values.keys() - {field.name for field in fields(TrainingConfig)}
    if unknown_fields:
        raise ValueError('unknown training fields: ' + ', '.join(sorted(unknown_fields)))
    config = TrainingConfig(**values)
    config.validate()
    ctx = distributed_context()

    model_dir = Path(args.model).expanduser()
    checkpoint = model_dir / 'multimodal_config.json'
    if args.require_original_base and (checkpoint.exists() or (model_dir / 'adapter_config.json').exists()):
        raise ValueError('fresh-base training must not load a decision checkpoint or adapter')
    saved = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}
    source = saved.get('backbone', args.model)
    config_dir = model_dir / 'backbone_config' if saved.get('mode') == 'full' else Path(source).expanduser()
    model_type = json.loads((config_dir / 'config.json').read_text(encoding="utf-8"))['model_type']
    if model_type not in {'gemma4', 'qwen3_5'}:
        raise ValueError('joint training requires Gemma 4 or Qwen3.5')
    if args.visual_only != (model_type == 'qwen3_5'):
        raise ValueError('Qwen3.5 requires --visual-only; Gemma4 keeps the full-omni recipe')
    if args.qwen_training_delta and model_type != 'qwen3_5':
        raise ValueError('--qwen-training-delta requires Qwen3.5')
    root = Path(args.data)
    manifest = args.evaluation_manifest
    if manifest is None and args.train_split == 'train' and not args.skip_evaluation:
        manifest = find_benchmark_manifest(root)
    suites = load_benchmark_suites(manifest) if manifest else None
    output = Path(args.out)
    if suites:
        validate_benchmark_outputs(suites, manifest, output / "evaluation")
    row_validator = (_visual_row_validator(source, config.max_len, not args.allow_unadmitted)
                     if args.visual_only else None)
    # Construct the model with the same seed that will be used for training.
    torch.manual_seed(config.seed)
    agent = MultimodalAgent(
        args.model, device=ctx.device, max_len=config.max_len, frames=4, max_audio_seconds=30.,
        use_audio_in_video=not args.visual_only, readout='candidate', prompt_version='v2', grounding_slots=1,
    )
    agent._training_variant = {
        "text_attention": args.text_attention,
        "qwen_training_delta": args.qwen_training_delta,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }
    if args.text_attention != 'sdpa':
        if model_type != 'gemma4':
            raise ValueError('Experimental text attention currently validated for Gemma only')
        agent.model.set_attn_implementation({
            '': 'sdpa', 'text_config': args.text_attention, 'vision_config': 'sdpa', 'audio_config': 'eager',
        })
    inherited_adapters = hasattr(agent.model, 'peft_config')
    base = agent.model.get_base_model() if inherited_adapters else agent.model
    if base.grounding_head.architecture != 'single-v1':
        raise ValueError('expected compact single-box head')
    if args.require_original_base and inherited_adapters:
        raise ValueError('inherited adapters forbidden')
    initialization_path = Path(args.out) / 'initialization.json'
    if ctx.main and (args.resume is None or not initialization_path.exists()):
        initialization_path.parent.mkdir(parents=True, exist_ok=True)
        initialization = {
            'model': str(model_dir.resolve()),
            'seed_before_head_construction': config.seed,
            'original_base': args.require_original_base,
            'readout': agent.readout,
            'prompt_version': agent.prompt_version,
            'grounding_architecture': 'single-v1',
            'inherited_adapters': inherited_adapters,
            'fresh_optimizer': args.resume is None,
            'world_size': ctx.world_size,
            **agent._training_variant,
        }
        _atomic_json(initialization_path, initialization)
    reporter = None
    if ctx.main and args.swanlab:
        from .training.reporting import SwanLabReporter

        reporter = SwanLabReporter(args.out, mode=args.swanlab, project=args.swanlab_project, name=args.swanlab_name)
    with record_training_events(output / "train.log") if ctx.main else nullcontext():
        if ctx.main:
            log_training_event("TRAIN_START", f"split={args.train_split} mode={config.mode} ranks={ctx.world_size}")
        with (
            reporter if reporter is not None else nullcontext(),
            use_qwen_training_delta() if args.qwen_training_delta else nullcontext(),
        ):
            train_multimodal(
                root / (args.train_split + '.jsonl'), root / 'dev.jsonl', args.out, model=args.model,
                decision_dev_data=root / 'decision_dev.jsonl', config=config, agent=agent,
                row_validator=row_validator, resume_from=args.resume, reporter=reporter,
            )
        if suites:
            del base, agent
            gc.collect()
            if ctx.device.type == "cuda":
                torch.cuda.empty_cache()
            _evaluate_selected_checkpoint(output, manifest, suites, config, ctx)


# The former Python names resolve to the same trainer and loader.
GroundingTrainConfig = TrainingConfig
finetune_grounding = train_multimodal
load_grounding_rows = load_training_rows


if __name__ == '__main__':
    main()
