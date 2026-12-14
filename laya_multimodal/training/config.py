"""Recipe options and validation for the native multimodal trainer."""
from __future__ import annotations

from dataclasses import dataclass, fields
import json
import math
from numbers import Real
from pathlib import Path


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
    # Per-request context limit, checked after the native processor expands media.
    # 单条请求的上下文上限，以原生处理器展开媒体后的长度为准。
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
    # Microbatch limits bound padding and memory within each optimizer update.
    # 微批限制控制一次优化器更新内的填充开销和显存占用。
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
    # This schedule ramp applies in every mode, including head warmup and LoRA.
    # 这是各阶段独立的学习率预热比例，头部预热和 LoRA 都适用。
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
    stratify_box_batches: bool = False
    rank_assignment: str = "fixed"
    rank_metrics_every: int = 0
    distributed_grounding_eval: bool = False
    box_learning_rate: float | None = None
    box_ema_decay: float | None = None
    box_dev_view: str | None = None

    def validate(self):
        """Reject malformed recipe values before loading data or initializing a model."""
        if self.mode not in ("head", "lora", "full"):
            raise ValueError("mode must be head, lora or full")
        if self.lora_targets not in ('qv', 'attention', 'all-linear'):
            raise ValueError('lora_targets must be qv, attention or all-linear')
        if self.rank_assignment not in ("fixed", "rotating"):
            raise ValueError("rank_assignment must be fixed or rotating")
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
        for key in ("eval_every", "checkpoint_every", "rank_metrics_every", "video_cache_size"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(key + " must be a nonnegative integer")

        if self.box_dev_view is not None and (
                not isinstance(self.box_dev_view, str) or not self.box_dev_view.strip()):
            raise ValueError("box_dev_view must be a nonempty name or None")
        if self.box_ema_decay is not None and (
                not _is_finite_number(self.box_ema_decay) or not 0 < self.box_ema_decay < 1):
            raise ValueError("box_ema_decay must lie in (0,1) or be None")
        for key in ("learning_rate", "head_learning_rate", "projector_learning_rate", "box_learning_rate"):
            value = getattr(self, key)
            if key in ("projector_learning_rate", "box_learning_rate") and value is None:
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
                    "distributed_grounding_eval",
                    "include_initial_selection", "quality_matched_only", "retention_tagged_only", "batch_decisions",
                    "length_bucketing", "train_readout_in_warmup", "stratify_box_batches"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(key + " must be boolean")
        if self.video_cache_dir is not None and (not isinstance(self.video_cache_dir, str) or not self.video_cache_dir):
            raise ValueError('video_cache_dir must be a nonempty local path or None')


def load_training_config(path):
    """Read a JSON recipe and reject unknown settings before model startup."""
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError('training config must be a JSON object')
    unknown_fields = values.keys() - {field.name for field in fields(TrainingConfig)}
    if unknown_fields:
        raise ValueError('unknown training fields: ' + ', '.join(sorted(unknown_fields)))
    config = TrainingConfig(**values)
    config.validate()
    return config
