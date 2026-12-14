"""Local dataset records with System One requests, labels and file references."""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List

from .decisions.image_assets import bind_image_references
from .decisions.questions import render_options, serialize_state
from .decisions.systemone import adapt_systemone_question

MEDIA_FIELDS = ("image", "audio", "video")
MEDIA_CONTROLS = ("sampling_rate", "video_audio", "video_bounds", "video_frames", "video_encoding")
BOX_EDGES = ("left", "top", "right", "bottom")
_POSITIONAL_OPTION = re.compile(
    r"\b(?:all|none|both|neither|any) of (?:the )?(?:above|below|other (?:options|choices))\b"
    r"|\b(?:first|last|previous|next) (?:option|choice|answer)\b"
    r"|\b(?:option|choice|answer|candidate)\s+(?:\([a-z0-9]+\)|[a-z]\b|\d+\b)",
    re.IGNORECASE,
)
_LETTER_PAIR = re.compile(r"\b[A-Z]\s+(?:and|or|&|plus|/)\s+[A-Z]\b")


def _resolve_media_path(value, directory, verify):
    path = Path(value)
    path = path if path.is_absolute() else directory / path
    if verify and not path.is_file():
        raise FileNotFoundError("missing media file: " + str(path))
    return str(path)


def _resolve_file_part(asset, media_files, used_parts, directory, verify):
    if not isinstance(asset, dict) or not isinstance(asset.get("part"), str) or not asset["part"].strip():
        raise ValueError("local asset needs a named file part")
    name = asset["part"]
    if name not in media_files:
        raise ValueError("file part has no media_files entry: " + name)
    if name in used_parts:
        raise ValueError("each asset needs a distinct file part: " + name)
    used_parts.add(name)
    return _resolve_media_path(media_files[name], directory, verify)


def _adapt_request_question(question):
    question = adapt_systemone_question(question)
    if isinstance(question, dict) and question.get("type") == "box":
        instructions = question.get("instructions")
        if isinstance(instructions, (dict, list)):
            return {**question, "instructions": serialize_state(instructions)}
    return question


def _restore_option_orders(questions, orders):
    restored = dict(questions)
    for qid, order in orders.items():
        question = questions.get(qid)
        if not isinstance(question, dict):
            raise ValueError("option_orders needs a question object for " + qid)
        if (not isinstance(order, list) or not all(type(index) is int for index in order)
                or sorted(order) != list(range(len(order)))):
            raise ValueError("invalid option order for " + qid)
        question = restored[qid] = {**question, "option_order": order}
        if question.get("type") == "choice":
            criteria = question.get("criteria")
            if not isinstance(criteria, (dict, list)) or len(criteria) != len(order):
                raise ValueError("option order and criteria differ in size for " + qid)
            # The wire request lists choices in display order. Labels use the original order.
            # 请求按呈现顺序列出候选项，训练标签对应原始候选顺序。
            entries = list(criteria.items()) if isinstance(criteria, dict) else criteria
            original = [entry for _, entry in sorted(zip(order, entries))]
            question["criteria"] = dict(original) if isinstance(criteria, dict) else original
    return restored


def _normalize_request(row, request, directory, verify_media):
    if not isinstance(request, dict) or "state" in row or "questions" in row:
        raise ValueError("provide either a request envelope or state and questions")
    if "state" not in request or "questions" not in request:
        raise ValueError("request needs state and questions")
    state = row["state"] = request["state"]
    questions = request["questions"]
    if isinstance(questions, dict):
        questions = {qid: _adapt_request_question(question) for qid, question in questions.items()}
    orders = row.pop("option_orders", {})
    if not isinstance(orders, dict) or (orders and not isinstance(questions, dict)):
        raise ValueError("option_orders must be keyed by question name")
    row["questions"] = _restore_option_orders(questions, orders) if orders else questions

    media_files = row.pop("media_files", {})
    if not isinstance(media_files, dict):
        raise ValueError("media_files must be an object of local paths")
    used_parts = set()
    assets = request.get("assets", {})
    if not isinstance(assets, dict):
        raise ValueError("assets must be an object")
    if assets:
        if any(not ref.strip() for ref in assets):
            raise ValueError("image references must be nonempty")
        if any(not isinstance(asset, dict) or asset.get("type", "image") != "image" for asset in assets.values()):
            raise ValueError("System One dataset assets must be images")
        row["_image_assets"] = {ref: _resolve_file_part(asset, media_files, used_parts, directory, verify_media)
                                for ref, asset in assets.items()}
    native_media = {}
    for kind in MEDIA_FIELDS:
        value = request.get(kind)
        if value is None:
            continue
        if isinstance(value, list) and (not value or kind == "video"):
            raise ValueError("each request needs one video part or nonempty image/audio parts")
        parts = value if isinstance(value, list) else [value]
        paths = [_resolve_file_part(part, media_files, used_parts, directory, verify_media) for part in parts]
        native_media[kind] = paths if isinstance(value, list) else paths[0]
    if used_parts != media_files.keys():
        raise ValueError("each media_files entry needs a matching asset or media part")
    if native_media:
        if assets:
            raise ValueError("combine media through the native extension or through image assets")
        row["state"] = {"text": state, **native_media,
                        **{key: request[key] for key in MEDIA_CONTROLS if key in request}}
    elif not assets and isinstance(state, dict) and any(key in state for key in MEDIA_FIELDS):
        # Media-like keys in a structured System One state can hold application data.
        # System One 的结构化状态中，同名媒体字段也可能存放业务数据。
        row["state"] = serialize_state(state)


def _resolve_state_media(row, directory, verify_media):
    state = row.get("state")
    if isinstance(state, dict) and any(state.get(key) is not None for key in MEDIA_FIELDS):
        state = row["state"] = {**state}
        for key in MEDIA_FIELDS:
            value = state.get(key)
            if value is not None:
                state[key] = ([_resolve_media_path(path, directory, verify_media) for path in value]
                              if isinstance(value, list) else _resolve_media_path(value, directory, verify_media))


def _normalize_supervision(row):
    questions = row["questions"]
    if any(isinstance(question, dict) and "label" in question for question in questions.values()):
        expected = dict(row.get("expected", {}))
        questions = row["questions"] = {qid: {**question} for qid, question in questions.items()}
        for qid, question in questions.items():
            if "label" in question:
                label = question.pop("label")
                if qid in expected and expected[qid] != label:
                    raise ValueError("disagreeing labels for question " + qid)
                expected[qid] = label
            question.pop("src", None)
        row["expected"] = expected
        metadata = row.get("_meta")
        if isinstance(metadata, dict):
            for name, key in (("id", "id"), ("group", "group_id"), ("source", "source")):
                if key in metadata:
                    row.setdefault(name, metadata[key])
    if "grounding" not in row and len(questions) == 1:
        qid, question = next(iter(questions.items()))
        answer = row.get("expected", {}).get(qid)
        if isinstance(question, dict) and question.get("type") == "box" and isinstance(answer, dict) and answer.get("type") == "box":
            # Box losses consume edges in a fixed order independent of JSON key order.
            # Box 损失按固定顺序读取边界坐标，与 JSON 键的排列无关。
            coordinates = answer.get("box")
            if not isinstance(coordinates, dict) or set(coordinates) != set(BOX_EDGES):
                raise ValueError("Box supervision needs four named coordinates")
            row["grounding"] = {"task": "single", "boxes": [[coordinates[key] for key in BOX_EDGES]],
                                "ignored": row.get("ignored_boxes", [])}


def normalize_record(row, directory, *, verify_media=True):
    """Load labelled native, Kev or System One records into the local trainer's layout."""
    if not isinstance(row, dict):
        raise ValueError("each record must be an object")
    row = {**row}
    for key in ("expected", "gold"):
        if key in row and not isinstance(row[key], dict):
            raise ValueError(key + " must be keyed by question name")
    request = row.pop("request", None)
    if request is not None:
        _normalize_request(row, request, directory, verify_media)
    else:
        _resolve_state_media(row, directory, verify_media)

    questions = row.get("questions")
    if "state" not in row or not isinstance(questions, dict) or not questions:
        raise ValueError("record needs state and a nonempty questions object")
    _normalize_supervision(row)
    return row


def read_records(path, *, verify_media=True, shard=None):
    """Read records, optionally parsing only one (rank, world_size) shard."""
    path = Path(path).resolve()
    rank, world_size = shard if shard is not None else (0, 1)
    if not 0 <= rank < world_size:
        raise ValueError("shard rank must be within world_size")
    with path.open("rb") as stream:
        # Shard by record position and retain physical line numbers for errors.
        # 按有效记录的位置分片，错误信息使用文件中的实际行号。
        lines = ((number, line) for number, line in enumerate(stream, 1)
                 if line.strip() and not line.lstrip().startswith(b"#"))
        for line_number, line in islice(lines, rank, None, world_size):
            try:
                yield normalize_record(json.loads(line), path.parent, verify_media=verify_media)
            except FileNotFoundError as error:
                raise FileNotFoundError("%s:%d: %s" % (path, line_number, error)) from error
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError("%s:%d: %s" % (path, line_number, error)) from error


def partition_records(rows):
    """Separate normalized decisions and Box rows while preserving order within each task."""
    decisions, boxes = [], []
    for row in rows:
        (boxes if "grounding" in row else decisions).append(row)
    return decisions, boxes


def load_rows(path):
    """Read native decision JSONL or labelled System One and Kev records."""
    rows = list(read_records(path))
    if not rows:
        raise ValueError("empty multimodal dataset: %s" % path)
    if any(not ("expected" in row or "gold" in row) for row in rows):
        raise ValueError("%s needs expected (or gold) labels" % path)
    return rows


def input_modality(state):
    """Return the reporting and calibration modality of a normalized model input."""
    # Group mixed inputs by their primary modality, with audiovisual clips counted as video.
    # 混合输入按主要模态分组，带音轨的视频仍归为视频。
    return next((key for key in ("video", "audio", "image")
                 if isinstance(state, dict) and state.get(key) is not None), "text")


def record_modality(row):
    return "image" if row.get("_image_assets") else input_modality(row["state"])


def record_media(row):
    if row.get("_image_assets"):
        yield from row["_image_assets"].values()
        return
    state = row["state"]
    if isinstance(state, dict):
        for kind in MEDIA_FIELDS:
            value = state.get(kind)
            if value is not None:
                yield from value if isinstance(value, list) else (value,)


@lru_cache(maxsize=524288)
def _media_hash(path, modified_ns, size):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprints(row):
    state = row["state"]
    keys = set()
    if row.get("group") is not None:
        keys.add(("group", row.get("dataset", ""), str(row["group"])))
    paths = tuple(record_media(row))
    for path in paths:
        stat = Path(path).stat()
        keys.add(("media", _media_hash(str(path), stat.st_mtime_ns, stat.st_size)))
    if not paths:
        text = json.dumps(state, ensure_ascii=False, sort_keys=True)
        if state in ("", "{}", "[]", "null", None) or state == {} or state == []:
            # An empty shared context is not the problem text: the question carries it.
            text += json.dumps(row["questions"], ensure_ascii=False, sort_keys=True)
        keys.add(("text", text))
    return keys


def check_splits(**splits):
    """Reject exact-media and source-group overlap before loading any model."""
    seen = {}
    for name, rows in splits.items():
        for row in rows or []:
            for key in _fingerprints(row):
                if key in seen and seen[key] != name:
                    raise ValueError("data leakage between %s and %s: %s" % (seen[key], name, key))
                seen[key] = name


def example_hash(row, qid, qdef):
    content = [row["state"], qid, qdef]
    if row.get("_image_assets"):
        content.append(row["_image_assets"])
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def target_from_gold(q: Dict[str, Any], gold_q: Dict[str, Any]) -> List[float]:
    """Return the normalized target distribution for an internal question, in option order.

    `gold_q["probabilities"]` is keyed by choice label, by `"false"`/`"true"` for noul, and by
    the level index as a string for score -- the `{state, questions, gold}` schema in
    `docs/finetune.md`. A choice label that is not a string is also looked up as its JSON key.
    A row whose probabilities sum to zero becomes uniform. A negative or
    non-finite probability raises `ValueError`.
    """
    probs = gold_q["probabilities"]
    if not isinstance(probs, Mapping):
        raise ValueError("gold probabilities must be keyed by option")

    def get(key, default):
        return probs.get(key, probs.get(str(key), default))

    t, crit = q["t"], q["crit"]
    if t == "choice":
        target = [float(get(k, 0.0)) for k in crit.keys()]
    elif t == "noul":
        target = [float(get("false", 0.5)), float(get("true", 0.5))]
    else:
        target = [float(get(str(i), 0.0)) for i in range(len(crit))]
    if any(not math.isfinite(v) or v < 0 for v in target):
        raise ValueError("probabilities must be finite and non-negative, got %r" % (target,))
    total = sum(target)
    if math.isinf(total):
        # The weights are finite, but their sum can still overflow.
        scale = max(target)
        target = [value / scale for value in target]
        total = sum(target)
    if total > 0:
        return [v / total for v in target]
    return [1.0 / len(target)] * len(target)


def target_from_expected(q: Dict[str, Any], expected_val: Any,
                         label_smoothing: float = 0.0) -> List[float]:
    """Return the normalized target distribution from one expected answer, in option order.

    `expected_val` is:
    - a choice label (str or value matching a criterion) for choice questions
    - a boolean for noul questions
    - an integer level index or level string for score questions

    When `label_smoothing > 0`, smooths probability mass uniformly:
    target[i] = (1 - eps) * one_hot[i] + eps / K.
    """
    if isinstance(label_smoothing, bool) or not (0.0 <= label_smoothing < 1.0):
        raise ValueError("label_smoothing must be in [0, 1), got %r" % (label_smoothing,))

    t, crit = q["t"], q["crit"]
    k = len(render_options(q))
    idx = None
    fraction = 0.0

    if t == "choice":
        keys = list(crit.keys())
        if expected_val in crit:
            idx = keys.index(expected_val)
        else:
            str_expected = str(expected_val)
            for i, key in enumerate(keys):
                if str(key) == str_expected:
                    idx = i
                    break
        if idx is None:
            raise ValueError("expected answer %r not found in choice options %r" % (expected_val, keys))
    elif t == "noul":
        if isinstance(expected_val, bool):
            idx = 1 if expected_val else 0
        elif isinstance(expected_val, (int, float)):
            if expected_val in (0, 1) or expected_val in (0.0, 1.0):
                idx = int(expected_val)
            else:
                raise ValueError("numeric noul expected answer must be 0 or 1, got %r" % (expected_val,))
        elif isinstance(expected_val, str):
            lower = expected_val.strip().lower()
            if lower in ("true", "1", "yes"):
                idx = 1
            elif lower in ("false", "0", "no"):
                idx = 0
        if idx is None:
            raise ValueError("expected answer %r cannot be parsed as a noul boolean" % (expected_val,))
    else:  # score
        keys = list(crit) if isinstance(crit, dict) else [str(i) for i in range(k)]
        if isinstance(expected_val, str) and expected_val in keys:
            idx = keys.index(expected_val)
        else:
            level = None
            if not isinstance(expected_val, bool):
                try:
                    level = float(expected_val)
                except (ValueError, TypeError):
                    pass
            if level is None:
                label = str(expected_val)
                idx = next((i for i, key in enumerate(keys) if str(key) == label), None)
                if idx is None:
                    raise ValueError("expected answer %r not found in score levels %r" % (expected_val, keys))
            else:
                if not 0.0 <= level <= k - 1:
                    raise ValueError("expected score %r out of bounds [0, %d]" % (expected_val, k - 1))
                idx = int(level)
                fraction = level - idx

    target = [0.0] * k
    target[idx] = 1.0 - fraction
    if fraction:
        target[idx + 1] = fraction
    if label_smoothing > 0.0:
        smooth_val = label_smoothing / k
        target = [(1.0 - label_smoothing) * v + smooth_val for v in target]
    return target


def decision_target(row, qid, question):
    """Read the target in canonical option order, preferring soft labels when supplied."""
    if qid in row.get("gold", {}):
        return target_from_gold(question, row["gold"][qid])
    return target_from_expected(question, row["expected"][qid])


def record_input(agent, row, qid, question):
    images = row.get("_image_assets")
    if not images:
        return agent._input(row["state"]), question
    # Bind the complete request so a question can use only a subset of request assets.
    # 先绑定完整请求，再按当前问题使用其中相关的图片。
    questions = {**row["questions"], qid: question}
    request, questions = bind_image_references(row["state"], questions, images, resolve_boxes=len(images) > 1)
    return request, questions[qid]


def can_shuffle_choice(question):
    """Keep the supplied order when option text or instructions refer to positions."""
    if question.get("type") != "choice" or question.get("option_order") is not None:
        return False
    criteria = question["criteria"]
    if isinstance(criteria, dict):
        options = [label if value in (None, "") else value for label, value in criteria.items()]
    else:
        options = criteria
    for value in (question.get("instructions", ""), *options):
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if _POSITIONAL_OPTION.search(text) or _LETTER_PAIR.search(text):
            return False
    return True


def microbatch_needs_flush(size, longest_input_tokens, sample_limit, padded_token_limit):
    """Check whether adding a record would exceed the packing limits."""
    # The processor enforces the request context limit. A valid singleton can exceed the packing budget.
    # 处理器检查单条上下文长度。符合上下文限制的样本可单独运行，即便超出合批预算。
    return size > 0 and (size >= sample_limit or (
        padded_token_limit is not None and longest_input_tokens * (size + 1) > padded_token_limit
    ))


def collate_multimodal_inputs(examples, pad_token_id):
    """Left-pad text and concatenate padded native media tensors in request order.

    Each request was processed independently, so image patches and audio features can have
    different lengths. Position padding is -1, which the Gemma processor uses for absent patches.
    """
    import torch
    from torch.nn import functional as F

    result = {}
    sequence_keys = {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}
    for key in set().union(*(example.keys() for example in examples)):
        values = [example[key] for example in examples if key in example]
        if key == "_candidate_positions":
            # Left padding shifts valid token positions and preserves the negative sentinel.
            # 左补齐会移动有效 token 的索引，负数占位值保持原样。
            length = max(example["input_ids"].shape[-1] for example in examples)
            values = [torch.where(example[key] < 0, example[key], example[key] + length - example["input_ids"].shape[-1])
                      for example in examples]
        if not all(isinstance(value, torch.Tensor) for value in values):
            raise ValueError("cannot batch a non-tensor processor field: " + key)
        if any(value.ndim != values[0].ndim for value in values):
            raise ValueError("inconsistent processor dimensions for " + key)
        sizes = [max(value.shape[axis] for value in values) for axis in range(1, values[0].ndim)]
        padded = []
        for value in values:
            widths = []
            for axis in reversed(range(1, value.ndim)):
                difference = sizes[axis - 1] - value.shape[axis]
                widths.extend([difference, 0] if key in sequence_keys else [0, difference])
            fill = pad_token_id if key == "input_ids" else -1 if key in {"image_position_ids", "video_position_ids", "_candidate_positions"} else 0
            padded.append(F.pad(value, widths, value=fill) if widths else value)
        result[key] = torch.cat(padded, dim=0)
    return result
