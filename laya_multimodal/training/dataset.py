"""Training-specific supervision checks and indexed JSONL access."""
from __future__ import annotations

from array import array
import hashlib
import json
import os
from pathlib import Path
import threading

from ..data import decision_target, load_rows, normalize_record, partition_records, read_records, record_modality
from ..models.grounding import validate_boxes
from ..models.multimodal import MultimodalAgent


_SCHEDULING_MODALITIES = ("text", "image", "audio", "video")
_SCHEDULING_BOX_TASKS = (None, "single", "multiple")


def scheduling_tokens(row):
    """Use zero for unmeasured lengths in both the index and the live batch."""
    admission = row.get("training_admission")
    tokens = admission.get("tokens") if isinstance(admission, dict) else None
    return tokens if type(tokens) is int and tokens > 0 else 0


def validate_training_row(row):
    """Validate the single training target after transport normalization."""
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
        validate_training_row(row)
    if not rows:
        raise ValueError("empty training dataset: " + str(path))
    return rows


def load_development_rows(path, decision_path=None):
    """Read a mixed dev split or the two files of an earlier training run."""
    rows = load_training_rows(path)
    decisions, boxes = partition_records(rows)
    if decision_path is None or Path(decision_path).resolve() == Path(path).resolve():
        return decisions, boxes
    if decisions and boxes:
        raise ValueError("mixed dev.jsonl already contains decisions, remove the separate decision_dev.jsonl")
    # Separate files may use Noul as a legacy object-presence target in the Box split.
    # 旧版双文件中的定位集可能含目标存在性判断，保留其原有指标口径。
    return load_rows(decision_path), rows


class IndexedTrainingRows:
    """Read validated JSONL rows by byte offset for large training splits."""

    def __init__(self, path, validate_split, *, index=None):
        self.path = Path(path).resolve()
        self.offsets = array('Q')
        self._tokens = array('I')
        self._row_kinds = bytearray()
        self._large_token_counts = {}
        if index is None:
            file_signature, self.sha256 = self._build_index(validate_split)
        else:
            file_signature, self.sha256, offsets, tokens, row_kinds, self._large_token_counts = index
            self.offsets.frombytes(offsets)
            self._tokens.frombytes(tokens)
            self._row_kinds.extend(row_kinds)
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
        token_limit = (1 << (8 * self._tokens.itemsize)) - 1
        with self.path.open('rb') as stream:
            file_signature = self._file_signature(os.fstat(stream.fileno()))
            for line_number, line in enumerate(stream, 1):
                # Fingerprint the entire file, including lines outside the training index.
                # 为整个文件计算指纹，包括索引跳过的注释和空行。
                digest.update(line)
                if line.strip() and not line.lstrip().startswith(b"#"):
                    try:
                        row = normalize_record(json.loads(line), self.path.parent, verify_media=False)
                        validate_training_row(row)
                        tokens = scheduling_tokens(row)
                        if tokens > token_limit:
                            self._large_token_counts[len(self.offsets)] = tokens
                            tokens = 0
                        self._tokens.append(tokens)
                        modality = _SCHEDULING_MODALITIES.index(record_modality(row))
                        task = _SCHEDULING_BOX_TASKS.index(row.get("grounding", {}).get("task"))
                        self._row_kinds.append(modality * len(_SCHEDULING_BOX_TASKS) + task)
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
        return (self.file_signature, self.sha256, self.offsets.tobytes(), self._tokens.tobytes(),
                bytes(self._row_kinds), self._large_token_counts)

    def scheduling_rows(self, indices):
        """Read scheduling fields without loading or normalizing the JSONL window."""
        rows = []
        for index in indices:
            if index < 0:
                index += len(self)
            if not 0 <= index < len(self):
                raise IndexError(index)
            modality, task = divmod(self._row_kinds[index], len(_SCHEDULING_BOX_TASKS))
            tokens = self._large_token_counts.get(index, self._tokens[index])
            state = {_SCHEDULING_MODALITIES[modality]: True} if modality else {}
            row = {"row_index": index, "state": state, "training_admission": {"tokens": tokens}}
            if task:
                row["grounding"] = {"task": _SCHEDULING_BOX_TASKS[task]}
            rows.append(row)
        return rows

    def check_unchanged(self):
        # The pathname and the open descriptor must still refer to the indexed revision.
        # 同时校验路径和已打开的文件描述符，识别原地修改和文件替换。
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
        # Read only the record line, since this range may include later comments or blanks.
        # 字节区间可能覆盖后续注释或空行，只解析首行训练记录。
        return normalize_record(json.loads(block.partition(b"\n")[0]), self.path.parent, verify_media=False)

    def __iter__(self):
        self.check_unchanged()
        for index in range(len(self)):
            yield self[index]


def load_indexed_training_rows(path, validate_split, ctx):
    """Build a validated index once and share it across training ranks."""
    if ctx.world_size == 1:
        return IndexedTrainingRows(path, validate_split)
    payload = rows = None
    if ctx.main:
        try:
            rows = IndexedTrainingRows(path, validate_split)
        except (OSError, ValueError) as exc:
            # Share rank zero's validation error before the other ranks open their readers.
            # 先广播 rank 0 的校验错误，再由其他 rank 决定是否打开数据文件。
            payload = str(exc), None
        else:
            payload = None, rows.share_index()
    error, index = ctx.broadcast(payload)
    if error is not None:
        raise ValueError(error)
    return rows if ctx.main else IndexedTrainingRows(path, validate_split, index=index)


def load_training_split(path, validate_split, ctx):
    """Select an indexed or in-memory reader for the training split."""
    file_probe = None
    if ctx.main:
        try:
            file_probe = None, Path(path).stat().st_size >= 128 * 1024**2
        except OSError as error:
            if ctx.world_size == 1:
                raise
            # All ranks need the outcome before they can choose a loading path.
            # 各 rank 根据同一次文件检查选择相同的加载分支。
            file_probe = str(error), False
    error, use_index = ctx.broadcast(file_probe)
    if error is not None:
        raise ValueError(error)
    if use_index:
        return load_indexed_training_rows(path, validate_split, ctx)
    rows = load_training_rows(path)
    for row in rows:
        validate_split(row)
    return rows


def visual_row_validator(model, max_len, require_admission):
    """Check Qwen's visual-only view against the processor used for admission."""
    # Reject audio-bearing rows to preserve the meaning of visual-only supervision.
    # 纯视觉训练拒绝含音频的记录，避免丢失标签所依据的音频信息。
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
    validate = visual_row_validator(model, max_len, require_admission)
    for split in (train_split, 'dev', 'decision_dev'):
        path = root / (split + '.jsonl')
        if split == 'decision_dev' and not path.is_file():
            continue
        for row in read_records(path, verify_media=False):
            validate('train' if split == train_split else split, row)
