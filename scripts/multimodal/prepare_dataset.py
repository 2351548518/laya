"""Build a local dataset with native splits and a single evaluation manifest."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laya_multimodal.models.multimodal import MultimodalAgent
from laya_multimodal.data import (
    BOX_EDGES, MEDIA_CONTROLS, MEDIA_FIELDS, can_shuffle_choice, decision_target, normalize_record, record_modality,
)
from laya_multimodal.decisions.systemone import (
    SystemOneRequestError, SystemOneValidationError, validate_systemone_question,
)
from laya_multimodal.evaluation.native_benchmarks import NATIVE_EVALUATION_ROLES
from laya_multimodal.training.dataset import validate_training_row

try:
    from orjson import dumps as encode_json, loads
except ImportError:
    loads = json.loads

    def encode_json(record):
        return json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


@lru_cache(maxsize=131072)
def resolved_media(path, directory, destination):
    local = (directory / path).resolve(strict=True)
    if not local.is_file():
        raise ValueError("media path must be a local file: " + str(local))
    return os.path.relpath(local, destination)


def _structured(value):
    return isinstance(value, (str, list, dict))


def systemone_question(question):
    if not isinstance(question, dict) or set(question) - {"type", "instructions", "criteria"}:
        return False
    try:
        validate_systemone_question(question, ["question"])
    except (SystemOneRequestError, SystemOneValidationError):
        return False
    return True


def _hard_label(question, target):
    index = target.index(1.)
    kind = question["type"]
    if kind == "choice":
        return list(question["criteria"])[index]
    return bool(index) if kind == "noul" else index


def _supervision(record, row, questions):
    expected, gold = dict(row.get("expected", {})), dict(row.get("gold", {}))
    for qid, question in questions.items():
        MultimodalAgent._check_question(qid, question)
        if question["type"] == "box":
            truth = row["grounding"]
            for box in truth["boxes"] + truth.get("ignored", []):
                if (len(box) != 4 or not all(math.isfinite(value) for value in box)
                        or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
                    raise ValueError("invalid normalized box")
            if truth["task"] == "single" and len(truth["boxes"]) == 1:
                expected[qid] = {"type": "box", "box": dict(zip(BOX_EDGES, truth["boxes"][0])),
                                 "confidence": None}
                record.pop("grounding", None)
                if truth.get("ignored"):
                    record["ignored_boxes"] = truth["ignored"]
            continue
        raw = gold.get(qid)
        if raw is not None:
            probabilities = raw["probabilities"]
            keys = (list(question["criteria"]) if question["type"] == "choice"
                    else ["false", "true"] if question["type"] == "noul"
                    else [str(i) for i in range(len(question["criteria"]))])
            if (not isinstance(probabilities, dict) or not probabilities
                    or not set(probabilities) <= {str(key) for key in keys}
                    or any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in probabilities.values())
                    or not sum(probabilities.values())):
                raise ValueError("invalid gold probability vector for " + qid)
        target = decision_target(row, qid, MultimodalAgent._to_internal(question))
        if max(target) == 1.:
            label = _hard_label(question, target)
            if qid not in expected or raw is None or expected[qid] == label:
                expected[qid] = label
                gold.pop(qid, None)
    if expected:
        record["expected"] = expected
    if gold:
        record["gold"] = gold


def export_record(row, directory, destination, model):
    questions = {}
    for qid, question in row["questions"].items():
        question = {**question}
        if (question["type"] == "choice" and isinstance(question.get("criteria"), list)
                and all(isinstance(label, str) for label in question["criteria"])):
            MultimodalAgent._check_question(qid, question)
            question["criteria"] = dict.fromkeys(question["criteria"])
        questions[qid] = question
    state = row["state"]
    request = {"model": model, "state": state}
    record = {key: value for key, value in row.items() if key not in {"state", "questions", "expected", "gold"}}
    record["request"] = request
    _supervision(record, row, questions)
    fixed = {}
    wire_questions = {}
    for qid, question in questions.items():
        wire = wire_questions[qid] = {**question}
        order = wire.pop("option_order", None)
        if order is not None:
            fixed[qid] = order
            if wire["type"] == "choice":
                criteria = wire["criteria"]
                if isinstance(criteria, dict):
                    entries = list(criteria.items())
                    wire["criteria"] = dict(entries[index] for index in order)
                else:
                    wire["criteria"] = [criteria[index] for index in order]
    request["questions"] = wire_questions
    if fixed:
        record["option_orders"] = fixed
    media = {key: state[key] for key in MEDIA_FIELDS if isinstance(state, dict) and state.get(key) is not None}
    if media:
        request["state"] = state.get("text", "")
        parts, files = {}, {}
        for kind, value in media.items():
            values = value if isinstance(value, list) else [value]
            names = ["__laya_media_%s_%d__" % (kind, i) for i in range(len(values))]
            files.update({name: resolved_media(path, directory, destination) for name, path in zip(names, values)})
            specs = [{"part": name} for name in names]
            parts[kind] = specs if isinstance(value, list) else specs[0]
        record["media_files"] = files
        if set(media) == {"image"}:
            request["state"] = [*files, state.get("text", "")]
            request["assets"] = {name: {"type": "image", "part": name} for name in files}
        else:
            request.update(parts)
            request.update({key: state[key] for key in MEDIA_CONTROLS if key in state})
    modality = next((key for key in ("video", "audio", "image") if key in media), "text")
    return record, modality


def _prepare_record(row, directory, destination, model):
    if not isinstance(row, dict):
        raise ValueError("each record must be an object")
    if "request" in row:
        # Keep wire order and asset references intact. Only local paths need rebasing.
        # 保留请求中的候选顺序和资源引用，只重算本地媒体的相对路径。
        normalized = normalize_record(row, directory, verify_media=False)
        record = dict(row)
        if "media_files" in row:
            record["media_files"] = {key: resolved_media(path, directory, destination)
                                     for key, path in row["media_files"].items()}
        if model is not None:
            record["request"] = {**row["request"], "model": model}
        return record, normalized, record_modality(normalized)
    if "_meta" in row:
        row = normalize_record(row, directory, verify_media=False)
    record, modality = export_record(row, directory, destination, model or "multimodal")
    return record, normalize_record(record, destination, verify_media=False), modality


def build_split(source, target, destination, model, check_training=False):
    counts, compatibility, sources, tasks = Counter(), Counter(), Counter(), Counter()
    checksum, output_checksum = hashlib.sha256(), hashlib.sha256()
    with source.open("rb") as stream, target.open("wb") as output:
        for line_number, line in enumerate(stream, 1):
            checksum.update(line)
            if not line.strip() or line.lstrip().startswith(b"#"):
                continue
            row = {}
            try:
                row = loads(line)
                record, normalized, modality = _prepare_record(row, source.parent, destination, model)
                if check_training:
                    validate_training_row(normalized)
                request = record["request"]
                if modality in ("video", "audio"):
                    compatibility["native_media"] += 1
                elif not _structured(request["state"]) or not all(map(systemone_question, request["questions"].values())):
                    compatibility["native_question_schema"] += 1
                else:
                    compatibility["systemone_image_parts" if modality == "image" else "systemone_text"] += 1
                for qid, question in request["questions"].items():
                    kind = question["type"]
                    counts[modality + "|" + kind] += 1
                    if kind == "choice" and not can_shuffle_choice(normalized["questions"][qid]):
                        compatibility["protected_choice_order"] += 1
                    order = record.get("option_orders", {}).get(qid)
                    if kind != "choice" and order is not None and order != list(range(len(order))):
                        compatibility["native_order_in_metadata"] += 1
                    task = (row.get("quality") or {}).get("decision_task") or row.get("benchmark_task") or row.get("skill")
                    if task:
                        tasks[modality + "|" + str(task)] += 1
                sources[str(normalized.get("source") or normalized.get("dataset") or "custom")] += 1
                encoded = encode_json(record) + b"\n"
                output.write(encoded)
                output_checksum.update(encoded)
            except (ValueError, TypeError, KeyError, OSError) as error:
                identifier = row.get("id", "?") if isinstance(row, dict) else "?"
                raise ValueError("%s:%d (%s): %s" % (source, line_number, identifier, error)) from error
    if not sources:
        raise ValueError("empty split: " + str(source))
    return {"source": str(source), "source_sha256": checksum.hexdigest(),
            "sha256": output_checksum.hexdigest(), "bytes": target.stat().st_size, "records": sum(sources.values()),
            "decisions": sum(counts.values()), "modality_types": dict(counts), "compatibility": dict(compatibility),
            "sources": dict(sources), "tasks": dict(tasks)}


def _inputs(args, parser):
    def source_file(value):
        path = Path(value).resolve()
        if not path.is_file():
            parser.error(f"input must be an existing JSONL file: {value}")
        return path

    splits, suites = {}, {}
    for item in args.split:
        name, _, source = item.partition("=")
        if not source or name not in ("train", "warmup", *NATIVE_EVALUATION_ROLES) or name in splits:
            parser.error("--split requires a unique train, warmup, dev or calibration name and a JSONL path")
        splits[name] = source_file(source)
    reserved = {"train", "warmup", *("native_" + key for key in NATIVE_EVALUATION_ROLES)}
    for enabled, items in ((True, args.suite), (False, args.optional_suite)):
        for item in items:
            label, _, source = item.partition("=")
            group, _, name = label.partition("/")
            if not source or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", s) for s in (group, name)):
                parser.error("evaluation suites require GROUP/NAME=JSONL")
            if name in reserved or name in suites:
                parser.error(f"Reserved or duplicate evaluation suite name: {name}")
            suites[name] = (group, source_file(source), enabled)
    if not splits and not suites:
        parser.error("provide at least one native split or evaluation suite")
    return splits, suites


def _write_manifest(path, report):
    path.parent.mkdir(exist_ok=True)
    payload = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _evaluation_summary(entries):
    return {"suites": len(entries), "records": sum(item["records"] for item in entries),
            "questions": sum(item["decisions"] for item in entries)}


def _build_package(stage, output, splits, suites, model):
    native, evaluation = {}, {}

    def convert(source, relative, training):
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # Paths in the staged JSONL must work after the entire package is moved into place.
        # 媒体路径以最终 JSONL 所在目录为基准，临时目录不写入数据。
        result = build_split(source, target, output / relative.parent, model, training)
        print(relative, result["records"], result["compatibility"], flush=True)
        return result

    for name, source in splits.items():
        relative = Path("native") / (name + ".jsonl")
        info = convert(source, relative, True)
        native[name] = dict(info, file=relative.name)
        if name in NATIVE_EVALUATION_ROLES:
            evaluation["native_" + name] = {
                **{key: info[key] for key in ("sha256", "bytes", "records", "decisions")},
                "file": "../" + relative.as_posix(), "role": NATIVE_EVALUATION_ROLES[name], "enabled_by_default": True,
            }

    for name, (group, source, enabled) in suites.items():
        relative = Path(group) / (name + ".jsonl")
        info = convert(source, Path("evaluation") / relative, False)
        evaluation[name] = dict(info, file=relative.as_posix(), enabled_by_default=enabled,
                                role="diagnostic" if group == "diagnostics" else "benchmark")

    release = {"status": "complete", "format": "laya-systemone-jsonl/1.0", "edition": output.name,
               "native_splits": native}
    if evaluation:
        counts = _evaluation_summary([item for item in evaluation.values() if item["enabled_by_default"]])
        counts["with_optional"] = _evaluation_summary(evaluation.values())
        manifest = "evaluation/manifest.json"
        digest = _write_manifest(stage / manifest, {
            "status": "complete", "dataset": output.name, "count_scope": "enabled_by_default",
            **counts, "splits": evaluation,
        })
        release["evaluation"] = dict(counts, file=manifest, sha256=digest)
    _write_manifest(stage / "manifest.json", release)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="append", default=[], metavar="NAME=JSONL",
                        help="Single-question train, warmup, dev or calibration split")
    parser.add_argument("--suite", action="append", default=[], metavar="GROUP/NAME=JSONL")
    parser.add_argument("--optional-suite", action="append", default=[], metavar="GROUP/NAME=JSONL")
    parser.add_argument("--out", required=True, type=Path, help="New dataset root containing native/ and evaluation/")
    parser.add_argument("--model", help="Override the request model. New requests default to multimodal.")
    args = parser.parse_args(argv)
    output = args.out.resolve()
    if output.exists():
        parser.error("--out must name a new directory")
    splits, suites = _inputs(args, parser)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".dataset-") as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        _build_package(stage, output, splits, suites, args.model)
        stage.rename(output)


if __name__ == "__main__":
    main()
