"""Run frozen native benchmark suites against one saved checkpoint."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import chain
import json
from pathlib import Path
import re
from time import perf_counter

from .decision_diagnostics import DECISION_PROTOCOLS
from .evaluator import file_fingerprint
from .native_metrics import collect_records, harmonic_accuracy, merge_grounding, metrics
from ..data import read_records
from ..training.checkpoint import _atomic_json
from ..training.reporting import log_training_event, record_training_events


_EVALUATION_LOG = "evaluation.log"
_NATIVE_EVALUATION_SPLITS = {"native/dev.jsonl", "native/decision_dev.jsonl", "native/calibration.jsonl"}


@dataclass(frozen=True)
class BenchmarkSuite:
    name: str
    path: Path
    sha256: str
    records: int | None
    questions: int | None
    max_len: int | None
    role: str
    protocol: str | None = None


@dataclass(frozen=True)
class BenchmarkSettings:
    micro_batch: int = 1
    grounding_micro_batch: int = 1
    max_micro_tokens: int = 4096
    max_len: int | None = None
    video_cache: str | None = None
    video_cache_size: int = 0


def find_benchmark_manifest(data):
    data = data.resolve()
    root = data.parent if data.name == "native" else data
    path = root / "evaluation/manifest.json"
    return path if path.is_file() else None


def _parse_suite_entry(name, path, entry):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(f"Invalid evaluation suite name: {name!r}")
    if not isinstance(entry, dict):
        raise ValueError(f"Evaluation suite {name} needs an object entry")
    limit = entry.get("max_len")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Suite max_len must be a positive integer")
    digest = entry.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError(f"Invalid evaluation digest for {name}")
    records, questions = entry.get("records"), entry.get("decisions")
    if any(count is not None and (type(count) is not int or count < 0) for count in (records, questions)):
        raise ValueError(f"Invalid record or question count for {name}")
    protocol = entry.get("protocol")
    if protocol is not None and (not isinstance(protocol, str) or protocol not in DECISION_PROTOCOLS):
        raise ValueError(f"Unknown decision protocol for {name}: {protocol!r}")
    roles = {"calibration": "calibration", "decision_dev": "development", "dev": "development"}
    return BenchmarkSuite(name, path.resolve(), digest, records, questions, limit,
                          roles.get(path.stem, "benchmark"), protocol)


def _read_evaluation_receipts(release):
    metadata = json.loads(release.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Dataset release manifest must be a JSON object: {release}")
    receipts_path = metadata.get("evaluation_receipts")
    if receipts_path in (None, ""):
        receipts_path = metadata.get("v8_evaluation_receipts")
    if receipts_path in (None, ""):
        return {}
    if not isinstance(receipts_path, str) or not receipts_path.strip():
        raise ValueError(f"Evaluation receipts must name a file in {release}")
    path = release.parent / receipts_path
    receipts = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipts, dict):
        raise ValueError(f"Evaluation receipts must be a JSON object: {path}")
    return receipts


def load_benchmark_suites(manifest_path):
    """Read declared suites and any evaluation receipts from their dataset release."""
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = manifest.get("splits") if isinstance(manifest, dict) else None
    if not isinstance(splits, dict) or not splits or manifest.get("status") != "complete":
        raise ValueError(f"Evaluation manifest is incomplete: {manifest_path}")
    folder = manifest_path.parent
    suites = {}
    for name, entry in splits.items():
        if name in {"train", "warmup"}:
            continue
        filename = entry.get("file") if isinstance(entry, dict) else None
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Evaluation suite {name} needs a file path")
        suites[name] = _parse_suite_entry(name, folder / filename, entry)
    if not suites:
        raise ValueError(f"Evaluation manifest has no evaluation splits: {manifest_path}")
    release = folder.parent / "manifest.json"
    if folder.name != "evaluation" or not release.is_file():
        return suites
    receipts = _read_evaluation_receipts(release)
    suites_by_path = {suite.path: suite for suite in suites.values()}
    for relative, receipt in receipts.items():
        if not relative.endswith(".jsonl") or not (
                relative.startswith("evaluation/") or relative in _NATIVE_EVALUATION_SPLITS):
            continue
        path = (release.parent / relative).resolve()
        existing = suites_by_path.get(path)
        if existing is not None:
            # The explicit suite entry controls counts, protocol and context limits.
            # 以显式分片配置为准，发布回执仍须确认相同的文件摘要。
            if not isinstance(receipt, dict) or receipt.get("sha256") != existing.sha256:
                raise ValueError(f"Evaluation manifest and release receipt disagree for {existing.name}")
            continue
        name = path.stem if Path(relative).parent.name == "evaluation" else f"{Path(relative).parent.name}_{path.stem}"
        if name in suites:
            raise ValueError(f"Duplicate evaluation suite name: {name}")
        suites[name] = _parse_suite_entry(name, path, receipt)
        suites_by_path[path] = suites[name]
    return suites


def collect_native_predictions(agent, decision_rows, box_rows, box_metrics, settings):
    """Collect option logits and box counts for the supplied records."""
    records = (collect_records(agent, decision_rows, settings.micro_batch,
                               max_micro_tokens=settings.max_micro_tokens) if decision_rows else [])
    geometry = (box_metrics(agent, box_rows, limit=0, micro_batch=settings.grounding_micro_batch,
                            max_micro_tokens=settings.max_micro_tokens, slices=True) if box_rows else None)
    return records, geometry


def score_native_predictions(agent, parts, *, protocol=None):
    """Compute metrics after pooling decision records and box counts across shards."""
    result = {}
    # Apply calibration and compute non-additive metrics over all questions.
    # 汇总各 rank 的预测后再校准并计算不可直接求和的指标。
    records = list(chain.from_iterable(part[0] for part in parts))
    geometry = [part[1] for part in parts if part[1] is not None]
    if records:
        result["decisions"] = metrics(records, agent.temperature, agent.temperature_by_options,
                                      agent.modality_calibration, agent.ordinal_calibration, slices=True,
                                      protocol=protocol)
    elif protocol is not None:
        raise ValueError(f"{protocol} requires decision questions")
    if geometry:
        result["grounding"] = geometry[0] if len(geometry) == 1 else merge_grounding(geometry)
    combined = harmonic_accuracy(result.get("decisions"), result.get("grounding"))
    if combined is not None:
        result["harmonic_accuracy"] = combined
    return result


def validate_benchmark_outputs(suites, manifest, output):
    sources = [suite.path for suite in suites.values()] + [Path(manifest).resolve()]
    targets = [output / _EVALUATION_LOG, output / "summary.json",
               *(output / "reports" / (name + ".json") for name in suites)]
    for target in targets:
        if any(target.resolve() == source or (
                target.is_file() and source.is_file() and target.samefile(source)) for source in sources):
            raise ValueError("Evaluation output must be separate from the input datasets")


def collect_benchmark_shard(agent, suite, settings, box_metrics, *, rank=0, world_size=1):
    """Decode and collect the records assigned to one evaluation rank."""
    decisions, boxes = [], []
    for row in read_records(suite.path, shard=(rank, world_size)):
        (boxes if "grounding" in row else decisions).append(row)
    return len(decisions) + len(boxes), collect_native_predictions(agent, decisions, boxes, box_metrics, settings)


def _run_evaluation_action(action, rank):
    """Return failures as data so the other ranks can finish the collective."""
    try:
        return action(), None
    except Exception as error:
        return None, f"rank {rank} {type(error).__name__}: {error}"


@contextmanager
def _synchronize_report_writes(ctx):
    """Let all ranks observe a writer failure before entering another collective."""
    if ctx.world_size == 1:
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    error = ctx.broadcast(error)
    if error is not None:
        raise RuntimeError(f"Benchmark reporting failed on rank 0: {error}")


def evaluation_file_identity(path):
    """Track the JSONL revision while hashing and scoring it."""
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def verify_benchmark_suite(suite):
    """Verify a frozen suite and capture the file identity used during scoring."""
    identity = evaluation_file_identity(suite.path)
    if file_fingerprint(suite.path) != suite.sha256:
        raise ValueError("Suite contents differ from the manifest")
    return identity


def score_benchmark_suite(agent, suite, identity, shards):
    """Check the frozen suite and report metrics over all completed shards."""
    if evaluation_file_identity(suite.path) != identity:
        raise ValueError("Suite changed during evaluation")
    count = sum(shard[0] for shard in shards)
    if not count or (suite.records is not None and count != suite.records):
        raise ValueError(f"Evaluated {count} records, manifest expects {suite.records}")
    result = score_native_predictions(agent, [shard[1] for shard in shards], protocol=suite.protocol)
    questions = result.get("decisions", {}).get("overall", {}).get("n", 0)
    questions += result.get("grounding", {}).get("evaluated", 0)
    if suite.questions is not None and questions != suite.questions:
        raise ValueError(f"Scored {questions} questions, manifest expects {suite.questions}")
    return {"records": count, **result}


def _suite_metric_summary(result):
    decisions = result.get("decisions", {}).get("overall", {})
    diagnostics = result.get("decisions", {}).get("diagnostics", {})
    boxes = result.get("grounding", {})
    return {key: value for key, value in {
        "decision_n": decisions.get("n"), "decision_accuracy": decisions.get("accuracy"),
        "score_mae": decisions.get("score_mae"), "nll": decisions.get("nll"),
        "ece": decisions.get("ece"), "brier": decisions.get("brier"),
        "box_n": boxes.get("single_n"), "acc_iou50": boxes.get("acc_iou50"),
        "acc_iou75": boxes.get("acc_iou75"), "miou": boxes.get("miou"),
        "harmonic_accuracy": result.get("harmonic_accuracy"),
        "decision_protocol": diagnostics.get("protocol"),
        "process_macro_f1": diagnostics.get("macro_f1"),
        "step_quality_macro_f1": diagnostics.get("step_quality", {}).get("macro_f1"),
        "first_error_accuracy": diagnostics.get("first_error", {}).get("accuracy"),
        "score_within_one_accuracy": diagnostics.get("within_one_accuracy"),
        "preference_direction_accuracy": diagnostics.get("direction_accuracy"),
        "attribution_agent_accuracy": diagnostics.get("agent_accuracy"),
        "attribution_step_accuracy": diagnostics.get("step_accuracy"),
    }.items() if value is not None}


def _start_benchmark_suite(suite):
    log_training_event("BENCHMARK", f"suite={suite.name} status=running")
    return verify_benchmark_suite(suite)


def _score_suite_shards(agent, suite, identity, shards, validation_error):
    if validation_error:
        return {"status": "failed", "errors": [validation_error]}
    errors = [error for _, error in shards if error]
    if errors:
        return {"status": "failed", "errors": errors}
    result, error = _run_evaluation_action(lambda: score_benchmark_suite(
        agent, suite, identity, [value for value, _ in shards]), 0)
    if error:
        return {"status": "failed", "errors": [error]}
    return {"status": "complete", **result}


def _run_benchmarks(checkpoint, manifest, suites, output, ctx, agent_factory, box_metrics,
                    settings, device, training_steps, selected_step):
    summary = {"status": "running", "checkpoint": str(checkpoint), "manifest": str(Path(manifest).resolve()),
               "world_size": ctx.world_size, "training_steps": training_steps,
               "selected_step": selected_step, "suites": {}}
    with _synchronize_report_writes(ctx):
        if ctx.main:
            (output / "reports").mkdir(parents=True, exist_ok=True)
            _atomic_json(output / "summary.json", summary)
            log_training_event("BENCHMARK_START", json.dumps(
                dict(checkpoint=str(checkpoint), selected_step=selected_step,
                     manifest=summary["manifest"], suites=len(suites))))
    agent, error = _run_evaluation_action(lambda: agent_factory(checkpoint, device=device or ctx.device), ctx.rank)
    errors = ctx.gather(error)
    load_errors = ctx.broadcast([err for err in errors if err] if ctx.main else None)
    if load_errors:
        summary.update(status="failed", errors=load_errors)
    else:
        default_limit = agent.max_len
        agent._video_cache_dir = settings.video_cache
        agent._video_cache_size = settings.video_cache_size
        for suite in suites.values():
            start = perf_counter()
            agent.max_len = settings.max_len or suite.max_len or default_limit
            identity, error = (_run_evaluation_action(lambda: _start_benchmark_suite(suite), ctx.rank)
                               if ctx.main else (None, None))
            # All ranks must take the same branch before the shard gather.
            # 先广播清单校验结果，确保所有 rank 同时进入或跳过分片汇总。
            error = ctx.broadcast(error)
            shards = (ctx.gather(_run_evaluation_action(
                lambda: collect_benchmark_shard(agent, suite, settings, box_metrics,
                                                rank=ctx.rank, world_size=ctx.world_size), ctx.rank))
                if error is None else None)
            with _synchronize_report_writes(ctx):
                if ctx.main:
                    report = {"name": suite.name, "path": str(suite.path), "sha256": suite.sha256, "role": suite.role,
                              "max_len": agent.max_len, "checkpoint": str(checkpoint), "world_size": ctx.world_size,
                              "micro_batch": settings.micro_batch, "grounding_micro_batch": settings.grounding_micro_batch,
                              "max_micro_tokens": settings.max_micro_tokens}
                    report.update(_score_suite_shards(agent, suite, identity, shards, error))
                    relative = f"reports/{suite.name}.json"
                    _atomic_json(output / relative, report)
                    entry = {"suite": suite.name, "status": report["status"], "report": relative,
                             "seconds": round(perf_counter() - start, 3), **_suite_metric_summary(report)}
                    if report["status"] == "complete":
                        entry["records"] = report["records"]
                    else:
                        entry["errors"] = report["errors"]
                    summary["suites"][suite.name] = entry
                    _atomic_json(output / "summary.json", summary)
                    log_training_event("BENCHMARK_RESULT", json.dumps(entry))
        summary["status"] = ("complete" if all(v["status"] == "complete" for v in summary["suites"].values())
                             else "failed")
    with _synchronize_report_writes(ctx):
        if ctx.main:
            summary["completed_suites"] = sum(entry["status"] == "complete" for entry in summary["suites"].values())
            summary["failed_suites"] = [name for name, entry in summary["suites"].items() if entry["status"] == "failed"]
            summary["records_evaluated"] = sum(entry.get("records", 0) for entry in summary["suites"].values())
            _atomic_json(output / "summary.json", summary)
            log_training_event("BENCHMARK_END", json.dumps({
                key: summary[key] for key in ("status", "completed_suites", "failed_suites", "records_evaluated", "errors")
                if key in summary
            } | {"report": str(output / "summary.json")}))
    return ctx.broadcast(summary)


def run_benchmarks(checkpoint, manifest, suites, output, *, ctx, agent_factory, box_metrics,
                   settings, device=None, training_steps=None, selected_step=None):
    """Score every suite on the selected saved weights, with one model per rank."""
    output = Path(output).resolve()
    with ExitStack() as stack:
        with _synchronize_report_writes(ctx):
            if ctx.main:
                validate_benchmark_outputs(suites, manifest, output)
                stack.enter_context(record_training_events(output / _EVALUATION_LOG))
        return _run_benchmarks(checkpoint, manifest, suites, output, ctx, agent_factory,
                               box_metrics, settings, device, training_steps, selected_step)
