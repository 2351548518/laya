"""Evaluate local typed decisions and single-box targets."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laya_multimodal.evaluation.evaluator import file_fingerprint
from laya_multimodal.train import grounding_metrics, load_training_rows
from laya_multimodal.models.multimodal import MultimodalAgent
from laya_multimodal.data import load_rows, partition_records
from laya_multimodal.evaluation.native_metrics import harmonic_accuracy as harmonic_accuracy
from laya_multimodal.evaluation.native_benchmarks import (
    BenchmarkSettings, collect_benchmark_shard, collect_native_predictions, evaluation_file_identity, load_benchmark_suites,
    run_benchmarks, score_benchmark_suite, score_native_predictions, verify_benchmark_suite,
)
from laya_multimodal.training.checkpoint import _atomic_json
from laya_multimodal.training.distributed import distributed_context


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dev', type=Path, help='Score every decision and Box row in a combined development file')
    parser.add_argument('--decisions', type=Path)
    parser.add_argument('--grounding', type=Path)
    parser.add_argument('--suite-manifest', type=Path, help='manifest from prepare_dataset.py')
    parser.add_argument('--suite', help='named split in --suite-manifest')
    parser.add_argument('--all-suites', action='store_true', help='Run the full manifest and write a report directory')
    parser.add_argument('--out', type=Path, required=True, help='JSON report or directory for --all-suites')
    parser.add_argument('--device')
    parser.add_argument('--max-len', type=int, help='override the evaluation context limit in tokens')
    parser.add_argument('--micro-batch', type=int, default=1)
    parser.add_argument('--grounding-micro-batch', type=int, default=1)
    parser.add_argument('--max-micro-tokens', type=int, default=4096)
    parser.add_argument('--video-cache')
    parser.add_argument('--video-cache-size', type=int, default=0, help='decoded clips to retain in memory')
    return parser


def _load_suites(args, parser):
    if args.dev and (args.decisions or args.grounding):
        parser.error('--dev cannot be combined with --decisions or --grounding')
    individual = args.dev or args.decisions or args.grounding
    if args.all_suites:
        if not args.suite_manifest or args.suite or individual:
            parser.error('--all-suites requires --suite-manifest without individual inputs')
    elif bool(args.suite_manifest) != bool(args.suite) or (args.suite_manifest and individual):
        parser.error('Use --suite and --suite-manifest together, or pass individual files')
    elif not args.suite_manifest and not individual:
        parser.error('Provide --dev, --decisions, --grounding, or a named suite')
    if args.suite_manifest is None:
        return {}
    try:
        suites = load_benchmark_suites(args.suite_manifest)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.suite and args.suite not in suites:
        parser.error('Suite is missing from the completed manifest')
    return suites


def _evaluate_input_files(agent, args, settings):
    sources = {name: (path, loader) for name, path, loader in (
        ("dev", args.dev, load_training_rows),
        ("decisions", args.decisions, load_rows), ("grounding", args.grounding, load_training_rows),
    ) if path is not None}
    datasets, revisions, rows = {}, {}, {}
    for name, (path, loader) in sources.items():
        # Capture the identity before parsing rows so a report cannot cite a newer revision.
        # 解析记录前记录文件版本，避免报告引用本次推理未使用的新版本。
        revisions[name] = evaluation_file_identity(path)
        datasets[name] = dict(path=str(path.resolve()), sha256=file_fingerprint(path))
        rows[name] = loader(path)
    if args.dev:
        rows["decisions"], rows["grounding"] = partition_records(rows.pop("dev"))
    part = collect_native_predictions(agent, rows.get("decisions", []), rows.get("grounding", []),
                                      grounding_metrics, settings)
    result = score_native_predictions(agent, [part])
    for name, (path, _) in sources.items():
        if evaluation_file_identity(path) != revisions[name]:
            raise ValueError(f"Evaluation input changed during evaluation: {path}")
    return dict(datasets=datasets, **result)


def _evaluate_single(args, parser, settings, suite):
    # One writer per report. The multi-suite runner coordinates distributed output.
    # 单文件报告由一个进程写入，多进程写入由全量评测路径协调。
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error('torchrun requires --all-suites')
    output = args.out.resolve()
    for source in (args.dev, args.decisions, args.grounding, suite.path if suite else None, args.suite_manifest):
        if source and (output == source.resolve() or
                       (output.is_file() and source.is_file() and output.samefile(source))):
            parser.error('--out must refer to a separate file from the input datasets')
    if suite:
        try:
            identity = verify_benchmark_suite(suite)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    agent = MultimodalAgent(args.model, device=args.device)
    suite_limit = suite.max_len if suite else None
    context_limit = settings.max_len or suite_limit
    if context_limit is not None:
        agent.max_len = context_limit
    if args.video_cache:
        agent._video_cache_dir = args.video_cache
    agent._video_cache_size = args.video_cache_size
    result = dict(model=args.model, backbone=agent.model_type, revision=agent.revision,
        device=str(agent.device), max_len=agent.max_len, default_video_frames=agent.frames,
        video_audio=agent.use_audio_in_video, micro_batch=args.micro_batch,
        grounding_micro_batch=args.grounding_micro_batch, max_micro_tokens=args.max_micro_tokens,
        video_cache_size=args.video_cache_size, output_tokens=0)
    if suite:
        shard = collect_benchmark_shard(agent, suite, settings, grounding_metrics)
        result['datasets'] = {'suite': dict(name=suite.name, path=str(suite.path), sha256=suite.sha256)}
        result.update(score_benchmark_suite(agent, suite, identity, [shard]))
    else:
        result.update(_evaluate_input_files(agent, args, settings))
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if min(args.micro_batch, args.grounding_micro_batch, args.max_micro_tokens) < 1 or (
            args.max_len is not None and args.max_len < 1):
        parser.error('Batch size, token budget and context length must be positive')
    if args.video_cache_size < 0:
        parser.error('Video cache size must be nonnegative')
    settings = BenchmarkSettings(micro_batch=args.micro_batch, grounding_micro_batch=args.grounding_micro_batch,
                                 max_micro_tokens=args.max_micro_tokens, max_len=args.max_len,
                                 video_cache=args.video_cache, video_cache_size=args.video_cache_size)
    suites = _load_suites(args, parser)
    if not args.all_suites:
        return _evaluate_single(args, parser, settings, suites.get(args.suite))

    ctx = distributed_context()
    if ctx.world_size > 1 and args.device:
        parser.error('torchrun assigns one device to each rank for --all-suites')
    summary = run_benchmarks(args.model, args.suite_manifest, suites, args.out, ctx=ctx,
                             agent_factory=MultimodalAgent, box_metrics=grounding_metrics,
                             settings=settings, device=args.device)
    if summary['status'] != 'complete':
        raise RuntimeError(f"Benchmark evaluation failed. See {args.out / 'summary.json'}")


if __name__ == '__main__':
    main()
