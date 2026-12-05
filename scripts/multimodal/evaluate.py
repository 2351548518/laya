"""Evaluate local typed decisions and single-box targets."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laya_multimodal.evaluation.evaluator import file_fingerprint
from laya_multimodal.train import grounding_metrics, load_training_rows
from laya_multimodal.models.multimodal import MultimodalAgent
from laya_multimodal.data import load_rows
from laya_multimodal.evaluation.native_metrics import harmonic_accuracy as harmonic_accuracy
from laya_multimodal.evaluation.native_benchmarks import (
    BenchmarkSettings, collect_benchmark_shard, collect_native_predictions, load_benchmark_suites,
    run_benchmarks, score_benchmark_suite, score_native_predictions, verify_benchmark_suite,
)
from laya_multimodal.training.checkpoint import _atomic_json
from laya_multimodal.training.distributed import distributed_context


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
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
    args = parser.parse_args(argv)
    suite = None
    if args.all_suites:
        if not args.suite_manifest or args.suite or args.decisions or args.grounding:
            parser.error('--all-suites requires --suite-manifest without individual inputs')
    elif args.suite_manifest or args.suite:
        if not args.suite_manifest or not args.suite or args.decisions or args.grounding:
            parser.error('Use --suite and --suite-manifest together, or pass individual files')
        try:
            suite = load_benchmark_suites(args.suite_manifest).get(args.suite)
            if suite is None:
                parser.error('Suite is missing from the completed manifest')
            identity = verify_benchmark_suite(suite)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    elif not args.decisions and not args.grounding:
        parser.error('Provide --decisions, --grounding, or a named suite')
    if min(args.micro_batch, args.grounding_micro_batch, args.max_micro_tokens) < 1 or (
            args.max_len is not None and args.max_len < 1):
        parser.error('Batch size, token budget and context length must be positive')
    if args.video_cache_size < 0:
        parser.error('Video cache size must be nonnegative')
    settings = BenchmarkSettings(micro_batch=args.micro_batch, grounding_micro_batch=args.grounding_micro_batch,
                                max_micro_tokens=args.max_micro_tokens, max_len=args.max_len,
                                video_cache=args.video_cache, video_cache_size=args.video_cache_size)
    if args.all_suites:
        ctx = distributed_context()
        if ctx.world_size > 1 and args.device:
            parser.error('torchrun assigns one device to each rank for --all-suites')
        try:
            suites = load_benchmark_suites(args.suite_manifest)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        summary = run_benchmarks(args.model, args.suite_manifest, suites, args.out, ctx=ctx,
                                 agent_factory=MultimodalAgent, box_metrics=grounding_metrics,
                                 settings=settings, device=args.device)
        if summary['status'] != 'complete':
            raise RuntimeError(f"Benchmark evaluation failed. See {args.out / 'summary.json'}")
        return
    output = args.out.resolve()
    for source in (args.decisions, args.grounding, suite.path if suite else None, args.suite_manifest):
        if source and (output == source.resolve() or
                       (output.is_file() and source.is_file() and output.samefile(source))):
            parser.error('--out must refer to a separate file from the input datasets')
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
        video_cache_size=args.video_cache_size, output_tokens=0, datasets={})
    if suite:
        shard = collect_benchmark_shard(agent, suite, settings, grounding_metrics)
        result['datasets']['suite'] = dict(name=suite.name, path=str(suite.path), sha256=suite.sha256)
        result.update(score_benchmark_suite(agent, suite, identity, [shard]))
    else:
        decision_rows = load_rows(args.decisions) if args.decisions else []
        box_rows = load_training_rows(args.grounding) if args.grounding else []
        part = collect_native_predictions(agent, decision_rows, box_rows, grounding_metrics, settings)
        result.update(score_native_predictions(agent, [part]))
        if decision_rows:
            result['datasets']['decisions'] = dict(path=str(args.decisions.resolve()), sha256=file_fingerprint(args.decisions))
        if box_rows:
            result['datasets']['grounding'] = dict(path=str(args.grounding.resolve()), sha256=file_fingerprint(args.grounding))
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
