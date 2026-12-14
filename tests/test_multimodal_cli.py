"""Portable training tools must work without local collection or experiment code."""
import ast
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from laya_multimodal.train import TrainingConfig
from scripts.multimodal import evaluate
from scripts.multimodal.calibrate import calibration_passes
from scripts.multimodal.train import validate_visual_training


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_and_commands_have_no_research_dependencies():
    paths = list((ROOT / 'scripts/multimodal').glob('*.py'))
    paths += list((ROOT / 'laya_multimodal').rglob('*.py'))
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            modules = [node.module or ''] if isinstance(node, ast.ImportFrom) else [
                name.name for name in node.names] if isinstance(node, ast.Import) else []
            assert not any(name.startswith(('research', '_local')) for name in modules), str(path)


@pytest.mark.parametrize('command', [
    ('-m', 'laya_multimodal.train'),
    *[(str(ROOT / 'scripts/multimodal' / script),) for script in
      ('train.py', 'calibrate.py', 'evaluate.py', 'prepare_dataset.py', 'prepare_systemone.py')],
])
def test_cli_help_needs_no_local_datasets_or_weights(command):
    result = subprocess.run([sys.executable, *command, '--help'],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert '--model' in result.stdout and '--out' in result.stdout


def test_checkout_script_uses_the_packaged_entrypoint():
    from laya_multimodal import train
    from scripts.multimodal import train as checkout

    assert checkout.main is train.main
    assert validate_visual_training is train.validate_visual_training


@pytest.mark.parametrize(("merged", "resume"), [(False, False), (True, False), (False, True)])
def test_train_command_dispatches_to_joint_trainer(tmp_path, monkeypatch, merged, resume):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from laya_multimodal import cli, train

    model = tmp_path / ("merged" if merged else "base")
    config_dir = model / "backbone_config" if merged else model
    config_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text('{"model_type": "gemma4"}', encoding="utf-8")
    if merged:
        saved = {"mode": "full", "backbone": str(tmp_path / "original_no_longer_here")}
        (model / "multimodal_config.json").write_text(json.dumps(saved), encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text('{"mode": "head", "train_readout_in_warmup": true}')
    data, out = tmp_path / "native", tmp_path / "head"
    agent = SimpleNamespace(
        model=SimpleNamespace(grounding_head=SimpleNamespace(architecture="single-v1")),
        readout="candidate", prompt_version="v2",
    )
    if merged:
        agent.model.peft_config = {"default": object()}
    run = Mock()
    monkeypatch.setattr(train, "MultimodalAgent", Mock(return_value=agent))
    monkeypatch.setattr(train, "distributed_context",
                        lambda: SimpleNamespace(device="cpu", main=True, world_size=1))
    monkeypatch.setattr(train, "train_multimodal", run)

    flags = [] if merged else ["--require-original-base"]
    args = ["train", "--model", str(model), "--data", str(data), "--out", str(out),
            "--config", str(config), "--train-split", "warmup", *flags]
    initialization = out / "initialization.json"
    if resume:
        out.mkdir()
        original = b'{"fresh_optimizer":true,"world_size":4}\n'
        initialization.write_bytes(original)
        run.side_effect = ValueError("resume checkpoint does not match")
        with pytest.raises(ValueError, match="resume checkpoint does not match"):
            cli.main([*args, "--resume", str(out)])
        assert initialization.read_bytes() == original
    else:
        cli.main(args)
        assert json.loads(initialization.read_text())["inherited_adapters"] is False

    run.assert_called_once()
    assert run.call_args.args == (data / "warmup.jsonl", data / "dev.jsonl", str(out))
    assert run.call_args.kwargs["config"].train_readout_in_warmup
    assert run.call_args.kwargs["agent"] is agent
    assert initialization.is_file()
    assert run.call_args.kwargs["resume_from"] == (str(out) if resume else None)


@pytest.mark.parametrize("evaluation_status", ["complete", "failed", "skipped"])
def test_training_scores_the_selected_checkpoint_and_records_benchmark_status(tmp_path, monkeypatch, evaluation_status):
    from hashlib import sha256
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch
    from laya_multimodal import cli, train
    from laya_multimodal.training.distributed import DistributedContext
    from test_multimodal import tiny_agent

    class CpuContext(DistributedContext):
        @property
        def device(self):
            return torch.device("cpu")

    model, output = tmp_path / "base", tmp_path / "run"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "gemma4"}')
    config = tmp_path / "config.json"
    config.write_text('{"mode": "lora"}')
    data = tmp_path / "dataset"
    (data / "native").mkdir(parents=True)
    (data / "evaluation/decision").mkdir(parents=True)
    payload = (json.dumps({
        "state": "Current scene", "questions": {"present": {"type": "noul", "instructions": "Visible?"}},
        "expected": {"present": True},
    }) + "\n").encode()
    (data / "evaluation/decision/test.jsonl").write_bytes(payload)
    (data / "native/calibration.jsonl").write_bytes(payload)
    sha = sha256(payload).hexdigest()
    (data / "evaluation/manifest.json").write_text(json.dumps({
        "status": "complete", "splits": {"test": {"file": "decision/test.jsonl",
            "sha256": "0" * 64 if evaluation_status == "failed" else sha,
            "records": 1, "decisions": 1, "max_len": 256},
            "native_calibration": {"file": "../native/calibration.jsonl", "sha256": sha, "role": "calibration",
                                   "records": 1, "decisions": 1},
            "temporal": {"file": "diagnostics/temporal.jsonl", "sha256": sha,
                         "role": "diagnostic", "enabled_by_default": False}},
    }))
    agent = tiny_agent()
    agent.readout, agent.prompt_version = "letter", "v1"
    agent.model.grounding_head = SimpleNamespace(architecture="single-v1")
    agent.modality_calibration, agent.ordinal_calibration = {}, {}
    load = Mock(return_value=agent)
    selected = str(output / "earlier-best")

    def train_once(*args, **kwargs):
        (output / "training_report.json").write_text(json.dumps(
            {"status": "complete", "steps": 3, "selected_step": 1, "checkpoint": selected}))

    monkeypatch.setattr(train, "distributed_context", CpuContext)
    monkeypatch.setattr(train, "MultimodalAgent", load)
    monkeypatch.setattr(train, "train_multimodal", train_once)
    monkeypatch.chdir(data / "native")
    args = ["train", "--model", str(model), "--data", ".",
            "--out", str(output), "--config", str(config)]
    if evaluation_status == "failed":
        with pytest.raises(RuntimeError, match="Benchmark evaluation failed"):
            cli.main(args)
    else:
        cli.main([*args, "--skip-evaluation"] if evaluation_status == "skipped" else args)
    report = json.loads((output / "training_report.json").read_text())
    assert report["status"] == "complete" and report["checkpoint"] == selected
    if evaluation_status == "skipped":
        assert not (output / "evaluation").exists() and "evaluation" not in report
        load.assert_called_once()
        return
    assert [call.args[0] for call in load.call_args_list] == [str(model), selected]
    assert report["evaluation"]["status"] == evaluation_status
    summary = json.loads(Path(report["evaluation"]["report"]).read_text())
    assert summary["status"] == evaluation_status and summary["training_steps"] == 3
    assert summary["selected_step"] == 1
    assert set(summary["suites"]) == {"test", "native_calibration"}
    assert summary["suites"]["test"]["status"] == evaluation_status
    assert summary["suites"]["test"]["role"] == "benchmark"
    assert summary["suites"]["native_calibration"]["role"] == "calibration"
    assert summary["suites"]["native_calibration"]["status"] == "complete"
    assert " TRAIN_START split=train mode=lora ranks=1\n" in (output / "train.log").read_text()
    for path in ("train.log", "evaluation/evaluation.log"):
        log = (output / path).read_text()
        assert log.count(" BENCHMARK_RESULT ") == 2
        assert log.count(" BENCHMARK_END ") == 1


def test_evaluation_reader_checks_only_media_in_its_shard(tmp_path):
    from laya_multimodal.data import read_records

    row = {"id": "text", "state": "Current scene",
           "questions": {"present": {"type": "noul", "instructions": "Visible?"}},
           "expected": {"present": True}}
    image_row = {**row, "id": "image", "state": {"text": "Current scene", "image": "missing.png"}}
    path = tmp_path / "suite.jsonl"
    path.write_text("# header\n" + json.dumps(row) + "\n\n" + json.dumps(image_row) + "\n")
    assert list(read_records(path, shard=(0, 2))) == [row]
    with pytest.raises(FileNotFoundError, match=r"suite\.jsonl:4:.*missing\.png"):
        list(read_records(path, shard=(1, 2)))


def test_prediction_cli_loads_the_native_lane_for_text_and_media(tmp_path, monkeypatch, capsys):
    from PIL import Image
    from laya_multimodal import cli
    from laya_multimodal.models import multimodal
    from test_multimodal import Q, tiny_agent

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "multimodal_config.json").write_text("{}", encoding="utf-8")
    image = tmp_path / "scene.png"
    Image.new("RGB", (12, 12), "red").save(image)
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps(Q), encoding="utf-8")
    sources = []
    agent = tiny_agent()

    def native(source, **kwargs):
        sources.append(source)
        return agent

    monkeypatch.setattr(multimodal, "MultimodalAgent", native)
    args = ["--multimodal", str(checkpoint), "--questions", str(questions), "--json"]
    for inputs in (["Current scene"], ["--image", str(image), "Current scene"]):
        assert cli.main([*args, *inputs]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["routing"]["model"] == "multimodal"
        assert result["usage"]["forward_passes"] == len(Q)
    batch = tmp_path / "requests.txt"
    batch.write_text("First scene\nSecond scene\n", encoding="utf-8")
    assert cli.main([*args, "--batch", str(batch)]) == 0
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(results) == 2 and all(result["routing"]["model"] == "multimodal" for result in results)
    assert sources == [str(checkpoint)] * 3
    assert any(call.get("images") for call in agent.processor.calls)


def test_prediction_cli_reports_an_unavailable_native_checkpoint(tmp_path, capsys):
    from laya_multimodal import cli

    assert cli.main(["--multimodal", str(tmp_path / "missing"), "Text"]) == 2
    assert "multimodal_config.json" in capsys.readouterr().err


def test_example_verifier_and_benchmark_execute_the_native_contract(tmp_path, monkeypatch, capsys):
    from PIL import Image
    import torch
    from benchmarks import bench_multimodal
    from examples import native_multimodal
    from verify import multimodal_smoke_test
    from test_multimodal import Q, tiny_agent

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "multimodal_config.json").write_text("{}", encoding="utf-8")
    image = tmp_path / "scene.png"
    Image.new("RGB", (112, 112), "red").save(image)
    agent = tiny_agent()
    agent.modality_calibration, agent.ordinal_calibration = {}, {}
    agent.grounding_trained = True

    def grounding_outputs(inputs, *, multiple=False):
        assert not multiple
        return {"boxes": torch.tensor([[[0.2, 0.2, 0.8, 0.8]]]), "quality_logits": torch.zeros(1, 1)}

    agent._grounding_outputs = grounding_outputs

    for module in (native_multimodal, multimodal_smoke_test, bench_multimodal, evaluate):
        monkeypatch.setattr(module, "MultimodalAgent", lambda *args, **kwargs: agent)
    native_multimodal.main([str(checkpoint), "--image", str(image)])
    example = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [result["modality"] for result in example] == ["text", "image"]
    assert example[1]["answers"]["target"]["type"] == "box"

    multimodal_smoke_test.main([str(checkpoint)])
    check = json.loads(capsys.readouterr().out)
    assert check["status"] == "passed"
    assert check["checks"]["text"]["types"] == ["choice", "noul", "score"]
    assert check["checks"]["image"]["types"] == ["noul", "box"]
    with pytest.raises(ValueError, match="token accounting"):
        multimodal_smoke_test.validate_prediction(example[0], "image", {"route": Q["category"]})

    workload = tmp_path / "requests.json"
    workload.write_text(json.dumps([{"id": "test", "state": "Current scene", "questions": Q}]), encoding="utf-8")
    output = tmp_path / "reports/latency.json"
    bench_multimodal.main(["--model", str(checkpoint), "--requests", str(workload),
                           "--repeats", "2", "--warmup", "0", "--out", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == report
    measured = report["cases"][0]
    assert measured["usage"]["forward_passes"] == len(Q)
    assert measured["usage"]["output_tokens"] == 0
    assert measured["median_ms"] <= measured["p95_ms"] == max(measured["samples_ms"])

    from scripts.multimodal.prepare_dataset import main as prepare_dataset

    mixed = tmp_path / "dev.jsonl"
    decision = {"state": "Current scene", "questions": {"present": Q["present"]}, "expected": {"present": True}}
    box = {
        "state": {"image": str(image)}, "questions": {"target": {"type": "box", "instructions": "the square"}},
        "dev_views": {"joint": 1}, "box_dev_slice": "open_en",
        "grounding": {"task": "single", "boxes": [[0.2, 0.2, 0.8, 0.8]]},
    }
    mixed.write_text("".join(json.dumps(row) + "\n" for row in (decision, box)))
    evaluation_output = tmp_path / "reports/accuracy.json"
    evaluate.main(["--model", str(checkpoint), "--dev", str(mixed), "--out", str(evaluation_output)])
    report = json.loads(evaluation_output.read_text(encoding="utf-8"))
    assert report["decisions"]["overall"]["n"] == report["grounding"]["single_n"] == 1
    assert report["grounding"]["acc_iou50"] == 1
    assert "harmonic_accuracy" in report and len(report["datasets"]["dev"]["sha256"]) == 64

    suite = tmp_path / "suite"
    prepare_dataset(["--suite", "diagnostics/mixed=" + str(mixed), "--out", str(suite)])
    manifest = suite / "evaluation/manifest.json"
    dataset = manifest.parent / "diagnostics/mixed.jsonl"
    exported = json.loads(dataset.read_text(encoding="utf-8").splitlines()[1])
    assert exported["dev_views"] == {"joint": 1} and exported["box_dev_slice"] == "open_en"
    args = ["--model", str(checkpoint), "--suite-manifest", str(manifest), "--suite", "mixed",
            "--out", str(evaluation_output)]
    evaluate.main(args)
    frozen = json.loads(evaluation_output.read_text(encoding="utf-8"))
    assert frozen["decisions"] == report["decisions"] and frozen["grounding"] == report["grounding"]
    assert frozen["harmonic_accuracy"] == report["harmonic_accuracy"]
    assert frozen["datasets"]["suite"]["name"] == "mixed" and frozen["records"] == 2
    suite_spec = json.loads(manifest.read_text(encoding="utf-8"))
    suite_spec["splits"]["mixed"].update(role="diagnostic", enabled_by_default=False)
    manifest.write_text(json.dumps(suite_spec), encoding="utf-8")
    evaluate.main(args)
    optional = json.loads(evaluation_output.read_text(encoding="utf-8"))
    assert optional["datasets"]["suite"]["role"] == "diagnostic"
    assert optional["grounding"] == frozen["grounding"]
    snapshot = evaluation_output.read_bytes()
    for field, message in (("records", "Evaluated 2 records"), ("decisions", "Scored 2 questions")):
        suite_spec["splits"]["mixed"][field] = 3
        manifest.write_text(json.dumps(suite_spec), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            evaluate.main(args)
        assert evaluation_output.read_bytes() == snapshot
        suite_spec["splits"]["mixed"][field] = 2
    suite_spec["splits"]["mixed"]["max_len"] = 32768
    manifest.write_text(json.dumps(suite_spec), encoding="utf-8")
    evaluate.main(args)
    assert json.loads(evaluation_output.read_text(encoding="utf-8"))["max_len"] == 32768
    evaluate.main([*args, "--max-len", "16384"])
    assert json.loads(evaluation_output.read_text(encoding="utf-8"))["max_len"] == 16384
    suite_spec["splits"]["mixed"]["max_len"] = True
    manifest.write_text(json.dumps(suite_spec), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        evaluate.main(args)
    assert exc.value.code == 2
    assert "Suite max_len must be a positive integer" in capsys.readouterr().err
    suite_spec["splits"]["mixed"].pop("max_len")
    manifest.write_text(json.dumps(suite_spec), encoding="utf-8")
    dataset.write_bytes(b"changed\n")
    with pytest.raises(SystemExit) as exc:
        evaluate.main(args)
    assert exc.value.code == 2


def test_harmonic_accuracy_requires_both_metrics_with_samples():
    decisions = {"overall": {"n": 10, "accuracy": 0.9}}
    assert evaluate.harmonic_accuracy(decisions, {"single_n": 8, "acc_iou50": 0.6}) == pytest.approx(0.72)
    assert evaluate.harmonic_accuracy(decisions, {"single_n": 0, "acc_iou50": 0.0}) is None
    assert evaluate.harmonic_accuracy({"overall": {"n": 1, "accuracy": 0}},
                                      {"single_n": 1, "acc_iou50": 0}) == 0.0


def test_evaluation_output_cannot_replace_an_input_dataset(tmp_path, capsys):
    dataset = tmp_path / "input.jsonl"
    dataset.write_bytes(b'{"state":"sample"}\n')
    output = tmp_path / "report.json"
    output.hardlink_to(dataset)
    for path in (dataset, output):
        with pytest.raises(SystemExit) as exc:
            evaluate.main(["--model", "unused", "--dev", str(dataset), "--out", str(path)])
        assert exc.value.code == 2 and "--out must refer to a separate file" in capsys.readouterr().err
    assert dataset.read_bytes() == b'{"state":"sample"}\n'


def test_evaluation_rejects_an_input_revision_change(tmp_path, monkeypatch):
    from types import SimpleNamespace

    dataset = tmp_path / "input.jsonl"
    question = {"type": "noul", "instructions": "Is an example present?"}
    dataset.write_text(json.dumps({"state": "sample", "questions": {"present": question},
                                   "expected": {"present": True}}) + "\n", encoding="utf-8")
    output = tmp_path / "report.json"
    output.write_text('{"previous": true}', encoding="utf-8")
    agent = SimpleNamespace(model_type="test", revision=None, device="cpu", max_len=32,
                            frames=4, use_audio_in_video=False)
    monkeypatch.setattr(evaluate, "MultimodalAgent", lambda *args, **kwargs: agent)

    def collect(*args):
        with dataset.open("a", encoding="utf-8") as stream:
            stream.write("# changed after reading the evaluation rows\n")
        return [], None

    monkeypatch.setattr(evaluate, "collect_native_predictions", collect)
    with pytest.raises(ValueError, match="Evaluation input changed"):
        evaluate.main(["--model", "unused", "--dev", str(dataset), "--out", str(output)])
    assert output.read_text(encoding="utf-8") == '{"previous": true}'


def test_multiprocess_evaluation_requires_all_suites(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(SystemExit) as exc:
        evaluate.main(["--model", "unused", "--dev", str(tmp_path / "input.jsonl"),
                       "--out", str(tmp_path / "report.json")])
    assert exc.value.code == 2
    assert "torchrun requires --all-suites" in capsys.readouterr().err


def test_portable_recipes_preserve_the_measured_optimizer_settings():
    head = json.loads((ROOT / 'configs/head.json').read_text(encoding='utf-8'))
    fit = json.loads((ROOT / 'configs/train.json').read_text(encoding='utf-8'))
    for values in [head, fit]:
        TrainingConfig(**values).validate()
        assert values['global_batch_size'] == 64
        assert values['slots'] == 1 and values['max_len'] == 16384
        assert values['box_dev_view'] == 'joint' and values['eval_limit'] == 1536
        assert not values['video_cache_dir'] or not Path(values['video_cache_dir']).is_absolute()
    assert (head['micro_batch'], head['max_micro_tokens']) == (4, 16384)
    assert head.get('box_learning_rate') is None and head.get('box_ema_decay') is None
    assert (fit['micro_batch'], fit['max_micro_tokens']) == (2, 8192)
    assert fit['learning_rate'] == 5e-5 and fit['head_learning_rate'] == 2e-4
    assert fit['box_learning_rate'] == 1e-4 and fit['box_ema_decay'] == .99
    assert fit['projector_learning_rate'] == 2e-5 and fit['checkpoint_every'] == 250
    assert fit['distributed_grounding_eval'] and fit['stratify_box_batches']
    assert fit['decision_brier_weight'] == fit['decision_ordinal_weight'] == 0


def test_mixed_dev_separates_decisions_from_positive_and_empty_boxes(tmp_path):
    from laya_multimodal.training.dataset import load_development_rows
    from scripts.multimodal.calibrate import validation_rows

    decision = {"state": "scene", "questions": {"q": {"type": "noul", "instructions": "Visible?"}},
                "expected": {"q": True}}
    box = {"state": "scene", "questions": {"q": {"type": "box", "instructions": "cup"}},
           "grounding": {"task": "single", "boxes": [[0., 0., .3, .5]]}}
    empty = dict(box, grounding={"task": "single", "boxes": []})
    path = tmp_path / "dev.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in (empty, decision, box)))
    decisions, boxes = load_development_rows(path)
    assert len(decisions) == 1 and len(boxes) == 2 and not boxes[0]["grounding"]["boxes"]
    assert validation_rows(path, "decision") == decisions
    assert validation_rows(path, "box") == boxes
    (tmp_path / "train.jsonl").write_text(json.dumps(decision) + "\n")
    validate_visual_training(tmp_path, tmp_path / "model", 16384, require_admission=False)


def test_allowing_unadmitted_inputs_never_discards_audio_or_wrong_processor(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    questions = {'check': {'type': 'noul', 'instructions': 'Is the context relevant?'}}
    for name in ['train', 'dev']:
        (tmp_path / (name + '.jsonl')).write_text(json.dumps(dict(state='context', questions=questions)) + '\n')
    with pytest.raises(ValueError, match='processor admission'):
        validate_visual_training(tmp_path, model, 16384)
    validate_visual_training(tmp_path, model, 16384, require_admission=False)
    (tmp_path / 'train.jsonl').write_text(json.dumps(dict(state={'audio': 'voice.wav'}, questions=questions)) + '\n')
    with pytest.raises(ValueError, match='audio cannot be discarded'):
        validate_visual_training(tmp_path, model, 16384, require_admission=False)


def test_calibration_rejects_an_aggregate_gain_hiding_a_modality_regression():
    baseline = dict(n=10, nll=.3, ece=.05, score_mae=.4)
    raw = dict(overall=copy.deepcopy(baseline), by_modality={'image': copy.deepcopy(baseline)})
    changed = copy.deepcopy(raw)
    changed['overall']['ece'] = .04
    changed['by_modality']['image']['nll'] = .34
    assert not calibration_passes(raw, changed)[0]
    changed['by_modality']['image']['nll'] = .3
    assert calibration_passes(raw, changed) == (True, [])


def test_manifest_keeps_opt_in_diagnostics_separate_from_default_reports(tmp_path):
    from laya_multimodal.evaluation.native_benchmarks import load_benchmark_suites

    folder = tmp_path / "evaluation"
    folder.mkdir()
    manifest = folder / "manifest.json"
    extra = {"file": "diagnostics/time.jsonl", "sha256": "b" * 64,
             "enabled_by_default": False, "role": "diagnostic"}
    splits = {"native_dev": {"file": "../native/dev.jsonl", "sha256": "a" * 64}, "time": extra}
    manifest.write_text(json.dumps({"status": "complete", "splits": splits}))
    # Only the evaluation manifest determines which files to score.
    (tmp_path / "manifest.json").write_text('{"status":"complete","native_splits":{}}')
    (folder / "unlisted.jsonl").touch()
    defaults = load_benchmark_suites(manifest)
    assert list(defaults) == ["native_dev"] and defaults["native_dev"].role == "development"
    parser = evaluate._build_parser()
    args = ["--model", "checkpoint", "--suite-manifest", str(manifest), "--out", "result"]
    assert evaluate._load_suites(parser.parse_args(args + ["--all-suites"]), parser) == defaults
    suites = evaluate._load_suites(parser.parse_args(args + ["--all-suites", "--include-optional"]), parser)
    assert list(suites) == ["native_dev", "time"]
    assert suites["time"].path == folder / "diagnostics/time.jsonl"
    assert not suites["time"].enabled_by_default and suites["time"].role == "diagnostic"
    with pytest.raises(SystemExit):
        evaluate._load_suites(parser.parse_args(args + ["--suite", "time", "--include-optional"]), parser)
    for field, value, message in (("enabled_by_default", "false", "boolean"), ("role", "typo", "role")):
        bad = {**splits, "time": {**extra, field: value}}
        manifest.write_text(json.dumps({"status": "complete", "splits": bad}))
        with pytest.raises(ValueError, match=message):
            load_benchmark_suites(manifest)


def test_prepared_package_has_one_manifest_for_native_and_grouped_suites(tmp_path):
    from PIL import Image
    from laya_multimodal.evaluation.evaluator import file_fingerprint
    from laya_multimodal.evaluation.native_benchmarks import (
        find_benchmark_manifest, load_benchmark_suites, verify_benchmark_suite,
    )
    from scripts.multimodal.prepare_dataset import main
    from scripts.multimodal.prepare_systemone import build

    image = tmp_path / "photo.png"
    Image.new("RGB", (400, 300)).save(image)
    q = {"type": "noul", "instructions": "Is the cup empty?"}
    record = {"id": "text", "state": "A full cup.", "questions": {"q": q}, "expected": {"q": False}}
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(record) + "\n")
    request = {"state": "", "assets": {"photo": {"type": "image", "part": "file"}},
               "questions": {"q": dict(q, instructions="Use photo. Is the cup empty?"), "empty": q}}
    visual = tmp_path / "image.jsonl"
    visual.write_text(json.dumps({"id": "image", "request": request, "media_files": {"file": image.name},
                                  "expected": {"q": False, "empty": False}}) + "\n")
    root = tmp_path / "package"
    native = root / "native"
    args = ["--out", str(root), "--suite", f"decision/cup={visual}", "--optional-suite",
            f"diagnostics/extra={source}"]
    for name in ("train", "warmup", "dev", "calibration"):
        args += ["--split", f"{name}={source}"]
    main(args)
    release = json.loads((root / "manifest.json").read_text())
    assert {p.name for p in native.iterdir()} == {"dev.jsonl", "warmup.jsonl", "train.jsonl", "calibration.jsonl"}
    for entry in release["native_splits"].values():
        assert file_fingerprint(native / entry["file"]) == entry["sha256"]
    manifest = find_benchmark_manifest(native)
    assert manifest == root / release["evaluation"]["file"] == root / "evaluation/manifest.json"
    assert release["evaluation"]["sha256"] == file_fingerprint(manifest)
    assert release["evaluation"]["records"] == 3 and release["evaluation"]["questions"] == 4
    assert release["evaluation"]["with_optional"] == {"suites": 4, "records": 4, "questions": 5}
    suites = load_benchmark_suites(manifest)
    assert set(suites) == {"native_dev", "native_calibration", "cup"}
    assert suites["native_dev"].path == native / "dev.jsonl"
    assert suites["native_calibration"].path == native / "calibration.jsonl"
    assert suites["cup"].path == root / "evaluation/decision/cup.jsonl"
    for suite in load_benchmark_suites(manifest, include_optional=True).values():
        verify_benchmark_suite(suite)

    export = tmp_path / "export"
    export.mkdir()
    report = build(manifest.parent, export, "jev-mm-latest")
    assert set(report["suites"]) == set(suites)
    assert report["counts"]["systemone_image"] == 1 and report["counts"]["kev_text"] == 2
    result = json.loads((export / "systemone/cup.jsonl").read_text())
    assert result["request"] == dict(request, model="jev-mm-latest")
    assert (export / "systemone" / result["media_files"]["file"]).resolve() == image

    # The same multi-question benchmark must fail as a native split, without publishing half a package.
    with pytest.raises(ValueError, match="exactly one question"):
        main(["--split", f"dev={visual}", "--out", str(tmp_path / "invalid")])
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("flags", [
    ["--split", "test=data.jsonl"], ["--suite", "test=data.jsonl"], ["--suite", "../test=data.jsonl"],
    ["--suite", "decision/native_dev=data.jsonl"], ["--suite", "decision/train=data.jsonl"],
])
def test_prepare_rejects_misplaced_splits_and_reserved_suite_names(tmp_path, flags):
    from scripts.multimodal.prepare_dataset import main

    with pytest.raises(SystemExit):
        main([*flags, "--out", str(tmp_path / "invalid")])
    assert not (tmp_path / "invalid").exists()


def test_request_shaped_dataset_preserves_media_labels_and_option_order(tmp_path):
    from laya_multimodal.train import load_training_rows
    from laya_multimodal.data import can_shuffle_choice, record_input
    from scripts.multimodal.prepare_dataset import main
    from test_multimodal import tiny_agent

    image = tmp_path / "photo.png"
    image.touch()
    source = tmp_path / "source.jsonl"
    box = [.1, .2, .5, .6]
    box_row = {"state": {"text": "Tabletop", "image": str(image)}, "id": "box-1",
               "questions": {"cup": {"type": "box", "instructions": "Find the cup"}},
               "grounding": {"task": "single", "boxes": [box], "ignored": []}}
    choice = {"type": "choice", "instructions": "Pick a response",
              "criteria": {"A": "accept", "B": "reject", "C": "none of the above"}, "option_order": [1, 0, 2]}
    choice_row = {"state": "Refund request", "id": "pick-1", "questions": {"action": choice},
                  "gold": {"action": {"probabilities": {"A": .75, "B": .25, "C": 0.}}}}
    source.write_text("\n".join(map(json.dumps, [box_row, choice_row])) + "\n")
    output = tmp_path / "dataset/native"
    main(["--split", "train=" + str(source), "--out", str(output.parent)])
    saved, saved_choice = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    assert saved["expected"]["cup"] == {"type": "box", "confidence": None,
                                         "box": dict(left=.1, top=.2, right=.5, bottom=.6)}
    assert saved["request"]["assets"]
    wire_choice = saved_choice["request"]["questions"]["action"]
    assert "option_order" not in wire_choice and list(wire_choice["criteria"]) == ["B", "A", "C"]
    assert not Path(next(iter(saved["media_files"].values()))).is_absolute()
    box_record, choice_record = load_training_rows(output / "train.jsonl")
    assert box_record["grounding"] == box_row["grounding"]
    request, _ = record_input(tiny_agent(), box_record, "cup", box_row["questions"]["cup"])
    assert request["text"] == "Tabletop" and Path(request["image"][0]).resolve() == image
    assert choice_record["gold"] == choice_row["gold"]
    assert choice_record["questions"]["action"] == choice
    nested = tmp_path / "new" / "native"
    saved["dev_views"] = {"joint": 1}
    saved_choice["request"]["model"] = "jev-mm-qwen-4b"
    (output / "train.jsonl").write_text("\n".join(map(json.dumps, [saved, saved_choice])) + "\n")
    main(["--split", "train=" + str(output / "train.jsonl"), "--out", str(nested.parent)])
    moved, moved_choice = map(json.loads, (nested / "train.jsonl").read_text().splitlines())
    assert moved_choice == saved_choice
    assert list(moved_choice["request"]["questions"]["action"]["criteria"]) == ["B", "A", "C"]
    assert moved["dev_views"] == {"joint": 1} and moved["request"] == saved["request"]
    assert (nested / next(iter(moved["media_files"].values()))).resolve() == image
    assert load_training_rows(nested / "train.jsonl")[1] == choice_record
    assert not can_shuffle_choice(choice)
    assert not can_shuffle_choice({key: value for key, value in choice.items() if key != "option_order"})
    assert can_shuffle_choice({"type": "choice", "instructions": "Pick a response", "criteria": ["accept", "reject"]})


@pytest.mark.parametrize(("order", "error"), [
    ([], "option_orders must be keyed by question name"),
    ({"unknown": [0, 1]}, "option_orders needs a question object for unknown"),
    ({"route": [0]}, "option order and criteria differ in size for route"),
])
def test_request_shaped_dataset_rejects_invalid_option_orders(tmp_path, order, error):
    from laya_multimodal.data import read_records

    dataset = tmp_path / "invalid.jsonl"
    row = {"request": {"state": "message", "questions": {
        "route": {"type": "choice", "criteria": ["accept", "reject"]}}},
        "expected": {"route": "accept"}, "option_orders": order}
    dataset.write_text("# header\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid.jsonl:2: " + error):
        list(read_records(dataset))


@pytest.mark.parametrize(("assets", "files", "error"), [
    ({"scene": {"type": "audio", "part": "file"}}, {"file": "scene.jpg"}, "assets must be images"),
    ({"scene": {"type": "image", "part": "file"}, "view": {"type": "image", "part": "file"}},
     {"file": "scene.jpg"}, "distinct file part"),
    ({"scene": {"type": "image", "part": "file"}}, {"file": "scene.jpg", "orphan": "other.jpg"},
     "matching asset"),
])
def test_request_shaped_dataset_checks_file_parts(tmp_path, assets, files, error):
    from laya_multimodal.data import normalize_record

    row = {"request": {"state": "scene", "assets": assets,
                       "questions": {"x": {"type": "noul", "instructions": "Is the scene clear?"}}},
           "media_files": files, "expected": {"x": True}}
    with pytest.raises(ValueError, match=error):
        normalize_record(row, tmp_path, verify_media=False)


def test_training_loads_structured_systemone_records(tmp_path):
    from laya_multimodal.data import record_media, record_modality
    from laya_multimodal.train import load_training_rows

    state = {"image": "product name", "audio": None, "video": {"duration": 10}}
    score = {"id": "score", "request": {"model": "jev-mm-latest", "state": state,
             "questions": {"rating": {"type": "score", "criteria": [None, {"level": "high"}]}}},
             "expected": {"rating": 1}}
    (tmp_path / "photo.png").touch()
    box = {"id": "box", "request": {"model": "jev-mm-latest", "state": {"image": "scene"},
           "assets": {"scene": {"part": "file"}},
           "questions": {"target": {"type": "box", "instructions": {"find": "the red cup"}}}},
           "media_files": {"file": "photo.png"},
           "expected": {"target": {"type": "box", "box": dict(left=.1, top=.2, right=.5, bottom=.6)}}}
    source = tmp_path / "train.jsonl"
    source.write_text("\n".join(map(json.dumps, (score, box))) + "\n", encoding="utf-8")
    score_row, box_row = load_training_rows(source)
    assert record_modality(score_row) == "text" and json.loads(score_row["state"]) == state
    assert score_row["questions"]["rating"]["instructions"]
    assert score_row["questions"]["rating"]["criteria"] == ["", {"level": "high"}]
    assert record_modality(box_row) == "image"
    assert list(record_media(box_row)) == [str(tmp_path / "photo.png")]
    assert json.loads(box_row["questions"]["target"]["instructions"]) == {"find": "the red cup"}


def test_local_box_record_selects_the_named_search_image(tmp_path):
    from PIL import Image
    from laya_multimodal.data import normalize_record, record_input
    from test_multimodal import tiny_agent

    for name, color in (("first", "black"), ("second", "white")):
        Image.new("RGB", (8, 8), color).save(tmp_path / (name + ".png"))
    row = normalize_record({
        "request": {
            "state": {"first": "ref-first", "second": "ref-second"},
            "assets": {"ref-first": {"part": "first"}, "ref-second": {"part": "second"}},
            "questions": {"target": {"type": "box", "instructions": "Find the object in `state.second`"}},
        },
        "media_files": {"first": "first.png", "second": "second.png"},
    }, tmp_path)
    agent = tiny_agent()
    request, question = record_input(agent, row, "target", row["questions"]["target"])
    _, _, metadata = agent._prepare(request, question)
    assert metadata["images"] == 1
    assert agent.processor.calls[-1]["images"][0].getpixel((0, 0)) == (255, 255, 255)


def test_systemone_box_prefix_uses_the_same_prompt_as_local_record(tmp_path):
    from PIL import Image
    from laya_multimodal.data import normalize_record, record_input
    from laya_multimodal.decisions.image_assets import prepare_image_request
    from test_multimodal import tiny_agent

    path = tmp_path / "photo.png"
    Image.new("RGB", (320, 280), "white").save(path)
    state = ["image-ref", "A store window"]
    questions = {"target": {"type": "box", "instructions": "Find the sign"}}
    assets = {"image-ref": {"type": "image", "part": "photo"}}
    row = normalize_record({"request": {"state": state, "questions": questions, "assets": assets},
                            "media_files": {"photo": path.name}}, tmp_path)
    agent = tiny_agent()
    request, question = record_input(agent, row, "target", row["questions"]["target"])
    agent._prepare(request, question)
    content = agent.processor.messages[0]["content"]
    request, converted = prepare_image_request(state, questions, assets, {"photo": path.read_bytes()},
                                               images_enabled=True)
    agent._prepare(request, converted["target"])
    assert content == agent.processor.messages[0]["content"]
    assert content[0] == {"type": "image"}


@pytest.mark.parametrize("include_grounding", [False, True])
def test_systemone_export_updates_box_targets_after_padding(tmp_path, include_grounding):
    from PIL import Image
    from laya_multimodal.data import read_records
    from laya_multimodal.evaluation.evaluator import file_fingerprint
    from scripts.multimodal.prepare_systemone import build

    path = tmp_path / "wide.png"
    Image.new("RGB", (1600, 100)).save(path)
    edges = {"left": .25, "top": .10, "right": .75, "bottom": .90}
    row = {"id": "wide", "request": {
               "state": ["photo", ""], "assets": {"photo": {"type": "image", "part": "source"}},
               "questions": {"target": {"type": "box", "instructions": "Locate the sign"}}},
           "media_files": {"source": path.name}, "ignored_boxes": [[.25, .10, .75, .90]],
           "expected": {"target": {"type": "box", "box": edges, "confidence": None}}}
    if include_grounding:
        row["grounding"] = {"task": "single", "boxes": [[.25, .10, .75, .90]]}
    dataset = tmp_path / "wide.jsonl"
    dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
    manifest = {"status": "complete", "splits": {"test": {
        "file": dataset.name, "sha256": file_fingerprint(dataset), "records": 1}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "export"
    output.mkdir()
    report = build(tmp_path, output, "jev-mm-latest")
    assert report["adapted_image_files"] == 1
    exported_path = output / "systemone/test.jsonl"
    exported = json.loads(exported_path.read_text(encoding="utf-8"))
    expected = {"left": .25, "top": .36, "right": .75, "bottom": .64}
    assert exported["expected"]["target"]["box"] == pytest.approx(expected)
    loaded, = read_records(exported_path)
    assert loaded["grounding"]["boxes"][0] == pytest.approx(list(expected.values()))
    assert exported["ignored_boxes"][0] == pytest.approx(list(expected.values()))
    assert row["expected"]["target"]["box"]["top"] == .10


def test_native_swanlab_reporter_logs_metrics_and_isolates_sdk_failure(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace
    from laya_multimodal.training.reporting import SwanLabReporter

    runs = []

    def init(**options):
        points, states = [], []
        runs.append((options, points, states))

        def log(data, step):
            if step == 12:
                raise OSError("simulated transport failure")
            points.append((step, data))

        return SimpleNamespace(log=log, finish=lambda state: states.append(state))

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=init, Settings=lambda **values: values))
    config = dict(starting_step=0, planned_steps=12, world_size=4, global_batch_size=64, train_records=65)
    baseline = dict(single_n=2, acc_iou50=.5, acc_iou75=.5)
    output = tmp_path / "training/sft"
    with SwanLabReporter(output, mode="online", project="training") as reporter:
        reporter.start(config, baseline)
        reporter.training_step(1, 1.5, 20., .8, 64, {"head": .0002})
        reporter.training_step(10, .9, 110., .5, 1, {"head": .0001})
        reporter.evaluation(10, baseline, score=.55, selected=True, final=True)
    options, points, states = runs[0]
    assert options["log_dir"] == str(output / "swanlog")
    assert options["on_online_error"] == "offline" and options["public"] is False
    assert points[0] == (0, {"dev/box/single_n": 2, "dev/box/acc_iou50": .5, "dev/box/acc_iou75": .5})
    assert points[1][1]["lr/head"] == .0002 and points[1][1]["train/gradient_norm"] == .8
    # Five one-row tails and four full batches since the first logged step.
    assert points[2][1]["train/examples_per_second"] == pytest.approx((5 + 4 * 64) / 90)
    assert points[2][1]["train/seconds_per_step_500"] == 10
    assert points[3][1]["final/joint/selection_score"] == .55 and states == ["success"]

    with SwanLabReporter(output, mode="online", project="training") as reporter:
        reporter.start(dict(config, starting_step=10), baseline)
        reporter.training_step(11, .8, 20., .5, 64, {"head": .0001})
        reporter.training_step(12, .7, 40., .4, 64, {"head": .0001})
        reporter.evaluation(12, baseline, score=.55, selected=False, final=True)
    options, points, states = runs[1]
    assert options["group"] == "training" and options["name"].endswith("-resume-10")
    assert [step for step, _ in points] == [11] and states == ["crashed"]
    assert "SwanLab logging failed (OSError)" in caplog.text


def test_native_swanlab_reporter_leaves_a_run_the_sdk_already_closed(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from laya_multimodal.training.reporting import SwanLabReporter

    finish = Mock()
    with pytest.raises(KeyboardInterrupt):
        with SwanLabReporter(tmp_path, mode="online", project="training") as reporter:
            reporter.run = SimpleNamespace(alive=False, finish=finish)
            raise KeyboardInterrupt
    finish.assert_not_called()


@pytest.mark.skipif(os.name != "posix", reason="torchrun signal forwarding requires POSIX")
def test_torchrun_sigterm_closes_swanlab_on_rank_zero(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(
        r"""
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path.cwd()))
from laya_multimodal import train

root = Path(__file__).parent
rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
out = root / "run"

def finish(state):
    with (root / "finished").open("a") as stream:
        stream.write(f"{rank} {state}\n")

def train_stub(*args, reporter, **kwargs):
    if reporter is not None:
        reporter.start(dict(starting_step=0, planned_steps=2, world_size=world_size, global_batch_size=2), {})
    out.mkdir(exist_ok=True)
    (out / f"ready-{rank}").touch()
    time.sleep(45)

sys.modules["swanlab"] = SimpleNamespace(
    init=lambda **kwargs: SimpleNamespace(alive=True, log=lambda *args, **kwargs: None, finish=finish),
    Settings=lambda **kwargs: kwargs,
)
train.find_spec = lambda name: object()
train.distributed_context = lambda: SimpleNamespace(device="cpu", main=(rank == 0), world_size=world_size)
train.MultimodalAgent = lambda *args, **kwargs: SimpleNamespace(
    model=SimpleNamespace(grounding_head=SimpleNamespace(architecture="single-v1")),
    readout="candidate", prompt_version="v2",
)
train.train_multimodal = train_stub
train.main(["--model", str(root), "--data", str(root), "--out", str(out),
            "--config", str(root / "train.json"), "--skip-evaluation", "--swanlab", "online"])
""",
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text('{"model_type":"gemma4"}')
    (tmp_path / "train.json").write_text("{}")
    launcher_log = tmp_path / "launcher.log"
    with launcher_log.open("wb") as stream:
        process = subprocess.Popen(
            [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", str(worker)],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
        )
        try:
            deadline = time.monotonic() + 45
            while not all((tmp_path / "run" / f"ready-{rank}").exists() for rank in (0, 1)):
                assert process.poll() is None and time.monotonic() < deadline, launcher_log.read_text()
                time.sleep(.05)
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=30) != 0
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    assert (tmp_path / "finished").read_text().splitlines() == ["0 aborted"], launcher_log.read_text()
    assert " TRAIN_STOPPED signal=SIGTERM" in (tmp_path / "run" / "train.log").read_text()


@pytest.mark.parametrize(("entry", "message"), [
    (None, "needs an object entry"),
    ({"file": ""}, "relative file path"),
    ({"file": "/other/data.jsonl"}, "relative file path"),
    ({"file": "../native/train.jsonl"}, "Invalid evaluation split"),
    ({"file": "../native/warmup.jsonl"}, "Invalid evaluation split"),
    ({"file": "../native/dev.bak"}, "Invalid evaluation split"),
    ({"file": "../native/dev.jsonl", "sha256": "0" * 64, "role": "benchmark"}, "Invalid evaluation role"),
    ({"file": "decision/test.jsonl", "sha256": "bad"}, "Invalid evaluation digest"),
])
def test_evaluation_cli_rejects_invalid_suite_entries(tmp_path, capsys, entry, message):
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    manifest = evaluation / "manifest.json"
    manifest.write_text(json.dumps({"status": "complete", "splits": {"test": entry}}))

    with pytest.raises(SystemExit) as exc:
        evaluate.main(["--model", "unused", "--suite-manifest", str(manifest), "--suite", "test",
                       "--out", str(tmp_path / "report.json")])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def _benchmark_report_failure_worker(rank, directory):
    from datetime import timedelta
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch.distributed as dist
    from laya_multimodal.evaluation import native_benchmarks as benchmarks
    from laya_multimodal.training.distributed import DistributedContext

    root = Path(directory)
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method=(root / "rendezvous").as_uri(), timeout=timedelta(seconds=15))
    try:
        manifest = root / "manifest.json"
        writer = benchmarks._atomic_json

        def fail_suite_write(path, report):
            if path.parent.name == "reports":
                raise OSError("suite report is unwritable")
            writer(path, report)

        with patch.object(benchmarks, "_atomic_json", fail_suite_write), patch.object(
                benchmarks, "collect_benchmark_shard", return_value=(1, ([], None))):
            with pytest.raises(RuntimeError, match="Benchmark reporting failed on rank 0.*suite report is unwritable"):
                benchmarks.run_benchmarks("checkpoint", manifest, benchmarks.load_benchmark_suites(manifest),
                    root / "output", ctx=DistributedContext(rank=rank, world_size=2),
                    agent_factory=lambda *args, **kwargs: SimpleNamespace(max_len=32),
                    box_metrics=None, settings=benchmarks.BenchmarkSettings())
    finally:
        dist.destroy_process_group()


def test_distributed_evaluation_broadcasts_suite_report_write_failure(tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from laya_multimodal.evaluation.evaluator import file_fingerprint

    if not dist.is_gloo_available():
        pytest.skip("Gloo is required for CPU distributed evaluation")
    suite = tmp_path / "test.jsonl"
    suite.write_text("{}\n{}\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "complete", "splits": {
        "test": {"file": suite.name, "sha256": file_fingerprint(suite), "records": 2},
    }}), encoding="utf-8")
    mp.spawn(_benchmark_report_failure_worker, args=(str(tmp_path),), nprocs=2, join=True)
