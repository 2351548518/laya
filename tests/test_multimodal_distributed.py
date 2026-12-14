"""Real two-process gradient synchronization, uneven tails and optimizer/data-cursor resume."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("PIL")
pytest.importorskip("scipy")
pytestmark = pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="needs PyTorch Gloo")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laya_multimodal.training.distributed import DistributedContext, _atomic_torch_save, distributed_context  # noqa: E402
from laya_multimodal.training.dataset import load_indexed_training_rows  # noqa: E402
from laya_multimodal.training.sampling import select_box_development  # noqa: E402
from laya_multimodal.train import (  # noqa: E402
    TrainingConfig, _evaluate_development, train_multimodal,
)
from laya_multimodal.models.grounding import GroundingHead  # noqa: E402
from laya_multimodal.data import load_rows  # noqa: E402
from test_multimodal import Q, tiny_agent  # noqa: E402


def _save_head(agent, directory):
    from safetensors.torch import save_file
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().clone() for k, v in agent.model.lm_head.state_dict().items()},
              str(directory / "decision_head.safetensors"))
    save_file(agent.model.grounding_head.state_dict(), str(directory / "box_head.safetensors"))


def _joint_agent():
    agent = tiny_agent()
    agent.model.grounding_head = GroundingHead(8, 16, 1, "single-v1")
    agent.grounding_trained = agent.detection_trained = False
    agent.save = lambda path: _save_head(agent, path)
    return agent


def _train_cpu(directory, output):
    agent = _joint_agent()
    config = TrainingConfig(epochs=2, micro_batch=1, global_batch_size=4,
        eval_every=2, head_learning_rate=.01, train_readout_in_warmup=True, batch_decisions=True,
        distributed_decision_eval=True)
    train_multimodal(directory / "train.jsonl", directory / "dev.jsonl", output, agent=agent, config=config)
    report = json.loads((output / "training_report.json").read_text())
    return agent.model.lm_head.weight.detach().clone(), report


def _distributed_worker(rank, world, directory):
    torch.set_num_threads(1)
    directory = Path(directory)
    dist.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=world)
    try:
        context = distributed_context()
        with pytest.raises(ValueError, match="missing-train.jsonl"):
            train_multimodal(directory / "missing-train.jsonl", directory / "dev.jsonl",
                             directory / "invalid", agent=_joint_agent())

        # One conditional parameter per rank and a globally unused parameter.
        parameters = [torch.nn.Parameter(torch.zeros(2)) for _ in range(3)]
        parameters[rank].grad = torch.full((2,), float(rank + 1))
        context.sum_gradients(iter(parameters), loss=torch.tensor(float(rank)))
        torch.testing.assert_close(parameters[0].grad, torch.ones(2))
        torch.testing.assert_close(parameters[1].grad, torch.full((2,), 2.))
        assert parameters[2].grad is None
        values = torch.tensor([rank + .5, 2.], dtype=torch.float64)
        assert context.sum_values(values) == [2., 4.]
        assert values.tolist() == [rank + .5, 2.]
        assert context.sum_values([rank, 1.]) == [1., 2.]

        # A bad loss on just one rank stops both ranks even with finite gradients.
        parameter = torch.nn.Parameter(torch.ones(2))
        parameter.grad = torch.full((2,), float(rank + 1))
        optimizer = torch.optim.AdamW([parameter])
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
                with pytest.raises(RuntimeError, match="nonfinite training loss"):
                    context.sum_gradients([parameter], loss=torch.tensor(invalid if rank == 1 else 1.))
                    optimizer.step()
                reduce.assert_called_once()
            torch.testing.assert_close(parameter, torch.ones(2))
            torch.testing.assert_close(parameter.grad, torch.full((2,), float(rank + 1)))
            assert not optimizer.state

        # A noncontiguous BF16 matrix larger than one FP32 reduction bucket.
        large = torch.nn.Parameter(torch.zeros((4097, 2048), dtype=torch.bfloat16).T)
        large.grad = torch.full_like(large, float(rank + 1))
        context.sum_gradients([large])
        assert torch.all(large.grad == 3)
        del large
        weight, report = _train_cpu(directory, directory / "parallel")
        assert report["world_size"] == world and report["steps"] == 4
        assert report["forward_passes"] == {"geometry": 0, "decisions": 10}
        assert len(report["selection_history"]) == 2 and report["after"]["decisions"]["overall"]["n"] == 5
        torch.save(weight, directory / ("rank%d.pt" % rank))
    finally:
        dist.destroy_process_group()


def _dataset(path):
    rows = [{"id": str(i), "state": "%s context %d" % (path.stem, i),
             "questions": {"category": Q["category"]}, "expected": {"category": "bright" if i % 2 else "dark"}}
            for i in range(5)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("cuda_available", [False, True])
def test_distributed_startup_binds_device_for_nccl_only(monkeypatch, cuda_available):
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with (
        patch.object(torch.cuda, "is_available", return_value=cuda_available),
        patch.object(torch.cuda, "set_device") as set_device,
        patch.object(dist, "init_process_group") as initialize,
        patch.object(dist, "is_initialized", side_effect=[False, True]),
        patch.object(dist, "get_rank", return_value=1),
        patch.object(dist, "get_world_size", return_value=2),
    ):
        assert distributed_context() == DistributedContext(rank=1, world_size=2, local_rank=1)

    initialize.assert_called_once()
    kwargs = initialize.call_args.kwargs
    if cuda_available:
        device = torch.device("cuda", 1)
        set_device.assert_called_once_with(device)
        assert kwargs["backend"] == "nccl" and kwargs["device_id"] == device
    else:
        set_device.assert_not_called()
        assert kwargs["backend"] == "gloo" and "device_id" not in kwargs


def test_two_process_training_matches_single_process_with_uneven_tail(tmp_path):
    for name in ("train", "dev"):
        _dataset(tmp_path / (name + ".jsonl"))
    expected, _ = _train_cpu(tmp_path, tmp_path / "single")
    mp.spawn(_distributed_worker, args=(2, str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        actual = torch.load(tmp_path / ("rank%d.pt" % rank), weights_only=True)
        torch.testing.assert_close(actual, expected, atol=3e-7, rtol=3e-6)


def test_single_rank_checks_explicit_loss_without_any_gradients():
    context = DistributedContext()
    context.sum_gradients([], loss=torch.tensor(0.))
    context.sum_gradients([])
    with pytest.raises(RuntimeError, match="nonfinite training loss"):
        context.sum_gradients([], loss=torch.tensor(float("nan")))


def _joint_development_worker(rank, world, directory):
    torch.set_num_threads(1)
    path = Path(directory)
    dist.init_process_group("gloo", init_method=(path / "joint-rendezvous").as_uri(), rank=rank, world_size=world)
    try:
        ctx = distributed_context()
        validated = []
        rows = load_indexed_training_rows(path / "train.jsonl", lambda row: validated.append(row["id"]), ctx)
        expected = load_rows(path / "train.jsonl")
        assert list(rows) == expected and rows[-1] == expected[-1]
        assert validated == ([row["id"] for row in expected] if ctx.main else [])

        agent = tiny_agent()
        agent._video_cache_size = 2
        def prepare(request, question):
            value = int(request["text"][-1])
            inputs = {"input_ids": torch.tensor([[1, value + 2]])}
            return inputs, agent._to_internal(question), {}
        agent._prepare = prepare
        decision_rows = [{**row, "state": {"text": row["state"], "video": "clip.mp4"}}
                         if i < 2 else row for i, row in enumerate(expected)]
        cfg = TrainingConfig(distributed_decision_eval=True, retention_tagged_only=True)
        decision_rows[-1]["retention_reference"] = True
        actual = _evaluate_development(agent, ([], None), decision_rows, cfg, ctx)
        if ctx.main:
            original = _evaluate_development(agent, ([], None), decision_rows, cfg, DistributedContext())
            assert actual == original and actual["decisions"]["overall"]["n"] == len(decision_rows)
        else:
            assert actual is None

        box_rows = [{"state": f"geometry {index}", "questions": {"target": {
            "type": "box", "instructions": "a target"}}, "grounding": {"task": "single",
            "boxes": [[0, 0, .5, .5]] if index in (1, 4) else []}} for index in range(5)]
        seen = []

        def grounding_outputs(inputs, multiple):
            assert not multiple
            indexes = (inputs["input_ids"][:, -1] - 2).tolist()
            seen.extend(indexes)
            boxes = [[0, 0, .5, .5] if index == 4 else [0, 0, .25, .25] for index in indexes]
            return {"boxes": torch.tensor(boxes)[:, None]}

        agent._grounding_outputs = grounding_outputs
        for decisions, micro_batch in (([], 1), (decision_rows, 1), (decision_rows, 2)):
            seen.clear()
            sharded = replace(cfg, distributed_grounding_eval=True, eval_limit=4,
                              grounding_eval_micro_batch=2, decision_eval_micro_batch=micro_batch)
            sample = select_box_development(box_rows, sharded.box_dev_view, sharded.eval_limit)
            actual = _evaluate_development(agent, sample, decisions, sharded, ctx)
            # The global sample is [3, 4, 0, 1]. Rank zero has no positive targets.
            assert seen == [[3, 0], [4, 1]][rank]
            if ctx.main:
                original = _evaluate_development(agent, sample, decisions, sharded, DistributedContext())
                assert actual == original
                assert actual["evaluated"] == 4 and actual["single_n"] == 2
                assert actual["miou"] == .625 and actual["acc_iou50"] == .5
                assert ("decisions" in actual) == bool(decisions)
            else:
                assert actual is None

        seen.clear()
        legacy = replace(cfg, eval_limit=4)
        sample = select_box_development(box_rows, legacy.box_dev_view, legacy.eval_limit)
        result = _evaluate_development(agent, sample, [], legacy, ctx)
        assert seen == ([3, 4, 0, 1] if ctx.main else [])
        assert (result is not None) == ctx.main

        seen.clear()
        single_row = replace(sharded, eval_limit=1)
        sample = select_box_development(box_rows, single_row.box_dev_view, single_row.eval_limit)
        result = _evaluate_development(agent, sample, [], single_row, ctx)
        assert len(seen) == int(ctx.main)
        if ctx.main:
            assert result["evaluated"] == 1
        else:
            assert result is None

        from laya_multimodal.training.reporting import development_metrics
        paired = [dict(box_rows[index], box_dev_slice=f"open_{language}", pair_id=str(index))
                  for index in (1, 4) for language in ("en", "zh")]
        for position, row in enumerate(paired, 1):
            row["dev_views"] = {"joint": position}
        combined = [box_rows[0], *reversed(paired)]
        joint = replace(sharded, box_dev_view="joint")
        with pytest.raises(ValueError, match="eval_limit"):
            select_box_development(combined, joint.box_dev_view, 1)
        seen.clear()
        sample = select_box_development(combined, joint.box_dev_view, joint.eval_limit)
        actual = _evaluate_development(agent, sample, [], joint, ctx)
        assert seen == [1, 4]
        if ctx.main:
            assert actual == _evaluate_development(agent, sample, [], joint, DistributedContext())
            assert actual["box_dev_view"] == "joint" and actual["evaluated"] == 4
            assert actual["by_slice"]["open_zh"]["n"] == 2
            metrics = development_metrics(actual)
            assert metrics["dev/box/slice/open_zh/acc_iou50"] == .5
            assert metrics["dev/box/slice/open_en/miou"] == .625
            assert metrics["dev/box/area/large/n"] == 4
    finally:
        dist.destroy_process_group()


def test_joint_development_and_startup_share_work_without_changing_results(tmp_path):
    _dataset(tmp_path / "train.jsonl")
    mp.spawn(_joint_development_worker, args=(2, str(tmp_path)), nprocs=2, join=True)


def _joint_restart_worker(rank, world, directory, stratified):
    from laya_multimodal.training.checkpoint import resolve_checkpoint, save_checkpoint

    torch.set_num_threads(1)
    path = Path(directory)
    dist.init_process_group("gloo", init_method=(path / "restart-rendezvous").as_uri(), rank=rank, world_size=world)
    ctx = distributed_context()

    class Recorder:
        def __init__(self):
            self.events = []

        def start(self, config, baseline):
            self.events.append(("start", config["starting_step"]))
            assert config["world_size"] == world and config["planned_steps"] == 6

        def training_step(self, step, loss, elapsed, grad_norm, window_size, learning_rates):
            self.events.append(("train", step))
            assert loss >= 0 and elapsed >= 0 and grad_norm >= 0 and window_size <= 2
            assert 0 < learning_rates["head"] <= .01

        def evaluation(self, step, report, *, score, selected, final=False):
            self.events.append(("final" if final else "dev", step))
            assert report["grounding_retention_passed"] and isinstance(selected, bool)

    def train(output, resume_from=None, reporter=None, rank_assignment=None):
        agent = _joint_agent()
        if stratified:
            agent._backbone_hidden_state = lambda base, inputs: base.embeddings(inputs["input_ids"])
        if rank_assignment is None:
            rank_assignment = "rotating" if stratified else "fixed"
        cfg = TrainingConfig(epochs=2, global_batch_size=2, micro_batch=1, eval_every=2,
            learning_rate=.01, head_learning_rate=.01, train_readout_in_warmup=True,
            box_learning_rate=.005 if stratified else None, box_ema_decay=.9 if stratified else None,
            box_dev_view="joint" if stratified else None, distributed_grounding_eval=stratified,
            batch_decisions=True, shuffle_options=True, checkpoint_every=1, replay_fraction=.5,
            stratify_box_batches=stratified, balance_ranks=stratified, prefetch_video=stratified,
            rank_metrics_every=3 if stratified and resume_from is not None else 0, rank_assignment=rank_assignment)
        replay = None if stratified else path / "replay.jsonl"
        with (patch("laya_multimodal.train.load_training_split", side_effect=load_indexed_training_rows)
              if stratified else nullcontext()):
            train_multimodal(path / "train.jsonl", path / "dev.jsonl", output, agent=agent, config=cfg,
                             replay_data=replay, resume_from=resume_from, reporter=reporter)
        return {name: value.detach().clone() for name, value in agent.model.named_parameters() if value.requires_grad}

    def interrupted(*args):
        save_checkpoint(*args)
        if args[4]["steps"] == 2:
            raise RuntimeError("simulated interruption after publishing the checkpoint")

    try:
        expected = train(path / "full")
        with patch("laya_multimodal.train.save_checkpoint", side_effect=interrupted):
            with pytest.raises(RuntimeError, match="simulated interruption"):
                train(path / "interrupted")
        saved = resolve_checkpoint(path / "interrupted")
        progress = json.loads((saved / "progress.json").read_text())
        assert progress["steps"] == 2
        assert set(progress["identity"]["data"]) == ({"train", "dev"} if stratified else {"train", "dev", "replay"})
        assert progress["identity"]["config"].get("stratify_box_batches") is (True if stratified else None)
        assert progress["identity"]["config"].get("rank_assignment") == ("rotating" if stratified else None)
        assert "rank_metrics_every" not in progress["identity"]["config"]
        assert (saved / "box_ema.safetensors").is_file() == stratified
        assert ("box_ema_decay" in progress["identity"]["config"]) == stratified
        assert (saved / ("option_rng_rank%d.pt" % rank)).is_file()
        reporter = Recorder()
        log = StringIO()
        with redirect_stdout(log):
            actual = train(path / "continued", resume_from=path / "interrupted", reporter=reporter)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if ctx.main:
            entries = [line.split(" ", 2) for line in log.getvalue().splitlines()]
            assert entries[0][1] == "DEV_DATA"
            assert entries[0][2] == ("decisions=5 boxes=1/2 box_view=joint" if stratified else
                                     "decisions=5 boxes=0/0 box_view=seeded")
            events = [entry for entry in entries[1:] if entry[1] != "RANK_UPDATE"]
            profiles = [json.loads(payload) for _, kind, payload in entries if kind == "RANK_UPDATE"]
            assert [profile["step"] for profile in profiles] == ([3, 6] if stratified else [])
            for profile in profiles:
                assert [rank["rank"] for rank in profile["ranks"]] == [0, 1]
                assert all(rank["input_tokens"] <= rank["padded_tokens"] for rank in profile["ranks"])
            assert [kind for _, kind, _ in events] == [
                "RESUME", "TRAIN", "DEV", "TRAIN", "DEV_START", "DEV", "TRAIN_END",
            ]
            assert all(datetime.fromisoformat(stamp).utcoffset() is not None for stamp, _, _ in events)
            assert events[0][2] == "step=2"
            assert events[1][2].startswith("step=3 loss=") and events[1][2].endswith(" ranks=2")
            assert reporter.events == [("start", 2), ("train", 3), ("dev", 4), ("train", 6), ("final", 6)]
            reference = json.loads((path / "full/training_report.json").read_text())
            resumed = json.loads((path / "continued/training_report.json").read_text())
            assert resumed["steps"] == reference["steps"] == 6
            assert resumed["resume"]["starting_step"] == 2
            assert resumed["forward_passes"]["geometry"] == (6 if stratified else 0)
            assert resumed["selection_history"] == reference["selection_history"]
            if stratified:
                from safetensors.torch import load_file
                assert resumed["dev_records"] == 7 and resumed["after"]["evaluated"] == 1
                assert resumed["after"]["decisions"]["overall"]["n"] == 5
                assert resumed["box_dev_view"] == "joint"
                ema = load_file(resolve_checkpoint(path / "continued") / "box_ema.safetensors")
                for run in ("full", "continued"):
                    exported = load_file(path / run / "last/box_head.safetensors")
                    torch.testing.assert_close(exported, ema, atol=0, rtol=0)
                assert any(not torch.equal(value, actual["grounding_head." + key]) for key, value in ema.items())
            assert resumed["selected_step"] == reference["selected_step"]
            assert json.loads(events[-1][2])["selected_step"] == resumed["selected_step"]
            assert [json.loads(payload) for _, kind, payload in events if kind == "DEV"] == resumed["selection_history"][-2:]
            assert len(list((path / "continued/optimizer-checkpoints").glob("step-*"))) == 2
        else:
            assert not reporter.events and not log.getvalue()
        if stratified:
            old = path / "fixed-interrupted"
            with patch("laya_multimodal.train.save_checkpoint", side_effect=interrupted):
                with pytest.raises(RuntimeError, match="simulated interruption"):
                    train(old, rank_assignment="fixed")
            progress = json.loads((resolve_checkpoint(old) / "progress.json").read_text())
            assert "rank_assignment" not in progress["identity"]["config"]
            dest = path / "fixed-resumed"
            train(dest, resume_from=old, rank_assignment="fixed")
            if ctx.main:
                report = json.loads((dest / "training_report.json").read_text())
                assert report["config"]["rank_assignment"] == "fixed"
                assert report["resume"]["starting_step"] == 2 and report["steps"] == 6
            with pytest.raises(ValueError, match="resume checkpoint does not match"):
                train(path / "incompatible", resume_from=old, rank_assignment="rotating")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("stratified", [False, True])
def test_joint_training_restores_optimizer_and_order_across_ranks(tmp_path, stratified):
    for name in ("train", "dev", "replay"):
        _dataset(tmp_path / (name + ".jsonl"))
    if stratified:
        from PIL import Image

        Image.new("RGB", (8, 8), "white").save(tmp_path / "sample.png")
        train_path = tmp_path / "train.jsonl"
        rows = [json.loads(line) for line in train_path.read_text().splitlines()]
        for length, (row, boxes) in enumerate(zip(rows, ([], [[0, 0, .1, .1]], [[0, 0, .4, .4]])), 8):
            row.pop("expected")
            row.update(state={"image": "sample.png"}, questions={"target": {"type": "box", "instructions": "a target"}},
                       grounding={"task": "single", "boxes": boxes}, training_admission={"tokens": length})
        train_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        Image.new("RGB", (8, 8), "green").save(tmp_path / "dev.png")
        with (tmp_path / "dev.jsonl").open("a") as stream:
            for i, view in enumerate(("other", "joint")):
                row = dict(rows[i], id=f"box-{i}", state={"image": "dev.png"}, dev_views={view: 1}, box_dev_slice="open_en")
                stream.write(json.dumps(row) + "\n")
    mp.spawn(_joint_restart_worker, args=(2, str(tmp_path), stratified), nprocs=2, join=True)


@pytest.mark.parametrize("order", [[0, 0, 2], [-1, 0, 1], [1, 2, 3], [[0, 1, 2]], [0., 1., 2.]])
def test_resume_validates_selection_and_row_order_before_restoring(tmp_path, order):
    from laya_multimodal.training.checkpoint import load_checkpoint

    snapshot = tmp_path / "snapshot"
    (snapshot / "initial").mkdir(parents=True)
    identity = {"train_records": 3, "schedule_steps": 2, "config": {"global_batch_size": 2, "epochs": 1},
                "data": {"train": "a", "dev": "b"}}
    saved = dict(identity, data={**identity["data"], "replay": None})
    progress = {"identity": saved, "steps": 1, "epoch": 0, "next_offset": 2, "best": 0.}
    (snapshot / "progress.json").write_text(json.dumps(progress))
    torch.save({"order": torch.tensor(order)}, snapshot / "sampler.pt")
    args = (snapshot, tmp_path, None, None, None, identity, None, None)
    with pytest.raises(ValueError, match="does not match the data"):
        load_checkpoint(snapshot, tmp_path, None, None, None, dict(identity, data={"train": "a"}), None, None)
    with pytest.raises(ValueError, match="missing the best model directory"):
        load_checkpoint(*args)
    (snapshot / "best").mkdir()
    with pytest.raises(ValueError, match="invalid sampling order"):
        load_checkpoint(*args)


def test_optimizer_restore_rejects_missing_rank_rng_before_mutating_optimizer(tmp_path):
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter])
    parameter.sum().backward()
    optimizer.step()
    torch.save(optimizer.state_dict(), tmp_path / "optimizer.pt")
    fresh = torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))])
    with pytest.raises(ValueError, match="RNG state"):
        distributed_context().restore_training_state(tmp_path, fresh)
    assert not fresh.state


def test_resume_rejects_unpublished_checkpoint(tmp_path):
    from laya_multimodal.training.checkpoint import resolve_checkpoint

    previous = tmp_path / "optimizer-checkpoints" / "step-00000001-abc"
    partial = previous.with_name(".partial-test")
    for snapshot in (previous, partial):
        snapshot.mkdir(parents=True)
        (snapshot / "progress.json").write_text("{}")
    pointer = tmp_path / "checkpoint_latest.json"
    pointer.write_text(json.dumps({"path": str(previous.relative_to(tmp_path))}))
    assert resolve_checkpoint(tmp_path) == previous
    with pytest.raises(ValueError, match="unpublished"):
        resolve_checkpoint(partial)
    pointer.write_text(json.dumps({"path": str(partial.relative_to(tmp_path))}))
    with pytest.raises(ValueError, match="unpublished"):
        resolve_checkpoint(tmp_path)


def test_failed_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "optimizer.pt"
    torch.save({"step": 1}, path)

    def fail_during_save(value, stream):
        stream.write(b"partial checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail_during_save)
    with pytest.raises(OSError, match="disk full"):
        _atomic_torch_save({"step": 2}, path)
    assert torch.load(path, weights_only=True) == {"step": 1}
    assert list(tmp_path.iterdir()) == [path]
