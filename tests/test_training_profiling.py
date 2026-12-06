import importlib.util

import pytest


if importlib.util.find_spec("torch") is None:
    pytest.skip("training profiling requires torch", allow_module_level=True)

import torch

from laya_multimodal.training import profiling


def test_cpu_profile_counts_real_and_padded_tokens(monkeypatch):
    ticks = iter((10.0, 10.25, 10.5, 11.0, 11.25, 12.0, 12.5, 13.0, 14.25))
    monkeypatch.setattr(profiling, "perf_counter", lambda: next(ticks))
    padded = torch.zeros((2, 4), dtype=torch.long)
    mask = torch.tensor([[False, False, True, True], [False, True, True, True]])
    original = mask.clone()

    profile = profiling.RankUpdateProfile("cpu", offload_min_tokens=8)
    profile.observe({"input_ids": padded, "attention_mask": mask})
    profile.finish_microbatch()
    profile.observe({"input_ids": padded, "attention_mask": mask})
    profile.finish_microbatch()
    profile.observe({"input_ids": torch.zeros((1, 5), dtype=torch.long)})
    profile.finish_microbatch()
    profile.start_reduction()
    report = profile.finish()

    assert report == {
        "microbatches": 3,
        "offloaded_microbatches": 2,
        "input_tokens": 15,
        "padded_tokens": 21,
        "max_row_tokens": 5,
        "max_microbatch_tokens": 8,
        "input_stage_seconds": 1.5,
        "local_seconds": 3.0,
        "reduction_optimizer_seconds": 1.25,
    }
    assert torch.equal(mask, original)
