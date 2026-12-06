"""Observe one sampled optimizer update without changing its inputs or gradients."""

from time import perf_counter

import torch


class RankUpdateProfile:
    """Measure rank-local microbatches, update time and CUDA allocator usage."""

    def __init__(self, device, *, offload_min_tokens=None):
        self.device = torch.device(device)
        self._cuda = self.device.type == "cuda"
        if self._cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._started = perf_counter()
        self._previous_microbatch_end = self._started
        self._reduction_started = None
        self._input_stage_seconds = 0.
        self._model_start = None
        self._model_intervals = []
        self._microbatches = 0
        self._offload_min_tokens = offload_min_tokens
        self._offloaded_microbatches = 0
        self._padded_tokens = 0
        self._max_microbatch_tokens = 0
        self._unmasked_tokens = 0
        self._max_unmasked_row_tokens = 0
        self._masked_tokens = None
        self._max_masked_row_tokens = None

    def observe(self, inputs):
        """Count the processed inputs without synchronizing after each microbatch."""
        self._input_stage_seconds += perf_counter() - self._previous_microbatch_end
        if self._cuda:
            self._model_start = torch.cuda.Event(enable_timing=True)
            self._model_start.record(torch.cuda.current_stream(self.device))
        ids = inputs["input_ids"]
        padded = ids.numel()
        self._microbatches += 1
        if self._offload_min_tokens is not None and padded >= self._offload_min_tokens and torch.is_grad_enabled():
            self._offloaded_microbatches += 1
        self._padded_tokens += padded
        self._max_microbatch_tokens = max(self._max_microbatch_tokens, padded)
        if not padded:
            return
        mask = inputs.get("attention_mask")
        if mask is None:
            self._unmasked_tokens += padded
            self._max_unmasked_row_tokens = max(self._max_unmasked_row_tokens, ids.shape[-1])
            return
        # Keep reductions on the input device until finishing the sampled update.
        # 计数在输入设备上累积，等这次采样更新结束时统一读取。
        lengths = mask.sum(dim=-1, dtype=torch.int64)
        tokens, longest = lengths.sum(), lengths.max()
        if self._masked_tokens is None:
            self._masked_tokens = tokens
            self._max_masked_row_tokens = longest
        else:
            self._masked_tokens.add_(tokens)
            self._max_masked_row_tokens = torch.maximum(self._max_masked_row_tokens, longest)

    def finish_microbatch(self):
        """Record the end of the forward/backward stream interval without blocking."""
        if self._cuda:
            completed = torch.cuda.Event(enable_timing=True)
            completed.record(torch.cuda.current_stream(self.device))
            self._model_intervals.append((self._model_start, completed))
        self._previous_microbatch_end = perf_counter()

    def start_reduction(self):
        """Mark the boundary before reducing gradients across ranks."""
        if self._cuda:
            torch.cuda.synchronize(self.device)
        self._reduction_started = perf_counter()

    def finish(self):
        """Return JSON-compatible measurements after the optimizer update."""
        if self._reduction_started is None:
            raise RuntimeError("start_reduction must precede finish")
        if self._cuda:
            torch.cuda.synchronize(self.device)
        finished = perf_counter()
        input_tokens = self._unmasked_tokens
        max_row_tokens = self._max_unmasked_row_tokens
        if self._masked_tokens is not None:
            input_tokens += self._masked_tokens.item()
            max_row_tokens = max(max_row_tokens, self._max_masked_row_tokens.item())
        report = {
            "microbatches": self._microbatches,
            "offloaded_microbatches": self._offloaded_microbatches,
            "input_tokens": input_tokens,
            "padded_tokens": self._padded_tokens,
            "max_row_tokens": max_row_tokens,
            "max_microbatch_tokens": self._max_microbatch_tokens,
            "input_stage_seconds": self._input_stage_seconds,
            "local_seconds": self._reduction_started - self._started,
            "reduction_optimizer_seconds": finished - self._reduction_started,
        }
        if self._cuda:
            mib = 1024 ** 2
            report.update({
                "model_stream_seconds": sum(start.elapsed_time(stop) for start, stop in self._model_intervals) / 1000,
                "cuda_allocated_mib": torch.cuda.memory_allocated(self.device) / mib,
                "cuda_reserved_mib": torch.cuda.memory_reserved(self.device) / mib,
                "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(self.device) / mib,
                "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(self.device) / mib,
            })
        return report
