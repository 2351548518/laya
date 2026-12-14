"""Timestamped training logs and optional rank-zero SwanLab reporting."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import logging
import math
from pathlib import Path
import signal
from threading import current_thread, main_thread


_LOGGER = logging.getLogger(__name__)
_EVENT_LOGS = ContextVar("training_event_logs", default=())
_DECISION_FIELDS = ("n", "accuracy", "nll", "brier", "ece", "score_mae", "score_rps")
_BOX_FIELDS = ("evaluated", "single_n", "acc_iou50", "acc_iou75", "miou", "presence_accuracy", "set_f1_50")


class TrainingTerminated(SystemExit):
    """Carry a forwarded shutdown signal through normal training cleanup."""

    def __init__(self, signum):
        self.signal_name = signal.Signals(signum).name
        super().__init__(128 + signum)


@contextmanager
def handle_training_termination():
    """Let the CLI close its reports when the launcher forwards SIGTERM."""
    if current_thread() is not main_thread():
        yield
        return

    stopping = False

    def terminate(signum, _frame):
        nonlocal stopping
        # Keep a second signal from interrupting the reporter's cleanup.
        # 收尾期间忽略重复信号，让上报器完成状态写入。
        if not stopping:
            stopping = True
            raise TrainingTerminated(signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _scalars(prefix, values, fields):
    return {f"{prefix}/{key}": value for key in fields
            if isinstance((value := values.get(key)), (int, float)) and math.isfinite(value)}


def development_metrics(report):
    decision = report.get("decisions", {})
    metrics = _scalars("dev/decision", decision.get("overall", {}), _DECISION_FIELDS)
    for section, name in (("by_modality", "modality"), ("by_type", "type")):
        for label, scores in decision.get(section, {}).items():
            metrics.update(_scalars(f"dev/{name}/{label}", scores, _DECISION_FIELDS))
    metrics.update(_scalars("dev/box", report, _BOX_FIELDS))
    for dimension, prefix in (("by_area", "area"), ("by_slice", "slice")):
        for label, scores in report.get(dimension, {}).items():
            metrics.update(_scalars(f"dev/box/{prefix}/{label}", scores, ("n", "acc_iou50", "acc_iou75", "miou")))
    modalities = [value for key, value in metrics.items()
                  if key.startswith("dev/modality/") and key.endswith("/accuracy")]
    if modalities:
        macro = sum(modalities) / len(modalities)
        metrics["dev/decision/macro_accuracy"] = macro
        box = metrics.get("dev/box/acc_iou50")
        if box is not None and report.get("single_n"):
            metrics["dev/joint/macro_harmonic_accuracy"] = (
                2 * macro * box / (macro + box) if macro + box else 0.
            )
    for kind in ("decision", "grounding"):
        passed = report.get(f"{kind}_retention_passed")
        if isinstance(passed, bool):
            metrics[f"dev/joint/{kind}_retention_passed"] = int(passed)
    return metrics


def _examples_seen(step, batch_size, train_records):
    # Each epoch ends with its own partial update, even between two sparse log points.
    # 每轮末批可能不足一个全局批次，两个日志点之间也可能跨越多轮。
    if not train_records:
        return step * batch_size
    steps_per_epoch = (train_records + batch_size - 1) // batch_size
    epochs, updates = divmod(step, steps_per_epoch)
    return epochs * train_records + updates * batch_size


def progress_metrics(step, loss, elapsed, ranks, history, total_steps, batch_size, train_records=None):
    metrics = {"train/loss": loss, "train/optimizer_step": step,
               "train/elapsed_hours": elapsed / 3600, "train/ranks": ranks}
    if total_steps:
        metrics["train/progress_pct"] = 100 * step / total_steps
    history.append((step, elapsed))
    while len(history) > 1 and step - history[1][0] >= 500:
        history.popleft()
    first_step, first_elapsed = history[0]
    if step > first_step and elapsed > first_elapsed:
        seconds = (elapsed - first_elapsed) / (step - first_step)
        metrics["train/seconds_per_step_500"] = seconds
        if batch_size:
            examples = (_examples_seen(step, batch_size, train_records)
                        - _examples_seen(first_step, batch_size, train_records))
            metrics["train/examples_per_second"] = examples / (elapsed - first_elapsed)
        if total_steps:
            metrics["train/estimated_hours_left"] = max(0, total_steps - step) * seconds / 3600
    return metrics


class SwanLabReporter:
    """Record scalars from rank zero and isolate SDK failures from training."""

    def __init__(self, output, *, mode, project, name=None):
        self.output = Path(output).resolve()
        self.mode = mode
        self.project = project
        self.group = self.output.parent.name
        self.name = name or f"{self.group}-{self.output.name}"
        self.history = deque()
        self.run = None
        self.failed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.run is None or not getattr(self.run, "alive", True):
            return
        if isinstance(exc, (KeyboardInterrupt, TrainingTerminated)):
            state = "aborted"
        else:
            state = "crashed" if exc_type or self.failed else "success"
        try:
            self.run.finish(state=state)
        except Exception as error:
            _LOGGER.warning("SwanLab finish failed (%s). Check the run status on the dashboard.", type(error).__name__)

    def _failure(self, action, error):
        if not self.failed:
            _LOGGER.warning("SwanLab %s failed (%s). Training uses the standard log.", action, type(error).__name__)
        self.failed = True

    def _log(self, metrics, step):
        if self.run is not None and not self.failed:
            try:
                self.run.log(metrics, step=step)
            except Exception as error:
                self._failure("logging", error)

    def start(self, config, baseline):
        starting_step = config["starting_step"]
        self.total_steps = config["planned_steps"]
        self.ranks = config["world_size"]
        self.batch_size = config["global_batch_size"]
        self.train_records = config.get("train_records")
        # Training can roll back to a step already shown in the previous experiment.
        # 续训可能回到已上报过的步数，单独命名以区分续训前后的曲线。
        name = f"{self.name}-resume-{starting_step}" if starting_step else self.name
        try:
            import swanlab

            settings = swanlab.Settings(interactive=False, probe={
                "hardware": False, "runtime": False, "requirements": False, "git": False, "monitor": False,
            })
            dashboard_config = {key: value for key, value in config.items() if key != "video_cache_dir"}
            self.run = swanlab.init(mode=self.mode, log_dir=str(self.output / "swanlog"), project=self.project,
                                    public=False, name=name, group=self.group, config=dashboard_config,
                                    settings=settings, on_online_error="offline")
        except Exception as error:
            self._failure("initialization", error)
        if not starting_step:
            self.evaluation(0, baseline)

    def training_step(self, step, loss, elapsed, grad_norm, window_size, learning_rates):
        metrics = progress_metrics(step, loss, elapsed, self.ranks, self.history, self.total_steps,
                                   self.batch_size, self.train_records)
        metrics.update({"train/gradient_norm": grad_norm, "train/window_size": window_size})
        metrics.update({f"lr/{name}": value for name, value in learning_rates.items()})
        self._log(metrics, step)

    def evaluation(self, step, report, *, score=None, selected=None, final=False):
        metrics = development_metrics(report)
        if score is not None:
            metrics["dev/joint/selection_score"] = score
        if selected is not None:
            metrics["dev/joint/checkpoint_selected"] = int(selected)
        if final:
            metrics = {"final/" + key.removeprefix("dev/"): value for key, value in metrics.items()}
        self._log(metrics, step)


def log_training_event(event: str, message: str) -> None:
    """Write an event with the local wall-clock time and UTC offset."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    line = f"{timestamp} {event} {message}"
    for stream in _EVENT_LOGS.get():
        stream.write(line + "\n")
    print(line, flush=True)


@contextmanager
def record_training_events(path):
    """Append emitted events to a run log while keeping stdout available."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        token = _EVENT_LOGS.set((*_EVENT_LOGS.get(), stream))
        try:
            yield
        finally:
            _EVENT_LOGS.reset(token)
