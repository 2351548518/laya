"""Additional metrics for frozen decision benchmarks."""
from collections import Counter, defaultdict

import numpy as np

from ..decisions.questions import QTYPES


def _accuracy(pairs):
    return sum(target == prediction for target, prediction in pairs) / len(pairs) if pairs else None


def _harmonic(left, right):
    if left is None or right is None:
        return None
    return 2 * left * right / (left + right) if left + right else 0.0


def _indices(record, probabilities):
    target = np.asarray(record["target"])
    if target.max() != 1.0 or np.count_nonzero(target) != 1:
        raise ValueError("Benchmark diagnostics require one original label per question")
    return int(target.argmax()), int(np.argmax(probabilities))


def _processbench(rows):
    groups = defaultdict(list)
    for record, probabilities in rows:
        category = record.get("category")
        keys = record.get("choice_keys")
        if record["qtype"] != QTYPES["choice"] or not category or not keys or "0" not in keys:
            raise ValueError("ProcessBench needs a subset and choice key '0' for an all-correct solution")
        target, prediction = _indices(record, probabilities)
        groups[category].append((keys[target], keys[prediction]))
    subsets = {}
    for category, pairs in sorted(groups.items()):
        erroneous = [pair for pair in pairs if pair[0] != "0"]
        correct = [pair for pair in pairs if pair[0] == "0"]
        error_acc, correct_acc = _accuracy(erroneous), _accuracy(correct)
        subsets[category] = dict(error_n=len(erroneous), no_error_n=len(correct),
            error_step_accuracy=error_acc, no_error_accuracy=correct_acc, f1=_harmonic(error_acc, correct_acc))
    scores = [entry["f1"] for entry in subsets.values()]
    return {"by_subset": subsets,
            "macro_f1": sum(scores) / len(scores) if scores and None not in scores else None}


def _classification(pairs):
    matrix = Counter(pairs)
    targets = Counter(target for target, _ in pairs)
    predictions = Counter(prediction for _, prediction in pairs)
    labels = sorted(targets.keys() | predictions.keys())
    by_class = {}
    for label in labels:
        tp = matrix[label, label]
        n = targets[label]
        by_class[label] = dict(n=n, recall=tp / n if n else None,
                              f1=2 * tp / (n + predictions[label]),
                              predicted=predictions[label])
    return dict(n=len(pairs), accuracy=_accuracy(pairs),
                majority_accuracy=max(targets.values()) / len(pairs),
                macro_f1=sum(item["f1"] for item in by_class.values()) / len(by_class),
                by_class=by_class,
                confusion={target: {pred: matrix[target, pred] for pred in labels} for target in labels})


def _agent_process(rows):
    step, first, length = [], [], defaultdict(list)
    for record, probabilities in rows:
        keys = record.get("choice_keys")
        task = record.get("task")
        if record["qtype"] != QTYPES["choice"] or not keys:
            raise ValueError("Agent process metrics require named choices")
        target, prediction = _indices(record, probabilities)
        pair = keys[target], keys[prediction]
        if task == "step_quality":
            if set(keys) != {"correct", "neutral", "error"}:
                raise ValueError("Step quality needs correct, neutral and error choices")
            step.append(pair)
        elif task == "first_error":
            first.append(pair)
        else:
            raise ValueError(f"Unknown agent process task: {task!r}")
        if record.get("input_tokens") is not None:
            band = "up_to_16384" if record["input_tokens"] <= 16384 else "over_16384"
            length[task, band].append(pair)
    result = {}
    if step:
        result["step_quality"] = _classification(step)
    if first:
        error = [pair for pair in first if pair[0] != "none"]
        correct = [pair for pair in first if pair[0] == "none"]
        result["first_error"] = dict(n=len(first), accuracy=_accuracy(first), error_n=len(error),
                                     error_step_accuracy=_accuracy(error), no_error_n=len(correct),
                                     no_error_accuracy=_accuracy(correct))
    if length:
        result["by_context_length"] = {
            f"{task}:{band}": {"n": len(pairs), "accuracy": _accuracy(pairs)}
            for (task, band), pairs in sorted(length.items())
        }
    return result


def _preference_strength(rows):
    within_one, direction = [], []
    for record, probabilities in rows:
        if record["qtype"] != QTYPES["score"] or record["k"] != 7:
            raise ValueError("Preference strength needs ordered Score levels for -3 to 3")
        target, prediction = _indices(record, probabilities)
        within_one.append(abs(target - prediction) <= 1)
        # Compare total mass for each preference direction, including ties.
        # 将各评分档位的概率归入三种偏好方向，再按总概率判断方向。
        left_tie_right = (sum(probabilities[:3]), probabilities[3], sum(probabilities[4:]))
        direction.append(int(np.sign(target - 3)) == int(np.argmax(left_tie_right)) - 1)
    return dict(n=len(rows), within_one_accuracy=sum(within_one) / len(rows),
                direction_accuracy=sum(direction) / len(rows))


def _failure_attribution(rows):
    agents, steps = [], []
    for record, probabilities in rows:
        keys = record.get("choice_keys")
        if record["qtype"] != QTYPES["choice"] or not keys:
            raise ValueError("Failure attribution requires named choices")
        target, prediction = _indices(record, probabilities)
        if record["qid"] == "responsible_agent":
            agents.append((keys[target], keys[prediction]))
        elif record["qid"] == "decision":
            steps.append((int(keys[target]), int(keys[prediction])))
        else:
            raise ValueError("Unexpected failure attribution question")
    return dict(agent_n=len(agents), step_n=len(steps), agent_accuracy=_accuracy(agents),
                step_accuracy=_accuracy(steps),
                step_within_one_accuracy=sum(abs(a - b) <= 1 for a, b in steps) / len(steps) if steps else None)


DECISION_PROTOCOLS = {
    "processbench": _processbench,
    "agent_process": _agent_process,
    "preference_strength": _preference_strength,
    "failure_attribution": _failure_attribution,
}
