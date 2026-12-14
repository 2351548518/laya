"""Fit local decision or Box confidence calibration and verify it on held-out examples."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laya_multimodal.models.multimodal import MultimodalAgent
from laya_multimodal.models.modality_calibration import calibrate_multimodal
from laya_multimodal.data import check_splits, load_rows, partition_records, read_records
from laya_multimodal.evaluation.native_metrics import collect_records, metrics
from laya_multimodal.training.dataset import validate_training_row


@torch.no_grad()
def collect_box_quality(agent, rows):
    from laya_multimodal.models.grounding import aligned_box_iou, validate_boxes
    from laya_multimodal.train import TrainingConfig, _box_microbatches

    if any(row.get("grounding", {}).get("task") != "single" for row in rows):
        raise ValueError("Box calibration needs a single-box dataset")
    rows = [row for row in rows if row["grounding"]["boxes"]]
    if not rows:
        raise ValueError("Box calibration needs positive target boxes")
    config = TrainingConfig(micro_batch=3, max_micro_tokens=4096)
    qualities, hits = [], []
    for chunk, inputs, _ in _box_microbatches(agent, rows, config):
        prediction = agent._grounding_outputs(inputs)
        boxes = validate_boxes([row["grounding"]["boxes"][0] for row in chunk]).to(agent.device)
        qualities.extend(prediction["quality_logits"][:, 0].tolist())
        hits.extend((aligned_box_iou(prediction["boxes"][:, 0], boxes) >= .5).tolist())
    return np.asarray(qualities, dtype=np.float64), np.asarray(hits, dtype=np.float64)


def fit_box_confidence(logits, targets):
    from scipy.optimize import minimize

    if len(logits) != len(targets) or len(np.unique(targets)) != 2:
        raise ValueError("Box confidence fitting needs both hits and misses")

    def nll(coefficients):
        transformed = coefficients[0] * logits + coefficients[1]
        return float((np.logaddexp(0, transformed) - targets * transformed).mean())
    fit = minimize(nll, [1., 0.], bounds=((.1, 4.), (-3., 3.)), method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError("Box confidence calibration failed: " + fit.message)
    return {"scale": float(fit.x[0]), "bias": float(fit.x[1])}


def box_quality_brier(logits, targets, calibration):
    from scipy.special import expit

    if calibration is not None:
        logits = logits * calibration["scale"] + calibration["bias"]
    return float(np.square(expit(logits) - targets).mean())


def calibrate_box(agent, rows, development):
    if not agent.grounding_trained:
        raise ValueError("Box calibration requires a trained grounding head")
    logits, targets = collect_box_quality(agent, rows)
    candidate = fit_box_confidence(logits, targets)
    validation_logits, validation_targets = collect_box_quality(agent, development)
    before = box_quality_brier(validation_logits, validation_targets, agent.box_confidence_calibration)
    after = box_quality_brier(validation_logits, validation_targets, candidate)
    accepted = after < before
    if accepted:
        agent.box_confidence_calibration = candidate
    return {"kind": "box", "accepted": accepted, "confidence_event": "IoU>=0.5",
            "calibration_records": len(logits), "validation_records": len(validation_logits),
            "before_brier": before, "candidate_brier": after, "candidate": candidate}


def calibration_passes(raw, changed):
    failures = []
    for name, left, right in [('overall', raw['overall'], changed['overall'])] + [
            (mode, values, changed['by_modality'][mode]) for mode, values in raw['by_modality'].items()]:
        if not left['n']:
            continue
        if right['nll'] > left['nll'] + .02:
            failures.append(name + ':NLL')
        if right['ece'] > left['ece'] + .02:
            failures.append(name + ':ECE')
        if left.get('score_mae') is not None and right['score_mae'] > left['score_mae'] + .02:
            failures.append(name + ':ordinal_MAE')
    if changed['overall']['ece'] > raw['overall']['ece']:
        failures.append('overall:ECE_did_not_improve')
    return not failures, failures


def validation_rows(path, kind):
    """Use the relevant targets from a mixed development file for each calibrator."""
    decisions, boxes = partition_records(read_records(path))
    rows = boxes if kind == "box" else decisions
    if not rows:
        raise ValueError(f"No {kind} validation rows in {path}")
    if kind == "box":
        for row in rows:
            validate_training_row(row)
    elif any("expected" not in row and "gold" not in row for row in rows):
        raise ValueError(f"{path} needs expected (or gold) labels")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--kind', choices=('decision', 'box'), default='decision')
    parser.add_argument('--device')
    parser.add_argument('--video-cache')
    args = parser.parse_args()
    reader = load_rows
    if args.kind == 'box':
        from laya_multimodal.train import load_training_rows
        reader = load_training_rows
    rows, development = reader(args.calibration), validation_rows(args.validation, args.kind)
    check_splits(calibration=rows, development=development)
    agent = MultimodalAgent(args.model, device=args.device)
    if args.video_cache:
        agent._video_cache_dir = args.video_cache
    if args.kind == 'box':
        report = calibrate_box(agent, rows, development)
        agent.save(args.out)
        (args.out / 'calibration_report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        return
    names = ('temperature', 'temperature_by_options', 'modality_calibration', 'ordinal_calibration', 'calibrated')
    original = {name: copy.deepcopy(getattr(agent, name)) for name in names}
    calibration = collect_records(agent, rows, 1)
    records = collect_records(agent, development, 1)
    raw = metrics(records, agent.temperature, agent.temperature_by_options,
        agent.modality_calibration, agent.ordinal_calibration)
    agent.ordinal_calibration = {}
    calibrate_multimodal(agent, calibration, ordinal_guard=True)
    candidate = metrics(records, agent.temperature, agent.temperature_by_options, agent.modality_calibration)
    accepted, failures = calibration_passes(raw, candidate)
    if not accepted:
        for name, value in original.items():
            setattr(agent, name, value)
    agent.save(args.out)
    report = dict(accepted=accepted, failures=failures, calibration_records=len(calibration),
        validation_records=len(records), before=raw, candidate=candidate)
    (args.out / 'calibration_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
