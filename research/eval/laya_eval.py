"""Evaluate the frozen MASSIVE intent test split with a native decision checkpoint.

    python -m research.eval.laya_eval --model ./local-checkpoint --langs en,de,ro \
        --out ./report.json

The report includes per-language accuracy, calibration and per-case decisions.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Running this file directly puts research/eval/ on sys.path, not the repo root, so
# `import laya_multimodal` would fail. Allow both `python research/eval/laya_eval.py` and
# `python -m research.eval.laya_eval` to find the package.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

SEED = 13
N_OPTS = 20
PER_LANG = 100
INSTRUCTIONS = "What is the user asking for in `utterance`?"
DATASET = "mteb/amazon_massive_intent"
ECE_BINS = 15


# --------------------------------------------------------------------- sampling
def render_label(key: str) -> str:
    """Render the readable text of a MASSIVE intent label."""
    return key.replace("_", " ").replace(".", ": ")


def build_case(text: str, gold: str, pool: Sequence[str], rng: random.Random,
               n_opts: int) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    """One case: a state, a 20-option choice question, and the gold option index."""
    keys = [gold] + rng.sample(list(pool), min(n_opts - 1, len(pool)))
    rng.shuffle(keys)
    state = {"utterance": text}
    question = {
        "intent": {
            "type": "choice",
            "instructions": INSTRUCTIONS,
            "criteria": {k: render_label(k) for k in keys},
        }
    }
    return state, question, keys.index(gold)


def build_suite(rows: Sequence[Dict[str, Any]], labels: Sequence[str],
                per_lang: int, n_opts: int, seed: int = SEED):
    """Deterministic suite for one language. Returns (cases, gold, option_keys)."""
    labels = sorted(labels)
    # Restart sampling per language so adding another language leaves its cases unchanged.
    # 每种语言单独初始化采样，增减其他语言不会改变该语言的样本和候选项。
    rng = random.Random(seed)
    cases, gold, option_keys = [], [], []
    for row in list(rows)[:per_lang]:
        pool = [x for x in labels if x != row["label_text"]]
        state, question, gold_idx = build_case(row["text"], row["label_text"],
                                               pool, rng, n_opts)
        keys = list(question["intent"]["criteria"])
        cases.append((state, question))
        gold.append(gold_idx)
        option_keys.append(keys)
    return cases, gold, option_keys


def load_language(lang: str, split: str = "test"):
    """Load one language config. Raises with a readable message if unavailable."""
    from datasets import load_dataset
    try:
        ds = load_dataset(DATASET, lang, split=split)
    except Exception as exc:                       # pragma: no cover - network path
        raise RuntimeError(
            "could not load %s config %r: %s" % (DATASET, lang, exc)
        ) from exc
    return [{"text": r["text"], "label_text": r["label_text"]} for r in ds]


def available_languages() -> List[str]:
    """Language configs the dataset exposes, excluding the aggregate 'default'."""
    from datasets import get_dataset_config_names
    names = get_dataset_config_names(DATASET)
    return sorted(n for n in names if n != "default")


# ---------------------------------------------------------------------- scoring
def score_cases(agent, cases) -> List[Any]:
    """Read native decision logits in the order of each question's options."""
    import torch
    from laya_multimodal.decisions.questions import render_options, unpermute_probs

    agent.model.eval()
    rows = []
    with torch.inference_mode():
        for state, questions in cases:
            request = agent._input(state)
            for question in questions.values():
                inputs, q, _ = agent._prepare(request, question)
                logits = agent._logits(inputs, len(render_options(q)))[0].float().cpu().numpy()
                rows.append(unpermute_probs(logits, q.get("option_order")))
    return rows


def softmax_t(z, temperature: float = 1.0):
    import numpy as np
    z = np.asarray(z, dtype=float) / max(1e-3, float(temperature))
    e = np.exp(z - z.max())
    return e / e.sum()


def temperature_for(agent, qtype: int, k: int) -> float:
    """Use the loaded checkpoint's text calibration for this option count."""
    from laya_multimodal.decisions.calibration import temp_bucket

    calibration = getattr(agent, "modality_calibration", {}).get("text", {})
    buckets = calibration.get("temperature_by_options", agent.temperature_by_options)
    temperatures = calibration.get("temperature", agent.temperature)
    return float(buckets.get(temp_bucket(qtype, k), temperatures[qtype]))


def ece(confidence, correct, bins: int = ECE_BINS) -> float:
    """Expected calibration error over equal-width confidence bins.

    The first bin is closed at the bottom (`>= lo`), so `confidence == 0.0` is counted.
    That is the boundary #39 settled in `laya_multimodal.decisions.calibration.ece_score`,
    `research/scripts/bench_local.py` and `research/scripts/build_benchmark_nb.py`. This
    harness kept the pre-#39 test until the divergence was found, which made it the only
    one of the four implementations that binned differently.
    """
    import numpy as np
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if not len(confidence):
        return float("nan")
    total, edges = 0.0, np.linspace(0.0, 1.0, bins + 1)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (confidence >= lo if i == 0 else confidence > lo) & (confidence <= hi)
        if sel.any():
            total += sel.mean() * abs(confidence[sel].mean() - correct[sel].mean())
    return float(total)


def macro_f1(gold, pred) -> float:
    import numpy as np
    gold, pred = np.asarray(gold), np.asarray(pred)
    scores = []
    for cls in sorted(set(gold.tolist()) | set(pred.tolist())):
        tp = int(((pred == cls) & (gold == cls)).sum())
        fp = int(((pred == cls) & (gold != cls)).sum())
        fn = int(((pred != cls) & (gold == cls)).sum())
        scores.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else float("nan")


def summarise(confidences, corrects, golds, preds) -> Dict[str, float]:
    """The metric block, matching bench_local.py:132-144."""
    import numpy as np
    confidences = np.asarray(confidences, dtype=float)
    corrects = np.asarray(corrects, dtype=float)
    n = len(confidences)
    if not n:
        return {"n": 0}
    half = max(1, n // 2)
    order = np.argsort(-confidences)[:half]
    return {
        "n": n,
        "accuracy": round(float(corrects.mean()), 4),
        "macro_f1": round(macro_f1(golds, preds), 4),
        "ece": round(ece(confidences, corrects), 4),
        "mean_confidence": round(float(confidences.mean()), 4),
        "acc_at_50_coverage": round(float(corrects[order].mean()), 4),
    }


# ------------------------------------------------------------------------ runner
def run_language(agent, lang: str, per_lang: int, n_opts: int, seed: int = SEED) -> Dict[str, Any]:
    """Evaluate one language and return its report plus per-case records."""
    import numpy as np
    from laya_multimodal.decisions.questions import QTYPES

    rows = load_language(lang)
    cases, gold, option_keys = build_suite(
        rows, sorted({r["label_text"] for r in rows}), per_lang, n_opts, seed)
    logits = score_cases(agent, cases)

    confidences, corrects, preds, records = [], [], [], []
    for i, z in enumerate(logits):
        k = len(z)
        temperature = temperature_for(agent, QTYPES["choice"], k)
        probs = softmax_t(z, temperature)
        pred = int(np.argmax(probs))
        correct = int(pred == gold[i])
        confidences.append(float(probs.max()))
        corrects.append(float(correct))
        preds.append(pred)
        records.append({
            "lang": lang,
            "index": i,
            "state": cases[i][0],
            "instructions": INSTRUCTIONS,
            "options": option_keys[i],
            "gold_index": int(gold[i]),
            "gold_label": option_keys[i][gold[i]],
            "pred_index": pred,
            "pred_label": option_keys[i][pred],
            "probability": round(float(probs[pred]), 6),
            "p_gold": round(float(probs[gold[i]]), 6),
            "confidence": round(float(probs.max()), 6),
            "correct": correct,
            "temperature": round(float(temperature), 6),
        })

    report = summarise(confidences, corrects, gold, preds)
    report["temperature"] = round(
        float(temperature_for(agent, QTYPES["choice"], n_opts)), 6)
    return {"report": report, "cases": records}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="laya-eval",
        description="Per-language accuracy and calibration report for a Laya checkpoint.")
    parser.add_argument("--model", help="trained native checkpoint directory or Hub ID")
    parser.add_argument("--device", default=None, help="cpu, cuda, mps (default: auto)")
    parser.add_argument("--langs", default="en",
                        help="comma-separated configs, or 'all'")
    parser.add_argument("--per-lang", type=int, default=PER_LANG)
    parser.add_argument("--n-opts", type=int, default=N_OPTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=None, help="write the JSON report here")
    parser.add_argument("--no-cases", action="store_true",
                        help="omit per-case records (smaller file)")
    args = parser.parse_args(argv)

    if args.langs.strip().lower() == "all":
        try:
            langs = available_languages()
        except Exception as exc:
            print("could not list dataset configs: %s" % exc, file=sys.stderr)
            return 2
    else:
        langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    if not langs:
        print("no languages selected", file=sys.stderr)
        return 2

    import laya_multimodal
    from laya_multimodal.models.revisions import default_checkpoint

    source = args.model or default_checkpoint()
    started = time.time()
    agent = laya_multimodal.load(source, device=args.device)
    agent.model.eval()
    payload: Dict[str, Any] = {
        "config": {
            "model": source,
            "revision": agent.checkpoint_revision,
            "device": str(agent.device),
            "max_len": agent.cfg.get("max_len"),
            "dataset": DATASET,
            "split": "test",
            "per_lang": args.per_lang,
            "n_opts": args.n_opts,
            "seed": args.seed,
            "instructions": INSTRUCTIONS,
            "temperatures": dict(agent.modality_calibration.get("text", {}).get(
                "temperature_by_options", agent.temperature_by_options)),
            "laya_version": getattr(laya_multimodal, "__version__", "unknown"),
        },
        "report": {},
        "cases": [],
    }

    for lang in langs:
        t0 = time.time()
        try:
            out = run_language(agent, lang, args.per_lang, args.n_opts,
                               args.seed)
        except Exception as exc:
            print("  %-8s FAILED: %s" % (lang, str(exc)[:110]), file=sys.stderr)
            payload["report"][lang] = {"error": str(exc)[:200]}
            continue
        payload["report"][lang] = out["report"]
        if not args.no_cases:
            payload["cases"].extend(out["cases"])
        r = out["report"]
        print("  %-8s n=%-4d acc=%.4f macro_f1=%.4f ece=%.4f conf=%.4f  (%.1fs)"
              % (lang, r.get("n", 0), r.get("accuracy", float("nan")),
                 r.get("macro_f1", float("nan")), r.get("ece", float("nan")),
                 r.get("mean_confidence", float("nan")), time.time() - t0),
              flush=True)

    scored = {k: v for k, v in payload["report"].items() if "error" not in v and v.get("n")}
    if scored:
        payload["summary"] = {
            "languages": len(scored),
            "macro_accuracy": round(sum(v["accuracy"] for v in scored.values()) / len(scored), 4),
            "macro_ece": round(sum(v["ece"] for v in scored.values()) / len(scored), 4),
            "macro_f1": round(sum(v["macro_f1"] for v in scored.values()) / len(scored), 4),
            "seconds": round(time.time() - started, 1),
        }
        print("\n  macro over %d languages: acc=%.4f  ece=%.4f  f1=%.4f"
              % (len(scored), payload["summary"]["macro_accuracy"],
                 payload["summary"]["macro_ece"], payload["summary"]["macro_f1"]))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
        print("  wrote %s" % args.out)
    return 0


if __name__ == "__main__":                      # pragma: no cover
    raise SystemExit(main())
