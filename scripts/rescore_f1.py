"""Rescore RAGTruth answers with token-F1 instead of the LLM judge, and compare supported accuracy.

    PYTHONPATH=src python scripts/rescore_f1.py runs/full

The LLM judge (stage 5b) keeps its own verdict in `correct` and the token-F1 verdict in
`correct_f1`. This script recomputes each method's test metrics with token-F1 for RAGTruth
(FEVER keeps exact match), using the thresholds frozen in report/metrics.json, and reports
the supported-accuracy difference against abstention prompting with a paired group
bootstrap (2,000 resamples over evidence groups).
"""
import json
import sys
from pathlib import Path

import numpy as np

from abstain.common import read_jsonl
from abstain.evaluate import group_weights, metrics

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/full")
items = {it["id"]: it for it in read_jsonl(run / "data" / "items.jsonl")}
M = json.load(open(run / "report" / "metrics.json"))
methods = [m for m in M if (run / "preds" / f"{m}.jsonl").exists()]


def arrays(m):
    rows = [r for r in read_jsonl(run / "preds" / f"{m}.jsonl") if r["split"] == "test"]
    its = [items[r["id"]] for r in rows]
    corr = [r["correct_f1"] if r.get("correct_f1") is not None else r["correct"] for r in rows]
    return dict(score=np.array([r["score"] for r in rows]), gen=np.array([r["gen_abstained"] for r in rows], bool),
                label=np.array([it["label"] for it in its]), group=np.array([it["group_id"] for it in its]),
                pert=np.array([it["perturbation"] for it in its]), source=np.array([it["source"] for it in its]),
                correct=np.array([bool(c) for c in corr], bool))


A = {m: arrays(m) for m in methods}
for m in methods:
    r = metrics(A[m], M[m]["tau"])
    print(f"{m:14s} coverage {100*r['coverage']:.1f}  unsupported {100*r['unsupported_rate']:.1f}  "
          f"supported acc (token-F1) {100*r['supported_accuracy']:.1f}")
ref = "prompt"
diffs = {m: [] for m in methods}
for w in group_weights(A[ref]["group"], 2000, 230):
    base = metrics(A[ref], M[ref]["tau"], w)["supported_accuracy"]
    for m in methods:
        diffs[m].append(metrics(A[m], M[m]["tau"], w)["supported_accuracy"] - base)
for m in methods:
    d = 100 * np.array(diffs[m])
    print(f"{m:14s} supported-acc difference vs {ref}: {d.mean():+.1f} pts  95% CI [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]")
