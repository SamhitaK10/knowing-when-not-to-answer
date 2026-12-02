"""Milestone numbers that need no LLM: the lexical (surface word-overlap) gate on RAGTruth.

    PYTHONPATH=src python scripts/milestone_baseline.py runs/milestone

Trains the lexical classifier from abstain.probes on RAGTruth train, sets the threshold on
val for 90% answerable coverage, and reports test metrics with 95% group-bootstrap CIs.
A random gate at 90% coverage answers 90% of insufficient items in expectation, which is
the chance reference. Writes <run>/milestone/baseline.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from abstain.common import read_jsonl
from abstain.evaluate import calibrate_tau, group_weights, metrics
from abstain.probes import lexical_features

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/milestone")
items = [i for i in read_jsonl(run / "data" / "items.jsonl") if i["source"] == "ragtruth"]
split = {s: [i for i in items if i["split"] == s] for s in ("train", "val", "test")}

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=230))
clf.fit([lexical_features(i) for i in split["train"]], [i["label"] for i in split["train"]])


def arr(its):
    return dict(score=clf.predict_proba([lexical_features(i) for i in its])[:, 1],
                gen=np.zeros(len(its), bool), label=np.array([i["label"] for i in its]),
                correct=np.ones(len(its), bool), group=np.array([i["group_id"] for i in its]),
                pert=np.array([i["perturbation"] for i in its]))


va, te = arr(split["val"]), arr(split["test"])
tau = calibrate_tau(va, 0.90)
out = {"tau": float(tau), "n": {s: len(v) for s, v in split.items()}}


def sub(a, pert):  # all sufficient items + insufficient items of one perturbation
    m = (a["label"] == 0) | (a["pert"] == pert)
    return {k: v[m] for k, v in a.items()}


for name, a in (("val", va), ("test", te)):
    r = metrics(a, tau)
    r["auroc"] = float(roc_auc_score(a["label"], a["score"]))
    r["auprc"] = float(average_precision_score(a["label"], a["score"]))
    r["by_pert"] = {}
    for p in ("swap", "remove", "natural"):
        s = sub(a, p)
        r["by_pert"][p] = {"n_insufficient": int((s["label"] == 1).sum()),
                           "auroc": float(roc_auc_score(s["label"], s["score"])),
                           "unsupported_rate": metrics(s, tau)["unsupported_rate"]}
    out[name] = r

# group bootstrap on test
bs = {"unsupported_rate": [], "coverage": [], "auroc": [], "swap_unsup": [], "remove_unsup": [],
      "swap_auroc": [], "remove_auroc": []}
rng_groups = te["group"]
for w in group_weights(rng_groups, 2000, 230):
    m = metrics(te, tau, w)
    bs["unsupported_rate"].append(m["unsupported_rate"])
    bs["coverage"].append(m["coverage"])
    rep = np.repeat(np.arange(len(w)), w.astype(int))
    if len(set(te["label"][rep])) == 2:
        bs["auroc"].append(roc_auc_score(te["label"][rep], te["score"][rep]))
    for p in ("swap", "remove"):
        s = sub(te, p)
        ws = w[(te["label"] == 0) | (te["pert"] == p)]
        bs[f"{p}_unsup"].append(metrics(s, tau, ws)["unsupported_rate"])
        r2 = np.repeat(np.arange(len(ws)), ws.astype(int))
        if len(set(s["label"][r2])) == 2:
            bs[f"{p}_auroc"].append(roc_auc_score(s["label"][r2], s["score"][r2]))
out["test_ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
(run / "milestone").mkdir(exist_ok=True)
json.dump(out, open(run / "milestone" / "baseline.json", "w"), indent=1)
print(json.dumps(out, indent=1))
