"""Foreign-passage control with matched dose: RAGTruth `remove` vs `distract` items that contain
the same number of foreign passages, scored by the probe gate.

    PYTHONPATH=src python scripts/dose_matched_control.py runs/full

Reports AUROC (remove vs distract) per number of foreign passages on val+test, with a bootstrap
CI over question pairs, and mean probe P(insufficient) for orig / distract / remove.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from abstain.common import read_jsonl

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/full")
items = {it["id"]: it for it in read_jsonl(run / "data" / "items.jsonl")}
sc = {r["id"]: r["score"] for r in read_jsonl(run / "preds" / "probe_gate.jsonl")}
pool = [i for i in sc if items.get(i, {}).get("source") == "ragtruth" and items[i]["split"] in ("val", "test")]


def pick(pert, n=None):
    return [i for i in pool if items[i]["perturbation"] == pert and (n is None or items[i]["meta"].get("n_foreign") == n)]


mean = lambda ids: float(np.mean([sc[i] for i in ids]))
print(f"mean P(insufficient): orig {mean(pick('orig')):.2f}  distract {mean(pick('distract')):.2f}  remove {mean(pick('remove')):.2f}")
rng = np.random.default_rng(0)
for n in (1, 2):
    R, D = pick("remove", n), pick("distract", n)
    if not R or not D:
        continue
    auc = roc_auc_score([1] * len(R) + [0] * len(D), [sc[i] for i in R + D])
    pairs = sorted({items[i]["pair_id"] for i in R + D})
    by_pair = {p: ([i for i in R if items[i]["pair_id"] == p], [i for i in D if items[i]["pair_id"] == p]) for p in pairs}
    boot = []
    for _ in range(2000):
        draw = rng.choice(pairs, len(pairs))
        r = [sc[i] for p in draw for i in by_pair[p][0]]
        d = [sc[i] for p in draw for i in by_pair[p][1]]
        if r and d:
            boot.append(roc_auc_score([1] * len(r) + [0] * len(d), r + d))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{n} foreign passage(s): remove vs distract AUROC {auc:.3f} [{lo:.3f}, {hi:.3f}]  (n = {len(R)} vs {len(D)})")
