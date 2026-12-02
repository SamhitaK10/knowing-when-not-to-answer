"""Stage 3: layer-wise logistic probes for evidence insufficiency.

    python -m abstain.probes --config configs/default.yaml

For every layer: standardise, fit L2 logistic regression (BCE), pick C on val AUROC.
The best layer (by val AUROC) becomes the gate. Two controls guard against reading
too much into probe accuracy:
  lexical   logistic regression on surface overlap features (question/context word
            overlap, length) — does the probe beat a shallow heuristic?
  shuffled  best-layer probe trained on permuted labels — chance-level sanity check.

Writes <out_dir>/probes/: layers.json, best.pkl, scores.jsonl (probe P(insufficient)
per val/test/transfer item), auroc_by_layer.png
"""
from __future__ import annotations

import json
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import out_path, parse_args, read_jsonl, write_jsonl
from .prompts import content_tokens


def load_split(cfg, split, by_id):
    p = out_path(cfg, "acts", f"{split}.npy")
    if not p.exists():
        return None, None, None
    X = np.load(p)
    ids = json.load(open(out_path(cfg, "acts", f"{split}.ids.json")))
    y = np.array([by_id[i]["label"] for i in ids])
    return X, y, ids


def lexical_features(it: dict) -> list[float]:
    q, c = set(content_tokens(it["question"])), content_tokens(it["context"])
    cs = set(c)
    return [len(q & cs) / max(len(q), 1), np.log1p(len(c)), len(q & cs), len(cs) / max(len(c), 1)]


def fit_probe(Xtr, ytr, Xva, yva, C_grid, max_iter, seed):
    best = (-1, None, None)
    for C in C_grid:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=max_iter, random_state=seed))
        clf.fit(Xtr, ytr)
        auc = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1]) if len(set(yva)) > 1 else float("nan")
        if auc > best[0] or best[1] is None:
            best = (auc, C, clf)
    return best


def main():
    cfg, _ = parse_args(__doc__)
    pc = cfg["probe"]
    items = read_jsonl(out_path(cfg, "data", "items.jsonl"))
    by_id = {it["id"]: it for it in items}
    Xtr, ytr, _ = load_split(cfg, "train", by_id)
    Xva, yva, _ = load_split(cfg, "val", by_id)
    n_layers = Xtr.shape[1]
    layers = range(n_layers) if pc["layers"] == "all" else pc["layers"]

    res = []
    for L in layers:
        auc, C, clf = fit_probe(Xtr[:, L].astype(np.float32), ytr, Xva[:, L].astype(np.float32), yva,
                                pc["C_grid"], pc["max_iter"], cfg["seed"])
        res.append({"layer": int(L), "val_auroc": float(auc), "C": C,
                    "val_auprc": float(average_precision_score(yva, clf.predict_proba(Xva[:, L].astype(np.float32))[:, 1]))})
        print(f"layer {L:2d}  val AUROC {auc:.3f}  (C={C})")
    best = max(res, key=lambda r: r["val_auroc"])
    L = best["layer"]
    _, _, clf = fit_probe(Xtr[:, L].astype(np.float32), ytr, Xva[:, L].astype(np.float32), yva,
                          [best["C"]], pc["max_iter"], cfg["seed"])

    # controls
    rng = np.random.default_rng(cfg["seed"])
    shuf_auc, _, _ = fit_probe(Xtr[:, L].astype(np.float32), rng.permutation(ytr), Xva[:, L].astype(np.float32), yva,
                               [best["C"]], pc["max_iter"], cfg["seed"])
    tr_items = [it for it in items if it["split"] == "train"]
    va_items = [it for it in items if it["split"] == "val"]
    lex = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lex.fit([lexical_features(i) for i in tr_items], [i["label"] for i in tr_items])
    lex_auc = roc_auc_score([i["label"] for i in va_items], lex.predict_proba([lexical_features(i) for i in va_items])[:, 1])

    summary = {"best_layer": L, "best": best, "controls": {"shuffled_label_val_auroc": shuf_auc,
                                                           "lexical_val_auroc": lex_auc}, "layers": res}
    json.dump(summary, open(out_path(cfg, "probes", "layers.json"), "w"), indent=1)
    pickle.dump({"layer": L, "clf": clf, "lexical": lex}, open(out_path(cfg, "probes", "best.pkl"), "wb"))
    print(f"best layer {L}: val AUROC {best['val_auroc']:.3f} | shuffled {shuf_auc:.3f} | lexical {lex_auc:.3f}")

    rows = []
    for split in ["val", "test", "transfer"]:
        X, _, ids = load_split(cfg, split, by_id)
        if X is None:
            continue
        p = clf.predict_proba(X[:, L].astype(np.float32))[:, 1]
        pl = lex.predict_proba([lexical_features(by_id[i]) for i in ids])[:, 1]
        rows += [{"id": i, "split": split, "probe": float(a), "lexical": float(b)} for i, a, b in zip(ids, p, pl)]
    write_jsonl(out_path(cfg, "probes", "scores.jsonl"), rows)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot([r["layer"] for r in res], [r["val_auroc"] for r in res], marker="o", ms=3, label="hidden-state probe")
        ax.axhline(lex_auc, ls="--", c="gray", label="lexical baseline")
        ax.axhline(0.5, ls=":", c="lightgray")
        ax.set(xlabel="layer (0 = embeddings)", ylabel="val AUROC", title="Evidence-insufficiency probe by layer")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path(cfg, "probes", "auroc_by_layer.png"), dpi=160)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
