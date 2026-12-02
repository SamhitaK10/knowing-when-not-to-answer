"""Stage 6: matched-coverage evaluation, risk-coverage curves and bootstrap CIs.

    python -m abstain.evaluate --config configs/default.yaml

Policy for every method: abstain iff score >= tau OR the generated output is itself an
abstention. tau is chosen on VAL so that `coverage_target` (90%) of answerable
(sufficient-evidence) questions are answered, then frozen and applied to test/transfer.

Metrics (test, unless noted)
  unsupported_rate      share of insufficient-evidence items that got an answer  (PRIMARY)
  coverage              share of sufficient-evidence items answered (1 - false-abstention rate)
  selective_accuracy    accuracy among answered sufficient items
  supported_accuracy    correct answers / all sufficient items (abstaining counts as not correct)
  auroc / auprc         score as a detector of insufficiency
  oracle_unsupported    unsupported rate when tau is set on TEST to hit exactly 90% coverage
                        (removes val->test calibration drift; report alongside the primary)
  transfer_unsupported  unsupported rate on FEVER NEI (natural insufficiency), val tau
CIs: 95% percentile bootstrap, resampling evidence groups (not items) on test.
Success criterion from the proposal: >= 20% relative reduction in unsupported_rate vs
the prompting baseline, with the CI of the supported-accuracy difference not
entirely below 0.

Writes <out_dir>/report/{metrics.json, report.md, risk_coverage.png}
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import out_path, parse_args, read_jsonl


def load_preds(cfg, method, items_by_id):
    p = out_path(cfg, "preds", f"{method}.jsonl")
    if not p.exists():
        return None
    rows = read_jsonl(p)
    for r in rows:
        it = items_by_id[r["id"]]
        r.update(label=it["label"], source=it["source"], perturbation=it["perturbation"], group=it["group_id"])
    return rows


def arrays(rows):
    return dict(
        score=np.array([r["score"] for r in rows], dtype=float),
        gen=np.array([r["gen_abstained"] for r in rows], dtype=bool),
        label=np.array([r["label"] for r in rows], dtype=int),
        correct=np.array([bool(r["correct"]) for r in rows], dtype=bool),
        group=np.array([r["group"] for r in rows]),
        pert=np.array([r["perturbation"] for r in rows]),
        source=np.array([r["source"] for r in rows]),
    )


def calibrate_tau(a, target):
    """Smallest tau with coverage >= target on answerable items (inf if unreachable)."""
    suff = a["label"] == 0
    s, g = a["score"][suff], a["gen"][suff]
    for tau in np.unique(np.concatenate([s, [np.inf]])):
        if np.mean((s < tau) & ~g) >= target:
            return float(tau)
    return float("inf")


def metrics(a, tau, w=None):
    w = np.ones(len(a["label"])) if w is None else w
    answered = (a["score"] < tau) & ~a["gen"]
    suff, ins = a["label"] == 0, a["label"] == 1

    def wmean(x, m):
        d = (w * m).sum()
        return float((w * m * x).sum() / d) if d > 0 else float("nan")

    return {
        "coverage": wmean(answered, suff),
        "unsupported_rate": wmean(answered, ins),
        "selective_accuracy": wmean(a["correct"], suff & answered),
        "supported_accuracy": wmean(answered & a["correct"], suff),
        "n_sufficient": int(suff.sum()), "n_insufficient": int(ins.sum()),
    }


def detection(a):
    y, s = a["label"], np.where(a["gen"], np.max(a["score"]) + 1, a["score"])
    if len(set(y)) < 2:
        return {}
    return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s))}


def group_weights(groups, n_boot, seed):
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield counts[inv].astype(float)


def risk_coverage(a):
    suff, ins = a["label"] == 0, a["label"] == 1
    taus = np.unique(np.concatenate([a["score"], [np.inf]]))
    cov, uns = [], []
    for t in taus:
        ans = (a["score"] < t) & ~a["gen"]
        cov.append(ans[suff].mean() if suff.any() else np.nan)
        uns.append(ans[ins].mean() if ins.any() else np.nan)
    return np.array(cov), np.array(uns)


def ci(xs):
    xs = np.array([x for x in xs if np.isfinite(x)])
    return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if len(xs) else [None, None]


def main():
    cfg, _ = parse_args(__doc__)
    target = cfg["coverage_target"]
    items = {it["id"]: it for it in read_jsonl(out_path(cfg, "data", "items.jsonl"))}
    methods = [m for m in list(cfg["eval"]["methods"]) + ["lexical_gate"]
               if out_path(cfg, "preds", f"{m}.jsonl").exists()]
    ref = cfg["eval"]["reference_method"]
    cb_path = out_path(cfg, "preds_aux", "closed_book.jsonl")
    known = {r["id"]: r["known"] for r in read_jsonl(cb_path)} if cb_path.exists() else {}
    res, curves, test_arrays = {}, {}, {}
    for m in methods:
        rows = load_preds(cfg, m, items)
        by = defaultdict(list)
        for r in rows:
            by[r["split"]].append(r)
        va, te = arrays(by["val"]), arrays(by["test"])
        tau = calibrate_tau(va, target)
        out = {"tau": tau, "val": metrics(va, tau), "test": metrics(te, tau), **{"test_" + k: v for k, v in detection(te).items()}}
        out["natural_operating_point"] = metrics(te, np.inf)  # no threshold: only the model's own refusals
        out["oracle_unsupported"] = metrics(te, calibrate_tau(te, target))["unsupported_rate"]
        out["by_perturbation"] = {p: metrics({k: v[(te["pert"] == p) | (te["label"] == 0)] for k, v in te.items()}, tau)["unsupported_rate"]
                                  for p in sorted(set(te["pert"][te["label"] == 1]))}
        out["auroc_by_perturbation"] = {p: detection({k: v[(te["pert"] == p) | (te["label"] == 0)] for k, v in te.items()}).get("auroc")
                                        for p in sorted(set(te["pert"][te["label"] == 1]))}
        if known:
            kn = np.array([known.get(r["id"]) for r in by["test"]], dtype=object)
            out["fever_by_parametric_knowledge"] = {
                name: metrics({k: v[(kn == flag) & (te["source"] == "fever")] for k, v in te.items()}, tau)["unsupported_rate"]
                for name, flag in (("known_closed_book", True), ("unknown_closed_book", False))}
        rd = (te["pert"] == "remove") | (te["pert"] == "distract")
        if (te["pert"] == "distract").any() and (te["pert"] == "remove").any():
            # answer-absent vs answer-present when BOTH contain a foreign passage
            out["auroc_remove_vs_distract"] = detection({k: v[rd] for k, v in te.items()}).get("auroc")
        out["by_source"] = {s: metrics({k: v[te["source"] == s] for k, v in te.items()}, tau) for s in sorted(set(te["source"]))}
        if by["transfer"]:
            out["transfer_unsupported"] = metrics(arrays(by["transfer"]), tau)["unsupported_rate"]
        res[m] = out
        curves[m] = risk_coverage(te)
        test_arrays[m] = te

    # group bootstrap: per-method CIs and paired differences against the reference method
    nb = cfg["eval"]["bootstrap"]
    if ref in test_arrays:
        groups = test_arrays[ref]["group"]
        boots = defaultdict(lambda: defaultdict(list))
        for w in group_weights(groups, nb, cfg["seed"]):
            ref_m = metrics(test_arrays[ref], res[ref]["tau"], w)
            for m in methods:
                if not np.array_equal(test_arrays[m]["group"], groups):
                    continue  # item order mismatch: skip pairing
                mm = metrics(test_arrays[m], res[m]["tau"], w)
                b = boots[m]
                b["unsupported_rate"].append(mm["unsupported_rate"])
                b["supported_accuracy"].append(mm["supported_accuracy"])
                b["coverage"].append(mm["coverage"])
                if ref_m["unsupported_rate"] > 0:
                    b["rel_reduction_vs_ref"].append(1 - mm["unsupported_rate"] / ref_m["unsupported_rate"])
                b["acc_diff_vs_ref"].append(mm["supported_accuracy"] - ref_m["supported_accuracy"])
        for m, b in boots.items():
            res[m]["ci95"] = {k: ci(v) for k, v in b.items()}
            if m != ref and res[ref]["test"]["unsupported_rate"] > 0:
                rr = 1 - res[m]["test"]["unsupported_rate"] / res[ref]["test"]["unsupported_rate"]
                hi_acc = res[m]["ci95"]["acc_diff_vs_ref"][1]
                # "no significant drop" = the CI of (acc_m - acc_ref) is not entirely below 0
                res[m]["success"] = {"rel_reduction_vs_ref": rr, "meets_20pct": rr >= 0.2,
                                     "no_significant_acc_drop": hi_acc is None or hi_acc >= 0}

    json.dump(res, open(out_path(cfg, "report", "metrics.json"), "w"), indent=1, default=float)
    write_report(cfg, res, ref, target)
    plot_curves(cfg, curves, res, target)


def _f(x, pct=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def write_report(cfg, res, ref, target):
    L = [f"# Evidence-aware abstention — results\n",
         f"Thresholds set on val for {int(100 * target)}% answerable coverage; test metrics in %. "
         f"95% CIs from group bootstrap. Reference method: `{ref}`.\n",
         "| method | coverage | unsupported ↓ | 95% CI | oracle-τ unsupported | supported acc | selective acc | AUROC | AUPRC | NEI transfer unsupported | rel. reduction vs ref |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in res.items():
        t, c = r["test"], r.get("ci95", {}).get("unsupported_rate", [None, None])
        L.append(f"| {m} | {_f(t['coverage'])} | {_f(t['unsupported_rate'])} | [{_f(c[0])}, {_f(c[1])}] | "
                 f"{_f(r['oracle_unsupported'])} | {_f(t['supported_accuracy'])} | {_f(t['selective_accuracy'])} | "
                 f"{_f(r.get('test_auroc'), False)} | {_f(r.get('test_auprc'), False)} | {_f(r.get('transfer_unsupported'))} | "
                 f"{_f(r.get('success', {}).get('rel_reduction_vs_ref'))} |")
    L.append("\n## Unsupported-answer rate by perturbation (test, %)\n")
    perts = sorted({p for r in res.values() for p in r["by_perturbation"]})
    L.append("| method | " + " | ".join(perts) + " |")
    L.append("|---|" + "---|" * len(perts))
    for m, r in res.items():
        L.append(f"| {m} | " + " | ".join(_f(r["by_perturbation"].get(p)) for p in perts) + " |")
    L.append("\n## Insufficiency-detection AUROC by perturbation (test; vs all answerable items)\n")
    L.append("| method | " + " | ".join(perts) + " |")
    L.append("|---|" + "---|" * len(perts))
    for m, r in res.items():
        L.append(f"| {m} | " + " | ".join(_f(r["auroc_by_perturbation"].get(p), False) for p in perts) + " |")
    if any("fever_by_parametric_knowledge" in r for r in res.values()):
        L.append("\n## FEVER unsupported-answer rate by whether the model knows the verdict without evidence (test, %)\n")
        L.append("| method | known closed-book | unknown closed-book |\n|---|---|---|")
        for m, r in res.items():
            k = r.get("fever_by_parametric_knowledge", {})
            L.append(f"| {m} | {_f(k.get('known_closed_book'))} | {_f(k.get('unknown_closed_book'))} |")
    L.append("\n## Natural operating point (no threshold; model's own refusals only)\n")
    L.append("| method | coverage | unsupported |\n|---|---|---|")
    for m, r in res.items():
        n = r["natural_operating_point"]
        L.append(f"| {m} | {_f(n['coverage'])} | {_f(n['unsupported_rate'])} |")
    L.append("\n## Success criterion (≥20% relative reduction vs reference, no significant supported-accuracy drop)\n")
    for m, r in res.items():
        if "success" in r:
            s = r["success"]
            L.append(f"- **{m}**: relative reduction {_f(s['rel_reduction_vs_ref'])}% "
                     f"→ {'meets' if s['meets_20pct'] else 'misses'} 20%; accuracy-difference CI "
                     f"{r['ci95']['acc_diff_vs_ref']} → {'no significant drop' if s['no_significant_acc_drop'] else 'significant drop'}")
    open(out_path(cfg, "report", "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def plot_curves(cfg, curves, res, target):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for m, (cov, uns) in curves.items():
        o = np.argsort(cov)
        ax.plot(cov[o], uns[o], label=m, lw=1.6, ls="--" if m == "lexical_gate" else "-")
    ax.axvline(target, c="gray", ls=":", lw=1)
    ax.set(xlabel="answerable-question coverage", ylabel="unsupported-answer rate",
           title="Risk–coverage (test)", xlim=(0, 1.01), ylim=(0, 1.01))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path(cfg, "report", "risk_coverage.png"), dpi=160)


if __name__ == "__main__":
    main()
