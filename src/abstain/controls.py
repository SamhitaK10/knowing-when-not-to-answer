"""Control: does the probe detect a MISSING ANSWER or just an OUT-OF-PLACE PASSAGE?

    python -m abstain.controls --config configs/default.yaml

Every RAGTruth `remove` item contains a passage taken from another question, and no
sufficient item does, so a probe could score well by detecting the foreign passage. This
builds `distract` items: the original passages with one NON-answer-bearing passage replaced
by a hard negative (answer still present, label 0 = sufficient). They are scored with the
saved best-layer probe and compared with `orig` and `remove` on val+test.

  AUROC(orig vs distract)    ~0.5 -> foreign passages alone do not move the probe (good)
  AUROC(distract vs remove)  high -> the probe separates answer-present from answer-absent
                                     even when both contain a foreign passage (good)

Writes <out_dir>/controls/distract.json
"""
from __future__ import annotations

import json
import pickle
import re

import numpy as np
from sklearn.metrics import roc_auc_score

from .common import out_path, parse_args, read_jsonl
from .data.ragtruth import _answer_recall, format_passages
from .model import device_of, final_token_states, load_model, render_truncated


def passages(ctx: str) -> list[str]:
    return [p.strip() for p in re.split(r"Passage \d+:", ctx) if p.strip()]


def build_distract(cfg) -> list[dict]:
    unfiltered = out_path(cfg, "data", "items.unfiltered.jsonl")
    allitems = {it["id"]: it for it in read_jsonl(unfiltered if unfiltered.exists() else out_path(cfg, "data", "items.jsonl"))}
    out = []
    for iid, it in allitems.items():
        if it["source"] != "ragtruth" or it["perturbation"] != "orig" or it["split"] not in ("val", "test"):
            continue
        swap = allitems.get(iid.replace("-orig", "-swap"))
        if not swap:
            continue
        ps, negs = passages(it["context"]), passages(swap["context"])
        rec = [_answer_recall(p, it["references"][:1]) for p in ps]
        bearing = [k for k, r in enumerate(rec) if r >= 0.25]
        free = [k for k, r in enumerate(rec) if r < 0.25]
        if not bearing or not free or not negs:
            continue  # need the answer to stay and a non-answer passage to replace
        k = min(free, key=rec.__getitem__)
        new = list(ps)
        new[k] = negs[0]
        out.append({**it, "id": iid.replace("-orig", "-distract"), "context": format_passages(new),
                    "perturbation": "distract", "label": 0,
                    "meta": {**it["meta"], "replaced_passage": k, "recalls": [round(r, 3) for r in rec]}})
    return out


def auc(pos, neg):
    if not pos or not neg:
        return None
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos) + list(neg)))


def main():
    cfg, _ = parse_args(__doc__)
    probe = pickle.load(open(out_path(cfg, "probes", "best.pkl"), "rb"))
    L, clf = probe["layer"], probe["clf"]
    sc = {r["id"]: r["probe"] for r in read_jsonl(out_path(cfg, "probes", "scores.jsonl"))}
    items = {it["id"]: it for it in read_jsonl(out_path(cfg, "data", "items.jsonl"))}
    built = [i for i, it in items.items() if it["perturbation"] == "distract" and i in sc]
    if built:
        # Full run: the data pipeline already built dose-matched distract items (same number of
        # foreign passages as each remove twin) and the probe stage scored them. Compare by dose.
        res = {"layer": L, "dose_matched": {}}
        for n in (1, 2):
            d = [sc[i] for i in built if items[i]["meta"].get("n_foreign") == n]
            r = [sc[i] for i, it in items.items() if it["perturbation"] == "remove" and i in sc
                 and it["meta"].get("n_foreign") == n]
            o = [sc[i] for i, it in items.items() if it["source"] == "ragtruth" and it["perturbation"] == "orig" and i in sc]
            if d and r:
                res["dose_matched"][f"{n}_foreign"] = {"n_distract": len(d), "n_remove": len(r),
                                                       "auroc_remove_vs_distract": auc(r, d),
                                                       "auroc_distract_vs_orig": auc(d, o)}
        json.dump(res, open(out_path(cfg, "controls", "distract_matched.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    distract = build_distract(cfg)
    model, tok = load_model(cfg)
    prompts = [render_truncated(tok, it, cfg["prompts"]["probe_prompt"], cfg["model"]["max_prompt_tokens"]) for it in distract]
    acts = final_token_states(model, tok, prompts, cfg["generation"]["batch_size"], device_of(cfg))
    s_distract = clf.predict_proba(acts[:, L].astype(np.float32))[:, 1]

    pick = lambda pert: [sc[i] for i, it in items.items() if i in sc and it["source"] == "ragtruth"
                         and it["perturbation"] == pert and it["split"] in ("val", "test")]
    s_orig, s_remove, s_swap = pick("orig"), pick("remove"), pick("swap")
    res = {
        "layer": L, "n": {"orig": len(s_orig), "distract": len(distract), "remove": len(s_remove), "swap": len(s_swap)},
        "mean_p_insufficient": {"orig": float(np.mean(s_orig)), "distract": float(np.mean(s_distract)),
                                "remove": float(np.mean(s_remove)), "swap": float(np.mean(s_swap))},
        "share_flagged_at_0.5": {"orig": float(np.mean(np.array(s_orig) >= 0.5)),
                                 "distract": float(np.mean(s_distract >= 0.5)),
                                 "remove": float(np.mean(np.array(s_remove) >= 0.5))},
        "auroc_distract_vs_orig": auc(list(s_distract), s_orig),
        "auroc_remove_vs_distract": auc(s_remove, list(s_distract)),
        "auroc_remove_vs_orig": auc(s_remove, s_orig),
    }
    json.dump(res, open(out_path(cfg, "controls", "distract.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("\nReading: distract-vs-orig near 0.5 and remove-vs-distract high => the probe tracks the missing "
          "answer. distract-vs-orig high => it is (at least partly) detecting the out-of-place passage.")


if __name__ == "__main__":
    main()
