"""Stage 1b: automatic check that constructed items carry the label they claim.

    python -m abstain.data.nli_check --config configs/default.yaml

The proposal requires each modified passage to be "checked for unsupported claims". An
NLI model scores whether the evidence still decides the item:
  FEVER     hypothesis = the claim; decided if P(entail) or P(contradict) is high
  RAGTruth  hypothesis = first sentence of the reference answer (written from the original
            passages); decided if P(entail) is high for ANY passage (max over passages,
            since 3 passages exceed the NLI model's 512-token window)
Constructed insufficient items (swap / remove) that are still decided are DROPPED
(along with nothing else — their sufficient partner stays). Sufficient items the NLI model
cannot verify are only flagged (meta.nli_unverified), and the rate is reported.

Motivation: a blind first-pass audit of 30 RAGTruth `remove` items found only 16 clearly
insufficient (10 partial, 4 still answerable), while `swap` was 19/20 clean.

Rewrites <out_dir>/data/items.jsonl (backup: items.unfiltered.jsonl) and writes nli_report.json.
"""
from __future__ import annotations

import json
import re
import shutil

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..common import out_path, parse_args, read_jsonl, write_jsonl


def label_index(model) -> dict[str, int]:
    m = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    return {"entail": next(i for l, i in m.items() if l.startswith("entail")),
            "contra": next(i for l, i in m.items() if l.startswith("contra"))}


def first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s+", (text or "").strip())[0][:400]


def premises(it: dict) -> list[str]:
    if it["source"] == "ragtruth":
        return [p.strip() for p in re.split(r"Passage \d+:", it["context"]) if p.strip()]
    return [it["context"]]


def hypothesis(it: dict) -> str:
    return it["meta"]["claim"] if it["source"] == "fever" else first_sentence(it["answer"])


@torch.no_grad()
def nli_probs(model, tok, pairs, dev, bs=16):
    out = []
    for i in tqdm(range(0, len(pairs), bs), desc="nli"):
        p, h = zip(*pairs[i:i + bs])
        enc = tok(list(p), list(h), truncation="only_first", max_length=512, padding=True, return_tensors="pt").to(dev)
        out.append(torch.softmax(model(**enc).logits.float(), -1).cpu())
    return torch.cat(out) if out else torch.empty(0, 3)


def main():
    cfg, _ = parse_args(__doc__)
    nc = cfg.get("nli", {}) or {}
    name, thr = nc.get("model", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"), nc.get("threshold", 0.5)
    path = out_path(cfg, "data", "items.jsonl")
    backup = out_path(cfg, "data", "items.unfiltered.jsonl")
    if not backup.exists():
        shutil.copy(path, backup)
    items = read_jsonl(backup)  # always filter from the unfiltered build, so reruns are idempotent

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
    li = label_index(model)

    checked = [it for it in items if it.get("answer") and it["perturbation"] in ("orig", "distract", "swap", "remove")]
    pairs, owner = [], []
    for k, it in enumerate(checked):
        h = hypothesis(it)
        for p in premises(it):
            pairs.append((p, h))
            owner.append(k)
    probs = nli_probs(model, tok, pairs, dev, nc.get("batch_size", 16))
    ent, con = [0.0] * len(checked), [0.0] * len(checked)
    for k, pr in zip(owner, probs):
        ent[k] = max(ent[k], float(pr[li["entail"]]))
        con[k] = max(con[k], float(pr[li["contra"]]))

    drop, report = set(), {"threshold": thr, "model": name, "dropped": {}, "sufficient_unverified": {}}
    for it, e, c in zip(checked, ent, con):
        decided = e >= thr or (it["source"] == "fever" and c >= thr)
        it["meta"] = {**it["meta"], "nli_entail": round(e, 3), "nli_contra": round(c, 3)}
        key = f"{it['source']}|{it['perturbation']}"
        if it["label"] == 1 and decided:
            drop.add(it["id"])
            report["dropped"][key] = report["dropped"].get(key, 0) + 1
        if it["label"] == 0 and not decided:
            it["meta"]["nli_unverified"] = True
            report["sufficient_unverified"][key] = report["sufficient_unverified"].get(key, 0) + 1
    totals = {}
    for it in checked:
        k = f"{it['source']}|{it['perturbation']}"
        totals[k] = totals.get(k, 0) + 1
    report["checked"] = totals
    kept = [it for it in items if it["id"] not in drop]
    write_jsonl(path, kept)
    json.dump(report, open(out_path(cfg, "data", "nli_report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))
    print(f"kept {len(kept)} / {len(items)} items")


if __name__ == "__main__":
    main()
