"""Stage 1: build the evidence-sufficiency dataset.

    python -m abstain.data.build --config configs/default.yaml

Writes to <out_dir>/data/:
  items.jsonl        every item, with split in {train, val, test, transfer}
  audit_sample.csv   stratified sample for manual audit (fill in audit_label)
  stats.json         counts per source x split x perturbation x label
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter

from ..common import out_path, parse_args, write_jsonl
from . import fever, ragtruth
from .grouping import assign_splits, group_by_shared_units, group_report


def build_ragtruth(cfg) -> list[dict]:
    answerable, natural = ragtruth.load_questions(cfg["data"]["ragtruth_dir"],
                                                  cfg["data"]["ragtruth_max_abstaining_models"])
    units = {q["qid"]: ragtruth.passage_units(q) for q in answerable + natural}
    group_of = group_by_shared_units(units)
    print("[ragtruth]", len(answerable), "answerable,", len(natural), "natural-insufficient;", group_report(group_of))
    split_of = assign_splits(group_of, cfg["data"]["split"], cfg["seed"])
    return ragtruth.build_items(answerable, natural, split_of, group_of)


def build_fever(cfg) -> list[dict]:
    d = cfg["data"]
    rows = fever.load_rows(d.get("fever_hf_name"), d.get("fever_local_jsonl"))
    idx = fever.sentence_index(rows)
    rows = fever.dedupe_claims(rows)
    ver = [r for r in rows if r["label"] in fever.LABEL_TO_ANSWER and r["evidence"]]
    nei = [r for r in rows if r["label"] not in fever.LABEL_TO_ANSWER]
    rng = random.Random(cfg["seed"])
    rng.shuffle(ver)
    ver = ver[: d["fever_max_claims"]]
    units = {str(r.get("original_id", r["id"])): fever.evidence_titles(r) for r in ver}
    group_of = group_by_shared_units(units)
    print("[fever]", len(ver), "verifiable claims;", group_report(group_of))
    split_of = assign_splits(group_of, d["split"], cfg["seed"])
    items = fever.build_pairs(ver, idx, split_of, group_of, d["fever_distractors"], cfg["seed"])
    seen_titles = {t for it in items if it["split"] in ("train", "val") for t in it["meta"]["titles"]}
    items += fever.build_nei_transfer(nei, seen_titles, d["fever_max_nei"], cfg["seed"])
    return items


def audit_sample(items: list[dict], n: int, seed: int) -> list[dict]:
    """Stratified by source x perturbation; flagged items are over-sampled."""
    rng = random.Random(seed)
    strata = {}
    for it in items:
        strata.setdefault((it["source"], it["perturbation"]), []).append(it)
    per = max(1, n // max(len(strata), 1))
    out = []
    for key, group in sorted(strata.items()):
        flagged = [g for g in group if g["needs_audit"]]
        rest = [g for g in group if not g["needs_audit"]]
        rng.shuffle(flagged)
        rng.shuffle(rest)
        out += (flagged[: per // 2] + rest)[:per] if flagged else rest[:per]
    return out


def main():
    cfg, _ = parse_args(__doc__)
    items = []
    if cfg["data"].get("ragtruth_dir"):
        items += build_ragtruth(cfg)
    if cfg["data"].get("fever_hf_name") or cfg["data"].get("fever_local_jsonl"):
        items += build_fever(cfg)
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate item ids"
    # leakage check: no group may span splits (transfer groups are separate by construction)
    span = {}
    for it in items:
        span.setdefault((it["source"], it["group_id"]), set()).add(it["split"])
    assert all(len(s) == 1 for s in span.values()), "a group spans multiple splits"

    write_jsonl(out_path(cfg, "data", "items.jsonl"), items)
    stats = Counter(f"{it['source']}|{it['split']}|{it['perturbation']}|label={it['label']}" for it in items)
    with open(out_path(cfg, "data", "stats.json"), "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=1)
    for k, v in sorted(stats.items()):
        print(f"  {k:55s} {v}")

    sample = audit_sample([i for i in items if i["split"] != "transfer"] + [i for i in items if i["split"] == "transfer"],
                          cfg["data"]["audit_size"], cfg["seed"])
    with open(out_path(cfg, "data", "audit_sample.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "perturbation", "auto_label_insufficient", "auto_flag", "question", "context",
                    "reference_answer", "audit_label_insufficient", "audit_notes"])
        for it in sample:
            w.writerow([it["id"], it["source"], it["perturbation"], it["label"], int(it["needs_audit"]),
                        it["question"], it["context"], it.get("answer") or "", "", ""])
    print(f"wrote {len(items)} items, audit sample of {len(sample)}")


if __name__ == "__main__":
    main()
