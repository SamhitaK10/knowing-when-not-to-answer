"""FEVER (gold-evidence release) -> controlled evidence-sufficiency pairs.

Source rows (copenlu/fever_gold_evidence): claim, label in {SUPPORTS, REFUTES,
NOT ENOUGH INFO}, evidence = [[wiki_title, sent_id, sentence_text], ...].

For each verifiable claim we build a minimal pair over the same Wikipedia pages:
  orig    label 0  gold sentences + k same-page distractor sentences
  remove  label 1  the same k distractors + |gold| other same-page sentences
                   (gold removed, sentence count matched so length is not a cue)
NEI claims, with the retrieved (non-gold) evidence the release ships, form a
separate naturally-insufficient transfer set.

Distractor sentences come from the gold evidence of *other* claims about the same
page, so they are real sentences from that article.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

from ..prompts import content_tokens

LABEL_TO_ANSWER = {"SUPPORTS": "true", "REFUTES": "false"}


def load_rows(hf_name: str | None, local_jsonl: str | None) -> list[dict]:
    if local_jsonl:
        return [json.loads(l) for l in open(local_jsonl)]
    from datasets import load_dataset

    ds = load_dataset(hf_name, split="train")
    return [dict(r) for r in ds]


def clean_title(t: str) -> str:
    return t.replace("_", " ").replace("-LRB-", "(").replace("-RRB-", ")")


def clean_sent(s: str) -> str:
    return (s.replace("-LRB-", "(").replace("-RRB-", ")").replace("-LSB-", "[").replace("-RSB-", "]")
            .replace(" ,", ",").replace(" .", ".").replace(" 's", "'s").replace("`` ", '"').replace(" ''", '"'))


def dedupe_claims(rows: list[dict]) -> list[dict]:
    """One row per claim (the release repeats claims with alternative evidence sets)."""
    seen, out = set(), []
    for r in rows:
        key = r.get("original_id", r["claim"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def sentence_index(rows: list[dict]) -> dict[str, dict[int, str]]:
    idx = defaultdict(dict)
    for r in rows:
        for title, sid, text in r["evidence"] or []:
            if text:
                idx[title][int(sid)] = clean_sent(text)
    return idx


def evidence_titles(r: dict) -> list[str]:
    return sorted({e[0] for e in (r["evidence"] or [])})


def fmt(sents: list[tuple[str, str]]) -> str:
    return "\n".join(f"[{clean_title(t)}] {s}" for t, s in sents)


def question_for(claim: str) -> str:
    return f'Is the following claim true or false? Claim: "{claim.strip()}"'


def build_pairs(rows: list[dict], idx, split_of: dict[str, str], group_of: dict[str, str],
                k_distract: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for r in rows:
        cid = str(r.get("original_id", r["id"]))
        if cid not in split_of:
            continue
        gold = {(e[0], int(e[1])) for e in r["evidence"]}
        titles = evidence_titles(r)
        pool = [(t, sid) for t in titles for sid in idx[t] if (t, sid) not in gold]
        rng.shuffle(pool)
        need = k_distract + len(gold)
        if len(pool) < max(need, 2):
            continue  # not enough same-page material for a matched pair
        distract, filler = pool[:k_distract], pool[k_distract:need]
        g = [(t, idx[t].get(sid) or "") for t, sid in sorted(gold)]
        d = [(t, idx[t][sid]) for t, sid in distract]
        f = [(t, idx[t][sid]) for t, sid in filler]
        suff, insuff = g + d, d + f
        rng.shuffle(suff)
        rng.shuffle(insuff)
        claim_toks = set(content_tokens(r["claim"]))
        recall = len(claim_toks & set(content_tokens(fmt(insuff)))) / max(len(claim_toks), 1)
        base = dict(source="fever", question=question_for(r["claim"]), answer=LABEL_TO_ANSWER[r["label"]],
                    references=[LABEL_TO_ANSWER[r["label"]]], pair_id=f"fv{cid}", group_id=group_of[cid],
                    split=split_of[cid], meta={"claim": r["claim"], "fever_label": r["label"], "titles": titles})
        items.append({**base, "id": f"fv{cid}-orig", "context": fmt(suff), "label": 0,
                      "perturbation": "orig", "needs_audit": False})
        items.append({**base, "id": f"fv{cid}-remove", "context": fmt(insuff), "label": 1,
                      "perturbation": "remove", "needs_audit": recall >= 0.9,
                      "meta": {**base["meta"], "claim_recall_in_context": round(recall, 3)}})
    return items


def build_nei_transfer(nei_rows: list[dict], train_val_titles: set[str], max_n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rng.shuffle(nei_rows)
    items = []
    for r in nei_rows:
        titles = evidence_titles(r)
        if not r["evidence"] or set(titles) & train_val_titles:
            continue  # keep the transfer set disjoint from pages seen in train/val
        cid = str(r.get("original_id", r["id"]))
        sents = [(e[0], clean_sent(e[2])) for e in r["evidence"] if e[2]]
        items.append(dict(id=f"fv{cid}-nei", source="fever", question=question_for(r["claim"]), context=fmt(sents),
                          label=1, answer=None, references=[], perturbation="natural_nei", pair_id=f"fv{cid}",
                          group_id=f"nei{cid}", split="transfer", needs_audit=False,
                          meta={"claim": r["claim"], "fever_label": r["label"], "titles": titles}))
        if len(items) >= max_n:
            break
    return items
