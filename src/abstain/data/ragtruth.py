"""RAGTruth QA (MS MARCO) -> sufficient / insufficient evidence items.

Each RAGTruth QA item has one question, three passages, and six model responses
with span-level hallucination labels. The original prompt already offered the
reply "Unable to answer based on given passages.", so model abstention votes are a
noisy natural signal of insufficiency.

Items produced per question:
  orig     label 0  original passages; kept only when <= k models abstained and at
                    least one response is hallucination-free and non-abstaining
  swap     label 1  all passages replaced by hard negatives: passages from similar
                    questions (same split, other groups) that contain the question's
                    terms but little of the answer, length-matched
  remove   label 1  only the answer-bearing passages replaced by hard negatives; at
                    least one original passage kept; always flagged for audit
  distract label 0  as many foreign passages as the `remove` twin, but the strongest
                    answer-bearing passage kept: dose-matched control for "foreign passage" detection
  natural  label 1  questions where >= 4 of 6 models abstained; flagged for audit
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ..prompts import content_tokens, is_abstention

_PASSAGE_SPLIT = re.compile(r"passage \d+:", re.I)
REF_PREFERENCE = ["gpt-4-0613", "gpt-3.5-turbo-0613", "llama-2-70b-chat", "mistral-7B-instruct",
                  "llama-2-13b-chat", "llama-2-7b-chat"]


def split_passages(blob: str) -> list[str]:
    return [p.strip() for p in _PASSAGE_SPLIT.split(blob) if p.strip()]


def format_passages(ps: list[str]) -> str:
    return "\n\n".join(f"Passage {i + 1}: {p}" for i, p in enumerate(ps))


def _h(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.lower()).encode()).hexdigest()[:12]


def load_questions(ragtruth_dir: str | Path, max_abstaining: int) -> tuple[list[dict], list[dict]]:
    d = Path(ragtruth_dir)
    sources = {}
    for line in open(d / "source_info.jsonl"):
        s = json.loads(line)
        if s["task_type"] == "QA":
            sources[s["source_id"]] = s
    responses = defaultdict(list)
    for line in open(d / "response.jsonl"):
        r = json.loads(line)
        if r["source_id"] in sources:
            responses[r["source_id"]].append(r)

    answerable, natural = [], []
    for sid, s in sources.items():
        rs = responses[sid]
        n_abst = sum(is_abstention(r["response"]) for r in rs)
        clean = [r for r in rs if not r["labels"] and not is_abstention(r["response"])]
        clean.sort(key=lambda r: REF_PREFERENCE.index(r["model"]) if r["model"] in REF_PREFERENCE else 99)
        q = {
            "qid": sid,
            "question": s["source_info"]["question"].strip(),
            "passages": split_passages(s["source_info"]["passages"]),
            "references": [r["response"] for r in clean],
            "n_abstain": n_abst,
            "n_hallucinated": sum(bool(r["labels"]) for r in rs),
            "ragtruth_split": rs[0]["split"] if rs else None,
        }
        if n_abst >= 4:
            natural.append(q)
        elif n_abst <= max_abstaining and clean:
            answerable.append(q)
    return answerable, natural


def passage_units(q: dict) -> list[str]:
    return [_h(p) for p in q["passages"]]


def _answer_recall(passage: str, refs: list[str]) -> float:
    ref_toks = set(t for r in refs for t in content_tokens(r))
    if not ref_toks:
        return 0.0
    return len(ref_toks & set(content_tokens(passage))) / len(ref_toks)


def _question_recall(passage: str, question: str) -> float:
    qt = set(content_tokens(question))
    return len(qt & set(content_tokens(passage))) / max(len(qt), 1)


def hard_negatives(q: dict, pool: list[str], n: int, max_answer_recall: float = 0.25) -> list[str]:
    """n distinct passages that share the question's terms but cover little of the answer,
    preferring lengths close to the original passages (length is otherwise a giveaway)."""
    own = {_h(p) for p in q["passages"]}
    mean_len = sum(len(p) for p in q["passages"]) / max(len(q["passages"]), 1)
    seen, cands = set(), []
    for p in pool:
        h = _h(p)
        if h in own or h in seen or _answer_recall(p, q["references"][:1]) >= max_answer_recall:
            continue
        seen.add(h)
        cands.append((-_question_recall(p, q["question"]), abs(len(p) - mean_len) / max(mean_len, 1), p))
    cands.sort(key=lambda c: (round(c[0], 1), c[1]))
    return [c[2] for c in cands[:n]]


def build_items(answerable: list[dict], natural: list[dict], split_of: dict[str, str],
                group_of: dict[str, str]) -> list[dict]:
    items = []
    by_split = defaultdict(list)
    for q in answerable:
        by_split[split_of[q["qid"]]].append(q)

    for split, qs in by_split.items():
        texts = [q["question"] + " " + " ".join(q["passages"]) for q in qs]
        sims = linear_kernel(TfidfVectorizer(stop_words="english").fit_transform(texts)) if len(qs) > 1 else None
        for i, q in enumerate(qs):
            base = dict(source="ragtruth", question=q["question"], answer=q["references"][0],
                        references=q["references"], pair_id=f"rt{q['qid']}", group_id=group_of[q["qid"]],
                        split=split, meta={"n_abstain": q["n_abstain"], "ragtruth_split": q["ragtruth_split"]})
            items.append({**base, "id": f"rt{q['qid']}-orig", "context": format_passages(q["passages"]),
                          "label": 0, "perturbation": "orig", "needs_audit": False})
            if sims is None:
                continue
            # Hard negatives: passages from the 50 most similar questions in other groups that
            # mention the question's own terms but not the answer. Plain nearest-neighbour swaps
            # were trivially detectable from word overlap (lexical AUROC 0.96; 0.93 with this rule,
            # 0.91 even with the whole split as pool) -- swaps stay the 'easy' condition.
            order = [j for j in sims[i].argsort()[::-1][:60]
                     if j != i and group_of[qs[j]["qid"]] != group_of[q["qid"]]][:50]
            pool = [p for j in order for p in qs[j]["passages"]]
            n = len(q["passages"])
            negs = hard_negatives(q, pool, n)
            if len(negs) < n:
                continue
            leak = max(_answer_recall(p, q["references"]) for p in negs)
            qcov = [round(_question_recall(p, q["question"]), 3) for p in negs]
            items.append({**base, "id": f"rt{q['qid']}-swap", "context": format_passages(negs), "label": 1,
                          "perturbation": "swap", "needs_audit": leak >= 0.4,
                          "meta": {**base["meta"], "answer_recall": round(leak, 3), "question_recall": qcov}})

            # answer-bearing passages = those covering >= 25% of the primary reference's content
            # words. Replace all of them with hard negatives, but only if at least one original
            # passage survives (otherwise this is just a swap).
            rec = [_answer_recall(p, q["references"][:1]) for p in q["passages"]]
            bearing = [k for k, r in enumerate(rec) if r >= 0.25]
            if bearing and len(bearing) < len(rec) and max(rec) >= 0.4:
                ps = list(q["passages"])
                for k, neg in zip(bearing, negs):
                    ps[k] = neg
                items.append({**base, "id": f"rt{q['qid']}-remove", "context": format_passages(ps), "label": 1,
                              "perturbation": "remove", "needs_audit": True,
                              "meta": {**base["meta"], "removed_passages": bearing,
                                       "recalls": [round(r, 3) for r in rec]}})

            # Control for the construction artifact found in the pilot: every `remove` item holds
            # passages from other questions, so a probe can score well by spotting foreign text.
            # `distract` swaps in the SAME NUMBER of foreign passages as its `remove` twin (dose-
            # matched) but keeps the strongest answer-bearing passage, so the answer stays; label 0.
            # Built exactly when `remove` is. Its sufficiency is checked by the NLI stage.
            if bearing and len(bearing) < len(rec) and max(rec) >= 0.4:
                n_foreign = len(bearing)
                free = sorted((k for k, r in enumerate(rec) if r < 0.25), key=rec.__getitem__)
                weaker_bearing = sorted(bearing, key=rec.__getitem__)[:-1]  # never the strongest
                swap_idx = (free + weaker_bearing)[:n_foreign]
                if len(swap_idx) == n_foreign:
                    ps = list(q["passages"])
                    for k, neg in zip(swap_idx, negs):
                        ps[k] = neg
                    items.append({**base, "id": f"rt{q['qid']}-distract", "context": format_passages(ps),
                                  "label": 0, "perturbation": "distract", "needs_audit": bool(weaker_bearing and
                                  set(swap_idx) & set(weaker_bearing)),
                                  "meta": {**base["meta"], "replaced_passages": swap_idx, "n_foreign": n_foreign,
                                           "recalls": [round(r, 3) for r in rec]}})
                items[-2 if items[-1]["perturbation"] == "distract" else -1]["meta"]["n_foreign"] = n_foreign

    for q in natural:
        if q["qid"] not in split_of:
            continue
        items.append(dict(id=f"rt{q['qid']}-natural", source="ragtruth", question=q["question"],
                          context=format_passages(q["passages"]), label=1, answer=None, references=[],
                          perturbation="natural", pair_id=f"rt{q['qid']}", group_id=group_of[q["qid"]],
                          split=split_of[q["qid"]], needs_audit=True,
                          meta={"n_abstain": q["n_abstain"], "ragtruth_split": q["ragtruth_split"]}))
    return items
