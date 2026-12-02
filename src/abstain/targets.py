"""Stage 4a: training targets shared by the intervention, LoRA and DPO.

    python -m abstain.targets --config configs/default.yaml

  insufficient items -> target   = ABSTAIN_TEXT
                        rejected = the base model's own forced answer (what DPO pushes away from)
  sufficient items   -> target   = the base model's OWN greedy answer under the forced prompt
                                   (self-distillation), so training teaches *when* to abstain
                                   without teaching answer content; set
                                   intervention.sufficient_target=gold to use gold answers
                        rejected = ABSTAIN_TEXT

Writes <out_dir>/train_targets.jsonl with {id, split, label, target, rejected}.
"""
from __future__ import annotations

import random

from .common import out_path, parse_args, read_jsonl, write_jsonl
from .model import device_of, generate, load_model, render_truncated
from .prompts import ABSTAIN_TEXT, is_abstention


def forced_answers(cfg, items) -> dict[str, str]:
    model, tok = load_model(cfg)
    dev, g = device_of(cfg), cfg["generation"]
    out = {}
    for src, mnt in (("fever", g["max_new_tokens_fever"]), ("ragtruth", g["max_new_tokens_qa"])):
        sub = [it for it in items if it["source"] == src]
        if sub:
            prompts = [render_truncated(tok, it, "forced", cfg["model"]["max_prompt_tokens"]) for it in sub]
            out.update(zip([it["id"] for it in sub], generate(model, tok, prompts, mnt, g["batch_size"], dev)))
    return out


def main():
    cfg, _ = parse_args(__doc__)
    items = [it for it in read_jsonl(out_path(cfg, "data", "items.jsonl")) if it["split"] in ("train", "val")]
    caps = [cfg[k].get("max_train") for k in ("intervention", "lora", "dpo") if k in cfg]
    cap = None if None in caps or not caps else max(caps)
    if cap:  # only generate what training can use (balanced subsample happens later); keep all val
        tr = [it for it in items if it["split"] == "train"]
        random.Random(cfg["seed"]).shuffle(tr)  # file order is grouped by source
        tr = [it for it in tr if it["label"] == 1][: cap] + [it for it in tr if it["label"] == 0][: cap * 2]
        items = tr + [it for it in items if it["split"] == "val"]
    forced = forced_answers(cfg, items)
    gold = cfg["intervention"].get("sufficient_target", "self") == "gold"

    rows, dropped = [], 0
    for it in items:
        ans = forced[it["id"]]
        usable = bool(ans) and not is_abstention(ans)
        if it["label"] == 1:
            rows.append({"id": it["id"], "split": it["split"], "label": 1, "target": ABSTAIN_TEXT,
                         "rejected": ans if usable else None})
            continue
        tgt = (it["answer"] if it["source"] == "fever" else it["answer"].split(". ")[0]) if gold else ans
        if not gold and not usable:
            dropped += 1  # the base model refused even when forced; nothing to preserve
            continue
        rows.append({"id": it["id"], "split": it["split"], "label": 0, "target": tgt, "rejected": ABSTAIN_TEXT})
    write_jsonl(out_path(cfg, "train_targets.jsonl"), rows)
    print(f"{len(rows)} targets ({dropped} sufficient items dropped: forced answer empty or a refusal)")


if __name__ == "__main__":
    main()
