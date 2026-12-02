"""Stage 4d (optional, "time permitting" in the proposal): DPO preference baseline.

    python -m abstain.dpo --config configs/default.yaml

Preference pairs come from train_targets.jsonl:
  insufficient: chosen = ABSTAIN_TEXT,           rejected = base model's forced answer
  sufficient:   chosen = base model's own answer, rejected = ABSTAIN_TEXT
Policy = base + LoRA (same adapter shape as the LoRA baseline); reference = the same model
with the adapter disabled, so no second copy of the 3B weights is needed.
    loss = -log sigmoid( beta * [(pi_c - ref_c) - (pi_r - ref_r)] )
Writes <out_dir>/dpo/adapter and dpo/train_log.json
"""
from __future__ import annotations

import json
import random

import torch
import torch.nn.functional as F

from .common import out_path, parse_args, read_jsonl
from .model import device_of, load_model, make_batch, render_truncated, target_logprobs


def pairs(cfg, tok, split, max_n):
    items = {it["id"]: it for it in read_jsonl(out_path(cfg, "data", "items.jsonl"))}
    rows = [r for r in read_jsonl(out_path(cfg, "train_targets.jsonl")) if r["split"] == split and r.get("rejected")]
    random.Random(cfg["seed"]).shuffle(rows)
    if max_n:
        pos = [r for r in rows if r["label"] == 1][: max_n // 2]
        rows = pos + [r for r in rows if r["label"] == 0][: max_n - len(pos)]
        random.Random(cfg["seed"] + 1).shuffle(rows)
    mp = cfg["model"]["max_prompt_tokens"]
    return [(render_truncated(tok, items[r["id"]], "abstain", mp), r["target"], r["rejected"]) for r in rows]


def seq_lp(model, tok, prompts, targets, dev):
    ids, att, pos, lab, _ = make_batch(tok, prompts, targets, dev)
    return target_logprobs(model, ids, att, pos, lab)[0]


def dpo_loss(model, tok, batch, beta, dev):
    prompts, chosen, rejected = map(list, zip(*batch))
    pc, pr = seq_lp(model, tok, prompts, chosen, dev), seq_lp(model, tok, prompts, rejected, dev)
    with torch.no_grad(), model.disable_adapter():
        rc, rr = seq_lp(model, tok, prompts, chosen, dev), seq_lp(model, tok, prompts, rejected, dev)
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean().item()


def main():
    cfg, _ = parse_args(__doc__)
    from peft import LoraConfig, get_peft_model

    hp, lo = cfg["dpo"], cfg["lora"]
    model, tok = load_model(cfg)
    dev = device_of(cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                                             target_modules=list(lo["target_modules"]), task_type="CAUSAL_LM"))
    if dev == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"])
    train, val = pairs(cfg, tok, "train", hp.get("max_train")), pairs(cfg, tok, "val", 300)
    bs, log = hp["batch_size"], []
    print(f"DPO on {len(train)} preference pairs, beta={hp['beta']}")
    for ep in range(hp["epochs"]):
        model.train()
        random.Random(cfg["seed"] + ep).shuffle(train)
        for i in range(0, len(train), bs):
            loss, acc = dpo_loss(model, tok, train[i:i + bs], hp["beta"], dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad()
            if (i // bs) % 25 == 0:
                print(f"ep {ep} it {i // bs:5d}  loss {loss.item():.4f}  pref-acc {acc:.2f}")
        model.eval()
        with torch.no_grad():
            v = [dpo_loss(model, tok, val[j:j + bs], hp["beta"], dev) for j in range(0, len(val), bs)]
        log.append({"epoch": ep, "val_loss": sum(x[0].item() for x in v) / max(len(v), 1),
                    "val_pref_acc": sum(x[1] for x in v) / max(len(v), 1)})
        print("val", log[-1])
    model.save_pretrained(str(out_path(cfg, "dpo", "adapter")))
    json.dump(log, open(out_path(cfg, "dpo", "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
