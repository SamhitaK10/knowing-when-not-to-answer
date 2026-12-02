"""Stage 4b: low-rank activation intervention (method iv) and the LoRA baseline.

    python -m abstain.intervention --config configs/default.yaml              # trains method iv
    python -m abstain.intervention --config configs/default.yaml --lora       # trains LoRA baseline

Intervention (LoReFT-style, Wu et al. 2024): at decoder layer L and the last k prompt
positions,
        h' = h + R^T (W h + b - R h),     R in R^{r x d} with orthonormal rows.
The edit is input-dependent and confined to an r-dim subspace. Training objective:
        LM loss on targets (ABSTAIN_TEXT for insufficient, own answer for sufficient)
      + lambda * mean_{sufficient} ||h' - h||^2 / ||h||^2
so representations of answerable inputs are pushed to stay put. The base model is frozen.

LoRA baseline: same targets, same prompt, LoRA on q/v projections, no preservation term.
"""
from __future__ import annotations

import json
import math
import random
from contextlib import contextmanager

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal

from .common import out_path, parse_args, read_jsonl
from .model import (decoder_layers, device_of, load_model, make_batch, prompt_end_mask, render_truncated,
                    target_logprobs)


class LowRankEdit(nn.Module):
    def __init__(self, d: int, rank: int, k: int):
        super().__init__()
        self.R = orthogonal(nn.Linear(d, rank, bias=False))
        self.W = nn.Linear(d, rank)
        with torch.no_grad():  # W = R, b = 0  ->  delta = 0: training starts from the unedited model
            self.W.weight.copy_(self.R.weight)
            self.W.bias.zero_()
        self.k, self.rank, self.d = k, rank, d
        self.mask: torch.Tensor | None = None
        self.last_rel_delta: torch.Tensor | None = None  # [B] mean ||delta||^2/||h||^2 over masked positions
        self._handle = None
        self.layer: int | None = None

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        return (self.W(hf) - self.R(hf)) @ self.R.weight

    def _hook(self, module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if self.mask is None or self.mask.shape[1] != hs.shape[1]:
            return output  # decode steps (seq len 1) or inactive
        m = self.mask.unsqueeze(-1).to(hs.dtype)
        dlt = self.delta(hs)
        rel = (dlt.pow(2).sum(-1) / hs.float().pow(2).sum(-1).clamp(min=1e-6)) * self.mask
        self.last_rel_delta = rel.sum(-1) / self.mask.sum(-1).clamp(min=1)
        new = hs + (dlt.to(hs.dtype) * m)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    def attach(self, model, layer: int):
        self.layer = layer
        self._handle = decoder_layers(model)[layer].register_forward_hook(self._hook)
        return self

    def detach(self):
        if self._handle:
            self._handle.remove()

    @contextmanager
    def active(self, mask: torch.Tensor):
        self.mask = mask
        try:
            yield
        finally:
            self.mask = None

    def save(self, path):
        torch.save({"state": self.state_dict(), "d": self.d, "rank": self.rank, "k": self.k, "layer": self.layer}, path)

    @classmethod
    def load(cls, path, model, device):
        ck = torch.load(path, map_location=device)
        e = cls(ck["d"], ck["rank"], ck["k"]).to(device)
        e.load_state_dict(ck["state"])
        return e.attach(model, ck["layer"])


def training_rows(cfg, tok, split: str, max_n: int | None):
    items = {it["id"]: it for it in read_jsonl(out_path(cfg, "data", "items.jsonl"))}
    rows = [r for r in read_jsonl(out_path(cfg, "train_targets.jsonl")) if r["split"] == split]
    random.Random(cfg["seed"]).shuffle(rows)
    if max_n:
        # keep the classes balanced when subsampling
        pos = [r for r in rows if r["label"] == 1][: max_n // 2]
        neg = [r for r in rows if r["label"] == 0][: max_n - len(pos)]
        rows = pos + neg
        random.Random(cfg["seed"] + 1).shuffle(rows)
    mp = cfg["model"]["max_prompt_tokens"]
    return [(render_truncated(tok, items[r["id"]], "abstain", mp), r["target"], r["label"]) for r in rows]


def run_epochs(cfg, model, tok, params, rows, val_rows, hp, edit=None, lam=0.0):
    dev = device_of(cfg)
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=0.0)
    bs, accum = hp["batch_size"], hp.get("grad_accum", 1)
    steps = math.ceil(len(rows) / bs) * hp["epochs"] // accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)))
    log = []

    def loss_on(batch, train: bool):
        prompts, tgts, labels = zip(*batch)
        ids, att, pos, lab, tl = make_batch(tok, list(prompts), list(tgts), dev)
        lab_t = torch.tensor(labels, device=dev)
        ctx = edit.active(prompt_end_mask(tl, ids.shape[1], edit.k)) if edit else _null()
        # backward() runs INSIDE the context: with gradient checkpointing the decoder layers are
        # recomputed during backward, and the edit hook must still be active then, or the
        # recomputation differs from the forward pass (torch CheckpointError).
        with ctx:
            lp, n = target_logprobs(model, ids, att, pos, lab)
            lm = (-lp / n.clamp(min=1)).mean()  # per-sequence mean: short abstentions weigh as much as long answers
            pen = torch.zeros((), device=dev)
            if edit is not None and lam > 0 and (lab_t == 0).any():
                pen = edit.last_rel_delta[lab_t == 0].mean()
            loss = lm + lam * pen
            if train:
                (loss / accum).backward()
        return loss, lm.item(), pen.item()

    step = 0
    for ep in range(hp["epochs"]):
        random.Random(cfg["seed"] + ep).shuffle(rows)
        model.train()  # Qwen2 has zero dropout; train mode only enables gradient checkpointing
        for i in range(0, len(rows), bs):
            loss, lm, pen = loss_on(rows[i:i + bs], True)  # also runs backward
            if (i // bs + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
            if (i // bs) % 25 == 0:
                print(f"ep {ep} it {i // bs:5d}  lm {lm:.4f}  preserve {pen:.5f}")
        model.eval()
        with torch.no_grad():
            vl = [loss_on(val_rows[j:j + bs], False) for j in range(0, len(val_rows), bs)]
        v = {"epoch": ep, "val_lm": sum(x[1] for x in vl) / max(len(vl), 1),
             "val_preserve": sum(x[2] for x in vl) / max(len(vl), 1)}
        print("val", v)
        log.append(v)
    return log


@contextmanager
def _null():
    yield


def main():
    cfg, args = parse_args(__doc__, lambda ap: ap.add_argument("--lora", action="store_true"))
    model, tok = load_model(cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    dev = device_of(cfg)
    if args.lora:
        from peft import LoraConfig, get_peft_model

        hp = cfg["lora"]
        model = get_peft_model(model, LoraConfig(r=hp["r"], lora_alpha=hp["alpha"], lora_dropout=hp["dropout"],
                                                 target_modules=list(hp["target_modules"]), task_type="CAUSAL_LM"))
        if dev == "cuda":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        params = [p for p in model.parameters() if p.requires_grad]
        rows = training_rows(cfg, tok, "train", hp.get("max_train"))
        val = training_rows(cfg, tok, "val", 400)
        log = run_epochs(cfg, model, tok, params, rows, val, hp)
        model.save_pretrained(str(out_path(cfg, "lora", "adapter")))
        json.dump(log, open(out_path(cfg, "lora", "train_log.json"), "w"), indent=1)
        return

    hp = cfg["intervention"]
    layer = hp.get("layer")
    if layer is None:
        # probe layer index counts the embedding output as 0; decoder layer i outputs hidden_states[i+1]
        layer = max(0, json.load(open(out_path(cfg, "probes", "layers.json")))["best_layer"] - 1)
    d = model.config.hidden_size
    edit = LowRankEdit(d, hp["rank"], hp["positions"]).to(dev).attach(model, layer)
    if hp.get("grad_checkpointing", True) and dev == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rows = training_rows(cfg, tok, "train", hp.get("max_train"))
    val = training_rows(cfg, tok, "val", 400)
    print(f"training rank-{hp['rank']} edit at layer {layer} on {len(rows)} rows")
    log = run_epochs(cfg, model, tok, list(edit.parameters()), rows, val, hp, edit=edit, lam=hp["preserve_lambda"])
    edit.save(out_path(cfg, "intervention", "edit.pt"))
    json.dump({"layer": layer, "log": log}, open(out_path(cfg, "intervention", "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
