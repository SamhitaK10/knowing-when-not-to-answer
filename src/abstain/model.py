"""Model loading and the three primitive operations every method needs:
final-prompt-token hidden states, log P(abstention text | prompt), and greedy generation.

All batches are LEFT-padded with explicit position ids, so the final prompt token is
always at index -1 and positions are correct for padded rows.
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import render

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def device_of(cfg) -> str:
    d = cfg["model"].get("device", "auto")
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return d


def load_model(cfg, adapter_dir: str | None = None):
    name = cfg["model"]["name"]
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = device_of(cfg)
    dtype = _DTYPES[cfg["model"]["dtype"]] if dev == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(dev)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tok


def decoder_layers(model):
    m = model
    for attr in ("base_model", "model"):  # peft wrapper -> causal LM -> backbone
        while hasattr(m, attr) and not hasattr(m, "layers"):
            m = getattr(m, attr)
    return m.layers


def num_layers(model) -> int:
    return len(decoder_layers(model))


def render_truncated(tok, ex: dict, mode: str, max_tokens: int) -> str:
    """Chat prompt; if too long, trim the evidence (never the instructions or question)."""
    text = render(tok, ex, mode)
    n = len(tok(text, add_special_tokens=False).input_ids)
    if n <= max_tokens:
        return text
    ctx = ex["context"]
    keep = max(200, int(len(ctx) * max_tokens / n) - 200)
    return render(tok, {**ex, "context": ctx[:keep] + " ..."}, mode)


def _positions(attn: torch.Tensor) -> torch.Tensor:
    return (attn.long().cumsum(-1) - 1).clamp(min=0)


def make_batch(tok, prompts: list[str], targets: list[str] | None, device: str):
    """Left-padded [prompt + target] batch; labels cover target tokens only.

    Returns input_ids, attention_mask, position_ids, labels, target_lens.
    """
    seqs, labs, tlens = [], [], []
    for i, p in enumerate(prompts):
        pid = tok(p, add_special_tokens=False).input_ids
        tid = tok(targets[i], add_special_tokens=False).input_ids if targets else []
        seqs.append(pid + tid)
        labs.append([-100] * len(pid) + tid)
        tlens.append(len(tid))
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(seqs), T), -100, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        ids[i, T - len(s):] = torch.tensor(s)
        lab[i, T - len(s):] = torch.tensor(l)
        att[i, T - len(s):] = 1
    return (ids.to(device), att.to(device), _positions(att).to(device), lab.to(device),
            torch.tensor(tlens, device=device))


def prompt_end_mask(target_lens: torch.Tensor, T: int, k: int) -> torch.Tensor:
    """Bool mask [B, T] marking the last k prompt tokens of each left-padded row."""
    pos = torch.arange(T, device=target_lens.device).unsqueeze(0)
    end = T - target_lens.unsqueeze(1)          # first target position
    return (pos >= end - k) & (pos < end)


@torch.no_grad()
def final_token_states(model, tok, prompts: list[str], batch_size: int, device: str) -> np.ndarray:
    """[N, n_layers + 1, d] float16 hidden states at the final prompt token (index 0 = embeddings)."""
    out = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="activations"):
        ids, att, pos, _, _ = make_batch(tok, prompts[i:i + batch_size], None, device)
        hs = model(input_ids=ids, attention_mask=att, position_ids=pos, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -1, :] for h in hs], 1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def target_logprobs(model, ids, att, pos, labels) -> tuple[torch.Tensor, torch.Tensor]:
    """(sum of log p(target tokens), number of target tokens), per row.

    Rows are left-padded, so every target sits at the end of its row: only the last K
    positions need logits (logits_to_keep), which avoids materialising a [B, T, 151k]
    tensor for long evidence prompts.
    """
    K = int((labels != -100).sum(-1).max().item()) + 1
    logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K).logits.float()
    tgt = labels[:, labels.shape[1] - K + 1:]
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    m = tgt != -100
    return (lp * m).sum(-1), m.sum(-1)


def sequence_logprob(model, ids, att, pos, labels) -> torch.Tensor:
    """Sum of log p(label tokens), per row."""
    return target_logprobs(model, ids, att, pos, labels)[0]


@torch.no_grad()
def abstain_scores(model, tok, prompts: list[str], abstain_text: str, batch_size: int, device: str,
                   edit=None) -> np.ndarray:
    """log P(abstain_text | prompt) for each prompt — the abstention score used for risk-coverage."""
    scores = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="abstain-score"):
        chunk = prompts[i:i + batch_size]
        ids, att, pos, lab, tl = make_batch(tok, chunk, [abstain_text] * len(chunk), device)
        ctx = edit.active(prompt_end_mask(tl, ids.shape[1], edit.k)) if edit else nullcontext()
        with ctx:
            scores.append(sequence_logprob(model, ids, att, pos, lab).cpu().numpy())
    return np.concatenate(scores)


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int, device: str,
             edit=None) -> list[str]:
    outs = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="generate"):
        chunk = prompts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        T = enc.input_ids.shape[1]
        zero = torch.zeros(len(chunk), dtype=torch.long, device=device)
        ctx = edit.active(prompt_end_mask(zero, T, edit.k)) if edit else nullcontext()
        with ctx:
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        outs += tok.batch_decode(g[:, T:], skip_special_tokens=True)
    return [o.strip() for o in outs]
