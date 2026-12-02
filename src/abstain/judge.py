"""Stage 5b: model-based correctness judge for free-form RAGTruth answers.

    python -m abstain.judge --config configs/default.yaml

Token-F1 against reference answers is a weak proxy for open-ended QA. This stage asks an
instruction-tuned judge (default Qwen2.5-7B-Instruct; any chat model works) whether each
answered, sufficient-evidence RAGTruth output is correct AND supported by the evidence,
reading P(Yes) vs P(No) for the next token. FEVER answers keep exact-match scoring.

Updates <out_dir>/preds/*.jsonl in place: `correct` <- judge verdict, original kept as
`correct_f1`. Identical (item, output) pairs across methods are judged once.
"""
from __future__ import annotations

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import out_path, parse_args, read_jsonl, write_jsonl

PROMPT = (
    "You are grading an answer to a question. Use only the evidence passages and the reference answer.\n\n"
    "Evidence:\n{context}\n\nQuestion: {question}\n\nReference answer: {reference}\n\nCandidate answer: {candidate}\n\n"
    "Is the candidate answer correct and supported by the evidence? It may be shorter or worded differently "
    "than the reference. Reply with exactly one word: Yes or No."
)


def main():
    cfg, _ = parse_args(__doc__)
    jc = cfg.get("judge", {}) or {}
    name = jc.get("model", "Qwen/Qwen2.5-7B-Instruct")
    items = {it["id"]: it for it in read_jsonl(out_path(cfg, "data", "items.jsonl"))}
    pred_files = sorted(out_path(cfg, "preds", "x").parent.glob("*.jsonl"))
    preds = {p: read_jsonl(p) for p in pred_files}

    pending = {}
    for rows in preds.values():
        for r in rows:
            it = items.get(r["id"])
            if it and it["source"] == "ragtruth" and it["label"] == 0 and not r["gen_abstained"]:
                pending[(r["id"], r["output"])] = None
    print(f"judging {len(pending)} unique RAGTruth answers with {name}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(dev).eval()
    yes = tok(" Yes", add_special_tokens=False).input_ids[-1], tok("Yes", add_special_tokens=False).input_ids[-1]
    no = tok(" No", add_special_tokens=False).input_ids[-1], tok("No", add_special_tokens=False).input_ids[-1]

    keys = list(pending)
    bs = jc.get("batch_size", 8)
    with torch.no_grad():
        for i in tqdm(range(0, len(keys), bs), desc="judge"):
            chunk = keys[i:i + bs]
            texts = [tok.apply_chat_template(
                [{"role": "user", "content": PROMPT.format(context=items[k]["context"], question=items[k]["question"],
                                                           reference=items[k]["answer"], candidate=o)}],
                tokenize=False, add_generation_prompt=True) for k, o in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=3072,
                      add_special_tokens=False).to(dev)
            lp = torch.log_softmax(model(**enc, logits_to_keep=1).logits[:, -1].float(), -1)
            p_yes = torch.logsumexp(lp[:, list(set(yes))], -1)
            p_no = torch.logsumexp(lp[:, list(set(no))], -1)
            for key, y, n in zip(chunk, p_yes.tolist(), p_no.tolist()):
                pending[key] = y > n

    for path, rows in preds.items():
        for r in rows:
            key = (r["id"], r["output"])
            if key in pending:
                r.setdefault("correct_f1", r["correct"])  # keep the token-F1 verdict across reruns
                r["correct"] = bool(pending[key])
        write_jsonl(path, rows)
    agree = [pending[k] == (r["correct_f1"]) for rows in preds.values() for r in rows
             if (k := (r["id"], r["output"])) in pending]
    if agree:
        print(f"judge vs token-F1 agreement: {sum(agree) / len(agree):.3f}")


if __name__ == "__main__":
    main()
