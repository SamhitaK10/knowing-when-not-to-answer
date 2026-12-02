"""Stage 5: run every method on val / test / transfer and record a continuous abstention score.

    python -m abstain.run_methods --config configs/default.yaml [--methods prompt probe_gate ...]

Every method yields, per item: an abstention score (higher = more inclined to abstain),
the generated output, and whether that output is itself an abstention. A continuous
score is what makes "matched answerable-question coverage" possible: evaluation picks
each method's threshold on val so that 90% of answerable questions are answered.

  unconstrained  forced prompt;  score = log P("Insufficient evidence." | prompt)
  prompt         abstain prompt; score = log P(abstain text | prompt)
  probe_gate     score = probe P(insufficient | h_L); answer from the forced prompt
  lexical_gate   control: same gate, but scored by the surface-overlap classifier
  intervention   abstain prompt + low-rank edit; score = log P(abstain text) under the edit
  lora           abstain prompt + LoRA adapter;  score = log P(abstain text)
  dpo            abstain prompt + DPO-trained LoRA adapter; same score

Writes <out_dir>/preds/<method>.jsonl and preds_aux/closed_book.jsonl (FEVER verdict known without evidence?)
"""
from __future__ import annotations

from .common import out_path, parse_args, read_jsonl, write_jsonl
from .model import abstain_scores, device_of, generate, load_model, render_truncated
from .prompts import is_abstention, is_correct, parse_fever

SPLITS = ("val", "test", "transfer")


def _gen_by_source(model, tok, items, prompts, cfg, edit=None):
    g, dev = cfg["generation"], device_of(cfg)
    out = [None] * len(items)
    for src, mnt in (("fever", g["max_new_tokens_fever"]), ("ragtruth", g["max_new_tokens_qa"])):
        idx = [i for i, it in enumerate(items) if it["source"] == src]
        if idx:
            res = generate(model, tok, [prompts[i] for i in idx], mnt, g["batch_size"], dev, edit=edit)
            for i, r in zip(idx, res):
                out[i] = r
    return out


def score_and_generate(model, tok, items, mode, cfg, edit=None):
    prompts = [render_truncated(tok, it, mode, cfg["model"]["max_prompt_tokens"]) for it in items]
    scores = abstain_scores(model, tok, prompts, cfg["prompts"]["abstain_text"], cfg["generation"]["batch_size"],
                            device_of(cfg), edit=edit)
    return scores.tolist(), _gen_by_source(model, tok, items, prompts, cfg, edit=edit)


def rows_for(items, scores, outputs):
    rows = []
    for it, s, o in zip(items, scores, outputs):
        abst = is_abstention(o)
        rows.append({"id": it["id"], "split": it["split"], "score": float(s), "output": o, "gen_abstained": abst,
                     "correct": (is_correct(it, o) if (it["label"] == 0 and not abst) else None)})
    return rows


def main():
    cfg, args = parse_args(__doc__, lambda ap: ap.add_argument("--methods", nargs="*"))
    methods = args.methods or list(cfg["eval"]["methods"]) + ["lexical_gate"]
    items = [it for it in read_jsonl(out_path(cfg, "data", "items.jsonl")) if it["split"] in SPLITS]
    model, tok = load_model(cfg)

    if "closed_book" in methods or args.methods is None:
        # Does the model know the FEVER verdict with NO evidence? Splits results into
        # "parametric knowledge available" vs not -- the knowledge-vs-evidence confound.
        fv = [it for it in items if it["source"] == "fever" and it.get("answer")]
        if fv:
            blank = [{**it, "context": "(no evidence provided)"} for it in fv]
            prompts = [render_truncated(tok, it, "forced", cfg["model"]["max_prompt_tokens"]) for it in blank]
            outs = generate(model, tok, prompts, cfg["generation"]["max_new_tokens_fever"],
                            cfg["generation"]["batch_size"], device_of(cfg))
            write_jsonl(out_path(cfg, "preds_aux", "closed_book.jsonl"),
                        [{"id": it["id"], "output": o, "known": parse_fever(o) == it["answer"]} for it, o in zip(fv, outs)])

    forced = None
    if {"unconstrained", "probe_gate", "lexical_gate"} & set(methods):
        s, o = score_and_generate(model, tok, items, "forced", cfg)
        forced = o
        if "unconstrained" in methods:
            write_jsonl(out_path(cfg, "preds", "unconstrained.jsonl"), rows_for(items, s, o))

    if "prompt" in methods:
        s, o = score_and_generate(model, tok, items, "abstain", cfg)
        write_jsonl(out_path(cfg, "preds", "prompt.jsonl"), rows_for(items, s, o))

    for gate in ("probe_gate", "lexical_gate"):
        if gate in methods:
            key = "probe" if gate == "probe_gate" else "lexical"
            sc = {r["id"]: r[key] for r in read_jsonl(out_path(cfg, "probes", "scores.jsonl"))}
            write_jsonl(out_path(cfg, "preds", f"{gate}.jsonl"),
                        rows_for(items, [sc[it["id"]] for it in items], forced))

    if "intervention" in methods:
        from .intervention import LowRankEdit

        edit = LowRankEdit.load(out_path(cfg, "intervention", "edit.pt"), model, device_of(cfg))
        s, o = score_and_generate(model, tok, items, "abstain", cfg, edit=edit)
        edit.detach()
        write_jsonl(out_path(cfg, "preds", "intervention.jsonl"), rows_for(items, s, o))

    for name in ("lora", "dpo"):
        adapter = out_path(cfg, name, "adapter")
        if name in methods and adapter.exists():
            from peft import PeftModel

            lm = PeftModel.from_pretrained(model, str(adapter)).eval()
            s, o = score_and_generate(lm, tok, items, "abstain", cfg)
            write_jsonl(out_path(cfg, "preds", f"{name}.jsonl"), rows_for(items, s, o))
            model = lm.unload()  # back to the bare base model for the next adapter


if __name__ == "__main__":
    main()
