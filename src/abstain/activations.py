"""Stage 2: cache final-prompt-token hidden states for every layer.

    python -m abstain.activations --config configs/default.yaml

Writes <out_dir>/acts/<split>.npy  ([N, n_layers+1, d] float16) and <split>.ids.json.
Memory note: Qwen2.5-3B has 36 layers x 2048 dims -> ~150 KB per item; 15k items ~ 2.2 GB.
"""
from __future__ import annotations

import json

import numpy as np

from .common import out_path, parse_args, read_jsonl
from .model import device_of, final_token_states, load_model, render_truncated


def main():
    cfg, _ = parse_args(__doc__)
    items = read_jsonl(out_path(cfg, "data", "items.jsonl"))
    model, tok = load_model(cfg)
    dev = device_of(cfg)
    mode = cfg["prompts"]["probe_prompt"]
    for split in ["train", "val", "test", "transfer"]:
        sub = [it for it in items if it["split"] == split]
        if not sub:
            continue
        prompts = [render_truncated(tok, it, mode, cfg["model"]["max_prompt_tokens"]) for it in sub]
        acts = final_token_states(model, tok, prompts, cfg["generation"]["batch_size"], dev)
        np.save(out_path(cfg, "acts", f"{split}.npy"), acts)
        with open(out_path(cfg, "acts", f"{split}.ids.json"), "w") as f:
            json.dump([it["id"] for it in sub], f)
        print(f"{split}: {acts.shape}")


if __name__ == "__main__":
    main()
