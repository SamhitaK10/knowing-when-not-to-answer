#!/usr/bin/env bash
# CPU smoke test with a tiny random model and synthetic FEVER rows. Checks plumbing only.
set -euo pipefail
python scripts/make_smoke_assets.py runs/smoke_assets
bash scripts/run_all.sh configs/default.yaml out_dir=runs/smoke model.name=runs/smoke_assets/tiny-qwen2 \
  model.dtype=float32 model.device=cpu model.max_prompt_tokens=512 data.fever_hf_name=null \
  data.fever_local_jsonl=runs/smoke_assets/fever_fake.jsonl data.fever_max_claims=480 data.fever_max_nei=80 \
  data.audit_size=60 generation.batch_size=16 generation.max_new_tokens_qa=16 \
  intervention.max_train=160 intervention.epochs=2 intervention.batch_size=8 intervention.lr=0.01 \
  lora.max_train=160 lora.batch_size=8 dpo.max_train=80 dpo.batch_size=4 eval.bootstrap=200 \
  intervention.sufficient_target=gold nli.model=runs/smoke_assets/tiny-nli judge.model=runs/smoke_assets/tiny-qwen2
