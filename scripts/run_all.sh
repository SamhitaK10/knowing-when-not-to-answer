#!/usr/bin/env bash
# Full pipeline. Usage: bash scripts/run_all.sh [configs/default.yaml] [dotted overrides...]
set -euo pipefail
CFG=${1:-configs/default.yaml}; shift || true
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
OVR="${*:-seed=230}"   # at least one harmless override keeps the arg list non-empty
python -m abstain.data.build     --config "$CFG" $OVR   # 1. items + splits + audit sample
python -m abstain.data.nli_check --config "$CFG" $OVR   # 1b. NLI check: drop items whose evidence still decides
python -m abstain.activations    --config "$CFG" $OVR   # 2. cache final-token hidden states
python -m abstain.probes         --config "$CFG" $OVR   # 3. layer-wise probes (+ lexical / shuffled controls)
python -m abstain.targets        --config "$CFG" $OVR   # 4a. self-distilled training targets
python -m abstain.intervention   --config "$CFG" $OVR   # 4b. low-rank intervention
python -m abstain.intervention   --config "$CFG" --lora $OVR   # 4c. LoRA baseline
python -m abstain.dpo            --config "$CFG" $OVR   # 4d. DPO preference baseline
python -m abstain.run_methods    --config "$CFG" $OVR   # 5. scores + generations for every method
python -m abstain.judge          --config "$CFG" $OVR   # 5b. judge RAGTruth answer correctness
python -m abstain.evaluate       --config "$CFG" $OVR   # 6. matched-coverage metrics, CIs, curves
