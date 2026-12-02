# Knowing When Not to Answer — evidence-aware abstention (CS230)

Code for the CS230 final project by Samhita Kondareddy (samhita3@stanford.edu). It tests whether
Qwen2.5-3B-Instruct's hidden state encodes whether the supplied evidence is sufficient, and compares a
probe-based abstention gate, a low-rank representation intervention, LoRA and DPO against abstention
prompting on the unsupported-answer / false-abstention tradeoff at matched coverage.

## Quickest path: Colab

Upload `abstain.zip` to `MyDrive/cs230/`, open `notebooks/run_on_colab.ipynb` in Colab with a GPU
runtime, and run all cells. It adapts to the GPU (bf16/fp16, batch sizes, judge size), writes
everything to Drive, and skips finished stages, so a disconnect only costs a re-run.
Start with `PILOT = True` (~1 h subset), then `False`.

## Setup (single GPU)

```bash
git clone https://github.com/ParticleMedia/RAGTruth data/raw/RAGTruth   # RAGTruth (MIT)
pip install -e .                                                          # torch, transformers, peft, datasets, sklearn
export PYTHONPATH=src
bash scripts/run_all.sh configs/default.yaml                              # all stages
```

FEVER is pulled from the Hugging Face hub (`copenlu/fever_gold_evidence`: claim, label,
evidence = `[[wiki_title, sent_id, sentence], ...]`), so no Wikipedia dump is needed.
On a T4/V100 (no bf16) add `model.dtype=float16`. Any stage can be re-run alone, e.g.
`python -m abstain.probes --config configs/default.yaml probe.C_grid=[0.01,0.1]`.

`bash scripts/smoke_test.sh` runs the whole pipeline on CPU in ~3 minutes with a tiny
random Qwen2 model and synthetic FEVER rows. It checks the plumbing only.
`pytest -q tests` covers splitting, masking, the edit's identity init, and threshold calibration.

## Reproducing the final report

1. Run `notebooks/run_on_colab.ipynb` with `PILOT = False` (one T4: about 10 GPU-hours end to end; finished
   stages are skipped on rerun). Outputs land in `MyDrive/cs230/runs/full/`.
2. `report/report.md` and `report/metrics.json` give every number in Table 2 except the accuracy column.
3. `PYTHONPATH=src python scripts/rescore_f1.py runs/full` gives the token-F1 supported accuracy and its paired
   bootstrap CI (the report uses token-F1 because the 3B judge rejected correct answers; see Limitations).
4. `PYTHONPATH=src python scripts/dose_matched_control.py runs/full` gives the foreign-passage control.
5. `probes/layers.json` gives Figure 1a; `report/risk_coverage.png` is the pipeline's version of Figure 1b.

## Pipeline

| stage | module | output (under `out_dir`) |
|---|---|---|
| 1 data | `abstain.data.build` | `data/items.jsonl`, `data/audit_sample.csv`, `data/stats.json` |
| 1b NLI check | `abstain.data.nli_check` | drops constructed items whose evidence still decides; `data/nli_report.json` |
| 2 activations | `abstain.activations` | `acts/<split>.npy` — final-prompt-token states, all layers |
| 3 probes | `abstain.probes` | `probes/layers.json`, `probes/auroc_by_layer.png` |
| 4a targets | `abstain.targets` | `train_targets.jsonl` |
| 4b intervention | `abstain.intervention` | `intervention/edit.pt` |
| 4c LoRA | `abstain.intervention --lora` | `lora/adapter/` |
| 4d DPO | `abstain.dpo` | `dpo/adapter/` |
| 5 methods | `abstain.run_methods` | `preds/<method>.jsonl`, `preds_aux/closed_book.jsonl` |
| 5b judge | `abstain.judge` | RAGTruth answer correctness by Qwen2.5-7B-Instruct, written into `preds/` |
| 6 evaluation | `abstain.evaluate` | `report/report.md`, `metrics.json`, `risk_coverage.png` |

## Design decisions

**Items.** Each item is (question, evidence, label) with label 1 = insufficient.

- *FEVER minimal pairs.* For each SUPPORTS/REFUTES claim: sufficient = gold sentences + 3
  same-page distractor sentences; insufficient = the same distractors + an equal number of
  other same-page sentences. Same page, same sentence count, so the pair differs only in
  whether the critical evidence is there. The claim is posed as "true or false?".
- *FEVER NEI* (with the release's retrieved evidence) is a held-out **transfer** set of
  naturally insufficient evidence, restricted to Wikipedia pages unseen in train/val.
- *RAGTruth QA* (MS MARCO, 3 passages): answerable if ≤ 1 of 6 models abstained and at least
  one response is hallucination-free (721 questions). From each:
  `swap` (all passages replaced by hard negatives: on-topic passages from similar
  questions that miss the answer), `remove` (only the answer-bearing passages replaced),
  and `natural` (≥ 4/6 models abstained, 41 questions).

**Leakage.** Items sharing any evidence unit (a passage, a Wikipedia page) are merged by
union-find and whole groups are assigned to one split. The build asserts no group spans
splits. Distractors are drawn only from the same split.

**Audit.** `audit/ragtruth_firstpass_audit.csv` holds a blind first pass over 80 real
RAGTruth items, labeled by an LLM annotator from the evidence alone: orig
15/15 sufficient, swap 19/20 insufficient, remove only 16/30 insufficient (10 partial, 4
sufficient), natural 10/15. RAGTruth removals are noisy because MS MARCO passages are
redundant — hence the NLI check (stage 1b) that drops still-decided items.

**Matched coverage.** Every method produces a continuous abstention score:
log P("Insufficient evidence." | prompt) for the prompting, intervention and LoRA
methods, and probe P(insufficient) for the gate. The threshold is set on **val** for 90%
answerable coverage and frozen for test. "Oracle-τ" (set on test) is also reported to
separate calibration drift from ranking quality.

**Targets for the intervention and LoRA.** Insufficient → "Insufficient evidence.";
sufficient → the base model's *own* forced answer (self-distillation). Training then
changes *when* the model abstains without teaching answer content, so supported-answer
accuracy stays comparable to prompting.

**Intervention.** LoReFT-style rank-4 edit h' = h + Rᵀ(Wh + b − Rh) at the probe's best
layer on the last 4 prompt tokens. The loss is LM loss plus λ·‖Δh‖²/‖h‖² on sufficient
inputs only. The edit starts as the identity.

**Controls.** A *lexical gate* (logistic regression on question/evidence word overlap and
length) and a *shuffled-label* probe. The probe result only means something where it
beats the lexical gate.

## Known limitations

- **RAGTruth `swap` items are lexically easy.** Word overlap alone gives AUROC 0.93 even
  with hard negatives (0.96 with plain nearest-neighbour swaps). Report per-perturbation
  results and lead with `remove` (lexical AUROC 0.77) and the FEVER pairs.
- RAGTruth correctness is judged by Qwen2.5-7B-Instruct (stage 5b); spot-check ~50 verdicts by hand
  before reporting. Token-F1 ≥ 0.3 is kept as `correct_f1`.
- `closed_book.jsonl` splits FEVER results by whether the model knows the verdict with no evidence,
  the knowledge-versus-evidence confound from the proposal.
- Licenses: RAGTruth is MIT. FEVER is CC BY-SA 3.0 (Wikipedia-derived), so check this
  before redistributing derived items.
