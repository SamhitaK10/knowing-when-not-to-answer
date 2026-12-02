"""Smoke-test assets that need no Hugging Face access:
a synthetic FEVER file in the copenlu/fever_gold_evidence schema, and a tiny randomly
initialised Qwen2 model with a locally trained BPE tokenizer and a Qwen-style chat template.
Only for checking the pipeline runs; numbers from it mean nothing.
"""
import json, random, sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/smoke_assets")
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)

# ---- synthetic FEVER ----
names = [f"Entity_{i}" for i in range(80)]
facts = ["was born in {}", "founded a company in {}", "starred in a film released in {}",
         "won an award in {}", "moved to a new city in {}", "published a book in {}", "retired in {}"]
pages = {n: [f"{n.replace('_', ' ')} {f.format(rng.randint(1900, 2020))} ." for f in rng.sample(facts, 6)] for n in names}
rows, cid = [], 0
for n in names:
    for sid, s in enumerate(pages[n]):
        lab = rng.choice(["SUPPORTS", "REFUTES"])
        claim = s[:-2] if lab == "SUPPORTS" else s.rsplit(" ", 2)[0] + f" {rng.randint(1900, 2020)}"
        rows.append({"claim": claim, "label": lab, "evidence": [[n, sid, s]], "id": f"x{cid}",
                     "verifiable": "VERIFIABLE", "original_id": cid}); cid += 1
    for _ in range(2):
        m = rng.choice(names)
        rows.append({"claim": f"{n.replace('_', ' ')} once met a famous painter", "label": "NOT ENOUGH INFO",
                     "evidence": [[m, 0, pages[m][0]], [m, 1, pages[m][1]]], "id": f"x{cid}",
                     "verifiable": "NOT VERIFIABLE", "original_id": cid}); cid += 1
with open(out / "fever_fake.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")

# ---- tiny tokenizer + model ----
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

corpus = [r["claim"] for r in rows] + [s for p in pages.values() for s in p]
rt = Path("data/raw/RAGTruth/dataset/source_info.jsonl")
if rt.exists():
    for l in list(open(rt))[:600]:
        si = json.loads(l)["source_info"]; corpus.append(json.dumps(si)[:3000])
corpus += ["Insufficient evidence. True False Evidence: Question: Answer briefly. Respond with one word: True or False."] * 50
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tk = Tokenizer(models.BPE(unk_token=None))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=2000, special_tokens=specials,
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                     "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
Qwen2ForCausalLM(cfg).save_pretrained(out / "tiny-qwen2")
tok.save_pretrained(out / "tiny-qwen2")
print("assets in", out, "| fever rows", len(rows), "| vocab", len(tok))

# ---- tiny NLI classifier (stand-in for the DeBERTa NLI model) ----
from transformers import BertConfig, BertForSequenceClassification
nli = BertForSequenceClassification(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2,
                                               num_attention_heads=2, intermediate_size=64, max_position_embeddings=512,
                                               num_labels=3, pad_token_id=tok.pad_token_id,
                                               id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
                                               label2id={"entailment": 0, "neutral": 1, "contradiction": 2}))
nli.save_pretrained(out / "tiny-nli")
tok.save_pretrained(out / "tiny-nli")
