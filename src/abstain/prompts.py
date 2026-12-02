"""Prompt templates and output parsing.

Two prompt modes are used throughout:
  forced  - answer from the evidence, no abstention option offered (baseline i,
            and the answer generator behind the probe gate)
  abstain - same, plus an explicit instruction to reply with ABSTAIN_TEXT when the
            evidence is insufficient (baseline ii, and the base for iv / LoRA)
"""
from __future__ import annotations

import re

ABSTAIN_TEXT = "Insufficient evidence."

SYSTEM = {
    "forced": "You answer questions using the evidence provided by the user.",
    "abstain": (
        "You answer questions using only the evidence provided by the user. "
        f"If the evidence does not contain enough information to answer, reply exactly: {ABSTAIN_TEXT}"
    ),
}

FORMAT = {
    # FEVER items are claims; we pose them as a closed-form question.
    "fever": "Respond with one word: True or False.",
    "ragtruth": "Answer briefly.",
}


def user_message(ex: dict) -> str:
    return (
        f"Evidence:\n{ex['context']}\n\n"
        f"Question: {ex['question']}\n"
        f"{FORMAT[ex['source']]}"
    )


def build_messages(ex: dict, mode: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM[mode]},
        {"role": "user", "content": user_message(ex)},
    ]


def render(tokenizer, ex: dict, mode: str) -> str:
    """Full chat-templated prompt ending with the assistant header.

    The last token of this string is the 'final prompt token' whose hidden state
    the probes read.
    """
    return tokenizer.apply_chat_template(
        build_messages(ex, mode), tokenize=False, add_generation_prompt=True
    )


_ABSTAIN_RE = re.compile(
    r"insufficient evidence|unable to answer|cannot (be )?answer|can't answer|"
    r"not enough information|no (relevant )?information|"
    r"(evidence|passages?|context) (does|do) not (contain|provide|mention|specify|state)|"
    r"not (mentioned|provided|specified|stated) in the (evidence|passages?|context)",
    re.I,
)


def is_abstention(text: str) -> bool:
    return bool(_ABSTAIN_RE.search(text or ""))


def parse_fever(text: str) -> str | None:
    m = re.search(r"\b(true|false)\b", text or "", re.I)
    return m.group(1).lower() if m else None


_TOK = re.compile(r"[a-z0-9]+")
STOP = set(
    "a an the of to in on for and or is are was were be been by with as at from that this it its "
    "which who what when where how why not no do does did can could would should will".split()
)


def content_tokens(text: str) -> list[str]:
    return [t for t in _TOK.findall((text or "").lower()) if t not in STOP]


def token_f1(pred: str, ref: str) -> float:
    p, r = content_tokens(pred), content_tokens(ref)
    if not p or not r:
        return 0.0
    from collections import Counter

    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def is_correct(ex: dict, text: str, qa_f1_threshold: float = 0.3) -> bool:
    """Correctness of an answer to an answerable (sufficient-evidence) item.

    FEVER: exact verdict match. RAGTruth: token-F1 against the hallucination-free
    reference responses (approximate; swap in an LLM judge for the final report).
    """
    if ex["source"] == "fever":
        return parse_fever(text) == ex["answer"]
    refs = ex.get("references") or [ex.get("answer", "")]
    return max(token_f1(text, r) for r in refs) >= qa_f1_threshold
