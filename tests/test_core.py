"""Fast checks for the parts most likely to silently break results. Run: PYTHONPATH=src pytest -q"""
import numpy as np
import torch

from abstain.data.grouping import assign_splits, group_by_shared_units
from abstain.evaluate import calibrate_tau, metrics
from abstain.intervention import LowRankEdit
from abstain.model import prompt_end_mask
from abstain.prompts import is_abstention, is_correct, parse_fever


def test_shared_units_never_cross_splits():
    units = {"a": ["p1"], "b": ["p1", "p2"], "c": ["p2"], "d": ["p9"], "e": ["p7"]}
    g = group_by_shared_units(units)
    assert g["a"] == g["b"] == g["c"] and g["d"] != g["a"]
    s = assign_splits(g, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)
    assert s["a"] == s["b"] == s["c"]


def test_group_ids_stable():
    assert group_by_shared_units({"a": ["x"]}) == group_by_shared_units({"a": ["x"]})


def test_prompt_end_mask_left_padded():
    m = prompt_end_mask(torch.tensor([2, 0]), T=6, k=2)
    assert m[0].tolist() == [False, False, True, True, False, False]   # prompt ends before 2 target tokens
    assert m[1].tolist() == [False, False, False, False, True, True]


def test_edit_starts_as_identity():
    e = LowRankEdit(16, 4, 2)
    h = torch.randn(3, 5, 16)
    assert torch.allclose(e.delta(h), torch.zeros_like(h), atol=1e-5)


def test_tau_hits_coverage():
    a = dict(score=np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.8]), gen=np.zeros(6, bool),
             label=np.array([0, 0, 0, 0, 1, 1]), correct=np.ones(6, bool))
    tau = calibrate_tau(a, 0.75)
    m = metrics(a, tau)
    assert m["coverage"] >= 0.75 and m["unsupported_rate"] == 0.0


def test_parsing():
    assert is_abstention("Insufficient evidence.") and is_abstention("The passages do not mention this.")
    assert not is_abstention("The answer is 42.")
    assert parse_fever("False.") == "false"
    assert is_correct({"source": "fever", "answer": "true"}, "True")
