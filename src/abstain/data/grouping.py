"""Leakage-safe grouping and splitting.

Items that share any evidence unit (a RAGTruth passage, a FEVER Wikipedia page) are
merged into one group with union-find, and whole groups are assigned to a split.
That keeps a passage seen in training from reappearing at test time under a
different question.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict


class UnionFind:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def group_by_shared_units(item_units: dict[str, list[str]]) -> dict[str, str]:
    """item_id -> group_id, where items sharing any unit end up in one group."""
    uf = UnionFind()
    for item, units in item_units.items():
        uf.find(("i", item))
        for u in units:
            uf.union(("i", item), ("u", u))
    # md5, not hash(): group ids must be stable across processes
    return {item: "g" + hashlib.md5(repr(uf.find(("i", item))).encode()).hexdigest()[:10] for item in item_units}


def assign_splits(group_of: dict[str, str], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Greedy group assignment so each split's item share tracks its target fraction."""
    sizes = Counter(group_of.values())
    groups = sorted(sizes)
    random.Random(seed).shuffle(groups)
    total = sum(sizes.values())
    target = {s: f * total for s, f in fractions.items()}
    filled = defaultdict(int)
    split_of_group = {}
    # place big groups first so they cannot blow a small split's budget late
    for g in sorted(groups, key=lambda g: -sizes[g]):
        s = max(target, key=lambda s: (target[s] - filled[s]) / max(target[s], 1))
        split_of_group[g] = s
        filled[s] += sizes[g]
    return {item: split_of_group[g] for item, g in group_of.items()}


def group_report(group_of: dict[str, str]) -> str:
    sizes = Counter(group_of.values())
    biggest = sizes.most_common(1)[0][1] if sizes else 0
    return f"{len(group_of)} items in {len(sizes)} groups; largest group = {biggest} items"
