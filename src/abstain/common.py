"""Config loading, IO helpers and seeding shared by every stage."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


class Cfg(dict):
    """dict with attribute access, recursively."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v


def _set_dotted(d: dict, key: str, value: str) -> None:
    *path, last = key.split(".")
    for p in path:
        d = d.setdefault(p, {})
    d[last] = yaml.safe_load(value)


def parse_args(description: str, extra: callable | None = None) -> tuple[Cfg, argparse.Namespace]:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. model.dtype=float32")
    if extra:
        extra(ap)
    args = ap.parse_args()
    # A list option such as --methods (nargs="*") swallows overrides written after it;
    # move any key=value tokens back to the overrides so argument order does not matter.
    for name, val in vars(args).items():
        if name != "overrides" and isinstance(val, list):
            setattr(args, name, [v for v in val if "=" not in str(v)] or None)
            args.overrides += [v for v in val if "=" in str(v)]
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for ov in args.overrides:
        k, v = ov.split("=", 1)
        _set_dotted(cfg, k, v)
    cfg = Cfg(cfg)
    seed_everything(cfg["seed"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.resolved.yaml", "w") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)
    return cfg, args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def out_path(cfg: Cfg, *parts: str) -> Path:
    p = Path(cfg["out_dir"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> int:
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
