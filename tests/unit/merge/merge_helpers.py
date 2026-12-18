"""Shared builders for the merge-check tests: toy parents and a one-call runner."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from deltaftscan.delta.merge import MergeReport, ParentSpec, check_merge
from deltaftscan.io import open_source
from tests.toy.merges import dense_delta, low_rank_delta
from tests.toy.models import ToyConfig, toy_weights, write_toy_gguf, write_toy_safetensors

Weights = Mapping[str, np.ndarray]

#: relative size of the parents' deltas (standard deviation over that of the weights)
DELTA_SCALE = 0.1


def base_weights() -> dict[str, np.ndarray]:
    return toy_weights(seed=0)


def parent_weights(base: Weights) -> dict[str, dict[str, np.ndarray]]:
    """Four fine-tunes of ``base``: A dense, B low-rank (matrices only), C dense,
    U dense (used as the undeclared one)."""
    return {
        "A": dense_delta(base, seed=101, scale=DELTA_SCALE),
        "B": low_rank_delta(base, seed=102, rank=8, scale=DELTA_SCALE),
        "C": dense_delta(base, seed=103, scale=DELTA_SCALE),
        "U": dense_delta(base, seed=104, scale=DELTA_SCALE),
    }


def n_layers(weights: Weights) -> int:
    return 1 + max(int(n.split(".")[2]) for n in weights if n.startswith("model.layers."))


def write_model(root: Path, name: str, weights: Weights, dtype: str = "F32", fmt: str = "gguf") -> Path:
    config = ToyConfig(n_layers=n_layers(weights))
    if fmt == "gguf":
        return write_toy_gguf(root / f"{name}.gguf", dtype=dtype, config=config, weights=weights)
    return write_toy_safetensors(root / name, dtype=dtype, config=config, weights=weights)


def run_check(
    root: Path,
    merged: Weights,
    parents: Mapping[str, Weights],
    base: Weights | None,
    *,
    merged_dtype: str = "F32",
    parent_dtype: str = "F32",
    base_dtype: str | None = None,
    fmt: str = "gguf",
    declared: Mapping[str, Any] | None = None,
    densities: Mapping[str, Any] | None = None,
    undeclared: tuple[str, ...] = (),
    method: str | None = None,
    **kwargs: Any,
) -> MergeReport:
    """Write the models under ``root``, run ``check_merge`` and close the files."""
    root.mkdir(parents=True, exist_ok=True)
    sources = []
    try:
        m = open_source(write_model(root, "merged", merged, merged_dtype, fmt))
        sources.append(m)
        b = None
        if base is not None:
            b = open_source(write_model(root, "base", base, base_dtype or parent_dtype, fmt))
            sources.append(b)
        specs = []
        for name, w in parents.items():
            src = open_source(write_model(root, f"parent_{name}", w, parent_dtype, fmt))
            sources.append(src)
            specs.append(
                ParentSpec(
                    name,
                    src,
                    declared=name not in undeclared,
                    weight=(declared or {}).get(name),
                    density=(densities or {}).get(name),
                )
            )
        return check_merge(m, specs, base=b, declared_method=method, **kwargs)
    finally:
        for s in sources:
            s.close()


def parent(report: MergeReport, name: str):
    return next(p for p in report.parents if p.name == name)


def flag_ids(report: MergeReport) -> list[str]:
    return sorted(f.id for f in report.flags)
